import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
import timm
import torch as ch
import yaml
from PIL import Image, ImageDraw
from scipy.stats import rankdata
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import functional as F
from utils.data import DATA_ROOT, build_transforms
from utils.metrics import artifact_size, load_detector

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"vit_small_patch16_224": "AugReg-S", "vit_base_patch16_224": "AugReg-B", "vit_large_patch16_224": "AugReg-L",
         "vit_large_patch14_clip_quickgelu_224": "CLIP-L", "vit_large_patch14_dinov2": "DINOv2-L"}
BAD = [1690, 1858, 1093, 2856, 2837, 2292, 3473, 2005, 2302, 2308]
TS = np.linspace(0.02, 0.9, 45)
RUN = re.compile(r"(.+)_(pets|cifar100)_(.+)_L\d_s(\d+)$")
PAIRS = [("slot_pen", "lora_pen"), ("diff_pen", "lora_pen"), ("slot_pen", "diff_pen"), ("fixed_pen", "lora_pen"),
         ("slot_pen", "fixed_pen"), ("lamtok_pen", "diff_pen"), ("slot_tok_pen", "slot_pen"), ("slot_tok_pen", "diff_pen"),
         ("slot_tok_pen", "lora_pen"), ("slot_tok", "slot"), ("slot_tok", "lora")]


def arm_of(label):
    m = RUN.match(label)
    if m is None:
        return label.split('.')[0], 'untouched', 0
    tags = m.group(3).split('-')
    lora = any(t.startswith('lora') for t in tags)
    arm = next((a for t, a in (('lam_tok', 'lamtok'), ('slot_tok', 'slot_tok'), ('slot_fixed', 'fixed'), ('slot', 'slot')) if t in tags), None)
    if arm is None:
        arm = ('diff' if lora else 'diff_full') if tags[0] == 'diff' else ('lora' if lora else 'head')
    return m.group(1), arm + ('_pen' if any(t.startswith('pn') for t in tags) else ''), int(m.group(4))


def geometry(base):
    m = timm.create_model(base, pretrained=False, img_size=224)
    _, tf = build_transforms(m, 224)
    resize = next(t for t in tf.transforms if type(t).__name__ == 'Resize').size
    crop = next(t for t in tf.transforms if type(t).__name__ == 'CenterCrop').size
    return resize, crop if isinstance(crop, int) else crop[0], m.patch_embed.grid_size[0]


def name_of(geom):
    return re.sub(r'\W+', '_', str(geom)).strip('_')


def to_patches(mask, geom, reduce):
    rsize, csize, g = geom
    m = np.array(F.center_crop(F.resize(Image.fromarray(mask), rsize, interpolation=F.InterpolationMode.NEAREST), csize))
    p = m.shape[0] // g
    return reduce(m[:g * p, :g * p].reshape(g, p, g, p).transpose(0, 2, 1, 3).reshape(g * g, p * p))


def pet_fraction(m):
    pet, bg = (m == 1).sum(1), (m == 2).sum(1)
    return np.where(pet + bg > 0, pet / np.maximum(pet + bg, 1), 0.5)


def decode(seg, h, w):
    m = Image.new('L', (w, h))
    if isinstance(seg, list):
        for poly in (p for p in seg if len(p) >= 6):
            ImageDraw.Draw(m).polygon(poly, fill=1)
        return np.array(m)
    flat, pos = np.zeros(h * w, np.uint8), 0
    for k, c in enumerate(seg['counts'] if isinstance(seg['counts'], list) else []):
        flat[pos:pos + c] = k % 2
        pos += c
    return flat.reshape(w, h).T.copy()


def pets_truth(geom, cache):
    path = cache / f"pets_{name_of(geom)}.npy"
    if not path.exists():
        test = OxfordIIITPet(DATA_ROOT / 'oxford-pets', split='test', target_types='segmentation')
        np.save(path, np.stack([to_patches(np.array(Image.open(s)), geom, pet_fraction) for s in test._segs]))
    return np.load(path)


def coco_truth(files, geom, cache):
    path = cache / f"coco{len(files)}_{name_of(geom)}.npy"
    if not path.exists():
        coco = DATA_ROOT / 'coco'
        names = sorted(p.name for p in (coco / 'val2017').glob('*.jpg'))
        ann = json.loads((coco / 'annotations' / 'instances_val2017.json').read_text())
        images, anns = {im['file_name']: im for im in ann['images']}, defaultdict(list)
        for a in ann['annotations']:
            anns[a['image_id']].append(a)
        objs = np.empty(len(files), dtype=object)
        for j, i in enumerate(files):
            im = images[names[i]]
            ms = [to_patches(decode(a['segmentation'], im['height'], im['width']), geom, lambda m: m.mean(1) > 0.5) for a in anns[im['id']]]
            objs[j] = np.array([o for o in ms if o.sum() >= 2], dtype=bool).reshape(-1, geom[2] ** 2)
        np.save(path, objs, allow_pickle=True)
    return list(np.load(path, allow_pickle=True))


def cls_map(attn, block):
    a = np.clip(attn.astype(np.float64)[block + 1:], 0, None).mean(0)
    return a / a.sum(1, keepdims=True)


def auroc(a, gt):
    r = rankdata(a, axis=1)
    npos, nneg = gt.sum(1), (~gt).sum(1)
    return ((r * gt).sum(1) - npos * (npos + 1) / 2) / np.maximum(npos * nneg, 1)


def iou(pred, gt):
    inter, union = (pred & gt).sum(1), (pred | gt).sum(1)
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)


def fitted_mask(a, gt):
    rel, half, pred = a / a.max(1, keepdims=True), np.arange(len(a)) % 2 == 0, np.zeros_like(gt)
    for fit, ev in ((half, ~half), (~half, half)):
        t = TS[np.argmax([iou(rel[fit] > t, gt[fit]).mean() for t in TS])]
        pred[ev] = rel[ev] > t
    return pred


def pets_metrics(z, block, fg):
    o = np.argsort(z['files'])
    keep = ~np.isin(z['files'][o], BAD)
    a, f = cls_map(z['cls_attn_blocks'][:, o], block)[keep], fg[z['files'][o]][keep]
    gt = f > 0.5
    ok = (gt.sum(1) > 0) & (gt.sum(1) < gt.shape[1])
    return {'pet_share': 100 * (a * f).sum(1).mean(), 'auroc': 100 * auroc(a[ok], gt[ok]).mean(),
            'iou': 100 * iou(fitted_mask(a[ok], gt[ok]), gt[ok]).mean(),
            'artifact_size': artifact_size(z['norms'][:, o][:, keep], block)}


def coco_metrics(z, block, objs):
    a = cls_map(z['cls_attn_blocks'], block)
    union = np.stack([o.any(0) if len(o) else np.zeros(a.shape[1], bool) for o in objs])
    ok = (union.sum(1) > 0) & (union.sum(1) < a.shape[1])
    lit = [np.mean([a[j][o].mean() > a[j][~union[j]].mean() for o in objs[j]]) for j in np.nonzero(ok)[0] if len(objs[j]) > 1]
    return {'coco_auroc': 100 * auroc(a[ok], union[ok]).mean(),
            'coco_iou': 100 * iou(fitted_mask(a[ok], union[ok]), union[ok]).mean(), 'objects_lit': 100 * np.mean(lit)}


def run_info(run_dir, arm):
    out = {}
    if (run_dir / 'results.yaml').exists():
        out['test_acc'] = 100 * float(yaml.safe_load((run_dir / 'results.yaml').read_text())['test_acc'])
    if arm.startswith(('diff', 'lamtok', 'slot')) and (run_dir / 'best.pt').exists():
        sd = ch.load(run_dir / 'best.pt', map_location='cpu', weights_only=True)['model']
        lam = [v for k, v in sd.items() if k.endswith('attn.lam')]
        slot = [v for k, v in sd.items() if k.endswith('attn.slot')]
        if lam:
            out['lam_neg_share'] = 100 * float((ch.stack(lam) < 0).float().mean())
        if slot:
            out['slot_b_mean'] = float(ch.stack(slot).float().mean())
            print(f"{run_dir.name}: b per block", " ".join(f"{b:+.2f}" for b in ch.stack(slot).float().mean(1).tolist()))
    return out


def quant_drops(path):
    rows = defaultdict(dict)
    for r in csv.DictReader(open(path)):
        rows[r['label']][r['setting']] = 100 * float(r['test_acc'])
    for label, d in rows.items():
        for name, mode in (('int8_drop', 'res'), ('int8_drop_cls', 'px')):
            xs = [d['bf16'] - d[f"W8A8-{mode}@{c}"] for c in range(3) if f"W8A8-{mode}@{c}" in d]
            if len(xs) == 3:
                yield label, name, float(np.mean(xs))


def every(a, b):
    return 'all+' if min(a) > max(b) else 'all-' if max(a) < min(b) else 'mixed'


def main():
    args = parse_args()
    cache = args.out.parent / 'truth'
    cache.mkdir(parents=True, exist_ok=True)
    table = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    geoms, fgs = {}, {}
    for path in sorted(p for d in args.results for p in (d / 'artifacts').glob('*.npz')):
        label, stem = path.stem.split('__')
        key, arm, seed = arm_of(label)
        if key not in NAMES or stem not in args.sets:
            continue
        z = np.load(path)
        base = str(z['base_model'])
        block = load_detector(base)['block']
        if base not in geoms:
            geoms[base] = geometry(base)
            fgs[base] = pets_truth(geoms[base], cache)
        if stem.startswith('pets'):
            row = pets_metrics(z, block, fgs[base])
        else:
            row = coco_metrics(z, block, coco_truth(z['files'], geoms[base], cache))
        for k, v in row.items():
            table[NAMES[key]][arm][k][seed] = float(v)
    for run_dir in args.runs:
        key, arm, seed = arm_of(run_dir.name)
        for k, v in (run_info(run_dir, arm).items() if key in NAMES else []):
            table[NAMES[key]][arm][k][seed] = v
    for path in args.quant:
        for label, k, v in quant_drops(path):
            key, arm, seed = arm_of(label)
            if key in NAMES:
                table[NAMES[key]][arm][k][seed] = v
    out = {m: {a: {k: [v[s] for s in sorted(v)] for k, v in ms.items()} for a, ms in arms.items()} for m, arms in table.items()}
    args.out.write_text(json.dumps(out, indent=1))
    lines = []
    for m, arms in out.items():
        lines.append(f"== {m}")
        for a, ms in arms.items():
            lines.append(f"  {a:11}" + " | ".join(f"{k} {'/'.join(f'{x:.1f}' for x in v)}" for k, v in ms.items()))
        for a, b in PAIRS:
            if a in arms and b in arms:
                lines.append(f"  {a} vs {b}: " + ", ".join(f"{k} {np.mean(arms[a][k]) - np.mean(arms[b][k]):+.1f} {every(arms[a][k], arms[b][k])}"
                                                    for k in ('pet_share', 'iou', 'coco_auroc', 'test_acc', 'int8_drop', 'artifact_size') if k in arms[a] and k in arms[b]))
    args.out.with_suffix('.txt').write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, nargs="+", default=[ROOT / "results" / "final", ROOT / "results" / "final_pretrained"])
    p.add_argument("--runs", type=Path, nargs="*", default=sorted((ROOT / "runs" / "final").glob("*_pets_*")))
    p.add_argument("--quant", type=Path, nargs="*", default=sorted((ROOT / "results" / "final_quant").glob("*.csv")))
    p.add_argument("--sets", nargs="+", default=["pets_3669", "coco_1000"])
    p.add_argument("--out", type=Path, default=ROOT / "results" / "final" / "tables.json")
    return p.parse_args()


if __name__ == "__main__":
    main()