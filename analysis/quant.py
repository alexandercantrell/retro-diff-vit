import argparse
import csv
from pathlib import Path
import torch as ch
from torch import nn
from evaluation import load_run, test_accuracy
from utils.data import build_loader, build_transforms

ROOT = Path(__file__).resolve().parents[1]


def fake_quant(x, lo, hi, bits=8):
    scale = (hi - lo).clamp(min=1e-8) / (2 ** bits - 1)
    zero = ch.round(-lo / scale)
    return (ch.clamp(ch.round(x / scale) + zero, 0, 2 ** bits - 1) - zero) * scale


def quantize_weights(model, bits=8):
    for m in model.blocks.modules():
        if isinstance(m, nn.Linear):
            s = m.weight.data.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / (2 ** (bits - 1) - 1)
            m.weight.data = ch.round(m.weight.data / s).clamp(-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) * s


def points(model):
    return [(m, 'pre') for m in model.blocks.modules() if isinstance(m, nn.Linear)] + [(b, 'post') for b in model.blocks]


@ch.no_grad()
def calibrate(model, pts, loader, device, skip=0, n=16):
    rng = {}
    def observe(k, x):
        x = x[:, skip:]
        lo, hi = x.min().float(), x.max().float()
        a, b = rng.get(k, (lo, hi))
        rng[k] = (ch.minimum(a, lo), ch.maximum(b, hi))
    hs = [m.register_forward_pre_hook(lambda mod, inp, k=k: observe(k, inp[0])) if kind == 'pre'
          else m.register_forward_hook(lambda mod, inp, out, k=k: observe(k, out)) for k, (m, kind) in enumerate(pts)]
    for i, (x, _) in enumerate(loader):
        if i == n:
            break
        model(x.to(device))
    for h in hs:
        h.remove()
    return rng


def quant_tokens(x, lo, hi, skip):
    if skip == 0:
        return fake_quant(x, lo, hi)
    y = x.clone()
    y[:, skip:] = fake_quant(x[:, skip:], lo, hi)
    return y


def attach(pts, rng, skip):
    return [m.register_forward_pre_hook(lambda mod, inp, r=rng[k]: (quant_tokens(inp[0], *r, skip),) + inp[1:]) if kind == 'pre'
            else m.register_forward_hook(lambda mod, inp, out, r=rng[k]: quant_tokens(out, *r, skip)) for k, (m, kind) in enumerate(pts)]


def main():
    args = parse_args()
    device = ch.device(args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = {r['label'] for r in csv.DictReader(open(args.out))} if args.out.exists() else None
    with open(args.out, 'a', newline='') as f:
        w = csv.writer(f)
        if done is None:
            w.writerow(['label', 'setting', 'test_acc'])
        for run in args.runs:
            if done and run.name in done:
                continue
            model, info = load_run(run)
            model.to(device).eval()
            _, eval_tf = build_transforms(model, 224)
            acc = lambda: test_accuracy(model, info['dataset'], eval_tf, 128, device)
            rows = [('bf16', acc())]
            calib = build_loader(info['dataset'], eval_tf, 64, split='train', num_workers=4)
            quantize_weights(model)
            pts = points(model)
            for mode, skip in (('res', 0), ('px', model.num_prefix_tokens)):
                for draw in range(args.draws):
                    ch.manual_seed(draw)
                    hs = attach(pts, calibrate(model, pts, calib, device, skip), skip)
                    rows.append((f"W8A8-{mode}@{draw}", acc()))
                    for h in hs:
                        h.remove()
            w.writerows([info['label'], s, a] for s, a in rows)
            f.flush()
            print(info['label'], " ".join(f"{s} {100 * a:.1f}" for s, a in rows), flush=True)
            del model
            ch.cuda.empty_cache()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "final_quant" / "quant.csv")
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


if __name__ == "__main__":
    main()