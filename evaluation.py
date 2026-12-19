import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch as ch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from models.model import build_model
from train.eval import evaluate
from utils.data import build_display_transform, build_loader, build_transforms, load_eval_set
from utils.hooks import measure
from utils.metrics import artifact_summary, load_detector
import inspect
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from utils.interventions import TokenIntervention

ROOT = Path(__file__).resolve().parent


def load_run(run_dir):
    run_dir = Path(run_dir)
    build_config = ch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)["config"]
    allowed = inspect.signature(build_model).parameters
    build_config = {k: v for k, v in build_config.items() if k in allowed}
    model = build_model(**build_config, checkpoint=run_dir / "best.pt")
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    cfg, arm = saved["config"], saved["arm"]
    info = {"label": run_dir.name, "base_model": build_config["name"], "dataset": cfg["dataset"],
            **{k: arm.get(k) for k in ("variant", "level", "rank", "seed", "tag")},
            "aux_norm": cfg.get("aux_norm", 0.0), "lr": cfg["lr"][arm["level"]] if isinstance(cfg["lr"], dict) else cfg["lr"],
            "epochs": cfg["epochs"], "aug": bool(cfg.get("aug")),
            "train_batch_size": cfg["batch_size"]}
    return model, info


def load_pretrained(name, img_size):
    return build_model(name, img_size, None), {"label": name, "base_model": name, "dataset": None, "variant": "pretrained"}


def test_accuracy(model, dataset, eval_tf, batch_size, device):
    loader = build_loader(dataset, eval_tf, batch_size, split="test")
    accuracy, _ = evaluate(model, loader, nn.CrossEntropyLoss(), device)
    return accuracy


def measure_eval_set(model, info, eval_tf, show_tf, list_file, out_dir, device, batch_size=32, n_show=8):
    result = measure(model, DataLoader(load_eval_set(list_file, eval_tf), batch_size=batch_size, num_workers=4), device)
    show_set = load_eval_set(list_file, show_tf)
    result["show"] = np.stack([show_set[i][0].permute(1, 2, 0).numpy() for i in range(n_show)])
    result.update(files=np.asarray(json.loads(Path(list_file).read_text())), grid=np.asarray(model.patch_embed.grid_size),
                  params=np.asarray(sum(p.numel() for p in model.parameters())), base_model=np.asarray(info["base_model"]))
    np.savez(Path(out_dir) / f"{info['label']}__{Path(list_file).stem}.npz", **result)
    detector = load_detector(info["base_model"])
    return artifact_summary(result, detector) if detector else {}


def measure_model(model, info, args, device):
    model.to(device)
    if device.type == "cuda":
        ch.cuda.reset_peak_memory_stats(device)
    _, eval_tf = build_transforms(model, args.img_size)
    show_tf = build_display_transform(model, args.img_size)
    row = {**info, "params": sum(p.numel() for p in model.parameters())}
    row["test_acc"] = test_accuracy(model, info["dataset"], eval_tf, args.batch_size, device) if info["dataset"] else None
    rows = []
    for list_file in args.eval_sets:
        summary = measure_eval_set(model, info, eval_tf, show_tf, list_file, args.out_dir / "artifacts", device, args.batch_size)
        rows.append({**row, "eval_set": Path(list_file).stem, **summary})
        if summary:
            print(f"{info['label']} | {Path(list_file).stem}: {summary['outliers_per_image']:.2f} outliers/img, "
                  f"{100 * summary['cls_attn_on_outliers']:.0f}% CLS attention on outliers")
    peak_gb = ch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
    return [{**r, "peak_gb": peak_gb} for r in rows]

@ch.inference_mode()
def intervened_accuracy(model, loader, iv, mode, control, device):
    iv.mode, iv.control = mode, control
    correct = total = targets = 0
    with ch.autocast(device.type, dtype=ch.bfloat16):
        for x, y in loader:
            correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
            total += len(y)
            targets += int(iv.mask.sum())
    iv.mode, iv.control = None, False
    return correct / total, targets / total


@ch.inference_mode()
def mean_target_vector(model, loader, iv, control, device, batches=16):
    iv.collect, iv.control = [ch.zeros(model.embed_dim, device=device), 0], control
    with ch.autocast(device.type, dtype=ch.bfloat16):
        for i, (x, _) in enumerate(loader):
            if i == batches:
                break
            model(x.to(device))
    total, count = iv.collect
    iv.collect, iv.control = None, False
    return total / max(count, 1)


@ch.inference_mode()
def probe_features(model, loader, iv, device, max_images=10000):
    feats, labels = {k: [] for k in ("target", "random_patch", "patch_mean", "cls")}, []
    with ch.autocast(device.type, dtype=ch.bfloat16):
        for x, y in loader:
            model(x.to(device))
            h = iv.features.float()
            idx = ch.arange(len(h), device=h.device)
            rand = ch.randint(iv.P, h.shape[1], (len(h),), device=h.device)
            feats["target"].append(h[idx, iv.top].cpu())
            feats["random_patch"].append(h[idx, rand].cpu())
            feats["patch_mean"].append(h[:, iv.P:].mean(dim=1).cpu())
            feats["cls"].append(h[:, 0].cpu())
            labels.append(y)
            if sum(map(len, labels)) >= max_images:
                break
    return {k: ch.cat(v).numpy() for k, v in feats.items()}, ch.cat(labels).numpy()


def linear_probe(x_train, y_train, x_test, y_test):
    scaler = StandardScaler().fit(x_train)
    clf = LogisticRegression(max_iter=2000).fit(scaler.transform(x_train), y_train)
    return clf.score(scaler.transform(x_test), y_test)


def sinkmem_model(model, info, args, device):
    model.to(device).eval()
    detector = load_detector(info["base_model"])
    block = detector["block"]
    _, eval_tf = build_transforms(model, args.img_size)
    split = dict(seed=0, split_path=ROOT / "splits" / f"{info['dataset']}_seed0.json")
    train = build_loader(info["dataset"], eval_tf, args.batch_size, split="train", **split)
    test = build_loader(info["dataset"], eval_tf, args.batch_size, split="test", **split)
    targets = ["artifacts"] + (["registers"] if model.num_prefix_tokens > 1 else [])
    rows = []
    for target in targets:
        iv = TokenIntervention(model, block, detector["threshold"], target, probe_block=min(block + 3, len(model.blocks) - 1))
        base, n_targets = intervened_accuracy(model, test, iv, None, False, device)
        row = {**info, "target": target, "targets_per_image": n_targets, "test_acc": base}
        for control in (False, True):
            tag = "_control" if control else ""
            row[f"knockout{tag}"] = intervened_accuracy(model, test, iv, "knockout", control, device)[0] - base
            iv.mean_vec = mean_target_vector(model, train, iv, control, device)
            row[f"mean_ablate{tag}"] = intervened_accuracy(model, test, iv, "mean", control, device)[0] - base
        f_train, y_train = probe_features(model, train, iv, device)
        f_test, y_test = probe_features(model, test, iv, device)
        for k in f_train:
            row[f"probe_{k}"] = linear_probe(f_train[k], y_train, f_test[k], y_test)
        iv.remove()
        print(f"{info['label']} [{target}, {n_targets:.1f}/image] acc {100 * base:.1f} | knockout {100 * row['knockout']:+.1f} "
              f"(control {100 * row['knockout_control']:+.1f}) | mean-ablate {100 * row['mean_ablate']:+.1f} "
              f"(control {100 * row['mean_ablate_control']:+.1f}) | probe target {100 * row['probe_target']:.1f}, "
              f"random patch {100 * row['probe_random_patch']:.1f}")
        rows.append(row)
    return rows

def write_csv(rows, path):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    device = ch.device(args.device)
    (args.out_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    run_model = {"measure": measure_model, "sinkmem": sinkmem_model}[args.mode]
    rows = []
    for run_dir in args.runs:
        model, info = load_run(run_dir)
        rows += run_model(model, info, args, device)
        del model
        ch.cuda.empty_cache()
    for name in args.pretrained if args.mode != "sinkmem" else []:
        model, info = load_pretrained(name, args.img_size)
        rows += run_model(model, info, args, device)
        del model
        ch.cuda.empty_cache()
    out_csv = args.out_dir / f"{args.mode}.csv"
    write_csv(rows, out_csv)
    print(f"wrote {len(rows)} rows to {out_csv}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, nargs="*", default=[])
    p.add_argument("--pretrained", nargs="*", default=[])
    p.add_argument("--eval-sets", type=Path, nargs="+", default=sorted((ROOT / "eval_sets").glob("*.json")))
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--mode", required=True, choices=["measure", "sinkmem"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    return p.parse_args()


if __name__ == "__main__":
    main()
