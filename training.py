import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch as ch
import torch.nn as nn
import yaml

from models.differential_attention import DifferentialAttention
from models.model import build_model
from train.eval import evaluate
from train.train import train_one_epoch
from utils.data import build_loader, build_transforms
from utils.optimizers import build_optimizer, build_scheduler, set_freezing
from utils.metrics import load_detector

ROOT = Path(__file__).resolve().parent
NUM_CLASSES = {"cifar100": 100, "pets": 37, "imagenette": 10, "tiny": 200}
SPLIT_SEED = 0

def apply_overrides(cfg, items):
    for item in items:
        key, value = item.split("=", 1)
        value = yaml.safe_load(value)
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                pass
        *path, last = [int(p) if p.isdigit() else p for p in key.split(".")]
        node = cfg
        for p in path:
            if not isinstance(node.get(p), dict):
                node[p] = {}
            node = node[p]
        node[last] = value
    return cfg

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    ch.manual_seed(seed)
    ch.cuda.manual_seed_all(seed)


def get_lambdas(model):
    lams = [block.attn.lam.detach().float().cpu() for block in model.blocks
        if isinstance(block.attn, DifferentialAttention)]
    return ch.stack(lams).numpy() if lams else None


def run_name(cfg, args):
    variant = args.variant if args.rank is None else f"{args.variant}-lora{args.rank}"
    if cfg.get("aux_norm"):
        variant += f"-pn{float(cfg['aux_norm']):g}"
    for key in ("slot", "slot_fixed", "slot_tok", "lam_tok"):
        if cfg.get(key):
            variant += f"-{key}"
    if args.tag:
        variant += f"-{args.tag}"
    return f"{cfg['model'].split('.')[0]}_{cfg['dataset']}_{variant}_L{args.level}_s{args.seed}"


def save_checkpoint(path, model, build_config, epoch, val_acc):
    ch.save({"model": model.state_dict(), "config": build_config, "epoch": epoch, "val_acc": val_acc}, path)


def train_loop(model, train_loader, val_loader, optimizer, scheduler, criterion, device, epochs, run_dir, build_config, pen_weight, pen_blocks):
    best_acc, lambdas = -1.0, []
    with open(run_dir / "log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_loss", "train_ce", "train_norm_pen", "val_loss", "val_acc", "lam_mean", "seconds"])
        for epoch in range(epochs):
            start = time.time()
            train = train_one_epoch(model, train_loader, optimizer, scheduler, criterion, device, epoch, pen_weight=pen_weight,pen_blocks=pen_blocks)
            val_acc, val_loss = evaluate(model, val_loader, criterion, device)

            lam = get_lambdas(model)
            if lam is not None:
                lambdas.append(lam)
                np.save(run_dir / "lambdas.npy", np.stack(lambdas))   # (epochs, blocks, heads)
            lam_mean = float(lam.mean()) if lam is not None else float("nan")

            seconds = time.time() - start
            log.writerow([epoch, train['loss'],train['ce'],
                          train.get('norm',float('nan')),
                          val_loss, val_acc, lam_mean, seconds])
            f.flush()
            pens = f" | norm pen {train['norm']:.3f}" if "norm" in train else ""
            print(f"epoch {epoch} | train loss {train['loss']:.3f} (ce {train['ce']:.3f}{pens}) | val loss {val_loss:.3f} | "
                  f"val acc {100 * val_acc:.1f}% | λ mean {lam_mean:.3f} | {seconds:.0f}s")

            if val_acc > best_acc:
                best_acc = val_acc
                save_checkpoint(run_dir / "best.pt", model, build_config, epoch, val_acc)
    return best_acc


def main():
    args = parse_args()
    cfg = apply_overrides(yaml.safe_load(args.config.read_text()), args.set)
    seed_everything(args.seed)
    device = ch.device(args.device)
    build_config = dict(name=cfg["model"], img_size=cfg["img_size"], num_classes=NUM_CLASSES[cfg["dataset"]],
                        variant=args.variant, rank=args.rank, lam_init=float(cfg.get('lam_init',0.0)),
                        lam_tok=bool(cfg.get('lam_tok',False)),slot=bool(cfg.get('slot',False)),
                        slot_fixed=bool(cfg.get('slot_fixed',False)),slot_tok=bool(cfg.get('slot_tok',False)))
    run_dir = args.out_dir / run_name(cfg, args)
    run_dir.mkdir(parents=True, exist_ok=True)
    arm = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"config": cfg, "arm": arm}, sort_keys=False))

    model = build_model(**build_config).to(device)
    if device.type == "cuda":
        ch.cuda.reset_peak_memory_stats(device)
    trainable, total = set_freezing(model, args.level, cfg.get("unfrozen_blocks"))
    print(f"{run_dir.name}: {trainable / 1e6:.2f}M of {total / 1e6:.2f}M parameters trainable")

    train_tf, eval_tf = build_transforms(model, cfg["img_size"], cfg.get("aug"))
    split_path = ROOT / "splits" / f"{cfg['dataset']}_seed{SPLIT_SEED}.json"
    loader_args = dict(seed=SPLIT_SEED, split_path=split_path, num_workers=cfg["num_workers"])
    train_loader = build_loader(cfg["dataset"], train_tf, cfg["batch_size"], split="train", **loader_args)
    val_loader = build_loader(cfg["dataset"], eval_tf, cfg["batch_size"], split="eval", **loader_args)

    lr = float(cfg["lr"][args.level] if isinstance(cfg["lr"], dict) else cfg["lr"])
    optimizer = build_optimizer(model, lr, float(cfg["lam_lr"]), float(cfg["weight_decay"]))
    total_steps = cfg["epochs"] * len(train_loader)
    scheduler = build_scheduler(optimizer, total_steps, max(1, int(cfg["warmup_frac"] * total_steps)))
    criterion = nn.CrossEntropyLoss()
    pen_weight = float(cfg.get('aux_norm',0.0))
    pen_blocks = list(range(load_detector(cfg['model'])['block'],len(model.blocks))) if pen_weight else None
    best_acc = train_loop(model, train_loader, val_loader, optimizer, scheduler, criterion, device,
                          cfg["epochs"], run_dir, build_config, pen_weight, pen_blocks)
    model.load_state_dict(ch.load(run_dir / "best.pt", map_location=device, weights_only=True)["model"])
    test_loader = build_loader(cfg["dataset"], eval_tf, cfg["batch_size"], split="test", **loader_args)
    test_acc, test_loss = evaluate(model, test_loader, criterion, device)
    print(f"test acc {100 * test_acc:.1f}% (best val {100 * best_acc:.1f}%)")

    results = {
        "best_val_acc": best_acc,
        "test_acc": test_acc,
        "test_loss": test_loss,
        "params_total": total,
        "params_trainable": trainable,
        "peak_gpu_gb": ch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None,
    }
    (run_dir / "results.yaml").write_text(yaml.safe_dump(results, sort_keys=False))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--variant", default="baseline", choices=["baseline", "diff"])
    p.add_argument("--level", type=int, default=0, choices=[0, 1, 2])
    p.add_argument("--rank", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--tag", default="")
    return p.parse_args()


if __name__ == "__main__":
    main()
