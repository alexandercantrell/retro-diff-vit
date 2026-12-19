import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from utils.data import DATA_ROOT, load_dataset

ROOT = Path(__file__).resolve().parents[1]
COCO_BINS = [(1, 1), (2, 3), (4, 6), (7, 12), (13, 10**6)]


def stratified_order(labels, n, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    pools = {c: list(rng.permutation(np.flatnonzero(labels == c))) for c in np.unique(labels)}
    order, classes = [], sorted(pools)
    while len(order) < n:
        for c in classes:
            if pools[c] and len(order) < n:
                order.append(int(pools[c].pop()))
    return order


def labels_of(dataset):
    return dataset.targets if hasattr(dataset, "targets") else dataset._labels


def coco_order(root, n_per_bin=40, seed=0):
    coco = Path(root) / "coco"
    ann = json.loads((coco / "annotations" / "instances_val2017.json").read_text())
    names = {img["id"]: img["file_name"] for img in ann["images"]}
    counts = Counter(a["image_id"] for a in ann["annotations"] if not a["iscrowd"])
    objects = {names[i]: counts.get(i, 0) for i in names}
    files = sorted(p.name for p in (coco / "val2017").glob("*.jpg"))
    rng = random.Random(seed)
    picks = [rng.sample(sorted(f for f, c in objects.items() if lo <= c <= hi), n_per_bin) for lo, hi in COCO_BINS]
    index = {f: i for i, f in enumerate(files)}
    return [index[picks[b][k]] for k in range(n_per_bin) for b in range(len(COCO_BINS))]


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        if name == "coco":
            indices = coco_order(args.data_root, args.n // len(COCO_BINS), args.seed)
        else:
            indices = stratified_order(labels_of(load_dataset(args.data_root, name, train=False)), args.n, args.seed)
        path = args.out_dir / f"{name}_{args.n}.json"
        path.write_text(json.dumps(indices))
        print(f"{path}: {len(indices)} images, first five {indices[:5]}")


def parse_args():
    p = argparse.ArgumentParser(description="Recreate the fixed eval image sets.")
    p.add_argument("--datasets", nargs="+", default=["cifar100", "pets", "imagenette", "tiny", "coco"])
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out-dir", type=Path, default=ROOT / "eval_sets")
    return p.parse_args()


if __name__ == "__main__":
    main()
