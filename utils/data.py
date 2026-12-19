from torchvision.datasets import CIFAR100, ImageFolder, OxfordIIITPet
from timm.data import resolve_model_data_config, create_transform
from torch.utils.data import Dataset, DataLoader, Subset
from pathlib import Path
from PIL import Image
import json
import torch as ch

DATA_ROOT = Path.home() / "data" / "difftrans"

#analysis stuff
class ImageList(Dataset):
    def __init__(self, folder, entries, transform=None):
        self.folder, self.entries, self.transform = Path(folder), list(entries), transform

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        image = Image.open(self.folder / self.entries[i]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, -1

def build_display_transform(model, img_size):
    cfg = resolve_model_data_config(model)
    cfg["input_size"] = (3, img_size, img_size)
    return create_transform(**cfg, is_training=False, use_prefetcher=True)

def load_eval_set(list_file, transform, root=DATA_ROOT):
    name = Path(list_file).stem.rsplit("_", 1)[0]
    indices = json.loads(Path(list_file).read_text())
    return Subset(load_dataset(root, name, train=False, transform=transform), indices)

#training stuff
class TinyImageNet(Dataset):
    def __init__(self, root, split="train",transform=None):
        root = Path(root)
        self.transform = transform
        self.classes = sorted((root/"wnids.txt").read_text().split())
        self.class_to_idx = {wnid:i for i, wnid in enumerate(self.classes)}
        if split == 'train':
            self.samples = [(path,self.class_to_idx[wnid]) for wnid in self.classes for path in sorted((root/"train"/wnid/"images").glob("*.JPEG"))]
        elif split=="val":
            self.samples = []
            for line in (root / "val" / "val_annotations.txt").read_text().splitlines():
                filename, wnid = line.split("\t")[:2]
                self.samples.append((root / "val" / "images" / filename, self.class_to_idx[wnid]))
        else:
            raise ValueError(f"unknown split: {split}")
        self.targets = [label for _, label in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label

def load_dataset(root,name,train=True,transform=None):
    root=Path(root)
    if name == 'cifar100':
        return CIFAR100(root/'cifar100',train=train,transform=transform,download=False)
    elif name =='pets':
        return OxfordIIITPet(root/"oxford-pets",split='trainval' if train else 'test',target_types='category',transform=transform,download=False)
    elif name == 'imagenette':
        return ImageFolder(root/"imagenette"/"imagenette2-320"/("train" if train else "val"),transform=transform)
    elif name == 'tiny':
        return TinyImageNet(root/'tiny-imagenet'/'tiny-imagenet-200',split='train' if train else 'val',transform=transform)
    elif name == "coco":
        if train:
            raise ValueError("COCO is for measuring only (it has no single-label classes)")
        folder = root / "coco" / "val2017"
        return ImageList(folder, sorted(p.name for p in folder.glob("*.jpg")), transform)
    else:
        raise ValueError("Invalid dataset")


def split_indices(n,val_fraction,seed,path=None):
    if path is not None and Path(path).exists():
        split = json.loads(Path(path).read_text())
        if split["seed"] != seed or len(split["train"]) + len(split["val"]) != n:
            raise ValueError(f"{path} was made for a different dataset or seed")
        return split["train"], split["val"]
    perm = ch.randperm(n, generator=ch.Generator().manual_seed(seed)).tolist()
    n_val = int(n * val_fraction)
    train_idx, val_idx = sorted(perm[n_val:]), sorted(perm[:n_val])
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"seed": seed, "train": train_idx, "val": val_idx}))
    return train_idx, val_idx

def build_transforms(model, img_size, aug=None):
    aug = aug or {}
    cfg = resolve_model_data_config(model)
    cfg["input_size"] = (3, img_size, img_size)
    train_tf = create_transform(**cfg, is_training=True,
                                scale=tuple(aug.get("scale", (0.5, 1.0))),
                                color_jitter=aug.get("color_jitter"),
                                auto_augment=aug.get("auto_augment"),
                                re_prob=aug.get("re_prob", 0.0))
    eval_tf = create_transform(**cfg, is_training=False)
    return train_tf, eval_tf

def build_loader(name,transform,batch_size,split='train',root=DATA_ROOT, val_fraction=0.1,seed=0,split_path=None,num_workers=8):
    train = split=='train'
    if train or  split =='eval':
        data = load_dataset(root,name,train=True,transform=transform)
        train_idx, val_idx = split_indices(len(data), val_fraction, seed, split_path)
        data = Subset(data,train_idx if train else val_idx)
    elif split =='test':
        data = load_dataset(root, name, train=False, transform=transform)
    else:
        raise ValueError("invalid split")
    loader = DataLoader(
        data,
        shuffle=train,
        drop_last = train,
        batch_size=batch_size,
        num_workers = num_workers,
        pin_memory=True,
        persistent_workers= num_workers>0
        )
    return loader
