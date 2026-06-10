from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset, Subset


CIFAR100_BASE_FOLDER = "cifar-100-python"
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CMC_IMAGENET100_PATH = Path(__file__).with_name("imagenet100_cmc_synsets.txt")


@dataclass(frozen=True)
class LoaderBundle:
    train: DataLoader
    test: DataLoader
    num_classes: int
    class_names: List[str]


def save_class_mapping(class_names: List[str], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mapping = {class_name: idx for idx, class_name in enumerate(class_names)}
    with output_path.open("w") as handle:
        json.dump(mapping, handle, indent=2)


def _resolve_cifar_root(data_root: str) -> str:
    root = Path(data_root)
    if root.name == CIFAR100_BASE_FOLDER:
        return str(root.parent)
    return str(root)


def _cifar100_transforms():
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=CIFAR100_MEAN, std=CIFAR100_STD),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=CIFAR100_MEAN, std=CIFAR100_STD),
        ]
    )
    return train_transform, test_transform


def _build_cifar100_loaders(args) -> LoaderBundle:
    train_transform, test_transform = _cifar100_transforms()
    cifar_root = _resolve_cifar_root(args.data_root)
    train_dataset = torchvision.datasets.CIFAR100(
        root=cifar_root,
        train=True,
        download=args.download,
        transform=train_transform,
    )
    test_dataset = torchvision.datasets.CIFAR100(
        root=cifar_root,
        train=False,
        download=args.download,
        transform=test_transform,
    )
    class_names = list(train_dataset.classes)
    print(f"  CIFAR-100: {len(train_dataset)} train / {len(test_dataset)} test samples")
    return LoaderBundle(
        train=DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
        ),
        test=DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        ),
        num_classes=100,
        class_names=class_names,
    )


def _load_cmc_imagenet100_synsets() -> List[str]:
    if not CMC_IMAGENET100_PATH.is_file():
        raise FileNotFoundError(f"Missing CMC split file: {CMC_IMAGENET100_PATH}")
    synsets = [
        line.strip()
        for line in CMC_IMAGENET100_PATH.read_text().splitlines()
        if line.strip()
    ]
    if len(synsets) != 100:
        raise ValueError(
            f"Expected 100 synsets in {CMC_IMAGENET100_PATH}, found {len(synsets)}"
        )
    return synsets


def _find_imagenet_split_dir(imagenet_root: str, split: str) -> Path:
    root = Path(imagenet_root)
    candidates = [
        root / split,
        root / "ImageNet" / split,
        root / "ILSVRC" / "Data" / "CLS-LOC" / split,
        root / "ImageNet" / "ILSVRC" / "Data" / "CLS-LOC" / split,
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    tried = "\n".join(f"  {candidate}" for candidate in candidates)
    raise FileNotFoundError(f"Cannot find ImageNet {split} directory. Tried:\n{tried}")


def _resolve_imagenet100_synsets(args, train_dir: Path) -> List[str]:
    all_synsets = sorted(path.name for path in train_dir.iterdir() if path.is_dir())
    if len(all_synsets) < args.num_classes:
        raise ValueError(
            f"Found only {len(all_synsets)} ImageNet classes, need {args.num_classes}"
        )

    if args.imagenet100_split == "cmc":
        synsets = _load_cmc_imagenet100_synsets()
        if args.num_classes != len(synsets):
            raise ValueError("The CMC ImageNet-100 split requires --num-classes 100")
        missing = [synset for synset in synsets if synset not in all_synsets]
        if missing:
            shown = ", ".join(missing[:10])
            suffix = " ..." if len(missing) > 10 else ""
            raise ValueError(f"Missing CMC synset directories: {shown}{suffix}")
        return synsets

    if args.imagenet100_split != "random":
        raise ValueError("--imagenet100-split must be 'cmc' or 'random'")

    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(all_synsets), generator=generator)[: args.num_classes]
    return sorted(all_synsets[idx] for idx in indices.tolist())


def _imagenet_transforms():
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, val_transform


class RemappedSubset(Dataset):
    def __init__(self, subset: Subset, original_to_new):
        self.subset = subset
        self.original_to_new = original_to_new

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, index: int):
        image, target = self.subset[index]
        return image, self.original_to_new[target]


def _build_imagenet_subset(split_dir: Path, synsets: List[str], transform):
    full_dataset = torchvision.datasets.ImageFolder(str(split_dir), transform=transform)
    synset_to_new = {synset: idx for idx, synset in enumerate(synsets)}
    original_to_new = {
        orig_idx: synset_to_new[synset]
        for orig_idx, synset in enumerate(full_dataset.classes)
        if synset in synset_to_new
    }
    indices = [
        idx
        for idx, (_path, target) in enumerate(full_dataset.samples)
        if target in original_to_new
    ]
    return RemappedSubset(Subset(full_dataset, indices), original_to_new)


def _build_imagenet100_loaders(args) -> LoaderBundle:
    train_dir = _find_imagenet_split_dir(args.data_root, "train")
    val_dir = _find_imagenet_split_dir(args.data_root, "val")
    synsets = _resolve_imagenet100_synsets(args, train_dir)
    train_transform, val_transform = _imagenet_transforms()
    train_dataset = _build_imagenet_subset(train_dir, synsets, train_transform)
    val_dataset = _build_imagenet_subset(val_dir, synsets, val_transform)
    print(f"  ImageNet-100: {len(train_dataset)} train / {len(val_dataset)} val samples")
    print(f"  Classes: {len(synsets)} (split={args.imagenet100_split})")
    return LoaderBundle(
        train=DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
        ),
        test=DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        ),
        num_classes=args.num_classes,
        class_names=synsets,
    )


def build_loaders(args, output_dir: Path) -> LoaderBundle:
    if args.dataset == "cifar100":
        bundle = _build_cifar100_loaders(args)
    elif args.dataset == "imagenet100":
        bundle = _build_imagenet100_loaders(args)
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    save_class_mapping(bundle.class_names, output_dir / "class_mapping.json")
    return bundle
