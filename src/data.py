"""数据加载、增强和固定划分读取。"""
from __future__ import annotations

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def read_split_csv(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class BirdDataset(Dataset):
    """读取固定划分 CSV；image 路径相对于 dataset root。"""

    def __init__(self, data_root: str | Path, split_csv: str | Path, transform=None):
        self.data_root = Path(data_root)
        self.rows = read_split_csv(split_csv)
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        path = self.data_root / row["image"]
        with Image.open(path) as im:
            im = im.convert("RGB")
            if self.transform is not None:
                im = self.transform(im)
        label = int(row["label"]) if str(row["label"]).strip() else -1
        return im, label, row["image"]


def build_transforms(image_size: int, train: bool):
    if train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.RandomRotation(degrees=10),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_dataloaders(
    data_root: str | Path,
    splits_dir: str | Path,
    image_size: int = 224,
    batch_size: int = 64,
    num_workers: int = 4,
    smoke_limit: int | None = None,
):
    splits_dir = Path(splits_dir)
    train_ds = BirdDataset(data_root, splits_dir / "train.csv", build_transforms(image_size, True))
    val_ds = BirdDataset(data_root, splits_dir / "val.csv", build_transforms(image_size, False))
    test_ds = BirdDataset(data_root, splits_dir / "test.csv", build_transforms(image_size, False))

    if smoke_limit is not None:
        train_ds.rows = train_ds.rows[:smoke_limit]
        val_ds.rows = val_ds.rows[: max(1, smoke_limit // 4)]
        test_ds.rows = test_ds.rows[: max(1, smoke_limit // 4)]

    common = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, **common)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False, **common)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, drop_last=False, **common)
    return train_loader, val_loader, test_loader
