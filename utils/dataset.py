import os
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from utils.config import (
    DATA_DIRS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    PROJECT_ROOT,
    SPLITS_DIRS,
)


class SignLanguageDataset(Dataset):
    """Dataset reading stratified split CSVs pointing to MediaPipe-cropped images."""

    def __init__(self, csv_path: str, root_dir: str, transform=None):
        csv_file = Path(csv_path)
        if not csv_file.exists():
            raise FileNotFoundError(
                f"Split CSV not found: {csv_file}. Run `python prepare_data.py` first."
            )

        self.df = pd.read_csv(csv_file)
        self.root_dir = Path(root_dir)
        self.transform = transform

        # Extract canonical class_names ordered by numeric label index
        pairs = self.df[["label", "class_name"]].drop_duplicates()
        idx_to_name = {int(r["label"]): str(r["class_name"]) for _, r in pairs.iterrows()}
        max_idx = max(idx_to_name.keys()) if idx_to_name else -1
        self.class_names: List[str] = [
            idx_to_name.get(i, f"class_{i}") for i in range(max_idx + 1)
        ]

        # Pre-resolve paths and labels into Python lists for fast __getitem__
        self.paths: List[str] = [
            os.path.join(str(self.root_dir), str(p).replace("\\", os.sep).replace("/", os.sep))
            for p in self.df["rel_path"].tolist()
        ]
        self.labels: List[int] = [int(x) for x in self.df["label"].tolist()]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path = self.paths[idx]
        with Image.open(img_path) as img:
            image = img.convert("RGB")
        label = self.labels[idx]

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def get_transforms(img_size: int = IMG_SIZE) -> Tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.RandomAffine(degrees=15, translate=(0.08, 0.08), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    return train_transform, eval_transform


def get_dataloaders(
    lang: str,
    batch_size: int = 64,
    num_workers: int = 4,
    img_size: int = IMG_SIZE,
) -> Tuple[DataLoader, DataLoader]:
    splits_dir = PROJECT_ROOT / SPLITS_DIRS[lang]
    root_dir = PROJECT_ROOT / DATA_DIRS[lang]
    train_transform, eval_transform = get_transforms(img_size)

    train_dataset = SignLanguageDataset(
        csv_path=str(splits_dir / "train.csv"),
        root_dir=str(root_dir),
        transform=train_transform,
    )
    val_dataset = SignLanguageDataset(
        csv_path=str(splits_dir / "val.csv"),
        root_dir=str(root_dir),
        transform=eval_transform,
    )

    pin_memory = torch.cuda.is_available()
    persistent = num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )

    return train_loader, val_loader


def get_test_dataloader(
    lang: str,
    batch_size: int = 64,
    num_workers: int = 4,
    img_size: int = IMG_SIZE,
) -> DataLoader:
    splits_dir = PROJECT_ROOT / SPLITS_DIRS[lang]
    root_dir = PROJECT_ROOT / DATA_DIRS[lang]
    _, eval_transform = get_transforms(img_size)

    test_dataset = SignLanguageDataset(
        csv_path=str(splits_dir / "test.csv"),
        root_dir=str(root_dir),
        transform=eval_transform,
    )

    pin_memory = torch.cuda.is_available()
    return DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
