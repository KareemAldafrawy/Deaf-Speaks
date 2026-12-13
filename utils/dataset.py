import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from utils.config import DATA_DIRS, SPLITS_DIRS, IMG_SIZE


class SignLanguageDataset(Dataset):
    def __init__(self, csv_path: str, root_dir: str, transform=None):
        self.df = pd.read_csv(csv_path)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.root_dir, row["rel_path"])
        image = Image.open(img_path).convert("RGB")
        label = int(row["label"])

        if self.transform:
            image = self.transform(image)

        return image, label


def get_transforms(img_size: int = IMG_SIZE):
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    return train_transform, eval_transform


def get_dataloaders(lang: str, batch_size: int = 64, num_workers: int = 4):
    splits_dir = SPLITS_DIRS[lang]
    root_dir = DATA_DIRS[lang]
    train_transform, eval_transform = get_transforms(IMG_SIZE)

    train_dataset = SignLanguageDataset(
        csv_path=os.path.join(splits_dir, "train.csv"),
        root_dir=root_dir,
        transform=train_transform,
    )
    val_dataset = SignLanguageDataset(
        csv_path=os.path.join(splits_dir, "val.csv"),
        root_dir=root_dir,
        transform=eval_transform,
    )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader


def get_test_dataloader(lang: str, batch_size: int = 64, num_workers: int = 4):
    splits_dir = SPLITS_DIRS[lang]
    root_dir = DATA_DIRS[lang]
    _, eval_transform = get_transforms(IMG_SIZE)

    test_dataset = SignLanguageDataset(
        csv_path=os.path.join(splits_dir, "test.csv"),
        root_dir=root_dir,
        transform=eval_transform,
    )

    pin_memory = torch.cuda.is_available()
    return DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )