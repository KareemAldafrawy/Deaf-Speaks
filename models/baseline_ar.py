import os
import sys
from typing import Optional

import torch
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import DEVICE, NUM_CLASSES


class ResidualConvBlock(nn.Module):
    """Two 3x3 conv layers with a skip connection and optional 2x downsampling."""

    def __init__(self, in_channels: int, out_channels: int, downsample: bool = True) -> None:
        super().__init__()
        
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.relu = nn.ReLU(inplace=False)
        self.pool = nn.MaxPool2d(2, 2) if downsample else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.conv(x) + self.shortcut(x))
        return self.pool(out)


class Baseline_AR(nn.Module):
    """Deeper 5-stage Residual 2D CNN trained from scratch for Arabic ArSL recognition."""

    def __init__(
        self,
        num_classes: Optional[int] = None,
        dropout_p: float = 0.4,
        classes: Optional[int] = None,
        out: Optional[int] = None,
    ) -> None:
        super().__init__()
        out_classes = (
            num_classes
            if num_classes is not None
            else (
                classes
                if classes is not None
                else (out if out is not None else NUM_CLASSES["ar"])
            )
        )

        self.block1 = ResidualConvBlock(3, 32, downsample=True)
        self.block2 = ResidualConvBlock(32, 64, downsample=True)
        self.block3 = ResidualConvBlock(64, 128, downsample=True)
        self.block4 = ResidualConvBlock(128, 256, downsample=True)
        self.block5 = ResidualConvBlock(256, 512, downsample=True)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p * 0.5),
            nn.Linear(256, out_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.gap(x)
        x = self.flatten(x)
        return self.classifier(x)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = Baseline_AR(num_classes=NUM_CLASSES["ar"], dropout_p=0.4).to(DEVICE)
    print(f"Baseline_AR trainable parameters: {parameter_count(model):,}")
    print(model)
