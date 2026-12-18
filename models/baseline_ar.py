import os
import sys
from typing import Optional

import torch
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import DEVICE, NUM_CLASSES


class Baseline_AR(nn.Module):
    """Custom 5-block 2D CNN trained from scratch for Arabic ArSL recognition."""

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

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2, 2),

            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_p),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p * 0.6),
            nn.Linear(256, out_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = Baseline_AR(num_classes=NUM_CLASSES["ar"], dropout_p=0.4).to(DEVICE)
    print(f"Baseline_AR trainable parameters: {parameter_count(model):,}")
    print(model)
