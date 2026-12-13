import os
import sys
from typing import Optional

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.efficientnet import EfficientNet_B0_Weights

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import NUM_CLASSES


class Pretrained_Efficientnet_EN(nn.Module):
    """Pretrained EfficientNet-B0 with 2-stage fine-tuning for English ASL."""

    def __init__(
        self,
        num_classes: Optional[int] = None,
        dropout_p: float = 0.2,
        freeze_backbone: bool = True,
        pretrained: bool = True,
        classes: Optional[int] = None,
    ) -> None:
        super().__init__()
        out_classes = num_classes if num_classes is not None else (
            classes if classes is not None else NUM_CLASSES["en"]
        )

        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = models.efficientnet_b0(weights=weights)

        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, out_classes),
        )

        if freeze_backbone:
            self.freeze_backbone()

    def freeze_backbone(self) -> None:
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self, num_blocks: Optional[int] = None) -> None:
        if num_blocks is None:
            for param in self.backbone.parameters():
                param.requires_grad = True
            return

        blocks = list(self.backbone.features.children())
        target_blocks = blocks[-num_blocks:] if num_blocks > 0 else []
        for block in target_blocks:
            for param in block.parameters():
                param.requires_grad = True
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = Pretrained_Efficientnet_EN(
        num_classes=NUM_CLASSES["en"], dropout_p=0.2, freeze_backbone=True, pretrained=False
    )
    print(f"Trainable parameters (frozen): {parameter_count(model):,}")
    model.unfreeze_backbone()
    print(f"Trainable parameters (unfrozen): {parameter_count(model):,}")
