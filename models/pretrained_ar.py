import os
import sys
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.efficientnet import EfficientNet_B0_Weights

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import NUM_CLASSES


class Pretrained_Efficientnet_AR(nn.Module):
    def __init__(self, classes: int = NUM_CLASSES["ar"], dropout_p: float = 0.2, freeze_backbone: bool = True):
        super().__init__()

        self.backbone = models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)

        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout_p),
            nn.Linear(in_features, classes)
        )

        if freeze_backbone:
            self.freeze_backbone()

    def freeze_backbone(self):
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def parameter_count(model: nn.Module) -> int:
    total = 0
    for p in model.parameters():
        if p.requires_grad:
            total += p.numel()
    return total


if __name__ == "__main__":
    model = Pretrained_Efficientnet_AR(NUM_CLASSES["ar"], dropout_p=0.2, freeze_backbone=True)
    print(f"Trainable parameters (frozen): {parameter_count(model):,}")
    model.unfreeze_backbone()
    print(f"Trainable parameters (unfrozen): {parameter_count(model):,}")