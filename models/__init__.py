from typing import Optional

import torch.nn as nn

from .baseline_ar import Baseline_AR
from .baseline_en import Baseline_EN
from .pretrained_ar import Pretrained_Efficientnet_AR
from .pretrained_en import Pretrained_Efficientnet_EN

MODEL_REGISTRY = {
    "baseline_en": Baseline_EN,
    "baseline_ar": Baseline_AR,
    "pretrained_en": Pretrained_Efficientnet_EN,
    "pretrained_ar": Pretrained_Efficientnet_AR,
}

MODEL_ARCH_NAME = {
    "baseline_en": "BaselineCNN",
    "baseline_ar": "BaselineCNN",
    "pretrained_en": "EfficientNet-B0",
    "pretrained_ar": "EfficientNet-B0",
}


def build_model(
    model_name: str,
    num_classes: Optional[int] = None,
    dropout_p: Optional[float] = None,
    freeze_backbone: bool = True,
    pretrained: bool = True,
) -> nn.Module:
    """Factory for all four Deaf-Speaks sign language models."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model name '{model_name}'. Expected one of: {list(MODEL_REGISTRY.keys())}"
        )

    cls = MODEL_REGISTRY[model_name]
    if model_name.startswith("baseline"):
        dp = 0.4 if dropout_p is None else dropout_p
        return cls(num_classes=num_classes, dropout_p=dp)

    dp = 0.2 if dropout_p is None else dropout_p
    return cls(
        num_classes=num_classes,
        dropout_p=dp,
        freeze_backbone=freeze_backbone,
        pretrained=pretrained,
    )


def parameter_count(model: nn.Module, trainable_only: bool = True) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


__all__ = [
    "Baseline_EN",
    "Baseline_AR",
    "Pretrained_Efficientnet_EN",
    "Pretrained_Efficientnet_AR",
    "MODEL_REGISTRY",
    "MODEL_ARCH_NAME",
    "build_model",
    "parameter_count",
]
