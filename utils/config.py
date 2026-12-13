import os
import random
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIRS = {
    "en": "raw_data/en",
    "ar": "raw_data/ar",
}

PROCESSED_DATA_DIRS = {
    "en": "data/processed/en",
    "ar": "data/processed/ar",
}

# Active dataset root used by Dataset / DataLoader / Evaluation (cropped 224x224 images)
DATA_DIRS = PROCESSED_DATA_DIRS

SPLITS_DIR = "data/splits"
SPLITS_DIRS = {
    "en": "data/splits/en",
    "ar": "data/splits/ar",
}

WEIGHTS_DIR = "weights"
CHECKPOINT_DIR = WEIGHTS_DIR  # Unified checkpoint directory
RESULTS_DIR = "results"
EXPORTS_DIR = "exports"
GUI_ONNX_DIR = "gui/DeafSpeakerMvc/OnnxModels"

# English excludes "nothing" by default (28 classes: A-Z, del, space)
# Arabic uses all 32 ArSL classes
NUM_CLASSES = {
    "en": 28,
    "ar": 32,
}

DEFAULT_EXCLUDED_CLASSES = {
    "en": ["nothing"],
    "ar": ["nothing"],
}

# Model registry mapping model name -> language
MODEL_LANG = {
    "baseline_en": "en",
    "baseline_ar": "ar",
    "pretrained_en": "en",
    "pretrained_ar": "ar",
}

# Mapping from Deaf-Speaks model names to GUI / ONNX model keys
MODEL_TO_ONNX_KEY = {
    "baseline_ar": "ar_scratch",
    "pretrained_ar": "ar_finetuned",
    "baseline_en": "en_scratch",
    "pretrained_en": "en_finetuned",
}

ONNX_KEY_TO_MODEL = {v: k for k, v in MODEL_TO_ONNX_KEY.items()}

# ImageNet normalization constants
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Training defaults (AdamW + AMP)
IMG_SIZE = 224
SEED = 42
BATCH_SIZE = 64
EPOCHS = 25
PATIENCE = 5
LR_BASELINE = 1e-3
LR_PRETRAINED_HEAD = 1e-3
LR_PRETRAINED_FINETUNE = 1e-4
WEIGHT_DECAY = 1e-4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def seed_everything(seed: int = SEED, deterministic: bool = False) -> None:
    """Locks random seeds for reproducible experiments."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
