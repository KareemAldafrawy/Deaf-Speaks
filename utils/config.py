import os
import random
import numpy as np
import torch

DATA_DIRS = {
    "en": "raw_data/en",   # Keep your exact inner ASL path if nested
    "ar": "raw_data/ar",   # Keep your exact inner ArSL path if nested
}

SPLITS_DIRS = {
    "en": "data/splits/en",
    "ar": "data/splits/ar",
}

CHECKPOINT_DIR = "weights"
RESULTS_DIR = "results"
EXPORTS_DIR = "exports"

NUM_CLASSES = {
    "en": 29,
    "ar": 32,
}

# Model registry mapping model name -> language
MODEL_LANG = {
    "baseline_en": "en",
    "baseline_ar": "ar",
    "pretrained_en": "en",
    "pretrained_ar": "ar",
}

CHECKPOINT_DIR = "checkpoints"
RESULTS_DIR = "results"

# Training defaults (Adam)
IMG_SIZE = 224
SEED = 42
BATCH_SIZE = 64
EPOCHS = 12
LR_BASELINE = 1e-3
LR_PRETRAINED_HEAD = 1e-3
LR_PRETRAINED_FINETUNE = 1e-4
WEIGHT_DECAY = 1e-4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def seed_everything(seed: int = SEED):
    """Locks all random seeds for reproducible results."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False