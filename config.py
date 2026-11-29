import os
import random
import numpy as np
import torch

# Paths
DATA_DIR = "data/raw/asl_alphabet_train"  # Path to the 29 class folders
SPLITS_DIR = "data/splits"
CHECKPOINT_DIR = "checkpoints"

# Dataset settings
IMG_SIZE = 224
NUM_CLASSES = 29
SEED = 42

# Training defaults (Adam)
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

   

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))