"""
Evaluation and Grad-CAM error analysis script for Deaf-Speaks (ASL & ArSL).

Usage:
    python evaluate.py --model baseline_en --checkpoint weights/baseline_en/best.pth
    python evaluate.py --model pretrained_en --checkpoint weights/pretrained_en/best.pth
    python evaluate.py --model baseline_ar --checkpoint weights/baseline_ar/best.pth
    python evaluate.py --model pretrained_ar --checkpoint weights/pretrained_ar/best.pth
"""

import argparse
import csv
import importlib
import inspect
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # Safe for headless servers / terminals without GUI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):  # type: ignore
        return iterable

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Constants matching project structure
VALID_MODELS = ("baseline_en", "baseline_ar", "pretrained_en", "pretrained_ar")
DEFAULT_NUM_CLASSES = {"en": 28, "ar": 32}
DEFAULT_IMAGENET_MEAN = (0.485, 0.456, 0.406)
DEFAULT_IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Utilities: Seed, Config, Model Factory, Checkpoint Loading
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """Use utils.config.seed_everything if available; otherwise fallback."""
    try:
        from utils.config import seed_everything  # type: ignore
        seed_everything(seed)
        return
    except Exception:
        pass

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_project_paths() -> Tuple[Path, Path, Path]:
    """Read SPLITS_DIR, RESULTS_DIR, WEIGHTS_DIR from utils.config if defined."""
    splits_dir = PROJECT_ROOT / "data" / "splits"
    results_dir = PROJECT_ROOT / "results"
    weights_dir = PROJECT_ROOT / "weights"

    try:
        import utils.config as cfg  # type: ignore
        if hasattr(cfg, "SPLITS_DIR"):
            splits_dir = Path(cfg.SPLITS_DIR)
        if hasattr(cfg, "RESULTS_DIR"):
            results_dir = Path(cfg.RESULTS_DIR)
        if hasattr(cfg, "WEIGHTS_DIR"):
            weights_dir = Path(cfg.WEIGHTS_DIR)
    except Exception:
        pass

    return splits_dir, results_dir, weights_dir


def _call_with_supported_kwargs(fn: Any, *args: Any, **candidate_kwargs: Any) -> Any:
    """Invoke a callable passing only keyword arguments it actually accepts."""
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_var_kw:
        return fn(*args, **candidate_kwargs)
    filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
    return fn(*args, **filtered)


def build_model(model_name: str, num_classes: int, device: torch.device) -> nn.Module:
    """
    Instantiate one of the 4 registered models using models/__init__.py
    (supports get_model / build_model / create_model / MODEL_REGISTRY / MODELS),
    with a fallback to importing models.<model_name> directly.
    """
    models_pkg = importlib.import_module("models")

    # 1. Try common factory functions in models/__init__.py
    for factory_name in ("get_model", "build_model", "create_model", "load_model"):
        factory = getattr(models_pkg, factory_name, None)
        if callable(factory):
            model = _call_with_supported_kwargs(
                factory,
                model_name,
                num_classes=num_classes,
                freeze_backbone=False,
                pretrained=False,
            )
            return model.to(device)

    # 2. Try registry dictionaries in models/__init__.py
    for registry_name in ("MODEL_REGISTRY", "MODELS", "REGISTRY"):
        registry = getattr(models_pkg, registry_name, None)
        if isinstance(registry, dict) and model_name in registry:
            builder = registry[model_name]
            model = _call_with_supported_kwargs(
                builder,
                num_classes=num_classes,
                pretrained=False,
            )
            return model.to(device)

    # 3. Fallback: inspect models/<model_name>.py directly
    submod = importlib.import_module(f"models.{model_name}")
    for attr_name in ("get_model", "build_model", "create_model"):
        builder = getattr(submod, attr_name, None)
        if callable(builder):
            model = _call_with_supported_kwargs(
                builder,
                num_classes=num_classes,
                pretrained=False,
            )
            return model.to(device)

    for _, obj in inspect.getmembers(submod, inspect.isclass):
        if issubclass(obj, nn.Module) and obj.__module__ == submod.__name__:
            model = _call_with_supported_kwargs(
                obj,
                num_classes=num_classes,
                pretrained=False,
            )
            return model.to(device)

    raise RuntimeError(
        f"Could not build model '{model_name}'. Check models/__init__.py or models/{model_name}.py."
    )


def load_checkpoint(
    model: nn.Module, checkpoint_path: Path, device: torch.device
) -> Dict[str, Any]:
    """Load model weights safely across PyTorch versions and checkpoint formats."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    metadata: Dict[str, Any] = {}
    if isinstance(checkpoint, dict):
        state_dict = None
        for key in ("model_state_dict", "state_dict", "model", "net", "weights"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                state_dict = checkpoint[key]
                break
        if state_dict is None:
            # Assume the dict itself is the state_dict
            state_dict = checkpoint
        else:
            metadata = {
                k: v for k, v in checkpoint.items()
                if k not in ("model_state_dict", "state_dict", "model", "net", "weights", "optimizer_state_dict")
                and isinstance(v, (int, float, str, bool, list))
            }
    else:
        raise ValueError(f"Unsupported checkpoint format at {checkpoint_path}")

    # Handle DataParallel 'module.' prefix if present
    cleaned_state_dict = {}
    for k, v in state_dict.items():
        new_k = k[len("module."):] if k.startswith("module.") else k
        cleaned_state_dict[new_k] = v

    model.load_state_dict(cleaned_state_dict, strict=True)
    model.eval()
    return metadata


# ---------------------------------------------------------------------------
# Dataset & Transforms
# ---------------------------------------------------------------------------
def get_eval_transform(
    img_size: int, model_name: str
) -> Tuple[transforms.Compose, Tuple[float, float, float], Tuple[float, float, float]]:
    """
    Attempt to reuse evaluation transforms from utils.dataset so preprocessing
    exactly matches training; fallback to standard Resize + ImageNet Normalize.
    """
    mean = DEFAULT_IMAGENET_MEAN
    std = DEFAULT_IMAGENET_STD

    try:
        import utils.config as cfg  # type: ignore
        if hasattr(cfg, "MEAN") and hasattr(cfg, "STD"):
            mean = tuple(cfg.MEAN)  # type: ignore
            std = tuple(cfg.STD)  # type: ignore
        elif hasattr(cfg, "IMAGENET_MEAN") and hasattr(cfg, "IMAGENET_STD"):
            mean = tuple(cfg.IMAGENET_MEAN)  # type: ignore
            std = tuple(cfg.IMAGENET_STD)  # type: ignore
    except Exception:
        pass

    try:
        import utils.dataset as ds_mod  # type: ignore

        for fn_name in ("get_eval_transforms", "get_val_transforms", "get_transforms"):
            fn = getattr(ds_mod, fn_name, None)
            if callable(fn):
                res = _call_with_supported_kwargs(
                    fn,
                    img_size=img_size,
                    image_size=img_size,
                    is_train=False,
                    train=False,
                    split="test",
                    model_name=model_name,
                )
                # Handle functions that return (train_tf, val_tf) or dict
                if isinstance(res, dict):
                    tf = res.get("test") or res.get("val") or res.get("eval")
                elif isinstance(res, tuple) and len(res) >= 2:
                    tf = res[1]
                else:
                    tf = res
                if tf is not None:
                    # Extract Normalize mean/std if present in Compose
                    if hasattr(tf, "transforms"):
                        for t in tf.transforms:
                            if isinstance(t, transforms.Normalize):
                                mean = tuple(float(x) for x in t.mean)
                                std = tuple(float(x) for x in t.std)
                    return tf, mean, std
    except Exception:
        pass

    fallback_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return fallback_tf, mean, std


def _detect_columns(df: pd.DataFrame) -> Tuple[str, Optional[str], Optional[str]]:
    """Auto-detect image path, numeric label, and string class name columns."""
    cols_lower = {c.lower(): c for c in df.columns}

    path_col = None
    for cand in ("rel_path", "image_path", "filepath", "file_path", "path", "img_path", "image", "filename"):
        if cand in cols_lower:
            path_col = cols_lower[cand]
            break
    if path_col is None:
        raise ValueError(f"Could not find image path column in CSV. Columns: {list(df.columns)}")

    idx_col = None
    name_col = None
    for cand in ("label_idx", "class_idx", "target", "label_id", "class_id"):
        if cand in cols_lower:
            idx_col = cols_lower[cand]
            break
    for cand in ("class_name", "label_name", "class", "category"):
        if cand in cols_lower:
            name_col = cols_lower[cand]
            break

    # Generic 'label' column could be either int or string
    if "label" in cols_lower:
        lbl_col = cols_lower["label"]
        if pd.api.types.is_integer_dtype(df[lbl_col]):
            idx_col = idx_col or lbl_col
        else:
            name_col = name_col or lbl_col

    if idx_col is None and name_col is None:
        raise ValueError(f"Could not find label column in CSV. Columns: {list(df.columns)}")

    return path_col, idx_col, name_col


def _resolve_image_path(raw_path: str, lang: str) -> Path:
    """Resolve relative or cross-platform paths stored in split CSVs."""
    cleaned = str(raw_path).replace("\\", "/")
    p = Path(cleaned)
    if p.is_absolute() and p.exists():
        return p

    candidates: List[Path] = []
    try:
        import utils.config as cfg  # type: ignore
        if hasattr(cfg, "DATA_DIRS") and lang in cfg.DATA_DIRS:
            candidates.append(PROJECT_ROOT / cfg.DATA_DIRS[lang] / p)
        if hasattr(cfg, "PROCESSED_DATA_DIRS") and lang in cfg.PROCESSED_DATA_DIRS:
            candidates.append(PROJECT_ROOT / cfg.PROCESSED_DATA_DIRS[lang] / p)
        if hasattr(cfg, "RAW_DATA_DIRS") and lang in cfg.RAW_DATA_DIRS:
            candidates.append(PROJECT_ROOT / cfg.RAW_DATA_DIRS[lang] / p)
    except Exception:
        pass

    candidates.extend([
        PROJECT_ROOT / "data" / "processed" / lang / p,
        PROJECT_ROOT / p,
        PROJECT_ROOT / "raw_data" / lang / p,
        PROJECT_ROOT / "data" / p,
    ])
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


class EvalCSVDataset(Dataset):
    """Dataset reading stratified split CSVs and returning (tensor, label_idx, img_path)."""

    def __init__(
        self,
        csv_path: Path,
        lang: str,
        transform: transforms.Compose,
        train_csv_path: Optional[Path] = None,
    ):
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Split CSV not found: {csv_path}. Run `python prepare_data.py --lang {lang}` first."
            )

        self.df = pd.read_csv(csv_path)
        self.lang = lang
        self.transform = transform

        self.path_col, self.idx_col, self.name_col = _detect_columns(self.df)

        # Build canonical class_names list matching training label encoding
        ref_df = pd.read_csv(train_csv_path) if (train_csv_path and train_csv_path.exists()) else self.df

        if self.idx_col is not None and self.name_col is not None:
            pairs = ref_df[[self.idx_col, self.name_col]].drop_duplicates()
            idx_to_name = {int(r[self.idx_col]): str(r[self.name_col]) for _, r in pairs.iterrows()}
            max_idx = max(idx_to_name.keys())
            self.class_names = [idx_to_name.get(i, f"class_{i}") for i in range(max_idx + 1)]
            self.labels = self.df[self.idx_col].astype(int).tolist()
        elif self.name_col is not None:
            self.class_names = sorted(ref_df[self.name_col].astype(str).unique().tolist())
            class_to_idx = {name: i for i, name in enumerate(self.class_names)}
            self.labels = [class_to_idx[str(v)] for v in self.df[self.name_col]]
        else:
            # Only integer indices exist; infer class names from parent folder names if possible
            assert self.idx_col is not None
            self.labels = self.df[self.idx_col].astype(int).tolist()
            num_cls = max(int(ref_df[self.idx_col].max()) + 1, DEFAULT_NUM_CLASSES[lang])
            idx_to_name: Dict[int, str] = {}
            for _, row in ref_df[[self.path_col, self.idx_col]].drop_duplicates(subset=[self.idx_col]).iterrows():
                p = Path(str(row[self.path_col]).replace("\\", "/"))
                idx_to_name[int(row[self.idx_col])] = p.parent.name if p.parent.name else f"class_{int(row[self.idx_col])}"
            self.class_names = [idx_to_name.get(i, f"class_{i}") for i in range(num_cls)]

        self.paths = [_resolve_image_path(p, lang) for p in self.df[self.path_col]]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        img_path = self.paths[idx]
        with Image.open(img_path) as img:
            img_rgb = img.convert("RGB")
            tensor = self.transform(img_rgb)
        return tensor, self.labels[idx], str(img_path)


# ---------------------------------------------------------------------------
# Grad-CAM Implementation (Pure PyTorch, no external grad-cam dependency)
# ---------------------------------------------------------------------------
def find_last_conv_layer(model: nn.Module) -> nn.Module:
    """Locate the final Conv2d layer (works for custom 4-block CNN & EfficientNet-B0)."""
    last_conv: Optional[nn.Module] = None
    for _, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise RuntimeError("No nn.Conv2d layer found in model for Grad-CAM.")
    return last_conv


class GradCAM:
    """Computes Grad-CAM heatmaps via forward activation & tensor gradient hooks."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handle = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module: nn.Module, _inputs: Any, output: torch.Tensor) -> None:
        self.activations = output.detach().clone()
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self.gradients = grad.detach().clone()

    def generate(
        self, input_tensor: torch.Tensor, class_idx: Optional[int] = None
    ) -> np.ndarray:
        self.model.eval()
        self.activations = None
        self.gradients = None

        # Setting requires_grad=True on input guarantees gradients flow even for frozen backbones
        x = input_tensor.clone().detach().requires_grad_(True)
        self.model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            logits = self.model(x)
            if class_idx is None:
                class_idx = int(logits.argmax(dim=1).item())
            score = logits[0, class_idx]
            score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM failed to capture activations or gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze(0).squeeze(0).cpu().numpy()

        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np

    def remove_hooks(self) -> None:
        self._handle.remove()


def load_display_image(
    img_path: str,
    fallback_tensor: torch.Tensor,
    target_size: Tuple[int, int],
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> np.ndarray:
    """Load crisp RGB image in [0, 1] from disk, falling back to denormalized tensor."""
    p = Path(img_path)
    if p.exists():
        with Image.open(p) as im:
            im_resized = im.convert("RGB").resize((target_size[1], target_size[0]), Image.BILINEAR)
            return np.asarray(im_resized, dtype=np.float32) / 255.0

    # Fallback: denormalize tensor
    t = fallback_tensor.detach().cpu().clone()
    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t = torch.tensor(std).view(3, 1, 1)
    t = (t * std_t + mean_t).clamp(0.0, 1.0)
    return t.permute(1, 2, 0).numpy()


def overlay_heatmap(rgb_img: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0, 1] Grad-CAM heatmap onto an RGB image using the jet colormap."""
    heatmap = plt.get_cmap("jet")(cam)[..., :3]
    blended = (1.0 - alpha) * rgb_img + alpha * heatmap
    return np.clip(blended, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Plotting & Saving Outputs
# ---------------------------------------------------------------------------
def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    output_path: Path,
    title: str,
    normalize: bool = False,
) -> None:
    """Save a readable confusion matrix heatmap scaled for 29-32 classes."""
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        matrix = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums != 0)
    else:
        matrix = cm

    n = len(class_names)
    fig_w = max(12.0, n * 0.48)
    fig_h = max(10.0, n * 0.42)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Recall" if normalize else "Count", rotation=270, labelpad=15)

    ax.set(
        xticks=np.arange(n),
        yticks=np.arange(n),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)

    thresh = matrix.max() / 2.0 if matrix.size > 0 else 0.0
    for i in range(n):
        for j in range(n):
            val = matrix[i, j]
            if (normalize and val >= 0.005) or (not normalize and val > 0):
                text = f"{val:.2f}" if normalize else f"{int(val)}"
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    color="white" if val > thresh else "black",
                    fontsize=6.5,
                )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_top_confusions(
    cm: np.ndarray, class_names: List[str], output_path: Path, top_k: int = 25
) -> None:
    """Export the most frequent misclassified (True -> Predicted) class pairs."""
    rows = []
    n = len(class_names)
    for i in range(n):
        row_total = int(cm[i].sum())
        for j in range(n):
            if i != j and cm[i, j] > 0:
                rows.append({
                    "true_class": class_names[i],
                    "predicted_class": class_names[j],
                    "count": int(cm[i, j]),
                    "pct_of_true_class": round(100.0 * cm[i, j] / max(row_total, 1), 2),
                })

    df_conf = pd.DataFrame(rows)
    if not df_conf.empty:
        df_conf = df_conf.sort_values(by="count", ascending=False).head(top_k)
    else:
        df_conf = pd.DataFrame(columns=["true_class", "predicted_class", "count", "pct_of_true_class"])
    df_conf.to_csv(output_path, index=False)


def save_misclassified_grid(
    dataset: EvalCSVDataset,
    misclassified_indices: List[int],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_conf: np.ndarray,
    class_names: List[str],
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    output_path: Path,
    max_samples: int = 16,
) -> None:
    """Save a grid of misclassified images sorted by highest wrong confidence."""
    if not misclassified_indices:
        print("[INFO] No misclassified samples found — skipping misclassified grid.")
        return

    # Prioritize high-confidence errors (most informative for error analysis)
    ranked = sorted(misclassified_indices, key=lambda idx: float(y_conf[idx]), reverse=True)
    selected = ranked[:max_samples]

    cols = min(4, len(selected))
    rows = int(np.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 3.6))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax_idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if ax_idx >= len(selected):
            continue
        sample_idx = selected[ax_idx]
        tensor, _, img_path = dataset[sample_idx]
        rgb = load_display_image(
            img_path, tensor, (tensor.shape[1], tensor.shape[2]), mean, std
        )
        t_lbl = class_names[int(y_true[sample_idx])]
        p_lbl = class_names[int(y_pred[sample_idx])]
        conf = float(y_conf[sample_idx]) * 100.0

        ax.imshow(rgb)
        ax.set_title(
            f"True: {t_lbl} | Pred: {p_lbl}\nConf: {conf:.1f}%",
            fontsize=9,
            color="#b91c1c",
            fontweight="bold",
        )

    fig.suptitle("Top High-Confidence Misclassifications", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_gradcam_visualizations(
    model: nn.Module,
    dataset: EvalCSVDataset,
    misclassified_indices: List[int],
    correct_indices: List[int],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_conf: np.ndarray,
    class_names: List[str],
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    device: torch.device,
    output_dir: Path,
    num_samples: int = 12,
) -> None:
    """
    Generate Grad-CAM overlays for a balanced mix of misclassified and correct
    predictions, saving both a summary grid and individual side-by-side images.
    """
    if num_samples <= 0:
        return

    # Half misclassified (highest wrong confidence), half correct (diverse classes)
    n_wrong = min(len(misclassified_indices), max(num_samples // 2, num_samples - len(correct_indices)))
    ranked_wrong = sorted(misclassified_indices, key=lambda i: float(y_conf[i]), reverse=True)[:n_wrong]

    n_right = min(len(correct_indices), num_samples - len(ranked_wrong))
    if n_right > 0:
        step = max(1, len(correct_indices) // n_right)
        selected_right = correct_indices[::step][:n_right]
    else:
        selected_right = []

    selected = ranked_wrong + selected_right
    if not selected:
        return

    target_layer = find_last_conv_layer(model)
    gradcam = GradCAM(model, target_layer)
    gradcam_dir = output_dir / "gradcam"
    gradcam_dir.mkdir(parents=True, exist_ok=True)

    cols = min(4, len(selected))
    rows = int(np.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 3.8))
    axes_flat = np.atleast_1d(axes).ravel()

    try:
        for ax_idx, ax in enumerate(axes_flat):
            ax.axis("off")
            if ax_idx >= len(selected):
                continue

            sample_idx = selected[ax_idx]
            tensor, _, img_path = dataset[sample_idx]
            input_batch = tensor.unsqueeze(0).to(device)

            t_idx = int(y_true[sample_idx])
            p_idx = int(y_pred[sample_idx])
            conf = float(y_conf[sample_idx]) * 100.0
            is_correct = t_idx == p_idx

            cam = gradcam.generate(input_batch, class_idx=p_idx)
            rgb = load_display_image(
                img_path, tensor, (tensor.shape[1], tensor.shape[2]), mean, std
            )
            overlay = overlay_heatmap(rgb, cam, alpha=0.45)

            t_lbl = class_names[t_idx]
            p_lbl = class_names[p_idx]
            status = "CORRECT" if is_correct else "WRONG"
            title_color = "#15803d" if is_correct else "#b91c1c"

            ax.imshow(overlay)
            ax.set_title(
                f"[{status}] T: {t_lbl} | P: {p_lbl}\nConf: {conf:.1f}%",
                fontsize=8.5,
                color=title_color,
                fontweight="bold",
            )

            # Save individual side-by-side figure (Original | Grad-CAM)
            indiv_fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3.6))
            ax1.imshow(rgb)
            ax1.set_title(f"Original (True: {t_lbl})", fontsize=10)
            ax1.axis("off")
            ax2.imshow(overlay)
            ax2.set_title(f"Grad-CAM (Pred: {p_lbl}, {conf:.1f}%)", fontsize=10, color=title_color)
            ax2.axis("off")
            indiv_fig.tight_layout()
            safe_t = "".join(c if c.isalnum() else "_" for c in t_lbl)
            safe_p = "".join(c if c.isalnum() else "_" for c in p_lbl)
            indiv_fig.savefig(
                gradcam_dir / f"{ax_idx + 1:02d}_{status.lower()}_T-{safe_t}_P-{safe_p}.png",
                dpi=150,
                bbox_inches="tight",
            )
            plt.close(indiv_fig)
    finally:
        gradcam.remove_hooks()

    fig.suptitle("Grad-CAM Error Analysis & Correct Predictions", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_dir / "gradcam_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def benchmark_inference_ms(
    model: nn.Module, img_size: int, device: torch.device, warmup: int = 20, runs: int = 100
) -> float:
    """Measure pure single-image forward-pass latency in milliseconds."""
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    use_cuda = device.type == "cuda"
    with torch.no_grad():
        for _ in range(warmup):
            if use_cuda:
                with torch.amp.autocast("cuda"):
                    _ = model(dummy)
            else:
                _ = model(dummy)
        if use_cuda:
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(runs):
            if use_cuda:
                with torch.amp.autocast("cuda"):
                    _ = model(dummy)
            else:
                _ = model(dummy)
        if use_cuda:
            torch.cuda.synchronize()
        elapsed_sec = time.perf_counter() - start
    return (elapsed_sec / runs) * 1000.0


def plot_per_class_accuracy(
    prediction_rows: List[Dict[str, Any]],
    class_names: List[str],
    model_name: str,
    save_path: Path,
) -> None:
    stats = []
    for cls in class_names:
        cls_rows = [r for r in prediction_rows if r["true_label"] == cls]
        if not cls_rows:
            acc = 0.0
            conf = 0.0
        else:
            acc = 100.0 * sum(1 for r in cls_rows if r["is_correct"]) / len(cls_rows)
            conf = float(np.mean([r["confidence_pct"] for r in cls_rows]))
        stats.append((cls, acc, conf, len(cls_rows)))

    stats.sort(key=lambda item: (item[1], item[2]))
    labels = [f"{item[0]} (n={item[3]})" for item in stats]
    accs = [item[1] for item in stats]
    confs = [item[2] for item in stats]

    y = np.arange(len(labels))
    bar_height = 0.38
    fig_height = max(8.0, len(labels) * 0.42)
    fig, ax = plt.subplots(figsize=(12, fig_height))

    bars_acc = ax.barh(y - bar_height / 2, accs, height=bar_height, color="#2563eb", label="Accuracy (%)")
    bars_conf = ax.barh(y + bar_height / 2, confs, height=bar_height, color="#f59e0b", alpha=0.85, label="Mean Confidence (%)")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Percentage (%)")
    ax.set_title(f"{model_name} - Per-Class Accuracy & Mean Confidence")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(loc="lower right")

    for bar in bars_acc:
        w = bar.get_width()
        ax.text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=7.5)
    for bar in bars_conf:
        w = bar.get_width()
        ax.text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Evaluation Pipeline
# ---------------------------------------------------------------------------
def evaluate(args: argparse.Namespace) -> None:
    set_seed(args.seed)

    model_name: str = args.model
    lang = "en" if model_name.endswith("_en") else "ar"
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    splits_dir, results_root, weights_root = get_project_paths()
    checkpoint_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else (weights_root / model_name / "best.pth")
    )
    output_dir = Path(args.output_dir) if args.output_dir else (results_root / model_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_csv = splits_dir / lang / f"{args.split}.csv"
    train_csv = splits_dir / lang / "train.csv"

    print(f"[INFO] Model      : {model_name} (lang={lang})")
    print(f"[INFO] Device     : {device}")
    print(f"[INFO] Split CSV  : {eval_csv}")
    print(f"[INFO] Checkpoint : {checkpoint_path}")
    print(f"[INFO] Output Dir : {output_dir}")

    # 1. Dataset & DataLoader
    eval_transform, mean, std = get_eval_transform(args.img_size, model_name)
    dataset = EvalCSVDataset(
        csv_path=eval_csv,
        lang=lang,
        transform=eval_transform,
        train_csv_path=train_csv,
    )
    class_names = dataset.class_names
    num_classes = len(class_names)

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # 2. Model & Checkpoint
    model = build_model(model_name, num_classes=num_classes, device=device)
    ckpt_meta = load_checkpoint(model, checkpoint_path, device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # 3. Inference Pass (stores predictions, top-2 confidences, and paths)
    all_true: List[int] = []
    all_pred: List[int] = []
    all_conf: List[float] = []
    prediction_rows: List[Dict[str, Any]] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    with torch.no_grad():
        for images, labels, img_paths in tqdm(dataloader, desc=f"Evaluating {model_name} ({args.split})"):
            images = images.to(device, non_blocking=True)
            if device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    logits = model(images)
            else:
                logits = model(images)
            probs = F.softmax(logits.float(), dim=1)
            k = min(2, num_classes)
            top_probs, top_indices = torch.topk(probs, k=k, dim=1)

            top_probs_np = top_probs.cpu().numpy()
            top_indices_np = top_indices.cpu().numpy()
            labels_np = labels.cpu().numpy()

            for i in range(len(labels_np)):
                true_idx = int(labels_np[i])
                pred_idx = int(top_indices_np[i, 0])
                conf = float(top_probs_np[i, 0])
                top2_idx = int(top_indices_np[i, 1]) if k > 1 else pred_idx
                top2_conf = float(top_probs_np[i, 1]) if k > 1 else 0.0

                all_true.append(true_idx)
                all_pred.append(pred_idx)
                all_conf.append(conf)
                prediction_rows.append(
                    {
                        "image_path": str(img_paths[i]),
                        "true_label": class_names[true_idx],
                        "predicted_label": class_names[pred_idx],
                        "confidence_pct": round(conf * 100.0, 4),
                        "is_correct": pred_idx == true_idx,
                        "top2_label": class_names[top2_idx],
                        "top2_confidence_pct": round(top2_conf * 100.0, 4),
                    }
                )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - start_time
    avg_ms_per_image = (elapsed_sec / max(len(dataset), 1)) * 1000.0
    pure_inference_ms = benchmark_inference_ms(model, args.img_size, device)
    model_size_mb = os.path.getsize(checkpoint_path) / (1024.0 * 1024.0)

    y_true = np.array(all_true, dtype=np.int64)
    y_pred = np.array(all_pred, dtype=np.int64)
    y_conf = np.array(all_conf, dtype=np.float32)

    correct_confs = [r["confidence_pct"] for r in prediction_rows if r["is_correct"]]
    wrong_confs = [r["confidence_pct"] for r in prediction_rows if not r["is_correct"]]
    mean_conf_correct = float(np.mean(correct_confs)) if correct_confs else 0.0
    mean_conf_wrong = float(np.mean(wrong_confs)) if wrong_confs else 0.0

    # 4. Compute Metrics
    label_ids = list(range(num_classes))
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=label_ids, average="weighted", zero_division=0))
    macro_precision = float(precision_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0))
    macro_recall = float(recall_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0))

    report_text = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)

    arch_name = ckpt_meta.get(
        "arch",
        "BaselineCNN" if model_name.startswith("baseline") else "EfficientNet-B0",
    )

    # 5. Print Summary
    print("\n" + "=" * 60)
    print(f"Evaluation Summary — {model_name} [{args.split}]")
    print("=" * 60)
    print(f"Samples          : {len(dataset)}")
    print(f"Accuracy         : {accuracy * 100:.2f}%")
    print(f"Macro-F1         : {macro_f1 * 100:.2f}%")
    print(f"Weighted-F1      : {weighted_f1 * 100:.2f}%")
    print(f"Macro Precision  : {macro_precision * 100:.2f}%")
    print(f"Macro Recall     : {macro_recall * 100:.2f}%")
    print(f"Conf (Correct)   : {mean_conf_correct:.2f}%")
    print(f"Conf (Wrong)     : {mean_conf_wrong:.2f}%")
    print(f"Model Latency    : {pure_inference_ms:.3f} ms (pure forward, batch=1)")
    print(f"End-to-End Speed : {avg_ms_per_image:.3f} ms/image (with I/O)")
    print(f"Parameters       : {total_params:,}")
    print(f"Checkpoint Size  : {model_size_mb:.2f} MB")
    print("=" * 60)

    # 6. Save Predictions CSV, JSON Metrics & Classification Report
    with open(output_dir / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_path",
                "true_label",
                "predicted_label",
                "confidence_pct",
                "is_correct",
                "top2_label",
                "top2_confidence_pct",
            ],
        )
        writer.writeheader()
        writer.writerows(prediction_rows)

    metrics_payload = {
        "model": model_name,
        "language": lang,
        "mode": "finetuned" if model_name.startswith("pretrained") else "scratch",
        "arch": arch_name,
        "split": args.split,
        "checkpoint": str(checkpoint_path),
        "num_samples": len(dataset),
        "num_classes": num_classes,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "model_size_mb": round(model_size_mb, 4),
        "accuracy": round(accuracy, 6),
        "test_accuracy": round(accuracy * 100.0, 4),
        "macro_f1": round(macro_f1, 6),
        "macro_f1_pct": round(macro_f1 * 100.0, 4),
        "weighted_f1": round(weighted_f1, 6),
        "macro_precision": round(macro_precision, 6),
        "macro_recall": round(macro_recall, 6),
        "mean_confidence_correct": round(mean_conf_correct, 4),
        "mean_confidence_wrong": round(mean_conf_wrong, 4),
        "avg_inference_ms": round(pure_inference_ms, 4),
        "avg_inference_ms_per_image": round(avg_ms_per_image, 4),
        "checkpoint_metadata": ckpt_meta,
        "per_class": {cls: report_dict[cls] for cls in class_names if cls in report_dict},
    }

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    with open(output_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Model: {model_name} | Split: {args.split} | Checkpoint: {checkpoint_path}\n\n")
        f.write(report_text)

    # 7. Save Confusion Matrices, Per-Class Accuracy & Top Confusions CSV
    plot_confusion_matrix(
        cm,
        class_names,
        output_dir / "confusion_matrix.png",
        title=f"{model_name} ({args.split}) — Confusion Matrix (Counts)",
        normalize=False,
    )
    plot_confusion_matrix(
        cm,
        class_names,
        output_dir / "confusion_matrix_normalized.png",
        title=f"{model_name} ({args.split}) — Confusion Matrix (Normalized)",
        normalize=True,
    )
    plot_per_class_accuracy(
        prediction_rows,
        class_names,
        model_name,
        output_dir / "per_class_accuracy.png",
    )
    save_top_confusions(cm, class_names, output_dir / "top_confusions.csv")

    # 8. Save Misclassified Grid & Grad-CAM Overlays
    misclassified_indices = np.where(y_true != y_pred)[0].tolist()
    correct_indices = np.where(y_true == y_pred)[0].tolist()

    save_misclassified_grid(
        dataset=dataset,
        misclassified_indices=misclassified_indices,
        y_true=y_true,
        y_pred=y_pred,
        y_conf=y_conf,
        class_names=class_names,
        mean=mean,
        std=std,
        output_path=output_dir / "misclassified_grid.png",
        max_samples=args.num_misclassified,
    )

    if not args.no_gradcam:
        save_gradcam_visualizations(
            model=model,
            dataset=dataset,
            misclassified_indices=misclassified_indices,
            correct_indices=correct_indices,
            y_true=y_true,
            y_pred=y_pred,
            y_conf=y_conf,
            class_names=class_names,
            mean=mean,
            std=std,
            device=device,
            output_dir=output_dir,
            num_samples=args.num_gradcam,
        )

    print(f"[DONE] All evaluation artifacts saved to: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained Deaf-Speaks model and generate Grad-CAM overlays."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=VALID_MODELS,
        help="Model name to evaluate.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to .pth checkpoint (default: weights/<model>/best.pth).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=("val", "test"),
        help="Dataset split to evaluate on (default: test).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Evaluation batch size (default: 64).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="DataLoader worker count (default: 2).",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=224,
        help="Fallback input image size if utils.dataset transforms are unavailable (default: 224).",
    )
    parser.add_argument(
        "--num-misclassified",
        type=int,
        default=16,
        help="Number of misclassified samples in misclassified_grid.png (default: 16).",
    )
    parser.add_argument(
        "--num-gradcam",
        type=int,
        default=12,
        help="Number of Grad-CAM samples to generate (default: 12).",
    )
    parser.add_argument(
        "--no-gradcam",
        action="store_true",
        help="Skip Grad-CAM generation for faster metric-only evaluation.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Custom output directory (default: results/<model>).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Force device ('cuda' or 'cpu'). Auto-detects by default.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())