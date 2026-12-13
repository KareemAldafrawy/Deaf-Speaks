import argparse
import inspect
import json
from pathlib import Path
import shutil
import sys
from typing import Dict, List, Optional

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models import build_model
from utils.config import (
    EXPORTS_DIR,
    GUI_ONNX_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    MODEL_LANG,
    MODEL_TO_ONNX_KEY,
    SPLITS_DIRS,
    WEIGHTS_DIR,
)

ARABIC_LABEL_MAP: Dict[str, str] = {
    "ain": "ع",
    "al": "ال",
    "aleff": "أ",
    "bb": "ب",
    "dal": "د",
    "dha": "ظ",
    "dhad": "ض",
    "fa": "ف",
    "gaaf": "ق",
    "ghain": "غ",
    "ha": "ه",
    "haa": "ح",
    "jeem": "ج",
    "kaaf": "ك",
    "khaa": "خ",
    "la": "لا",
    "laam": "ل",
    "meem": "م",
    "nun": "ن",
    "ra": "ر",
    "saad": "ص",
    "seen": "س",
    "sheen": "ش",
    "ta": "ط",
    "taa": "ت",
    "thaa": "ث",
    "thal": "ذ",
    "toot": "ة",
    "waw": "و",
    "ya": "ي",
    "yaa": "ئ",
    "zay": "ز",
}


class NormalizedOnnxWrapper(nn.Module):
    """Embeds [0, 255] -> [0, 1] scaling and ImageNet normalization inside the ONNX graph."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.register_buffer(
            "mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x / 255.0
        x = (x - self.mean) / self.std
        return self.model(x)


def map_labels(lang: str, class_names: List[str]) -> List[str]:
    if lang == "ar":
        return [ARABIC_LABEL_MAP.get(name.lower(), name) for name in class_names]
    return list(class_names)


def resolve_class_names(checkpoint: Dict, lang: str) -> List[str]:
    if "class_names" in checkpoint and checkpoint["class_names"]:
        return list(checkpoint["class_names"])

    train_csv = PROJECT_ROOT / SPLITS_DIRS[lang] / "train.csv"
    if train_csv.exists():
        df = pd.read_csv(train_csv)
        pairs = df[["label", "class_name"]].drop_duplicates()
        idx_to_name = {int(r["label"]): str(r["class_name"]) for _, r in pairs.iterrows()}
        max_idx = max(idx_to_name.keys())
        return [idx_to_name[i] for i in range(max_idx + 1)]

    raise RuntimeError(
        f"Checkpoint does not contain 'class_names' and {train_csv} was not found."
    )


def _load_verification_batch(lang: str, img_size: int, num_samples: int = 4) -> np.ndarray:
    """Load real processed images for verification, falling back to smooth synthetic images."""
    from PIL import Image

    data_root = PROJECT_ROOT / "data" / "processed" / lang
    for split_name in ("test.csv", "val.csv", "train.csv"):
        csv_path = PROJECT_ROOT / SPLITS_DIRS[lang] / split_name
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        if "rel_path" not in df.columns or df.empty:
            continue
        batch = []
        for rel in df["rel_path"].head(num_samples * 2):
            img_path = data_root / str(rel).replace("\\", "/")
            if not img_path.exists():
                continue
            with Image.open(img_path) as im:
                arr = np.asarray(
                    im.convert("RGB").resize((img_size, img_size), Image.BILINEAR),
                    dtype=np.float32,
                )
            batch.append(np.transpose(arr, (2, 0, 1)))
            if len(batch) >= num_samples:
                break
        if batch:
            return np.stack(batch, axis=0)

    # Smooth synthetic gradient fallback (avoids extreme OOD amplification from high-freq white noise)
    ys = np.linspace(0.0, 255.0, img_size, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 255.0, img_size, dtype=np.float32)[None, :]
    r = np.broadcast_to(xs, (img_size, img_size))
    g = np.broadcast_to(ys, (img_size, img_size))
    b = 0.5 * (r + g)
    sample1 = np.stack([r, g, b], axis=0)
    sample2 = np.stack([255.0 - r, g, 255.0 - b], axis=0)
    return np.stack([sample1, sample2], axis=0)


def verify_onnx_export(wrapper: nn.Module, onnx_path: Path, lang: str, img_size: int) -> float:
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    sample_np = _load_verification_batch(lang, img_size)

    with torch.no_grad():
        torch_out = wrapper(torch.from_numpy(sample_np)).cpu().numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(["logits"], {"input": sample_np})[0]

    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    torch_probs = np.exp(torch_out - np.max(torch_out, axis=1, keepdims=True))
    torch_probs /= np.sum(torch_probs, axis=1, keepdims=True)
    ort_probs = np.exp(ort_out - np.max(ort_out, axis=1, keepdims=True))
    ort_probs /= np.sum(ort_probs, axis=1, keepdims=True)
    max_prob_diff = float(np.max(np.abs(torch_probs - ort_probs)))

    if not np.allclose(torch_out, ort_out, rtol=1e-2, atol=1e-2) or max_prob_diff > 1e-3:
        raise RuntimeError(
            f"ONNX verification failed for {onnx_path.name}: "
            f"max_logit_diff={max_diff:.6f}, max_prob_diff={max_prob_diff:.6f}"
        )
    return max_diff


def export_model(
    model_name: str,
    checkpoint_path: Path,
    exports_dir: Path,
    copy_to_gui: bool = True,
) -> None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    lang = checkpoint.get("lang", MODEL_LANG[model_name])
    img_size = int(checkpoint.get("img_size", IMG_SIZE))
    class_names = resolve_class_names(checkpoint, lang)
    num_classes = len(class_names)

    base_model = build_model(
        model_name=model_name,
        num_classes=num_classes,
        freeze_backbone=False,
        pretrained=False,
    )

    state_dict = checkpoint.get("model_state_dict") or checkpoint.get("state_dict") or checkpoint
    cleaned_state_dict = {
        (k[len("module."):] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }
    base_model.load_state_dict(cleaned_state_dict, strict=True)
    base_model.eval()

    wrapper = NormalizedOnnxWrapper(base_model)
    wrapper.eval()

    exports_dir.mkdir(parents=True, exist_ok=True)
    onnx_key = MODEL_TO_ONNX_KEY[model_name]
    onnx_path = exports_dir / f"{onnx_key}.onnx"
    labels_path = exports_dir / f"{lang}_labels.json"

    dummy_input = torch.zeros(1, 3, img_size, img_size, dtype=torch.float32)
    export_kwargs = {
        "opset_version": 17,
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapper, dummy_input, str(onnx_path), **export_kwargs)

    mapped_labels = map_labels(lang, class_names)
    labels_payload = {
        "lang": lang,
        "model": model_name,
        "onnx_key": onnx_key,
        "labels": mapped_labels,
        "raw_classes": class_names,
        "index_to_label": {str(i): lbl for i, lbl in enumerate(mapped_labels)},
    }
    with labels_path.open("w", encoding="utf-8") as f:
        json.dump(labels_payload, f, ensure_ascii=False, indent=2)

    max_diff = verify_onnx_export(wrapper, onnx_path, lang, img_size)
    size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)

    gui_note = ""
    gui_dir = PROJECT_ROOT / GUI_ONNX_DIR
    if copy_to_gui and gui_dir.exists():
        shutil.copy2(onnx_path, gui_dir / onnx_path.name)
        shutil.copy2(labels_path, gui_dir / labels_path.name)
        gui_note = f" | synced -> {GUI_ONNX_DIR}"

    print(
        f"[EXPORTED] {model_name} ({checkpoint_path.name}) -> {onnx_path.name} "
        f"({size_mb:.2f} MB) | labels={labels_path.name} ({num_classes} classes) "
        f"| max_diff={max_diff:.2e} | OK{gui_note}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export trained Deaf-Speaks checkpoints to GUI-ready normalized ONNX models."
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=list(MODEL_TO_ONNX_KEY.keys()),
        default=None,
        help="Export a single model. If omitted, exports all found weights/<model>/best.pth.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional explicit checkpoint path (requires --model).",
    )
    parser.add_argument("--weights-dir", type=Path, default=PROJECT_ROOT / WEIGHTS_DIR)
    parser.add_argument("--exports-dir", type=Path, default=PROJECT_ROOT / EXPORTS_DIR)
    parser.add_argument(
        "--no-copy-to-gui",
        action="store_true",
        help="Do not copy exported .onnx and *_labels.json files into gui/DeafSpeakerMvc/OnnxModels.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    copy_to_gui = not args.no_copy_to_gui

    if args.model is not None:
        ckpt = args.checkpoint if args.checkpoint else (args.weights_dir / args.model / "best.pth")
        export_model(args.model, ckpt, args.exports_dir, copy_to_gui=copy_to_gui)
        return

    if args.checkpoint is not None:
        raise ValueError("--checkpoint requires --model to be specified.")

    exported_any = False
    for model_name in MODEL_TO_ONNX_KEY:
        ckpt = args.weights_dir / model_name / "best.pth"
        if ckpt.exists():
            export_model(model_name, ckpt, args.exports_dir, copy_to_gui=copy_to_gui)
            exported_any = True

    if not exported_any:
        raise FileNotFoundError(
            f"No trained checkpoints found in {args.weights_dir}/<model>/best.pth. "
            "Run train.py first."
        )


if __name__ == "__main__":
    main()
