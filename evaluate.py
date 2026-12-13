import argparse
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from utils.config import CHECKPOINT_DIR, DATA_DIRS, DEVICE, IMG_SIZE, MODEL_LANG, NUM_CLASSES, RESULTS_DIR, SEED, SPLITS_DIRS, seed_everything
from train import build_model  # Reuses your exact model factory from train.py

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class EvalDataset(Dataset):
    def __init__(self, csv_path: str, data_dir: str, transform):
        self.df = pd.read_csv(csv_path)
        self.data_dir = data_dir
        self.transform = transform
        pairs = self.df[["label", "class_name"]].drop_duplicates().sort_values("label")
        self.class_names = pairs["class_name"].tolist()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.data_dir, row["rel_path"])
        img = Image.open(img_path).convert("RGB")
        return self.transform(img), int(row["label"]), img_path


class GradCAM:
    def __init__(self, model: nn.Module):
        self.model = model
        self.acts, self.grads = None, None
        target = [m for m in model.modules() if isinstance(m, nn.Conv2d)][-1]
        self.handle = target.register_forward_hook(self._hook)

    def _hook(self, _, __, out):
        self.acts = out.detach()
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grads", g.detach()))

    def generate(self, x: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        x = x.clone().detach().requires_grad_(True)
        with torch.enable_grad():
            self.model(x)[0, class_idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False).squeeze().cpu().numpy()
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    def close(self):
        self.handle.remove()


def save_confusion_matrix(cm, class_names, save_path, title):
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(xticks=range(len(class_names)), yticks=range(len(class_names)),
           xticklabels=class_names, yticklabels=class_names,
           xlabel="Predicted", ylabel="True", title=title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def save_image_grid(dataset, indices, y_true, y_pred, y_conf, class_names, save_path, title, gradcam=None, device=None):
    if not indices:
        return
    cols = min(4, len(indices))
    rows = int(np.ceil(len(indices) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.6))
    for ax, idx in zip(np.atleast_1d(axes).ravel(), indices):
        tensor, _, img_path = dataset[idx]
        rgb = np.asarray(Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0
        if gradcam is not None:
            cam = gradcam.generate(tensor.unsqueeze(0).to(device), int(y_pred[idx]))
            rgb = np.clip(0.55 * rgb + 0.45 * plt.get_cmap("jet")(cam)[..., :3], 0, 1)
        t_lbl, p_lbl, conf = class_names[y_true[idx]], class_names[y_pred[idx]], y_conf[idx] * 100
        ax.imshow(rgb)
        ax.set_title(f"T: {t_lbl} | P: {p_lbl}\n{conf:.1f}%", fontsize=9, color="#15803d" if t_lbl == p_lbl else "#b91c1c")
        ax.axis("off")
    for ax in np.atleast_1d(axes).ravel()[len(indices):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Deaf-Speaks model + Grad-CAM")
    parser.add_argument("--model", required=True, choices=list(MODEL_LANG.keys()))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--no_gradcam", action="store_true")
    args = parser.parse_args()

    seed_everything(SEED)
    lang = MODEL_LANG[args.model]
    ckpt_path = args.checkpoint or os.path.join(CHECKPOINT_DIR, args.model, "best.pth")
    out_dir = Path(RESULTS_DIR) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data & Model
    tf = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    dataset = EvalDataset(os.path.join(SPLITS_DIRS[lang], f"{args.split}.csv"), DATA_DIRS[lang], tf)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = build_model(args.model, NUM_CLASSES[lang], dropout_p=0.0, freeze_backbone=False).to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.eval()

    # 2. Inference
    y_true, y_pred, y_conf = [], [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for imgs, labels, _ in loader:
            probs = F.softmax(model(imgs.to(DEVICE)), dim=1)
            confs, preds = probs.max(dim=1)
            y_true.extend(labels.tolist())
            y_pred.extend(preds.cpu().tolist())
            y_conf.extend(confs.cpu().tolist())
    ms_per_img = (time.perf_counter() - t0) / max(len(dataset), 1) * 1000

    y_true, y_pred, y_conf = np.array(y_true), np.array(y_pred), np.array(y_conf)

    # 3. Metrics & Reports
    metrics = {
        "model": args.model, "split": args.split, "samples": len(dataset),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "ms_per_image": round(ms_per_img, 3),
    }
    print(json.dumps(metrics, indent=2))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "classification_report.txt").write_text(
        classification_report(y_true, y_pred, target_names=dataset.class_names, digits=4, zero_division=0)
    )

    # 4. Plots: Confusion Matrix, Misclassified Grid, & Grad-CAM
    cm = confusion_matrix(y_true, y_pred)
    save_confusion_matrix(cm, dataset.class_names, out_dir / "confusion_matrix.png", f"{args.model} ({args.split})")

    wrong = sorted(np.where(y_true != y_pred)[0].tolist(), key=lambda i: y_conf[i], reverse=True)
    right = np.where(y_true == y_pred)[0].tolist()
    save_image_grid(dataset, wrong[:16], y_true, y_pred, y_conf, dataset.class_names,
                    out_dir / "misclassified_grid.png", "Top Misclassifications")

    if not args.no_gradcam:
        gc = GradCAM(model)
        sample_idx = wrong[:6] + right[::max(1, len(right) // 6)][:6]
        save_image_grid(dataset, sample_idx, y_true, y_pred, y_conf, dataset.class_names,
                        out_dir / "gradcam_grid.png", "Grad-CAM (Wrong & Correct)", gradcam=gc, device=DEVICE)
        gc.close()

    print(f"Saved all evaluation outputs to {out_dir}")


if __name__ == "__main__":
    main()