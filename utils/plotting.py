import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training_curves(
    history: List[Dict[str, Any]],
    best_epoch: int,
    unfreeze_epoch: Optional[int],
    model_name: str,
    save_path: Path,
) -> None:
    """Plot and save training/validation loss and accuracy curves."""
    if not history:
        return

    epochs = [item["epoch"] for item in history]
    train_losses = [item["train_loss"] for item in history]
    val_losses = [item["val_loss"] for item in history]
    train_accs = [item["train_acc"] for item in history]
    val_accs = [item["val_acc"] for item in history]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    axes[0].plot(epochs, train_losses, marker="o", linewidth=2, label="Train Loss")
    axes[0].plot(epochs, val_losses, marker="s", linewidth=2, label="Val Loss")
    axes[0].axvline(
        best_epoch, color="green", linestyle="--", linewidth=1.5, label=f"Best Epoch ({best_epoch})"
    )
    if unfreeze_epoch is not None and unfreeze_epoch <= max(epochs):
        axes[0].axvline(
            unfreeze_epoch,
            color="darkorange",
            linestyle=":",
            linewidth=1.8,
            label=f"Unfreeze Epoch ({unfreeze_epoch})",
        )
    axes[0].set_title(f"{model_name} - Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_accs, marker="o", linewidth=2, label="Train Accuracy")
    axes[1].plot(epochs, val_accs, marker="s", linewidth=2, label="Val Accuracy")
    axes[1].axvline(
        best_epoch, color="green", linestyle="--", linewidth=1.5, label=f"Best Epoch ({best_epoch})"
    )
    if unfreeze_epoch is not None and unfreeze_epoch <= max(epochs):
        axes[1].axvline(
            unfreeze_epoch,
            color="darkorange",
            linestyle=":",
            linewidth=1.8,
            label=f"Unfreeze Epoch ({unfreeze_epoch})",
        )
    axes[1].set_title(f"{model_name} - Accuracy Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 102)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def save_training_history(
    history: List[Dict[str, Any]],
    results_dir: Path,
    model_name: str,
    lang: str,
    arch: str,
    best_epoch: int,
    best_val_acc: float,
    best_val_loss: float,
    unfreeze_epoch: Optional[int],
) -> None:
    """Save history.csv, history.json, and training_curves.png to results_dir."""
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "history.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("epoch,train_loss,train_acc,val_loss,val_acc,lr,epoch_time_sec\n")
        for row in history:
            f.write(
                f"{row['epoch']},{row['train_loss']:.6f},{row['train_acc']:.4f},"
                f"{row['val_loss']:.6f},{row['val_acc']:.4f},{row['lr']:.6g},{row['epoch_time_sec']:.3f}\n"
            )

    json_payload = {
        "model": model_name,
        "lang": lang,
        "mode": "finetuned" if model_name.startswith("pretrained") else "scratch",
        "arch": arch,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 4),
        "best_val_loss": round(best_val_loss, 6),
        "unfreeze_epoch": unfreeze_epoch,
        "epochs": history,
    }
    json_path = results_dir / "history.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)

    plot_training_curves(
        history, best_epoch, unfreeze_epoch, model_name, results_dir / "training_curves.png"
    )
