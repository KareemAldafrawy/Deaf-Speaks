import argparse
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models import MODEL_ARCH_NAME, build_model, parameter_count
from utils.config import (
    BATCH_SIZE,
    EPOCHS,
    IMG_SIZE,
    LR_BASELINE,
    LR_PRETRAINED_FINETUNE,
    LR_PRETRAINED_HEAD,
    MODEL_LANG,
    PATIENCE,
    RESULTS_DIR,
    SEED,
    WEIGHT_DECAY,
    WEIGHTS_DIR,
    seed_everything,
)
from utils.dataset import get_dataloaders
from utils.plotting import save_training_history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Deaf-Speaks sign language models (AdamW + AMP).")
    parser.add_argument("--model", type=str, required=True, choices=["baseline_en", "baseline_ar", "pretrained_en", "pretrained_ar"])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=None, help="Initial LR (defaults to config value).")
    parser.add_argument("--finetune-lr", "--finetune_lr", dest="finetune_lr", type=float, default=None)
    parser.add_argument("--weight-decay", "--weight_decay", dest="weight_decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--dropout", type=float, default=None, help="Default: 0.4 baseline, 0.2 pretrained.")
    parser.add_argument("--patience", type=int, default=PATIENCE, help="Early stopping patience.")
    parser.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=4)
    parser.add_argument("--img-size", "--img_size", dest="img_size", type=int, default=IMG_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--freeze-only", "--freeze_only", dest="freeze_only", action="store_true")
    parser.add_argument("--unfreeze-epoch", "--unfreeze_epoch", dest="unfreeze_epoch", type=int, default=None, help="1-based epoch to unfreeze pretrained backbone (default: ~30%% of epochs).")
    parser.add_argument("--resume", action="store_true", help="Resume from weights/<model>/last.pth.")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA automatic mixed precision.")
    parser.add_argument("--require-cuda", action="store_true", help="Fail if CUDA GPU is unavailable.")
    parser.add_argument("--weights-dir", type=Path, default=PROJECT_ROOT / WEIGHTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / RESULTS_DIR)
    return parser.parse_args()


def resolve_device(require_cuda: bool) -> torch.device:
    if torch.cuda.is_available():
        print(f"Active CUDA GPU : {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    if require_cuda:
        raise RuntimeError("CUDA is required (--require-cuda), but torch.cuda.is_available() returned False.")
    print("[WARN] CUDA not available — training on CPU.")
    return torch.device("cpu")


def run_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    total_epochs: int,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)

    running_loss = 0.0
    correct = 0
    total = 0

    tag = "Train" if is_train else "Val  "
    progress = tqdm(dataloader, desc=f"Epoch {epoch:02d}/{total_epochs:02d} [{tag}]", leave=False)

    with torch.set_grad_enabled(is_train):
        for inputs, labels in progress:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with torch.amp.autocast("cuda"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            if is_train:
                if use_amp and scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += batch_size

    return running_loss / max(total, 1), 100.0 * correct / max(total, 1)


def save_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = resolve_device(args.require_cuda)
    use_amp = (device.type == "cuda") and (not args.no_amp)

    lang = MODEL_LANG[args.model]
    arch = MODEL_ARCH_NAME[args.model]
    is_pretrained = args.model.startswith("pretrained")

    # 1. DataLoaders
    train_loader, val_loader = get_dataloaders(
        lang=lang, batch_size=args.batch_size, num_workers=args.num_workers, img_size=args.img_size
    )
    class_names: List[str] = train_loader.dataset.class_names
    if class_names != val_loader.dataset.class_names:
        raise ValueError("Class mismatch between train.csv and val.csv.")
    num_classes = len(class_names)

    # 2. Build selected model (BaselineCNN or EfficientNet-B0 via models/__init__.py)
    model = build_model(
        model_name=args.model,
        num_classes=num_classes,
        dropout_p=args.dropout,
        freeze_backbone=True,
        pretrained=is_pretrained,
    ).to(device)

    start_lr = args.lr if args.lr is not None else (LR_PRETRAINED_HEAD if is_pretrained else LR_BASELINE)
    stage2_lr = args.finetune_lr if args.finetune_lr is not None else (
        args.lr * 0.1 if args.lr is not None else LR_PRETRAINED_FINETUNE
    )

    if is_pretrained and not args.freeze_only:
        if args.unfreeze_epoch is not None:
            unfreeze_epoch: Optional[int] = args.unfreeze_epoch
        else:
            freeze_epochs = max(1, int(round(args.epochs * 0.30)))
            unfreeze_epoch = freeze_epochs + 1 if freeze_epochs < args.epochs else None
    else:
        unfreeze_epoch = None

    ckpt_dir = args.weights_dir / args.model
    res_dir = args.results_dir / args.model
    best_path, last_path = ckpt_dir / "best.pth", ckpt_dir / "last.pth"

    criterion = nn.CrossEntropyLoss()
    current_lr = start_lr
    unfrozen = False
    start_epoch = 1
    best_val_acc, best_val_loss, best_epoch = -1.0, float("inf"), 1
    epochs_no_improve = 0
    history: List[Dict[str, Any]] = []

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=current_lr, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # 3. Optional resume from last checkpoint
    if args.resume:
        resume_path = last_path if last_path.exists() else best_path
        if not resume_path.exists():
            raise FileNotFoundError(f"--resume requested, but no checkpoint found at {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if is_pretrained and ckpt.get("unfrozen", False):
            model.unfreeze_backbone()
            unfrozen = True
            current_lr = stage2_lr
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=current_lr, weight_decay=args.weight_decay
            )
        model.load_state_dict(ckpt["model_state_dict"])
        try:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        except (KeyError, ValueError):
            pass
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_acc = float(ckpt.get("best_val_acc", ckpt.get("val_acc", -1.0)))
        best_val_loss = float(ckpt.get("best_val_loss", ckpt.get("val_loss", float("inf"))))
        best_epoch = int(ckpt.get("best_epoch", ckpt.get("epoch", 1)))
        history = list(ckpt.get("history", []))
        print(f"[RESUME] Loaded {resume_path} (epoch {start_epoch}, best_val_acc={best_val_acc:.2f}%)")

    print(
        f"Model: {args.model} ({arch}) | Lang: {lang} ({num_classes} classes) | "
        f"Train: {len(train_loader.dataset):,} | Val: {len(val_loader.dataset):,} | "
        f"Trainable Params: {parameter_count(model):,} | AMP: {use_amp} | Unfreeze Epoch: {unfreeze_epoch}"
    )

    # 4. Training loop
    for epoch in range(start_epoch, args.epochs + 1):
        if is_pretrained and not args.freeze_only and not unfrozen and unfreeze_epoch is not None and epoch >= unfreeze_epoch:
            model.unfreeze_backbone()
            unfrozen = True
            current_lr = stage2_lr
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=current_lr, weight_decay=args.weight_decay
            )
            epochs_no_improve = 0
            print(f"\n[Stage 2] Unfroze {arch} backbone at epoch {epoch} | lr={current_lr:.6g} | params={parameter_count(model):,}")

        t0 = time.perf_counter()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, use_amp, epoch, args.epochs, optimizer, scaler)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, use_amp, epoch, args.epochs)
        epoch_time_sec = time.perf_counter() - t0

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "train_acc": round(train_acc, 4),
            "val_acc": round(val_acc, 4),
            "lr": current_lr,
            "epoch_time_sec": round(epoch_time_sec, 3),
        })

        improved = (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss)
        if improved:
            best_val_acc, best_val_loss, best_epoch = val_acc, val_loss, epoch
            epochs_no_improve = 0
            marker = "*"
        else:
            epochs_no_improve += 1
            marker = " "

        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_acc": val_acc,
            "best_val_acc": best_val_acc,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "class_names": class_names,
            "num_classes": num_classes,
            "model_name": args.model,
            "lang": lang,
            "mode": "finetuned" if is_pretrained else "scratch",
            "arch": arch,
            "img_size": args.img_size,
            "unfrozen": unfrozen,
            "history": history,
        }
        if improved:
            save_checkpoint(best_path, ckpt_payload)
        save_checkpoint(last_path, ckpt_payload)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} {marker} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"train_acc={train_acc:6.2f}% | val_acc={val_acc:6.2f}% | "
            f"lr={current_lr:.1e} | time={epoch_time_sec:.1f}s"
        )

        if args.patience > 0 and epochs_no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch} (no improvement for {args.patience} epochs).")
            break

    save_training_history(history, res_dir, args.model, lang, arch, best_epoch, best_val_acc, best_val_loss, unfreeze_epoch)
    print(f"\nBest Checkpoint : {best_path} (epoch {best_epoch}, val_acc={best_val_acc:.2f}%)")
    print(f"Results Dir     : {res_dir}")


if __name__ == "__main__":
    train(parse_args())
