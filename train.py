import argparse
import os
import torch
import torch.nn as nn

from utils.config import (
    CHECKPOINT_DIR,
    DEVICE,
    EPOCHS,
    LR_BASELINE,
    LR_PRETRAINED_FINETUNE,
    LR_PRETRAINED_HEAD,
    MODEL_LANG,
    NUM_CLASSES,
    RESULTS_DIR,
    SEED,
    WEIGHT_DECAY,
    seed_everything
)

def parse_args():
    parser = argparse.ArgumentParser(description="Train a model for sign language recognition")
    parser.add_argument("--model", type=str, required=True, choices=["baseline_en", "baseline_ar", "pretrained_en", "pretrained_ar"], help="Name of the model to train")
    parser.add_argument("--output_dir", type=str, default="./output", help="Directory to save outputs")
    parser.add_argument("--resume", action="store_true", help="Resume training from the last checkpoint")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for reproducibility")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for training")
    parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY, help="Weight decay for optimizer")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout probability for the model")
    parser.add_argument("--freeze_only", action="store_true", help="Freeze the backbone of the model during training")
    return parser.parse_args()

def build_model(model_name: str, classes: int, dropout_p: float, freeze_backbone: bool):
    if model_name == "baseline_en":
        from models.baseline_en import Baseline_EN
        return Baseline_EN(classes=classes, dropout_p=dropout_p)
    elif model_name == "pretrained_en":
        from models.pretrained_en import Pretrained_Efficientnet_EN
        return Pretrained_Efficientnet_EN(classes=classes, dropout_p=dropout_p, freeze_backbone=freeze_backbone)
    elif model_name == "baseline_ar":
        from models.baseline_ar import Baseline_AR
        return Baseline_AR(classes=classes, dropout_p=dropout_p)
    elif model_name == "pretrained_ar":
        from models.pretrained_ar import Pretrained_Efficientnet_AR
        return Pretrained_Efficientnet_AR(classes=classes, dropout_p=dropout_p, freeze_backbone=freeze_backbone)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        correct_predictions += torch.sum(preds == labels.data)
        total_samples += inputs.size(0)
    epoch_loss = running_loss / total_samples
    epoch_acc = correct_predictions.item() / total_samples
    return epoch_loss, epoch_acc

def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct_predictions += torch.sum(preds == labels.data)
            total_samples += inputs.size(0)
    epoch_loss = running_loss / total_samples
    epoch_acc = correct_predictions.item() / total_samples
    return epoch_loss, epoch_acc

def save_checkpoint(model, optimizer, epoch, val_loss, val_acc, checkpoint_dir, filename="best.pth"):
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, filename)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss": val_loss,
        "val_acc": val_acc,
    }, checkpoint_path)
    print(f"Checkpoint saved at {checkpoint_path}")

def save_results(history, results_dir):
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "history.csv")
    with open(results_path, "w") as f:
        f.write("epoch,train_loss,train_acc,val_loss,val_acc\n")
        for row in history:
            f.write(
                f"{row['epoch']},{row['train_loss']:.4f},{row['train_acc']:.4f},"
                f"{row['val_loss']:.4f},{row['val_acc']:.4f}\n"
            )
    print(f"Results saved at {results_path}")

if __name__ == "__main__":
    args = parse_args()
    seed_everything(args.seed)

    lang = MODEL_LANG[args.model]
    num_classes = NUM_CLASSES[lang]
    is_pretrained = args.model.startswith("pretrained")

    model = build_model(
        args.model,
        num_classes,
        args.dropout,
        freeze_backbone=True,
    ).to(DEVICE)
    print(f"Model: {args.model} | Lang: {lang} | Classes: {num_classes} | Device: {DEVICE}")

    from utils.dataset import get_dataloaders
    train_loader, val_loader = get_dataloaders(lang=lang, batch_size=args.batch_size)

    criterion = nn.CrossEntropyLoss()
    start_lr = LR_PRETRAINED_HEAD if is_pretrained else args.lr
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=start_lr,
        weight_decay=args.weight_decay,
    )

    ckpt_dir = os.path.join(CHECKPOINT_DIR, args.model)
    res_dir = os.path.join(RESULTS_DIR, args.model)

    best_val_acc = 0.0
    history = []
    unfreeze_epoch = 3  

    for epoch in range(1, args.epochs + 1):
        if is_pretrained and not args.freeze_only and epoch == unfreeze_epoch + 1:
            print(f"\n--- Epoch {epoch}: Unfreezing backbone (lr={LR_PRETRAINED_FINETUNE}) ---")
            model.unfreeze_backbone()
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=LR_PRETRAINED_FINETUNE,
                weight_decay=args.weight_decay,
            )

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)

        print(
            f"Epoch [{epoch}/{args.epochs}] | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, optimizer, epoch, val_loss, val_acc, ckpt_dir, filename="best.pth")

    save_results(history, res_dir)
    print(f"Training complete! Best Val Accuracy: {best_val_acc:.4f}")
    