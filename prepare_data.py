import argparse
import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import DATA_DIRS, SPLITS_DIRS, NUM_CLASSES, IMG_SIZE, SEED, DEVICE, seed_everything


def create_splits(lang: str):
    seed_everything(SEED)

    data_dir = DATA_DIRS[lang]
    splits_dir = SPLITS_DIRS[lang]

    if not os.path.isdir(data_dir):
        print(f"[{lang.upper()}] Folder not found: {data_dir} - skipping.")
        return

    os.makedirs(splits_dir, exist_ok=True)

    # 1. Collect all image paths and class labels
    records = []
    classes = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])

    for label_idx, class_name in enumerate(classes):
        class_dir = os.path.join(data_dir, class_name)
        for img_name in os.listdir(class_dir):
            if img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                records.append({
                    "rel_path": os.path.join(class_name, img_name),
                    "class_name": class_name,
                    "label": label_idx,
                })

    df = pd.DataFrame(records)
    print(f"[{lang.upper()}] Total images found: {len(df)} across {len(classes)} classes.")

    if df.empty:
        print(f"[{lang.upper()}] No images found inside {data_dir}. Check folder nesting.")
        return

    # 2. Stratified 70% Train / 15% Val / 15% Test split
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED
    )

    # 3. Save to CSV
    train_df.to_csv(os.path.join(splits_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(splits_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(splits_dir, "test.csv"), index=False)

    print(
        f"[{lang.upper()}] Saved splits to {splits_dir} -> "
        f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create stratified 70/15/15 train/val/test splits.")
    parser.add_argument(
        "--lang",
        choices=["en", "ar", "all"],
        default="all",
        help="Language dataset to split: 'en', 'ar', or 'all' (default: all)",
    )
    args = parser.parse_args()

    langs = ["en", "ar"] if args.lang == "all" else [args.lang]
    for lang in langs:
        create_splits(lang)