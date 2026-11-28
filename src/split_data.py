import os
import pandas as pd
from sklearn.model_selection import train_test_split
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, SPLITS_DIR, SEED, seed_everything


def create_splits():
    seed_everything(SEED)
    os.makedirs(SPLITS_DIR, exist_ok=True)

    # 1. Collect all image paths and class labels
    records = []
    classes = sorted([
        d for d in os.listdir(DATA_DIR)
        if os.path.isdir(os.path.join(DATA_DIR, d))
    ])

    for label_idx, class_name in enumerate(classes):
        class_dir = os.path.join(DATA_DIR, class_name)
        for img_name in os.listdir(class_dir):
            if img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                records.append({
                    "rel_path": os.path.join(class_name, img_name),
                    "class_name": class_name,
                    "label": label_idx,
                })

    df = pd.DataFrame(records)
    print(f"Total images found: {len(df)} across {len(classes)} classes.")

    # 2. Stratified 70% Train / 15% Val / 15% Test split
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED
    )

    # 3. Save to CSV
    train_df.to_csv(os.path.join(SPLITS_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(SPLITS_DIR, "val.csv"), index=False)
    test_df.to_csv(os.path.join(SPLITS_DIR, "test.csv"), index=False)

    print(f"Saved splits -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")


if __name__ == "__main__":
    create_splits()