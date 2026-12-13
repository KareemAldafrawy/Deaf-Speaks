import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import random
import shutil
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import (
    DEFAULT_EXCLUDED_CLASSES,
    IMG_SIZE,
    PROCESSED_DATA_DIRS,
    RAW_DATA_DIRS,
    SEED,
    SPLITS_DIRS,
    seed_everything,
)
from utils.hand_cropper import HandCropper, ensure_model_file, square_pad_and_resize

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
_WORKER_CROPPER: Optional[HandCropper] = None


def _close_worker() -> None:
    global _WORKER_CROPPER
    if _WORKER_CROPPER is not None:
        _WORKER_CROPPER.close()
        _WORKER_CROPPER = None


def _init_worker(model_path: str, img_size: int) -> None:
    global _WORKER_CROPPER
    _WORKER_CROPPER = HandCropper(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.3,
        margin_ratio=0.20,
        output_size=img_size,
        model_path=model_path,
    )
    atexit.register(_close_worker)


def read_image_rgb(path: Path) -> Optional[np.ndarray]:
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except OSError:
        return None


def write_image_rgb(path: Path, image_rgb: np.ndarray) -> bool:
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        return False
    encoded.tofile(str(path))
    return True


def _process_single_image(
    task: Tuple[str, str, bool, int]
) -> Tuple[str, Optional[str]]:
    src_str, dst_str, fallback_square_pad, img_size = task
    src_path = Path(src_str)
    dst_path = Path(dst_str)

    image_rgb = read_image_rgb(src_path)
    if image_rgb is None:
        return "skipped", None

    assert _WORKER_CROPPER is not None
    cropped = _WORKER_CROPPER.crop(image_rgb)
    if cropped is not None:
        if write_image_rgb(dst_path, cropped):
            return "detected", str(dst_path)
        return "skipped", None

    if fallback_square_pad:
        padded = square_pad_and_resize(image_rgb, output_size=img_size)
        if write_image_rgb(dst_path, padded):
            return "fallback", str(dst_path)

    return "skipped", None


def compute_split_counts(total: int, train_ratio: float, val_ratio: float) -> Tuple[int, int, int]:
    if total <= 0:
        return 0, 0, 0
    if total == 1:
        return 1, 0, 0
    if total == 2:
        return 1, 1, 0

    n_train = max(1, int(total * train_ratio))
    n_val = max(1, int(total * val_ratio))
    if n_train + n_val >= total:
        n_train = max(1, total - 2)
        n_val = 1
    n_test = total - n_train - n_val
    return n_train, n_val, n_test


def list_class_images(class_dir: Path) -> List[Path]:
    return sorted(
        p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def prepare_language(lang: str, args: argparse.Namespace, model_path: Path) -> None:
    if args.train_ratio <= 0 or args.val_ratio <= 0 or (args.train_ratio + args.val_ratio) >= 1.0:
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1.0.")

    raw_dir = Path(args.raw_dir) if args.raw_dir else (PROJECT_ROOT / RAW_DATA_DIRS[lang])
    out_dir = Path(args.out_dir) if args.out_dir else (PROJECT_ROOT / PROCESSED_DATA_DIRS[lang])
    splits_dir = PROJECT_ROOT / SPLITS_DIRS[lang]

    if not raw_dir.exists() or not raw_dir.is_dir():
        print(f"[{lang.upper()}] Raw dataset directory not found: {raw_dir} — skipping.")
        return

    if args.exclude_classes is not None:
        exclude_set = {name.strip().lower() for name in args.exclude_classes if name.strip()}
    else:
        exclude_set = {name.strip().lower() for name in DEFAULT_EXCLUDED_CLASSES.get(lang, [])}

    # Arabic ASLAD-190K has tightly cropped hands where MediaPipe may miss landmarks,
    # so fallback square-padding is enabled by default for Arabic unless disabled.
    if args.fallback_square_pad:
        use_fallback = True
    elif lang == "ar" and not args.no_fallback_ar:
        use_fallback = True
    else:
        use_fallback = False

    class_dirs = sorted(
        p for p in raw_dir.iterdir() if p.is_dir() and p.name.lower() not in exclude_set
    )
    if not class_dirs:
        raise ValueError(f"[{lang.upper()}] No valid class directories found in {raw_dir}")

    # Clean previous processed images for this language so re-runs never mix stale files
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    totals: Dict[str, int] = {
        "detected": 0,
        "fallback": 0,
        "skipped": 0,
        "train": 0,
        "val": 0,
        "test": 0,
    }
    train_rows: List[Dict[str, object]] = []
    val_rows: List[Dict[str, object]] = []
    test_rows: List[Dict[str, object]] = []
    kept_classes: List[str] = []

    print(
        f"\n[{lang.upper()}] Preparing dataset: {raw_dir} -> {out_dir}\n"
        f"  Classes         : {len(class_dirs)} (excluded: {sorted(exclude_set) or 'none'})\n"
        f"  Workers         : {args.workers}\n"
        f"  Fallback Pad    : {use_fallback}\n"
        f"  Max / Class     : {args.max_per_class or 'all'}"
    )

    label_idx = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(model_path), args.img_size),
    ) as executor:
        for class_pos, class_dir in enumerate(class_dirs):
            class_name = class_dir.name
            images = list_class_images(class_dir)
            if not images:
                print(f"[SKIP] {class_name}: no image files found.")
                continue

            class_rng = random.Random(args.seed + class_pos)
            class_rng.shuffle(images)
            if args.max_per_class is not None and args.max_per_class > 0:
                images = images[: args.max_per_class]

            class_out_dir = out_dir / class_name
            class_out_dir.mkdir(parents=True, exist_ok=True)

            tasks = [
                (
                    str(img_path),
                    str(class_out_dir / f"{idx:06d}_{img_path.stem}.jpg"),
                    use_fallback,
                    args.img_size,
                )
                for idx, img_path in enumerate(images)
            ]

            detected = 0
            fallback = 0
            skipped = 0
            valid_files: List[Path] = []

            results = executor.map(_process_single_image, tasks, chunksize=16)
            for status, saved_path in tqdm(
                results,
                total=len(tasks),
                desc=f"[{lang.upper()}] {class_name}",
                leave=False,
            ):
                if status == "detected" and saved_path is not None:
                    detected += 1
                    valid_files.append(Path(saved_path))
                elif status == "fallback" and saved_path is not None:
                    fallback += 1
                    valid_files.append(Path(saved_path))
                else:
                    skipped += 1

            if not valid_files:
                shutil.rmtree(class_out_dir, ignore_errors=True)
                print(
                    f"[WARN] {class_name:<12} | detected={detected:>5} | "
                    f"fallback={fallback:>5} | skipped={skipped:>5} | kept=0"
                )
                totals["skipped"] += skipped
                continue

            valid_files.sort()
            split_rng = random.Random(args.seed + class_pos * 997)
            split_rng.shuffle(valid_files)

            n_train, n_val, n_test = compute_split_counts(
                len(valid_files), args.train_ratio, args.val_ratio
            )
            split_buckets = (
                (train_rows, valid_files[:n_train]),
                (val_rows, valid_files[n_train : n_train + n_val]),
                (test_rows, valid_files[n_train + n_val :]),
            )
            for bucket, files in split_buckets:
                for fpath in files:
                    bucket.append(
                        {
                            "rel_path": f"{class_name}/{fpath.name}",
                            "class_name": class_name,
                            "label": label_idx,
                        }
                    )

            kept_classes.append(class_name)
            label_idx += 1

            totals["detected"] += detected
            totals["fallback"] += fallback
            totals["skipped"] += skipped
            totals["train"] += n_train
            totals["val"] += n_val
            totals["test"] += n_test

            print(
                f"[DONE] {class_name:<12} | detected={detected:>5} | "
                f"fallback={fallback:>5} | skipped={skipped:>5} | "
                f"train={n_train:>5} | val={n_val:>4} | test={n_test:>4}"
            )

    # Shuffle split CSV rows reproducibly before saving
    row_rng = random.Random(args.seed)
    row_rng.shuffle(train_rows)
    row_rng.shuffle(val_rows)
    row_rng.shuffle(test_rows)

    pd.DataFrame(train_rows).to_csv(splits_dir / "train.csv", index=False)
    pd.DataFrame(val_rows).to_csv(splits_dir / "val.csv", index=False)
    pd.DataFrame(test_rows).to_csv(splits_dir / "test.csv", index=False)

    print(f"\n[{lang.upper()}] Preparation Summary:")
    print(f"  Written Classes : {len(kept_classes)}")
    print(f"  Detected        : {totals['detected']:,}")
    print(f"  Fallback Padded : {totals['fallback']:,}")
    print(f"  Skipped         : {totals['skipped']:,}")
    print(f"  Train Images    : {totals['train']:,}")
    print(f"  Val Images      : {totals['val']:,}")
    print(f"  Test Images     : {totals['test']:,}")
    print(f"  Splits CSV Dir  : {splits_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess ASL/ArSL datasets with MediaPipe hand cropping (square black padding "
            "to 224x224) and generate leak-free stratified 70/15/15 CSV splits."
        )
    )
    parser.add_argument(
        "--lang",
        choices=["en", "ar", "all"],
        default="all",
        help="Language dataset to prepare: 'en', 'ar', or 'all' (default: all).",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=None,
        help="Optional custom raw dataset directory (only when --lang is 'en' or 'ar').",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Optional custom processed output directory (only when --lang is 'en' or 'ar').",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument(
        "--exclude-classes",
        nargs="*",
        default=None,
        help="Class folder names to exclude (default: ['nothing']). Pass --exclude-classes with no values to keep all.",
    )
    parser.add_argument(
        "--fallback-square-pad",
        action="store_true",
        help="Force fallback square-padding when MediaPipe fails to detect a hand (enabled by default for 'ar').",
    )
    parser.add_argument(
        "--no-fallback-ar",
        action="store_true",
        help="Disable automatic fallback square-padding for Arabic ('ar').",
    )
    parser.add_argument("--img-size", type=int, default=IMG_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    if args.lang == "all" and (args.raw_dir or args.out_dir):
        raise ValueError("--raw-dir and --out-dir can only be used with a single --lang ('en' or 'ar').")

    # Download MediaPipe model once in main process before spawning workers
    model_path = ensure_model_file()

    langs = ["en", "ar"] if args.lang == "all" else [args.lang]
    for lang in langs:
        prepare_language(lang, args, model_path)


if __name__ == "__main__":
    main()
