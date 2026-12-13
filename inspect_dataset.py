import argparse
from collections import Counter
from pathlib import Path
import sys
from typing import Dict, List

from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import PROCESSED_DATA_DIRS, RAW_DATA_DIRS

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(folder: Path) -> List[Path]:
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def inspect_dataset(data_dir: Path, shape_samples_per_class: int, top_shapes: int) -> None:
    if not data_dir.exists() or not data_dir.is_dir():
        print(f"[SKIP] Dataset directory not found: {data_dir}")
        return

    class_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())
    if not class_dirs:
        print(f"[SKIP] No class subdirectories found in: {data_dir}")
        return

    class_counts: Dict[str, int] = {}
    sample_names: Dict[str, List[str]] = {}
    shape_counter: Counter = Counter()
    unreadable_count = 0

    for class_dir in class_dirs:
        images = list_images(class_dir)
        class_counts[class_dir.name] = len(images)
        sample_names[class_dir.name] = [p.name for p in images[:3]]

        subset = images if shape_samples_per_class <= 0 else images[:shape_samples_per_class]
        for img_path in subset:
            try:
                with Image.open(img_path) as img:
                    w, h = img.size
                    mode = img.mode
                    shape_counter[(h, w, mode)] += 1
            except (UnidentifiedImageError, OSError):
                unreadable_count += 1

    counts = list(class_counts.values())
    total_images = sum(counts)
    min_count = min(counts)
    max_count = max(counts)
    avg_count = total_images / len(counts)
    min_classes = [c for c, n in class_counts.items() if n == min_count]
    max_classes = [c for c, n in class_counts.items() if n == max_count]

    print("=" * 72)
    print(f"Dataset Directory : {data_dir.resolve()}")
    print(f"Total Classes     : {len(class_dirs)}")
    print(f"Total Images      : {total_images:,}")
    print(f"Min / Class       : {min_count:,} ({', '.join(min_classes[:5])})")
    print(f"Max / Class       : {max_count:,} ({', '.join(max_classes[:5])})")
    print(f"Mean / Class      : {avg_count:,.1f}")
    if unreadable_count > 0:
        print(f"Unreadable Sampled: {unreadable_count}")

    print("\nTop Image Shapes (H x W, Mode):")
    for (h, w, mode), freq in shape_counter.most_common(top_shapes):
        print(f"  {h}x{w} ({mode}): {freq:,}")

    print("\nClass Breakdown:")
    name_width = max(len(name) for name in class_counts) + 2
    header = f"{'Class':<{name_width}} {'Count':>8}   Sample Filenames"
    print(header)
    print("-" * len(header))
    for class_name, count in class_counts.items():
        samples = ", ".join(sample_names[class_name]) if sample_names[class_name] else "(empty)"
        print(f"{class_name:<{name_width}} {count:>8,}   {samples}")
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect sign language image datasets (EDA).")
    parser.add_argument(
        "--lang",
        choices=["en", "ar", "all"],
        default="all",
        help="Language dataset to inspect when --data-dir is not set (default: all).",
    )
    parser.add_argument(
        "--source",
        choices=["raw", "processed"],
        default="raw",
        help="Inspect raw_data or data/processed (default: raw).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional explicit directory to inspect.",
    )
    parser.add_argument("--shape-samples", type=int, default=200)
    parser.add_argument("--top-shapes", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.data_dir is not None:
        inspect_dataset(args.data_dir, args.shape_samples, args.top_shapes)
        return

    dir_map = RAW_DATA_DIRS if args.source == "raw" else PROCESSED_DATA_DIRS
    langs = ["en", "ar"] if args.lang == "all" else [args.lang]
    for lang in langs:
        inspect_dataset(PROJECT_ROOT / dir_map[lang], args.shape_samples, args.top_shapes)


if __name__ == "__main__":
    main()
