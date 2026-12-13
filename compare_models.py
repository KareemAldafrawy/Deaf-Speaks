import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import RESULTS_DIR

MODEL_ORDER = ["baseline_ar", "pretrained_ar", "baseline_en", "pretrained_en"]


def to_percentage(value: float) -> float:
    return value * 100.0 if 0.0 <= value <= 1.0 else value


def _load_history_csv(csv_path: Path, model_name: str) -> Dict[str, Any]:
    epochs = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(
                {
                    "epoch": int(float(row["epoch"])),
                    "train_loss": float(row["train_loss"]),
                    "val_loss": float(row["val_loss"]),
                    "train_acc": to_percentage(float(row["train_acc"])),
                    "val_acc": to_percentage(float(row["val_acc"])),
                }
            )
    return {"model": model_name, "epochs": epochs}


def load_results(results_dir: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    metrics_map: Dict[str, Dict[str, Any]] = {}
    history_map: Dict[str, Dict[str, Any]] = {}

    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    for subdir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        if subdir.name == "comparisons":
            continue

        metrics_file = subdir / "metrics.json"
        if metrics_file.exists():
            with metrics_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
            key = data.get("model", data.get("model_key", subdir.name))
            metrics_map[key] = data

        history_json = subdir / "history.json"
        history_csv = subdir / "history.csv"
        if history_json.exists():
            with history_json.open("r", encoding="utf-8") as f:
                data = json.load(f)
            key = data.get("model", data.get("model_key", subdir.name))
            history_map[key] = data
        elif history_csv.exists():
            history_map[subdir.name] = _load_history_csv(history_csv, subdir.name)

    return metrics_map, history_map


def ordered_keys(keys: List[str]) -> List[str]:
    ordered = [k for k in MODEL_ORDER if k in keys]
    extras = sorted(k for k in keys if k not in MODEL_ORDER)
    return ordered + extras


def _metric_value(m: Dict[str, Any], *fields: str, default: float = 0.0) -> float:
    for field in fields:
        if field in m and m[field] is not None:
            return float(m[field])
    return default


def plot_accuracy_and_f1(metrics_map: Dict[str, Dict[str, Any]], save_path: Path) -> None:
    languages = [("ar", "Arabic (ArSL)"), ("en", "English (ASL)")]
    active_langs = [
        (code, label)
        for code, label in languages
        if f"baseline_{code}" in metrics_map or f"pretrained_{code}" in metrics_map
    ]
    if not active_langs:
        return

    x = np.arange(len(active_langs))
    width = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    metric_specs = [
        (("test_accuracy", "accuracy"), "Test Accuracy (%)"),
        (("macro_f1_pct", "macro_f1"), "Macro F1 (%)"),
    ]

    for ax, (fields, title) in zip(axes, metric_specs):
        baseline_vals = [
            to_percentage(_metric_value(metrics_map[f"baseline_{code}"], *fields))
            if f"baseline_{code}" in metrics_map
            else 0.0
            for code, _ in active_langs
        ]
        pretrained_vals = [
            to_percentage(_metric_value(metrics_map[f"pretrained_{code}"], *fields))
            if f"pretrained_{code}" in metrics_map
            else 0.0
            for code, _ in active_langs
        ]

        bars1 = ax.bar(x - width / 2, baseline_vals, width, label="Baseline (Scratch CNN)", color="#3b82f6")
        bars2 = ax.bar(x + width / 2, pretrained_vals, width, label="Pretrained (EfficientNet-B0)", color="#10b981")

        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in active_langs], fontsize=10)
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.set_ylim(0, 108)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()

        for bar in list(bars1) + list(bars2):
            h = bar.get_height()
            if h > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 1.2,
                    f"{h:.2f}%",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )

    fig.suptitle("Baseline CNN vs Pretrained EfficientNet-B0 Performance", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_speed_and_size(metrics_map: Dict[str, Dict[str, Any]], save_path: Path) -> None:
    keys = ordered_keys(list(metrics_map.keys()))
    if not keys:
        return

    latencies = [
        _metric_value(metrics_map[k], "avg_inference_ms", "avg_inference_ms_per_image")
        for k in keys
    ]
    params_m = [
        _metric_value(metrics_map[k], "total_params", "num_params") / 1e6
        for k in keys
    ]
    sizes_mb = [_metric_value(metrics_map[k], "model_size_mb") for k in keys]
    colors = ["#3b82f6" if k.startswith("baseline") else "#10b981" for k in keys]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    panels = [
        (axes[0], latencies, "Avg Inference Latency (ms)", "{:.2f} ms"),
        (axes[1], params_m, "Parameters (Millions)", "{:.2f}M"),
        (axes[2], sizes_mb, "Checkpoint Size (MB)", "{:.2f} MB"),
    ]

    for ax, values, title, fmt in panels:
        bars = ax.bar(keys, values, color=colors)
        ax.set_title(title)
        ax.set_ylabel(title)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(True, axis="y", alpha=0.3)
        max_val = max(values) if values else 1.0
        ax.set_ylim(0, max_val * 1.22 if max_val > 0 else 1.0)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + max_val * 0.03,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    fig.suptitle("Inference Latency, Parameter Count, and Checkpoint Size", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_learning_curves(history_map: Dict[str, Dict[str, Any]], save_path: Path) -> None:
    languages = [("ar", "Arabic (ArSL)"), ("en", "English (ASL)")]
    active_langs = [
        (code, label)
        for code, label in languages
        if f"baseline_{code}" in history_map or f"pretrained_{code}" in history_map
    ]
    if not active_langs:
        return

    fig, axes = plt.subplots(1, len(active_langs), figsize=(7 * len(active_langs), 5.2), squeeze=False)
    for idx, (code, label) in enumerate(active_langs):
        ax = axes[0, idx]
        for prefix, color in [("baseline", "#3b82f6"), ("pretrained", "#10b981")]:
            key = f"{prefix}_{code}"
            if key not in history_map:
                continue
            entry = history_map[key]
            epoch_rows = entry.get("epochs", entry) if isinstance(entry, dict) else entry
            if not epoch_rows:
                continue
            epochs = [row["epoch"] for row in epoch_rows]
            val_accs = [to_percentage(float(row["val_acc"])) for row in epoch_rows]
            ax.plot(
                epochs,
                val_accs,
                marker="o",
                linewidth=2,
                color=color,
                label=f"{key} (best={max(val_accs):.2f}%)",
            )
            unfreeze_ep = entry.get("unfreeze_epoch") if isinstance(entry, dict) else None
            if unfreeze_ep is not None and epochs and unfreeze_ep <= max(epochs):
                ax.axvline(
                    unfreeze_ep,
                    color="darkorange",
                    linestyle=":",
                    linewidth=1.6,
                    label=f"{key} unfreeze (ep {unfreeze_ep})",
                )

        ax.set_title(f"{label} - Validation Accuracy")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation Accuracy (%)")
        ax.set_ylim(0, 102)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle("Learning Curves: Baseline CNN vs Pretrained EfficientNet-B0", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def save_and_print_summary(metrics_map: Dict[str, Dict[str, Any]], csv_path: Path) -> List[Dict[str, Any]]:
    keys = ordered_keys(list(metrics_map.keys()))
    rows: List[Dict[str, Any]] = []
    for key in keys:
        m = metrics_map[key]
        lang = m.get("language", m.get("lang", key.split("_")[-1]))
        mode = m.get("mode", "finetuned" if key.startswith("pretrained") else "scratch")
        arch = m.get("arch", "EfficientNet-B0" if key.startswith("pretrained") else "BaselineCNN")
        rows.append(
            {
                "model": key,
                "lang": lang,
                "mode": mode,
                "arch": arch,
                "test_accuracy": round(to_percentage(_metric_value(m, "test_accuracy", "accuracy")), 4),
                "macro_f1": round(to_percentage(_metric_value(m, "macro_f1_pct", "macro_f1")), 4),
                "mean_confidence_correct": round(_metric_value(m, "mean_confidence_correct"), 4),
                "mean_confidence_wrong": round(_metric_value(m, "mean_confidence_wrong"), 4),
                "avg_inference_ms": round(_metric_value(m, "avg_inference_ms", "avg_inference_ms_per_image"), 4),
                "num_params": int(_metric_value(m, "total_params", "num_params")),
                "model_size_mb": round(_metric_value(m, "model_size_mb"), 4),
            }
        )

    fieldnames = [
        "model",
        "lang",
        "mode",
        "arch",
        "test_accuracy",
        "macro_f1",
        "mean_confidence_correct",
        "mean_confidence_wrong",
        "avg_inference_ms",
        "num_params",
        "model_size_mb",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    header = (
        f"{'Model':<15} {'Arch':<16} {'Acc (%)':>9} {'Macro F1':>9} "
        f"{'Conf+ (%)':>10} {'Conf- (%)':>10} {'Lat (ms)':>9} {'Params':>11} {'Size (MB)':>10}"
    )
    print("\nModel Comparison Summary:")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['model']:<15} {r['arch']:<16} {r['test_accuracy']:>9.2f} {r['macro_f1']:>9.2f} "
            f"{r['mean_confidence_correct']:>10.2f} {r['mean_confidence_wrong']:>10.2f} "
            f"{r['avg_inference_ms']:>9.3f} {r['num_params']:>11,} {r['model_size_mb']:>10.2f}"
        )
    return rows


def save_markdown_report(
    rows: List[Dict[str, Any]],
    results_dir: Path,
    out_dir: Path,
    has_history: bool,
) -> Path:
    """Generate a presentation-ready Markdown report with tables, insights, and chart links."""
    report_path = out_dir / "comparison_report.md"
    row_by_model = {r["model"]: r for r in rows}

    lines: List[str] = [
        "# Deaf-Speaks — Model Comparison & Evaluation Report",
        "",
        "## 1. Overall Quantitative Comparison",
        "",
        "| Model | Language | Architecture | Test Acc (%) | Macro-F1 (%) | Conf+ (%) | Conf- (%) | Latency (ms) | Parameters | Size (MB) |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in rows:
        lang_label = "Arabic (ArSL)" if r["lang"] == "ar" else "English (ASL)"
        lines.append(
            f"| `{r['model']}` | {lang_label} | {r['arch']} | "
            f"**{r['test_accuracy']:.2f}%** | **{r['macro_f1']:.2f}%** | "
            f"{r['mean_confidence_correct']:.2f}% | {r['mean_confidence_wrong']:.2f}% | "
            f"{r['avg_inference_ms']:.2f} | {r['num_params']:,} | {r['model_size_mb']:.2f} |"
        )

    lines.extend(["", "## 2. Key Takeaways (Transfer Learning vs Scratch CNN)", ""])
    for code, title in [("en", "English (ASL)"), ("ar", "Arabic (ArSL)")]:
        base = row_by_model.get(f"baseline_{code}")
        pre = row_by_model.get(f"pretrained_{code}")
        if base and pre:
            acc_gain = pre["test_accuracy"] - base["test_accuracy"]
            f1_gain = pre["macro_f1"] - base["macro_f1"]
            param_ratio = pre["num_params"] / max(base["num_params"], 1)
            lines.append(
                f"- **{title}:** `pretrained_{code}` ({pre['arch']}) achieved "
                f"**{pre['test_accuracy']:.2f}%** accuracy / **{pre['macro_f1']:.2f}%** Macro-F1 "
                f"vs `{base['model']}` ({base['arch']}) at **{base['test_accuracy']:.2f}%** / "
                f"**{base['macro_f1']:.2f}%** ({acc_gain:+.2f}% Acc, {f1_gain:+.2f}% Macro-F1), "
                f"with {param_ratio:.1f}x more parameters ({pre['avg_inference_ms']:.2f} ms vs {base['avg_inference_ms']:.2f} ms)."
            )

    lines.extend(
        [
            "",
            "## 3. Visual Comparisons",
            "",
            "### Accuracy & Macro-F1",
            "![Accuracy and F1 Comparison](accuracy_and_f1_comparison.png)",
            "",
            "### Inference Speed, Parameters & Checkpoint Size",
            "![Speed and Size Comparison](speed_and_size_comparison.png)",
        ]
    )

    if has_history:
        lines.extend(
            [
                "",
                "### Validation Learning Curves",
                "![Learning Curves Comparison](learning_curves_comparison.png)",
            ]
        )

    lines.extend(["", "## 4. Per-Model Diagnostic Artifacts (Confusion Matrix & Grad-CAM)", ""])
    for r in rows:
        m = r["model"]
        model_dir = results_dir / m
        links: List[str] = []
        for fname, label in [
            ("training_curves.png", "Training Curves"),
            ("confusion_matrix_normalized.png", "Confusion Matrix"),
            ("per_class_accuracy.png", "Per-Class Accuracy"),
            ("misclassified_grid.png", "Misclassified Grid"),
            ("gradcam_grid.png", "Grad-CAM Grid"),
            ("top_confusions.csv", "Top Confusions CSV"),
            ("classification_report.txt", "Classification Report"),
        ]:
            if (model_dir / fname).exists():
                links.append(f"[{label}](../{m}/{fname})")
        joined = " | ".join(links) if links else "Run `evaluate.py` to generate."
        lines.append(f"- **`{m}`**: {joined}")

    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare evaluated Deaf-Speaks models.")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / RESULTS_DIR / "comparisons")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics_map, history_map = load_results(args.results_dir)

    if not metrics_map and not history_map:
        raise FileNotFoundError(f"No metrics.json or history files found inside {args.results_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if metrics_map:
        plot_accuracy_and_f1(metrics_map, args.out_dir / "accuracy_and_f1_comparison.png")
        plot_speed_and_size(metrics_map, args.out_dir / "speed_and_size_comparison.png")
        summary_rows = save_and_print_summary(metrics_map, args.out_dir / "summary_table.csv")
        report_path = save_markdown_report(
            summary_rows, args.results_dir, args.out_dir, has_history=bool(history_map)
        )
        print(f"Markdown Report : {report_path}")

    if history_map:
        plot_learning_curves(history_map, args.out_dir / "learning_curves_comparison.png")

    print(f"\nComparison artifacts saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
