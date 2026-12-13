import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import EXPORTS_DIR, IMG_SIZE, MODEL_TO_ONNX_KEY
from utils.hand_cropper import HandCropper

MODEL_KEYS = ["ar_scratch", "ar_finetuned", "en_scratch", "en_finetuned"]
HOTKEY_TO_MODEL = {
    ord("1"): "ar_scratch",
    ord("2"): "ar_finetuned",
    ord("3"): "en_scratch",
    ord("4"): "en_finetuned",
}


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def find_arabic_font(size: int = 34) -> Optional[ImageFont.FreeTypeFont]:
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/tahoma.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ]
    for font_path in candidates:
        if font_path.exists():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except OSError:
                continue
    return None


def draw_unicode_text(
    frame_bgr: np.ndarray,
    text: str,
    position: Tuple[int, int],
    color_bgr: Tuple[int, int, int],
    font: ImageFont.FreeTypeFont,
) -> np.ndarray:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(pil_img)
    color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
    draw.text(position, text, font=font, fill=color_rgb)
    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def load_labels(labels_path: Path) -> Tuple[List[str], List[str]]:
    with labels_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data, data
    labels = data.get("labels", [])
    raw_classes = data.get("raw_classes", labels)
    return labels, raw_classes


def load_available_models(exports_dir: Path) -> Dict[str, Dict[str, Any]]:
    available_providers = ort.get_available_providers()
    providers = [
        p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"] if p in available_providers
    ]
    if not providers:
        providers = ["CPUExecutionProvider"]

    loaded: Dict[str, Dict[str, Any]] = {}
    for key in MODEL_KEYS:
        lang = key.split("_")[0]
        onnx_path = exports_dir / f"{key}.onnx"
        labels_path = exports_dir / f"{lang}_labels.json"
        if not onnx_path.exists() or not labels_path.exists():
            continue

        session = ort.InferenceSession(str(onnx_path), providers=providers)
        labels, raw_classes = load_labels(labels_path)
        loaded[key] = {
            "lang": lang,
            "session": session,
            "input_name": session.get_inputs()[0].name,
            "output_name": session.get_outputs()[0].name,
            "labels": labels,
            "raw_classes": raw_classes,
        }
        print(f"[LOADED] {key} ({onnx_path.name}, {len(labels)} classes)")

    return loaded


def run_webcam(args: argparse.Namespace) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except OSError:
            pass

    models = load_available_models(args.exports_dir)
    if not models:
        raise FileNotFoundError(
            f"No exported ONNX models and label files found in: {args.exports_dir}. "
            "Run `python export_onnx.py` first."
        )

    if args.model is not None:
        requested_key = MODEL_TO_ONNX_KEY.get(args.model, args.model)
    else:
        requested_key = f"{args.lang}_{args.mode}"

    if requested_key in models:
        active_key = requested_key
    else:
        active_key = next(iter(models))
        print(f"[INFO] Requested model '{requested_key}' not found. Using '{active_key}'.")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open webcam device index {args.camera}.")

    arabic_font = find_arabic_font(size=34)
    cropper = HandCropper(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        margin_ratio=0.20,
        output_size=IMG_SIZE,
    )

    prev_frame_time = time.perf_counter()
    fps = 0.0
    last_console_ar = ""
    last_console_time = 0.0
    status_notice = ""
    status_notice_until = 0.0

    print("\nControls: [1] ar_scratch | [2] ar_finetuned | [3] en_scratch | [4] en_finetuned | [q] quit")

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            now = time.perf_counter()
            dt = now - prev_frame_time
            prev_frame_time = now
            if dt > 0:
                fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0 else 1.0 / dt

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            cropped_rgb, bbox = cropper.crop_with_bbox(frame_rgb)

            active = models[active_key]
            latency_ms = 0.0
            pred_label = ""
            pred_raw = ""
            confidence = 0.0

            if cropped_rgb is not None and bbox is not None:
                x1, y1, x2, y2 = bbox
                tensor = np.transpose(cropped_rgb.astype(np.float32), (2, 0, 1))[None, ...]

                t0 = time.perf_counter()
                logits = active["session"].run(
                    [active["output_name"]], {active["input_name"]: tensor}
                )[0][0]
                latency_ms = (time.perf_counter() - t0) * 1000.0

                probs = softmax(logits.astype(np.float64))
                pred_idx = int(np.argmax(probs))
                confidence = float(probs[pred_idx])
                pred_label = active["labels"][pred_idx]
                pred_raw = active["raw_classes"][pred_idx]

                above_thresh = confidence >= args.threshold
                box_color = (0, 220, 0) if above_thresh else (0, 180, 255)
                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), box_color, 2)

                pip_size = 160
                pip_bgr = cv2.cvtColor(
                    cv2.resize(cropped_rgb, (pip_size, pip_size), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_RGB2BGR,
                )
                fh, fw = frame_bgr.shape[:2]
                margin = 12
                if fw >= pip_size + margin * 2 and fh >= pip_size + margin * 2:
                    py1, py2 = margin, margin + pip_size
                    px1, px2 = fw - margin - pip_size, fw - margin
                    frame_bgr[py1:py2, px1:px2] = pip_bgr
                    cv2.rectangle(frame_bgr, (px1, py1), (px2, py2), box_color, 2)

                if active["lang"] == "en":
                    text_str = f"{pred_label} ({confidence * 100.0:.1f}%)"
                    text_y = max(30, y1 - 10)
                    cv2.putText(
                        frame_bgr,
                        text_str,
                        (x1, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        box_color,
                        2,
                        cv2.LINE_AA,
                    )
                else:
                    if above_thresh and (
                        pred_label != last_console_ar or (now - last_console_time) >= 1.0
                    ):
                        print(
                            f"[{active_key}] Arabic: {pred_label} ({pred_raw}) | "
                            f"Conf: {confidence * 100.0:.1f}% | Latency: {latency_ms:.2f} ms"
                        )
                        last_console_ar = pred_label
                        last_console_time = now

                    if arabic_font is not None:
                        frame_bgr = draw_unicode_text(
                            frame_bgr,
                            f"{pred_label} ({confidence * 100.0:.1f}%)",
                            (x1, max(10, y1 - 42)),
                            box_color,
                            arabic_font,
                        )
                    else:
                        cv2.putText(
                            frame_bgr,
                            f"{pred_raw} ({confidence * 100.0:.1f}%)",
                            (x1, max(30, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.85,
                            box_color,
                            2,
                            cv2.LINE_AA,
                        )

            overlay = frame_bgr.copy()
            cv2.rectangle(overlay, (10, 10), (375, 130), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.65, frame_bgr, 0.35, 0, frame_bgr)

            hud_lines = [
                f"Model : {active_key}",
                f"Conf  : {confidence * 100.0:5.1f}% (thr {args.threshold * 100.0:.0f}%)",
                f"Infer : {latency_ms:5.2f} ms | FPS: {fps:4.1f}",
                "Keys  : 1-ar_s 2-ar_f 3-en_s 4-en_f q-quit",
            ]
            for i, line in enumerate(hud_lines):
                cv2.putText(
                    frame_bgr,
                    line,
                    (20, 35 + i * 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (240, 240, 240),
                    1,
                    cv2.LINE_AA,
                )

            if status_notice and now < status_notice_until:
                cv2.putText(
                    frame_bgr,
                    status_notice,
                    (20, frame_bgr.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 165, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("Deaf-Speaks - Live ONNX Verification", frame_bgr)
            key_code = cv2.waitKey(1) & 0xFF
            if key_code == ord("q"):
                break
            if key_code in HOTKEY_TO_MODEL:
                target_key = HOTKEY_TO_MODEL[key_code]
                if target_key in models:
                    active_key = target_key
                    last_console_ar = ""
                    status_notice = f"Switched to {active_key}"
                    status_notice_until = now + 2.0
                    print(f"[SWITCH] Active model: {active_key}")
                else:
                    status_notice = f"Model not exported: {target_key}"
                    status_notice_until = now + 2.5
                    print(f"[WARN] Model not available in {args.exports_dir}: {target_key}")
    finally:
        cropper.close()
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live webcam verification for exported Deaf-Speaks ONNX models."
    )
    parser.add_argument("--exports-dir", type=Path, default=PROJECT_ROOT / EXPORTS_DIR)
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=list(MODEL_TO_ONNX_KEY.keys()) + MODEL_KEYS,
        help="Initial model to load (e.g., pretrained_en or en_finetuned).",
    )
    parser.add_argument("--lang", choices=["ar", "en"], default="en")
    parser.add_argument("--mode", choices=["scratch", "finetuned"], default="finetuned")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.80)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_webcam(args)


if __name__ == "__main__":
    main()
