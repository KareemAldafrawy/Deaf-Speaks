import os
import time
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"


def _ensure_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    return image


def ensure_model_file(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Download MediaPipe HandLandmarker task asset once in a process-safe manner."""
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_name(f"{model_path.name}.{os.getpid()}.tmp")
    try:
        urllib.request.urlretrieve(MODEL_URL, str(tmp_path))
        if not model_path.exists() or model_path.stat().st_size == 0:
            tmp_path.replace(model_path)
        else:
            tmp_path.unlink(missing_ok=True)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return model_path


def square_pad_and_resize(image_rgb: np.ndarray, output_size: int = 224) -> np.ndarray:
    """Pad an RGB image to a square with black borders and resize to output_size."""
    image_rgb = _ensure_rgb(image_rgb)
    h, w = image_rgb.shape[:2]
    side = max(h, w)
    pad_top = (side - h) // 2
    pad_bottom = side - h - pad_top
    pad_left = (side - w) // 2
    pad_right = side - w - pad_left

    padded = cv2.copyMakeBorder(
        image_rgb,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )

    interp = cv2.INTER_AREA if side > output_size else cv2.INTER_LINEAR
    return cv2.resize(padded, (output_size, output_size), interpolation=interp)


class HandCropper:
    """MediaPipe HandLandmarker wrapper producing square black-padded 224x224 crops."""

    def __init__(
        self,
        static_image_mode: bool = True,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.3,
        margin_ratio: float = 0.20,
        output_size: int = 224,
        model_path: Optional[str] = None,
    ) -> None:
        self.static_image_mode = static_image_mode
        self.margin_ratio = margin_ratio
        self.output_size = output_size
        self._last_timestamp_ms = 0

        resolved_path = ensure_model_file(
            Path(model_path) if model_path else DEFAULT_MODEL_PATH
        )
        running_mode = (
            mp_vision.RunningMode.IMAGE
            if static_image_mode
            else mp_vision.RunningMode.VIDEO
        )
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(resolved_path)),
            running_mode=running_mode,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
        )
        self._detector = mp_vision.HandLandmarker.create_from_options(options)

    def crop_with_bbox(
        self, image_rgb: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
        if image_rgb is None or image_rgb.size == 0:
            return None, None

        image_rgb = _ensure_rgb(image_rgb)
        h, w = image_rgb.shape[:2]
        contiguous = np.ascontiguousarray(image_rgb, dtype=np.uint8)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous)

        if self.static_image_mode:
            result = self._detector.detect(mp_image)
        else:
            ts_ms = int(time.monotonic() * 1000)
            if ts_ms <= self._last_timestamp_ms:
                ts_ms = self._last_timestamp_ms + 1
            self._last_timestamp_ms = ts_ms
            result = self._detector.detect_for_video(mp_image, ts_ms)

        if not result.hand_landmarks:
            return None, None

        landmarks = result.hand_landmarks[0]
        xs = [lm.x * w for lm in landmarks]
        ys = [lm.y * h for lm in landmarks]

        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        margin_x = max(max_x - min_x, 1.0) * self.margin_ratio
        margin_y = max(max_y - min_y, 1.0) * self.margin_ratio

        x1 = max(0, int(np.floor(min_x - margin_x)))
        y1 = max(0, int(np.floor(min_y - margin_y)))
        x2 = min(w, int(np.ceil(max_x + margin_x)))
        y2 = min(h, int(np.ceil(max_y + margin_y)))

        if x2 <= x1 or y2 <= y1:
            return None, None

        cropped_region = image_rgb[y1:y2, x1:x2]
        processed = square_pad_and_resize(cropped_region, self.output_size)
        return processed, (x1, y1, x2, y2)

    def crop(self, image_rgb: np.ndarray) -> Optional[np.ndarray]:
        cropped, _ = self.crop_with_bbox(image_rgb)
        return cropped

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def __enter__(self) -> "HandCropper":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


if __name__ == "__main__":
    path = ensure_model_file()
    with HandCropper(static_image_mode=True):
        pass
    print(f"HandLandmarker ready: {path}")
