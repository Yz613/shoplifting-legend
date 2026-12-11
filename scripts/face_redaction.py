"""
Offline face redaction utilities for training-frame and hard-case exports.

Uses OpenCV's built-in Haar Cascade detectors (no external downloads required)
to locate frontal and profile faces and apply strong Gaussian blur before
frames are written to disk.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

CASCADE_FILENAMES = (
    "haarcascade_frontalface_default.xml",
    "haarcascade_profileface.xml",
)


@lru_cache(maxsize=1)
def _load_cascades() -> tuple[cv2.CascadeClassifier, ...]:
    cascades_dir = Path(cv2.data.haarcascades)
    loaded: list[cv2.CascadeClassifier] = []
    for name in CASCADE_FILENAMES:
        cascade_path = cascades_dir / name
        if cascade_path.exists():
            clf = cv2.CascadeClassifier(str(cascade_path))
            if not clf.empty():
                loaded.append(clf)
    return tuple(loaded)


def _blur_region(image: np.ndarray, x: int, y: int, w: int, h: int, pad_ratio: float = 0.12) -> None:
    height, width = image.shape[:2]
    pad_x = int(round(w * pad_ratio))
    pad_y = int(round(h * pad_ratio))
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(width, x + w + pad_x)
    y2 = min(height, y + h + pad_y)
    if x2 <= x1 or y2 <= y1:
        return

    roi = image[y1:y2, x1:x2]
    # Kernel size scales with face dimensions and is always odd >= 23 for strong anonymization.
    k = max(23, int(round(max(x2 - x1, y2 - y1) * 0.6)))
    if k % 2 == 0:
        k += 1
    image[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)


def detect_face_boxes(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect face bounding boxes (x, y, w, h) in a BGR frame."""
    if frame is None or frame.size == 0:
        return []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    boxes: list[tuple[int, int, int, int]] = []
    for clf in _load_cascades():
        detections = clf.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(24, 24),
        )
        if len(detections) > 0:
            for x, y, w, h in detections:
                boxes.append((int(x), int(y), int(w), int(h)))
    return boxes


def redact_faces(
    frame: np.ndarray,
    *,
    extra_boxes: Iterable[tuple[int, int, int, int]] = (),
) -> tuple[np.ndarray, int]:
    """Return a copy of `frame` with all detected faces blurred and the count of blurred regions."""
    redacted = frame.copy()
    boxes = detect_face_boxes(redacted)
    for box in extra_boxes:
        boxes.append(tuple(int(v) for v in box))

    for x, y, w, h in boxes:
        _blur_region(redacted, x, y, w, h)

    return redacted, len(boxes)
