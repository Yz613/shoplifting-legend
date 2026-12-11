"""
Pose-guided head redaction for shopper and bystander privacy.

Computes padded head regions from COCO-17 pose keypoints (nose, eyes, ears)
scaled by shoulder width or keypoint spread, with a deterministic upper-25%
bounding-box fallback and short-horizon per-track holdover.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

import cv2
import numpy as np

# COCO 17-keypoint indices
COCO_HEAD_INDICES = (0, 1, 2, 3, 4)  # nose, left_eye, right_eye, left_ear, right_ear
COCO_LEFT_SHOULDER = 5
COCO_RIGHT_SHOULDER = 6

VALID_REDACTION_MODES = ("pixelate", "blur")
DEFAULT_REDACTION_MODE = "pixelate"
DEFAULT_HOLDOVER_FRAMES = 2
DEFAULT_KEYPOINT_CONF_THRESHOLD = 0.25


def normalize_redaction_mode(mode: Optional[str]) -> str:
    """Normalize redaction mode to 'pixelate' or 'blur'."""
    normalized = (mode or DEFAULT_REDACTION_MODE).strip().lower()
    if normalized not in VALID_REDACTION_MODES:
        return DEFAULT_REDACTION_MODE
    return normalized


class PrivacyRedactor:
    """Applies irreversible head redaction (pixelation or blur) to annotated frames."""

    def __init__(
        self,
        enabled: bool = True,
        mode: str = DEFAULT_REDACTION_MODE,
        holdover_frames: int = DEFAULT_HOLDOVER_FRAMES,
        keypoint_conf_threshold: float = DEFAULT_KEYPOINT_CONF_THRESHOLD,
    ):
        self.enabled = bool(enabled)
        self.mode = normalize_redaction_mode(mode)
        self.holdover_frames = max(0, int(holdover_frames))
        self.keypoint_conf_threshold = max(0.0, min(1.0, float(keypoint_conf_threshold)))
        # {track_id: (last_clamped_region, missed_frames)}
        self._track_cache: dict[int, tuple[tuple[int, int, int, int], int]] = {}

    def reset(self) -> None:
        """Clear all per-track holdover state (e.g., on source reset)."""
        self._track_cache.clear()

    def cleanup_tracks(self, active_tids: set[int]) -> None:
        """Evict tracks that are absent and have exhausted their holdover window."""
        for tid in list(self._track_cache.keys()):
            if tid not in active_tids:
                _, missed = self._track_cache[tid]
                if missed >= self.holdover_frames:
                    del self._track_cache[tid]

    @staticmethod
    def _is_valid_point(
        xy: Sequence[float],
        conf: Optional[float],
        conf_threshold: float,
    ) -> bool:
        if len(xy) < 2:
            return False
        x, y = float(xy[0]), float(xy[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
        if x <= 0.0 or y <= 0.0:
            return False
        if conf is not None:
            c = float(conf)
            if not math.isfinite(c) or c < conf_threshold:
                return False
        return True

    @staticmethod
    def _clamp_region(
        region: tuple[float, float, float, float],
        frame_shape: tuple[int, ...],
    ) -> Optional[tuple[int, int, int, int]]:
        h, w = int(frame_shape[0]), int(frame_shape[1])
        if h <= 0 or w <= 0:
            return None
        x1, y1, x2, y2 = region
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return None
        cx1 = max(0, min(w, int(math.floor(x1))))
        cy1 = max(0, min(h, int(math.floor(y1))))
        cx2 = max(0, min(w, int(math.ceil(x2))))
        cy2 = max(0, min(h, int(math.ceil(y2))))
        if cx2 <= cx1 or cy2 <= cy1:
            return None
        return (cx1, cy1, cx2, cy2)

    def compute_head_region(
        self,
        box: Sequence[float],
        keypoints_xy: Optional[Sequence[Sequence[float]]] = None,
        keypoints_conf: Optional[Sequence[float]] = None,
        frame_shape: Optional[tuple[int, ...]] = None,
    ) -> Optional[tuple[int, int, int, int]]:
        """Compute a padded head region (x1, y1, x2, y2) for a detected person.

        Uses all valid COCO head keypoints (nose, eyes, ears) scaled by shoulder
        width or keypoint spread. Falls back deterministically to the upper 25%
        of the person bounding box when no head keypoints are valid.
        """
        if box is None or len(box) < 4:
            return None
        bx1, by1, bx2, by2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        if not all(math.isfinite(v) for v in (bx1, by1, bx2, by2)):
            return None
        bw = bx2 - bx1
        bh = by2 - by1
        if bw <= 0.0 or bh <= 0.0:
            return None

        head_pts: list[tuple[float, float]] = []
        shoulder_pts: list[tuple[float, float]] = []

        if keypoints_xy is not None:
            n_kpts = len(keypoints_xy)
            n_conf = len(keypoints_conf) if keypoints_conf is not None else 0
            for idx in COCO_HEAD_INDICES:
                if idx >= n_kpts:
                    break
                conf = keypoints_conf[idx] if (keypoints_conf is not None and idx < n_conf) else None
                if self._is_valid_point(keypoints_xy[idx], conf, self.keypoint_conf_threshold):
                    head_pts.append((float(keypoints_xy[idx][0]), float(keypoints_xy[idx][1])))

            for idx in (COCO_LEFT_SHOULDER, COCO_RIGHT_SHOULDER):
                if idx < n_kpts:
                    conf = keypoints_conf[idx] if (keypoints_conf is not None and idx < n_conf) else None
                    if self._is_valid_point(keypoints_xy[idx], conf, self.keypoint_conf_threshold):
                        shoulder_pts.append((float(keypoints_xy[idx][0]), float(keypoints_xy[idx][1])))

        if head_pts:
            xs = [p[0] for p in head_pts]
            ys = [p[1] for p in head_pts]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            cx = 0.5 * (min_x + max_x)
            cy = 0.5 * (min_y + max_y)
            spread_x = max_x - min_x
            spread_y = max_y - min_y
            spread = max(spread_x, spread_y)

            shoulder_width = 0.0
            if len(shoulder_pts) == 2:
                shoulder_width = math.hypot(
                    shoulder_pts[0][0] - shoulder_pts[1][0],
                    shoulder_pts[0][1] - shoulder_pts[1][1],
                )
                # Cap noisy shoulder width to person box width.
                shoulder_width = min(shoulder_width, bw)

            # Scale half-extents by shoulder width, keypoint spread, and person-box floor.
            floor_half_w = max(6.0, min(bw * 0.25, bh * 0.11))
            floor_half_h = max(8.0, min(bw * 0.30, bh * 0.13))

            spread_half_w = (0.5 * spread_x) + max(0.35 * spread, 6.0) if spread > 0.0 else 0.0
            spread_half_h = (0.5 * spread_y) + max(0.50 * spread, 8.0) if spread > 0.0 else 0.0

            sw_half_w = 0.45 * shoulder_width if shoulder_width > 0.0 else 0.0
            sw_half_h = 0.55 * shoulder_width if shoulder_width > 0.0 else 0.0

            half_w = max(floor_half_w, spread_half_w, sw_half_w)
            half_h = max(floor_half_h, spread_half_h, sw_half_h)

            # Prevent runaway masks from covering the shopper's hands/torso.
            half_w = min(half_w, max(floor_half_w, bw * 0.55))
            half_h = min(half_h, max(floor_half_h, bh * 0.32))

            pad_x = max(4.0, 0.25 * half_w)
            pad_y_top = max(6.0, 0.35 * half_h)
            pad_y_bot = max(4.0, 0.25 * half_h)

            raw_region = (
                min(min_x - pad_x, cx - half_w),
                min(min_y - pad_y_top, cy - half_h * 1.10),
                max(max_x + pad_x, cx + half_w),
                max(max_y + pad_y_bot, cy + half_h * 1.00),
            )
        else:
            # Deterministic fallback: upper 25% of person bounding box.
            raw_region = (bx1, by1, bx2, by1 + (0.25 * bh))

        if frame_shape is not None:
            return self._clamp_region(raw_region, frame_shape)

        x1 = int(math.floor(raw_region[0]))
        y1 = int(math.floor(raw_region[1]))
        x2 = int(math.ceil(raw_region[2]))
        y2 = int(math.ceil(raw_region[3]))
        if x2 <= x1 or y2 <= y1:
            return None
        return (x1, y1, x2, y2)

    def apply_mask(
        self,
        frame: np.ndarray,
        region: tuple[int, int, int, int],
    ) -> Optional[tuple[int, int, int, int]]:
        """Apply irreversible pixelation or Gaussian blur to `region` in-place."""
        if frame is None or frame.size == 0:
            return None
        clamped = self._clamp_region(region, frame.shape)
        if clamped is None:
            return None
        x1, y1, x2, y2 = clamped
        roi = frame[y1:y2, x1:x2]
        rh, rw = roi.shape[:2]
        if rh == 0 or rw == 0:
            return None

        if self.mode == "blur":
            kx = max(15, (rw // 3) | 1)
            ky = max(15, (rh // 3) | 1)
            frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (kx, ky), 0)
        else:
            # Irreversible pixelation: downsample with INTER_AREA then upsample with INTER_NEAREST.
            small_w = max(1, min(rw, max(2, min(8, rw // 8))))
            small_h = max(1, min(rh, max(2, min(8, rh // 8))))
            if small_w >= rw and rw > 1:
                small_w = max(1, rw // 2)
            if small_h >= rh and rh > 1:
                small_h = max(1, rh // 2)
            small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_AREA)
            frame[y1:y2, x1:x2] = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)

        return clamped

    def redact_frame(
        self,
        frame: np.ndarray,
        persons: Sequence[Mapping[str, Any]],
    ) -> list[tuple[int, int, int, int]]:
        """Redact all detected persons (plus active holdover tracks) in-place on `frame`.

        Each element in `persons` is a mapping with:
          - 'tid': Optional[int]
          - 'box': Sequence[float] (x1, y1, x2, y2)
          - 'keypoints_xy': Optional[Sequence[Sequence[float]]]
          - 'keypoints_conf': Optional[Sequence[float]]
        """
        if not self.enabled or frame is None or frame.size == 0:
            return []

        regions_to_mask: list[tuple[int, int, int, int]] = []
        seen_tids: set[int] = set()

        for person in persons:
            tid = person.get("tid")
            box = person.get("box")
            kpts_xy = person.get("keypoints_xy")
            kpts_conf = person.get("keypoints_conf")

            region = self.compute_head_region(
                box=box,
                keypoints_xy=kpts_xy,
                keypoints_conf=kpts_conf,
                frame_shape=frame.shape,
            )
            if tid is not None:
                seen_tids.add(tid)
                if region is not None:
                    self._track_cache[tid] = (region, 0)
                elif tid in self._track_cache:
                    cached_region, _ = self._track_cache[tid]
                    region = self._clamp_region(cached_region, frame.shape)
            if region is not None:
                regions_to_mask.append(region)

        # Short-horizon holdover for tracked persons missed on this frame.
        for tid in list(self._track_cache.keys()):
            if tid in seen_tids:
                continue
            cached_region, missed = self._track_cache[tid]
            missed += 1
            if missed <= self.holdover_frames:
                self._track_cache[tid] = (cached_region, missed)
                clamped = self._clamp_region(cached_region, frame.shape)
                if clamped is not None:
                    regions_to_mask.append(clamped)
            else:
                del self._track_cache[tid]

        applied: list[tuple[int, int, int, int]] = []
        for region in regions_to_mask:
            masked = self.apply_mask(frame, region)
            if masked is not None:
                applied.append(masked)
        return applied
