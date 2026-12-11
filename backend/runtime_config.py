from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping

DEFAULT_DETECTOR_MODEL = "yolo11s"
DEFAULT_KINEMATIC_POSE_WEIGHTS = "yolo11n-pose.pt"
DEFAULT_TRACKER = "bytetrack.yaml"
MODEL_EXTENSIONS = (".pt", ".engine", ".onnx", ".torchscript", ".mlpackage", ".tflite")
ARCHITECTURE_SUFFIXES = ("-pose", "-seg", "-obb", "-cls")


def _env_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(value: str | None, default: int) -> int:
    if not value:
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    return max(32, parsed)


def _env_float(value: str | None, default: float) -> float:
    if not value:
        return default
    try:
        parsed = float(value)
    except ValueError:
        return default
    return max(0.0, min(1.0, parsed))


def _env_float_unclamped(value: str | None, default: float) -> float:
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_int_unclamped(value: str | None, default: int) -> int:
    """int env parsing without the imgsz >= 32 clamp in _env_int."""
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def normalize_weights_reference(value: str) -> str:
    ref = value.strip()
    if not ref:
        raise ValueError("weights reference cannot be empty")
    if ref.endswith(MODEL_EXTENSIONS):
        return ref
    return f"{ref}.pt"


def normalize_tracker_reference(value: str | None) -> str:
    tracker = (value or DEFAULT_TRACKER).strip()
    if tracker in {"botsort", "bytetrack"}:
        tracker = f"{tracker}.yaml"
    return tracker or DEFAULT_TRACKER


def base_architecture_name(weights_reference: str) -> str:
    stem = Path(weights_reference).stem
    for suffix in ARCHITECTURE_SUFFIXES:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def derive_pose_weights(detector_weights: str, fallback_model: str = DEFAULT_DETECTOR_MODEL) -> str:
    base_name = base_architecture_name(detector_weights or fallback_model)
    if not base_name:
        base_name = fallback_model
    return normalize_weights_reference(f"{base_name}-pose")


@dataclass(frozen=True)
class DetectorRuntimeConfig:
    detector_weights: str
    pose_weights: str
    tracker_config: str = DEFAULT_TRACKER
    detector_imgsz: int = 480
    pose_imgsz: int = 480
    confidence: float = 0.35
    benchmark_mode: bool = False
    requested_model: str = DEFAULT_DETECTOR_MODEL
    scoring_mode: str = "kinematic"
    kinematic_threshold: float = 0.50
    kinematic_score_every_frames: int = 30
    kinematic_window_seconds: float = 10.0
    kinematic_min_frames: int = 4

    def as_dict(self) -> dict:
        return {
            "requested_model": self.requested_model,
            "detector_weights": self.detector_weights,
            "pose_weights": self.pose_weights,
            "tracker_config": self.tracker_config,
            "detector_imgsz": self.detector_imgsz,
            "pose_imgsz": self.pose_imgsz,
            "confidence": self.confidence,
            "benchmark_mode": self.benchmark_mode,
            "scoring_mode": self.scoring_mode,
            "kinematic_threshold": self.kinematic_threshold,
            "kinematic_score_every_frames": self.kinematic_score_every_frames,
            "kinematic_window_seconds": self.kinematic_window_seconds,
            "kinematic_min_frames": self.kinematic_min_frames,
        }

    def summary_line(self) -> str:
        return (
            f"detector={self.detector_weights} "
            f"pose={self.pose_weights} "
            f"tracker={self.tracker_config} "
            f"det_imgsz={self.detector_imgsz} "
            f"pose_imgsz={self.pose_imgsz} "
            f"conf={self.confidence:.2f} "
            f"benchmark={self.benchmark_mode} "
            f"scoring={self.scoring_mode} "
            f"kin_thr={self.kinematic_threshold:.2f} "
            f"kin_every={self.kinematic_score_every_frames} "
            f"kin_win={self.kinematic_window_seconds:.1f}s "
            f"kin_min={self.kinematic_min_frames}"
        )

    def with_overrides(self, **kwargs) -> "DetectorRuntimeConfig":
        return replace(self, **kwargs)


def load_runtime_config(
    env: Mapping[str, str] | None = None,
    default_model: str = DEFAULT_DETECTOR_MODEL,
) -> DetectorRuntimeConfig:
    source = os.environ if env is None else env
    scoring_mode = (source.get("DETECTOR_SCORING_MODE") or "kinematic").strip().lower()
    if scoring_mode not in {"kinematic", "heuristic"}:
        scoring_mode = "kinematic"

    explicit_model = bool(source.get("DETECTOR_MODEL") or source.get("DETECTOR_WEIGHTS"))
    requested_model = (source.get("DETECTOR_MODEL") or default_model or DEFAULT_DETECTOR_MODEL).strip()
    detector_weights = normalize_weights_reference(source.get("DETECTOR_WEIGHTS") or requested_model)
    explicit_pose = source.get("DETECTOR_POSE_WEIGHTS") or source.get("POSE_MODEL")
    if explicit_pose:
        pose_weights = normalize_weights_reference(explicit_pose)
    elif scoring_mode == "kinematic" and not explicit_model and default_model == DEFAULT_DETECTOR_MODEL:
        pose_weights = normalize_weights_reference(DEFAULT_KINEMATIC_POSE_WEIGHTS)
    else:
        pose_weights = normalize_weights_reference(
            derive_pose_weights(detector_weights, fallback_model=requested_model)
        )

    shared_imgsz = _env_int(source.get("DETECTOR_IMGSZ"), 480)
    detector_imgsz = _env_int(source.get("DETECTOR_DET_IMGSZ"), shared_imgsz)
    pose_imgsz = _env_int(source.get("DETECTOR_POSE_IMGSZ"), shared_imgsz)

    return DetectorRuntimeConfig(
        detector_weights=detector_weights,
        pose_weights=pose_weights,
        tracker_config=normalize_tracker_reference(source.get("DETECTOR_TRACKER")),
        detector_imgsz=detector_imgsz,
        pose_imgsz=pose_imgsz,
        confidence=_env_float(source.get("DETECTOR_CONFIDENCE"), 0.35),
        benchmark_mode=_env_bool(source.get("BENCHMARK_MODE"), False),
        requested_model=requested_model,
        scoring_mode=scoring_mode,
        kinematic_threshold=_env_float(source.get("KINEMATIC_THRESHOLD"), 0.50),
        kinematic_score_every_frames=max(
            1, _env_int_unclamped(source.get("KINEMATIC_SCORE_EVERY_FRAMES"), 30)
        ),
        kinematic_window_seconds=max(
            1.0, _env_float_unclamped(source.get("KINEMATIC_WINDOW_SECONDS"), 10.0)
        ),
        kinematic_min_frames=max(
            1, _env_int_unclamped(source.get("KINEMATIC_MIN_FRAMES"), 4)
        ),
    )
