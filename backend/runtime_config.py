from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping

DEFAULT_DETECTOR_MODEL = "yolo11s"
DEFAULT_TRACKER = "bytetrack.yaml"
DEFAULT_SIGNED_URL_TTL_SECONDS = 900  # 15 minutes
MAX_SIGNED_URL_TTL_SECONDS = 3600     # 1 hour hard cap
MIN_SIGNED_URL_TTL_SECONDS = 60
DEFAULT_ALERTS_RETENTION_DAYS = 7
DEFAULT_RECORDINGS_RETENTION_DAYS = 7
DEFAULT_UPLOADS_RETENTION_DAYS = 1
DEFAULT_MAX_LOCAL_STORAGE_MB = 2048
DEFAULT_RETENTION_SWEEP_INTERVAL_SECONDS = 300
DEFAULT_SUPABASE_ALERT_BUCKET = "alert-videos"
DEFAULT_DASHBOARD_BASE_URL = "http://localhost:8000"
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
            f"kin_every={self.kinematic_score_every_frames}"
        )

    def with_overrides(self, **kwargs) -> "DetectorRuntimeConfig":
        return replace(self, **kwargs)


def load_runtime_config(
    env: Mapping[str, str] | None = None,
    default_model: str = DEFAULT_DETECTOR_MODEL,
) -> DetectorRuntimeConfig:
    source = os.environ if env is None else env
    requested_model = (source.get("DETECTOR_MODEL") or default_model or DEFAULT_DETECTOR_MODEL).strip()
    detector_weights = normalize_weights_reference(source.get("DETECTOR_WEIGHTS") or requested_model)
    pose_weights = normalize_weights_reference(
        source.get("DETECTOR_POSE_WEIGHTS")
        or source.get("POSE_MODEL")
        or derive_pose_weights(detector_weights, fallback_model=requested_model)
    )

    shared_imgsz = _env_int(source.get("DETECTOR_IMGSZ"), 480)
    detector_imgsz = _env_int(source.get("DETECTOR_DET_IMGSZ"), shared_imgsz)
    pose_imgsz = _env_int(source.get("DETECTOR_POSE_IMGSZ"), shared_imgsz)

    scoring_mode = (source.get("DETECTOR_SCORING_MODE") or "kinematic").strip().lower()
    if scoring_mode not in {"kinematic", "heuristic"}:
        scoring_mode = "kinematic"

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
    )


def _env_positive_float(value: str | None, default: float) -> float:
    if not value:
        return default
    try:
        parsed = float(value)
    except ValueError:
        return default
    return parsed if parsed > 0 else default


def _parse_ttl_seconds(
    source: Mapping[str, str],
    seconds_key: str,
    days_key: str,
    default_days: int,
) -> int:
    raw_seconds = source.get(seconds_key)
    if raw_seconds:
        try:
            parsed = int(float(raw_seconds))
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    days = _env_positive_float(source.get(days_key), float(default_days))
    return max(1, int(days * 86400))


def clamp_signed_url_ttl(ttl_seconds: int | None) -> int:
    """Clamp signed URL TTL to [60s, 3600s] (default 900s = 15 minutes)."""
    if ttl_seconds is None:
        return DEFAULT_SIGNED_URL_TTL_SECONDS
    return max(MIN_SIGNED_URL_TTL_SECONDS, min(MAX_SIGNED_URL_TTL_SECONDS, int(ttl_seconds)))


@dataclass(frozen=True)
class RetentionConfig:
    alerts_ttl_seconds: int = DEFAULT_ALERTS_RETENTION_DAYS * 86400
    recordings_ttl_seconds: int = DEFAULT_RECORDINGS_RETENTION_DAYS * 86400
    uploads_ttl_seconds: int = DEFAULT_UPLOADS_RETENTION_DAYS * 86400
    max_local_storage_bytes: int = DEFAULT_MAX_LOCAL_STORAGE_MB * 1024 * 1024
    sweep_interval_seconds: int = DEFAULT_RETENTION_SWEEP_INTERVAL_SECONDS
    signed_url_ttl_seconds: int = DEFAULT_SIGNED_URL_TTL_SECONDS
    supabase_alert_bucket: str = DEFAULT_SUPABASE_ALERT_BUCKET
    dashboard_base_url: str = DEFAULT_DASHBOARD_BASE_URL

    def as_dict(self) -> dict:
        return {
            "alerts_ttl_seconds": self.alerts_ttl_seconds,
            "recordings_ttl_seconds": self.recordings_ttl_seconds,
            "uploads_ttl_seconds": self.uploads_ttl_seconds,
            "max_local_storage_bytes": self.max_local_storage_bytes,
            "sweep_interval_seconds": self.sweep_interval_seconds,
            "signed_url_ttl_seconds": self.signed_url_ttl_seconds,
            "supabase_alert_bucket": self.supabase_alert_bucket,
            "dashboard_base_url": self.dashboard_base_url,
        }


def load_retention_config(env: Mapping[str, str] | None = None) -> RetentionConfig:
    source = os.environ if env is None else env

    alerts_ttl = _parse_ttl_seconds(
        source,
        "ALERTS_RETENTION_SECONDS",
        "ALERTS_RETENTION_DAYS",
        DEFAULT_ALERTS_RETENTION_DAYS,
    )
    recordings_ttl = _parse_ttl_seconds(
        source,
        "RECORDINGS_RETENTION_SECONDS",
        "RECORDINGS_RETENTION_DAYS",
        DEFAULT_RECORDINGS_RETENTION_DAYS,
    )
    uploads_ttl = _parse_ttl_seconds(
        source,
        "UPLOADS_RETENTION_SECONDS",
        "UPLOADS_RETENTION_DAYS",
        DEFAULT_UPLOADS_RETENTION_DAYS,
    )

    raw_bytes = source.get("MAX_LOCAL_STORAGE_BYTES")
    max_bytes = None
    if raw_bytes:
        try:
            parsed_bytes = int(raw_bytes)
            if parsed_bytes > 0:
                max_bytes = parsed_bytes
        except ValueError:
            pass
    if max_bytes is None:
        max_mb = _env_positive_float(
            source.get("MAX_LOCAL_STORAGE_MB"),
            float(DEFAULT_MAX_LOCAL_STORAGE_MB),
        )
        max_bytes = max(1, int(max_mb * 1024 * 1024))

    sweep_interval = max(
        1,
        _env_int_unclamped(
            source.get("RETENTION_SWEEP_INTERVAL_SECONDS"),
            DEFAULT_RETENTION_SWEEP_INTERVAL_SECONDS,
        ),
    )

    signed_url_ttl = clamp_signed_url_ttl(
        _env_int_unclamped(
            source.get("SIGNED_URL_TTL_SECONDS"),
            DEFAULT_SIGNED_URL_TTL_SECONDS,
        )
    )

    bucket = (source.get("SUPABASE_ALERT_BUCKET") or DEFAULT_SUPABASE_ALERT_BUCKET).strip() or DEFAULT_SUPABASE_ALERT_BUCKET
    dashboard_base_url = (
        (source.get("DASHBOARD_BASE_URL") or DEFAULT_DASHBOARD_BASE_URL).strip().rstrip("/")
        or DEFAULT_DASHBOARD_BASE_URL
    )

    return RetentionConfig(
        alerts_ttl_seconds=alerts_ttl,
        recordings_ttl_seconds=recordings_ttl,
        uploads_ttl_seconds=uploads_ttl,
        max_local_storage_bytes=max_bytes,
        sweep_interval_seconds=sweep_interval,
        signed_url_ttl_seconds=signed_url_ttl,
        supabase_alert_bucket=bucket,
        dashboard_base_url=dashboard_base_url,
    )

