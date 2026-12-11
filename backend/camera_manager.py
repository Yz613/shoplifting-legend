"""
In-process Multi-Camera RTSP Manager.

Manages multiple concurrent camera pipelines keyed by stable `camera_id`,
decouples low-latency RTSP frame reading (latest-frame buffer + reconnect
backoff) from model inference, shares loaded YOLO/kinematic weights across
pipelines, persists camera profiles and per-camera custom zones across
restarts, and masks RTSP credentials in API responses, UI labels, and logs.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np

try:
    from .alert_manager import AlertManager
    from .detector import Detector, SHARED_MODEL_POOL, SharedModelPool
    from .runtime_config import load_runtime_config
except ImportError:
    from alert_manager import AlertManager
    from detector import Detector, SHARED_MODEL_POOL, SharedModelPool
    from runtime_config import load_runtime_config


VALID_SOURCE_TYPES = {"rtsp", "demo", "upload", "webcam", "browser_cam"}
DEFAULT_MAX_ACTIVE_CAMERAS = 8
_URL_CRED_RE = re.compile(r"(rtsp[s]?|http[s]?)://([^/\s@]+)@", re.IGNORECASE)


class CameraError(Exception):
    """Base error for CameraManager operations."""


class CameraNotFoundError(CameraError):
    """Raised when a requested camera_id does not exist."""


class CameraLimitError(CameraError):
    """Raised when starting a camera would exceed max_active_cameras."""


class CameraValidationError(CameraError):
    """Raised on invalid camera profile inputs."""


def mask_rtsp_url(url: Optional[str]) -> str:
    """Mask username and password in RTSP/HTTP URLs for safe API/UI/log display."""
    if not url:
        return ""
    raw = str(url).strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
        if not parts.scheme:
            return raw
        if parts.username is not None or parts.password is not None:
            host = parts.hostname or ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            port = f":{parts.port}" if parts.port is not None else ""
            netloc = f"***:***@{host}{port}"
            return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
        return raw
    except Exception:
        return _URL_CRED_RE.sub(r"\1://***:***@", raw)


def sanitize_text_urls(text: str) -> str:
    """Mask any embedded credentials in arbitrary error or log strings."""
    if not text:
        return ""
    return _URL_CRED_RE.sub(r"\1://***:***@", str(text))


def _is_masked_url(url: str) -> bool:
    return "***:***" in (url or "") or "•••" in (url or "")


def _validate_rtsp_url(url: str) -> str:
    cleaned = (url or "").strip()
    if not cleaned:
        raise CameraValidationError("RTSP URL is required.")
    parts = urlsplit(cleaned)
    if parts.scheme.lower() not in {"rtsp", "rtsps", "http", "https"}:
        raise CameraValidationError(
            "Stream URL must start with rtsp://, rtsps://, http://, or https://."
        )
    if not parts.hostname:
        raise CameraValidationError("Stream URL must include a valid host.")
    return cleaned


def _validate_custom_zone(zone: Any) -> Optional[list[dict[str, float]]]:
    if zone is None:
        return None
    if not isinstance(zone, list) or len(zone) < 3:
        raise CameraValidationError("Custom zone must be a polygon with at least 3 points.")
    normalized: list[dict[str, float]] = []
    for pt in zone:
        if not isinstance(pt, dict) or "x" not in pt or "y" not in pt:
            raise CameraValidationError("Each zone point must contain numeric 'x' and 'y'.")
        try:
            x = max(0.0, min(1.0, float(pt["x"])))
            y = max(0.0, min(1.0, float(pt["y"])))
        except (TypeError, ValueError) as exc:
            raise CameraValidationError("Zone coordinates must be numbers.") from exc
        normalized.append({"x": round(x, 6), "y": round(y, 6)})
    return normalized


def _open_rtsp_capture(url: str):
    """Open an OpenCV VideoCapture configured for low-latency RTSP streaming."""
    if "OPENCV_FFMPEG_CAPTURE_OPTIONS" not in os.environ:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000"
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(url)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


def test_rtsp_connection(
    url: str,
    timeout_s: float = 5.0,
    capture_factory: Optional[Callable[[str], Any]] = None,
) -> dict:
    """Probe an RTSP stream in a bounded worker thread and return masked diagnostics."""
    cleaned = _validate_rtsp_url(url)
    masked = mask_rtsp_url(cleaned)
    factory = capture_factory or _open_rtsp_capture
    result: dict[str, Any] = {
        "ok": False,
        "masked_url": masked,
        "latency_ms": None,
        "width": None,
        "height": None,
        "error": None,
    }
    done = threading.Event()

    def _probe():
        t0 = time.monotonic()
        cap = None
        try:
            cap = factory(cleaned)
            if not cap or not cap.isOpened():
                result["error"] = f"Unable to open stream at {masked}"
                return
            ok, frame = cap.read()
            latency_ms = int(round((time.monotonic() - t0) * 1000))
            if not ok or frame is None:
                result["error"] = f"Connected to {masked} but received no video frames"
                return
            h, w = frame.shape[:2]
            result["ok"] = True
            result["latency_ms"] = latency_ms
            result["width"] = int(w)
            result["height"] = int(h)
        except Exception as exc:
            result["error"] = sanitize_text_urls(str(exc))
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            done.set()

    thread = threading.Thread(target=_probe, daemon=True)
    thread.start()
    if not done.wait(timeout=max(0.5, float(timeout_s))):
        result["ok"] = False
        result["error"] = f"Connection timed out after {timeout_s:.1f}s ({masked})"
    return result


class RTSPFrameReader:
    """Dedicated low-latency capture thread that retains only the newest frame and reconnects on drops."""

    def __init__(
        self,
        url: str,
        camera_id: str,
        *,
        capture_factory: Optional[Callable[[str], Any]] = None,
        initial_backoff: float = 1.0,
        max_backoff: float = 15.0,
        on_status_change: Optional[Callable[[str, Optional[str]], None]] = None,
    ):
        self.url = url
        self.masked_url = mask_rtsp_url(url)
        self.camera_id = camera_id
        self._capture_factory = capture_factory or _open_rtsp_capture
        self._initial_backoff = max(0.05, float(initial_backoff))
        self._max_backoff = max(self._initial_backoff, float(max_backoff))
        self._on_status_change = on_status_change

        self._cond = threading.Condition()
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_seq: int = 0
        self._dropped_frames: int = 0
        self._last_read_seq: int = 0
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._status: str = "connecting"
        self._last_error: Optional[str] = None
        self.reconnect_attempts: int = 0

    @property
    def status(self) -> str:
        return self._status

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    def _set_status(self, new_status: str, error: Optional[str] = None):
        masked_err = sanitize_text_urls(error) if error else None
        changed = (new_status != self._status) or (masked_err != self._last_error)
        self._status = new_status
        self._last_error = masked_err
        if changed and self._on_status_change:
            try:
                self._on_status_change(new_status, masked_err)
            except Exception:
                pass

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._set_status("connecting", None)
        self._thread = threading.Thread(
            target=self._run,
            name=f"rtsp-reader-{self.camera_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 3.0):
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._set_status("stopped", None)

    def get_latest_frame(self, last_seq: int, timeout: float = 0.5) -> tuple[int, Optional[np.ndarray]]:
        """Wait for a frame newer than `last_seq`, returning `(new_seq, frame)` or `(last_seq, None)`."""
        with self._cond:
            if self._frame_seq <= last_seq and not self._stop_event.is_set():
                self._cond.wait(timeout=timeout)
            if self._stop_event.is_set() or self._frame_seq <= last_seq or self._latest_frame is None:
                return last_seq, None
            self._last_read_seq = self._frame_seq
            return self._frame_seq, self._latest_frame.copy()

    def _run(self):
        backoff = self._initial_backoff
        while not self._stop_event.is_set():
            cap = None
            try:
                cap = self._capture_factory(self.url)
                if not cap or not cap.isOpened():
                    raise RuntimeError(f"Failed to open RTSP stream {self.masked_url}")

                backoff = self._initial_backoff
                self._set_status("online", None)

                while not self._stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        raise RuntimeError(f"Stream interrupted on {self.masked_url}")

                    with self._cond:
                        if self._frame_seq > self._last_read_seq:
                            self._dropped_frames += 1
                        self._latest_frame = frame
                        self._frame_seq += 1
                        self._cond.notify_all()
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                self.reconnect_attempts += 1
                err_msg = sanitize_text_urls(str(exc))
                self._set_status("reconnecting", err_msg)
                print(
                    f"[RTSPReader:{self.camera_id}] {err_msg} — "
                    f"reconnecting in {backoff:.1f}s (attempt {self.reconnect_attempts})"
                )
                self._stop_event.wait(timeout=backoff)
                backoff = min(self._max_backoff, backoff * 2.0)
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass


@dataclass
class CameraProfile:
    camera_id: str
    name: str
    source_type: str = "rtsp"  # rtsp | demo | upload | webcam | browser_cam
    source_url: str = ""  # raw URL or local file path; NEVER exposed directly in API responses
    enabled: bool = True
    custom_zone: Optional[list[dict[str, float]]] = None
    ephemeral: bool = False
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"))

    def to_storage_dict(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "name": self.name,
            "source_type": self.source_type,
            "source_url": self.source_url,
            "enabled": self.enabled,
            "custom_zone": self.custom_zone,
            "created_at": self.created_at,
        }

    @classmethod
    def from_storage_dict(cls, data: dict) -> "CameraProfile":
        source_type = str(data.get("source_type", "rtsp")).lower()
        if source_type not in VALID_SOURCE_TYPES:
            source_type = "rtsp"
        return cls(
            camera_id=str(data["camera_id"]),
            name=str(data.get("name") or data["camera_id"]),
            source_type=source_type,
            source_url=str(data.get("source_url") or ""),
            enabled=bool(data.get("enabled", True)),
            custom_zone=data.get("custom_zone"),
            ephemeral=False,
            created_at=str(data.get("created_at") or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")),
        )


@dataclass
class CameraSlot:
    profile: CameraProfile
    status: str = "stopped"  # stopped | connecting | online | reconnecting | error
    last_error: Optional[str] = None
    detector: Optional[Detector] = None
    reader: Optional[RTSPFrameReader] = None
    worker_thread: Optional[threading.Thread] = None
    stop_event: threading.Event = field(default_factory=threading.Event)
    last_alert_ts: float = 0.0
    last_alert_desc: Optional[str] = None
    reconnect_attempts: int = 0

    def is_active(self) -> bool:
        return self.status in {"connecting", "online", "reconnecting"}

    def to_public_dict(self) -> dict:
        d = self.detector
        masked_url = (
            mask_rtsp_url(self.profile.source_url)
            if self.profile.source_type == "rtsp"
            else (Path(self.profile.source_url).name if self.profile.source_type == "upload" and self.profile.source_url else self.profile.source_type.upper())
        )
        return {
            "camera_id": self.profile.camera_id,
            "name": self.profile.name,
            "source_type": self.profile.source_type,
            "masked_url": masked_url,
            "enabled": self.profile.enabled,
            "ephemeral": self.profile.ephemeral,
            "custom_zone": self.profile.custom_zone,
            "has_zone": bool(self.profile.custom_zone and len(self.profile.custom_zone) >= 3),
            "status": self.status,
            "running": self.is_active(),
            "fps": d.fps_display if d else 0.0,
            "active_persons": d.active_persons if d else 0,
            "frame_count": d.frame_count if d else 0,
            "last_error": sanitize_text_urls(self.last_error) if self.last_error else None,
            "last_alert_ts": self.last_alert_ts,
            "last_alert_desc": self.last_alert_desc,
            "reconnect_attempts": self.reader.reconnect_attempts if self.reader else self.reconnect_attempts,
            "created_at": self.profile.created_at,
        }


class CameraManager:
    """In-process registry managing multiple concurrent camera pipelines by stable camera_id."""

    def __init__(
        self,
        alert_manager: AlertManager,
        *,
        config_path: Optional[Path] = None,
        recordings_dir: Optional[Path] = None,
        max_active_cameras: Optional[int] = None,
        model_pool: Optional[SharedModelPool] = None,
        capture_factory: Optional[Callable[[str], Any]] = None,
        detector_factory: Optional[Callable[..., Detector]] = None,
        rtsp_initial_backoff: float = 1.0,
        rtsp_max_backoff: float = 15.0,
    ):
        self.alert_manager = alert_manager
        default_cfg = os.environ.get("CAMERAS_CONFIG_PATH")
        self.config_path = Path(config_path) if config_path else (
            Path(default_cfg) if default_cfg else Path(__file__).parent / "cameras.json"
        )
        self.recordings_dir = Path(recordings_dir) if recordings_dir else (Path(__file__).parent / "recordings")
        self.recordings_dir.mkdir(parents=True, exist_ok=True)

        env_limit = os.environ.get("MAX_ACTIVE_CAMERAS")
        if max_active_cameras is not None:
            self.max_active_cameras = max(1, int(max_active_cameras))
        elif env_limit and env_limit.isdigit():
            self.max_active_cameras = max(1, int(env_limit))
        else:
            self.max_active_cameras = DEFAULT_MAX_ACTIVE_CAMERAS

        self.model_pool = model_pool or SHARED_MODEL_POOL
        self._capture_factory = capture_factory
        self._detector_factory = detector_factory
        self._rtsp_initial_backoff = rtsp_initial_backoff
        self._rtsp_max_backoff = rtsp_max_backoff

        self._lock = threading.RLock()
        self._slots: dict[str, CameraSlot] = {}

        # Listen to alerts so tiles can highlight the alerting camera
        self.alert_manager.register_callback(self._on_alert)

        self._load_persisted_profiles()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _load_persisted_profiles(self):
        if not self.config_path.exists():
            return
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
            items = raw.get("cameras", []) if isinstance(raw, dict) else []
            with self._lock:
                for item in items:
                    if not isinstance(item, dict) or not item.get("camera_id"):
                        continue
                    profile = CameraProfile.from_storage_dict(item)
                    self._slots[profile.camera_id] = CameraSlot(profile=profile)
            print(f"[CameraManager] Loaded {len(self._slots)} persisted camera profile(s).")
        except Exception as exc:
            print(f"[CameraManager] Failed to load {self.config_path}: {exc}")

    def _save_persisted_profiles(self):
        with self._lock:
            persisted = [
                slot.profile.to_storage_dict()
                for slot in self._slots.values()
                if not slot.profile.ephemeral
            ]
        payload = {"version": 1, "cameras": persisted}
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.config_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        os.replace(tmp_path, self.config_path)

    def _next_camera_id(self, prefix: str = "CAM") -> str:
        existing = set(self._slots.keys())
        idx = 1
        while True:
            cid = f"{prefix}-{idx:02d}"
            if cid not in existing:
                return cid
            idx += 1

    def _sanitize_camera_id(self, raw_id: str) -> str:
        cleaned = re.sub(r"[^A-Za-z0-9_-]", "-", raw_id.strip()).strip("-").upper()
        if not cleaned:
            raise CameraValidationError("Invalid camera_id.")
        return cleaned[:32]

    def _on_alert(self, alert_dict: dict):
        if not isinstance(alert_dict, dict):
            return
        cid = alert_dict.get("camera_id")
        if not cid:
            return
        with self._lock:
            slot = self._slots.get(cid)
            if slot is not None:
                slot.last_alert_ts = float(alert_dict.get("timestamp") or time.time())
                slot.last_alert_desc = str(alert_dict.get("description") or "Alert detected")

    # ── Detector factory ──────────────────────────────────────────────────────

    def _build_detector(
        self,
        *,
        camera_id: str,
        use_demo: bool,
        recording_path: Optional[str],
        custom_zone: Optional[list],
    ) -> Detector:
        runtime = load_runtime_config()
        if self._detector_factory is not None:
            return self._detector_factory(
                alert_manager=self.alert_manager,
                camera_id=camera_id,
                use_demo_mode=use_demo,
                recording_path=recording_path,
                custom_zone=custom_zone,
                runtime=runtime,
                model_pool=self.model_pool,
            )

        shared_models = None
        if not use_demo:
            shared_models = self.model_pool.get_or_create(
                detector_weights=runtime.detector_weights,
                pose_weights=runtime.pose_weights,
                scoring_mode=runtime.scoring_mode,
            )

        return Detector(
            alert_manager=self.alert_manager,
            camera_id=camera_id,
            model_size=runtime.requested_model,
            confidence=runtime.confidence,
            use_demo_mode=use_demo,
            recording_path=recording_path,
            custom_zone=custom_zone,
            detector_weights=runtime.detector_weights,
            pose_weights=runtime.pose_weights,
            tracker_config=runtime.tracker_config,
            detector_imgsz=runtime.detector_imgsz,
            pose_imgsz=runtime.pose_imgsz,
            benchmark_mode=runtime.benchmark_mode,
            scoring_mode=runtime.scoring_mode,
            kinematic_threshold=runtime.kinematic_threshold,
            kinematic_score_every_frames=runtime.kinematic_score_every_frames,
            shared_models=shared_models,
        )

    # ── CRUD ──────────────────────────────────────────────────────────────────

    def list_cameras(self) -> list[dict]:
        with self._lock:
            return [slot.to_public_dict() for slot in self._slots.values()]

    def get_camera(self, camera_id: str) -> dict:
        with self._lock:
            slot = self._slots.get(camera_id)
            if slot is None:
                raise CameraNotFoundError(f"Camera '{camera_id}' not found.")
            return slot.to_public_dict()

    def create_camera(
        self,
        *,
        name: str,
        source_type: str = "rtsp",
        url: str = "",
        camera_id: Optional[str] = None,
        enabled: bool = True,
        custom_zone: Optional[list] = None,
        auto_start: bool = True,
        ephemeral: bool = False,
    ) -> dict:
        src_type = (source_type or "rtsp").strip().lower()
        if src_type not in VALID_SOURCE_TYPES:
            raise CameraValidationError(f"Unsupported source_type '{src_type}'.")

        clean_name = (name or "").strip()
        if not clean_name:
            raise CameraValidationError("Camera name is required.")

        clean_url = _validate_rtsp_url(url) if src_type == "rtsp" else str(url or "").strip()
        valid_zone = _validate_custom_zone(custom_zone)

        with self._lock:
            if camera_id:
                cid = self._sanitize_camera_id(camera_id)
                if cid in self._slots:
                    raise CameraValidationError(f"Camera '{cid}' already exists.")
            else:
                cid = self._next_camera_id("CAM")

            profile = CameraProfile(
                camera_id=cid,
                name=clean_name,
                source_type=src_type,
                source_url=clean_url,
                enabled=bool(enabled),
                custom_zone=valid_zone,
                ephemeral=ephemeral,
            )
            slot = CameraSlot(profile=profile)
            self._slots[cid] = slot
            if not ephemeral:
                self._save_persisted_profiles()

        print(
            f"[CameraManager] Created camera {cid} ({clean_name}) "
            f"type={src_type} url={mask_rtsp_url(clean_url)}"
        )

        if auto_start and enabled:
            return self.start_camera(cid)
        return self.get_camera(cid)

    def update_camera(
        self,
        camera_id: str,
        *,
        name: Optional[str] = None,
        url: Optional[str] = None,
        enabled: Optional[bool] = None,
        custom_zone: Any = ...,
    ) -> dict:
        restart_needed = False
        with self._lock:
            slot = self._slots.get(camera_id)
            if slot is None:
                raise CameraNotFoundError(f"Camera '{camera_id}' not found.")

            if name is not None:
                clean_name = name.strip()
                if not clean_name:
                    raise CameraValidationError("Camera name cannot be empty.")
                slot.profile.name = clean_name

            if url is not None and slot.profile.source_type == "rtsp":
                if not _is_masked_url(url):
                    clean_url = _validate_rtsp_url(url)
                    if clean_url != slot.profile.source_url:
                        slot.profile.source_url = clean_url
                        restart_needed = slot.is_active()

            if custom_zone is not ...:
                valid_zone = _validate_custom_zone(custom_zone)
                slot.profile.custom_zone = valid_zone
                if slot.detector is not None:
                    slot.detector.set_custom_zone(valid_zone)

            if enabled is not None:
                slot.profile.enabled = bool(enabled)

            if not slot.profile.ephemeral:
                self._save_persisted_profiles()

            should_stop = (enabled is False) and slot.is_active()
            should_start = (enabled is True) and not slot.is_active()

        if should_stop:
            self.stop_camera(camera_id)
        elif restart_needed:
            self.stop_camera(camera_id)
            self.start_camera(camera_id)
        elif should_start:
            self.start_camera(camera_id)

        return self.get_camera(camera_id)

    def delete_camera(self, camera_id: str) -> bool:
        self.stop_camera(camera_id)
        with self._lock:
            slot = self._slots.pop(camera_id, None)
            if slot is None:
                raise CameraNotFoundError(f"Camera '{camera_id}' not found.")
            if not slot.profile.ephemeral:
                self._save_persisted_profiles()
        print(f"[CameraManager] Deleted camera {camera_id}")
        return True

    # ── Zones ─────────────────────────────────────────────────────────────────

    def set_camera_zone(self, camera_id: str, zone: Any) -> dict:
        valid_zone = _validate_custom_zone(zone)
        with self._lock:
            slot = self._slots.get(camera_id)
            if slot is None:
                raise CameraNotFoundError(f"Camera '{camera_id}' not found.")
            slot.profile.custom_zone = valid_zone
            if slot.detector is not None:
                slot.detector.set_custom_zone(valid_zone)
            if not slot.profile.ephemeral:
                self._save_persisted_profiles()
            return slot.to_public_dict()

    def clear_camera_zone(self, camera_id: str) -> dict:
        with self._lock:
            slot = self._slots.get(camera_id)
            if slot is None:
                raise CameraNotFoundError(f"Camera '{camera_id}' not found.")
            slot.profile.custom_zone = None
            if slot.detector is not None:
                slot.detector.set_custom_zone(None)
            if not slot.profile.ephemeral:
                self._save_persisted_profiles()
            return slot.to_public_dict()

    # ── Connection testing ────────────────────────────────────────────────────

    def test_url(self, url: str, timeout_s: float = 5.0) -> dict:
        return test_rtsp_connection(
            url,
            timeout_s=timeout_s,
            capture_factory=self._capture_factory,
        )

    def test_camera(self, camera_id: str, timeout_s: float = 5.0) -> dict:
        with self._lock:
            slot = self._slots.get(camera_id)
            if slot is None:
                raise CameraNotFoundError(f"Camera '{camera_id}' not found.")
            source_type = slot.profile.source_type
            source_url = slot.profile.source_url

        if source_type == "rtsp":
            return self.test_url(source_url, timeout_s=timeout_s)
        return {
            "ok": True,
            "masked_url": source_type.upper(),
            "latency_ms": 1,
            "width": None,
            "height": None,
            "error": None,
        }

    # ── Lifecycle (Start / Stop / Startup / Shutdown) ─────────────────────────

    def _active_count_locked(self) -> int:
        return sum(1 for s in self._slots.values() if s.is_active())

    def start_camera(self, camera_id: str) -> dict:
        with self._lock:
            slot = self._slots.get(camera_id)
            if slot is None:
                raise CameraNotFoundError(f"Camera '{camera_id}' not found.")
            if slot.is_active():
                return slot.to_public_dict()
            if self._active_count_locked() >= self.max_active_cameras:
                raise CameraLimitError(
                    f"Maximum concurrent active cameras reached ({self.max_active_cameras}). "
                    "Stop another camera before starting a new one."
                )

            slot.stop_event.clear()
            slot.last_error = None
            slot.status = "connecting"
            slot.profile.enabled = True
            if not slot.profile.ephemeral:
                self._save_persisted_profiles()

            src_type = slot.profile.source_type
            src_url = slot.profile.source_url
            zone = slot.profile.custom_zone

        use_demo = (src_type == "demo")
        rec_path = None
        if src_type == "upload" and src_url:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            base = Path(src_url).stem or "upload"
            rec_path = str(self.recordings_dir / f"{base}_{ts}.mp4")
        elif src_type == "webcam":
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            rec_path = str(self.recordings_dir / f"webcam_{ts}.mp4")

        try:
            detector = self._build_detector(
                camera_id=camera_id,
                use_demo=use_demo,
                recording_path=rec_path,
                custom_zone=zone,
            )
        except Exception as exc:
            with self._lock:
                slot.status = "error"
                slot.last_error = sanitize_text_urls(str(exc))
            raise

        with self._lock:
            slot.detector = detector

        if src_type == "rtsp":
            def _on_reader_status(new_status: str, err: Optional[str]):
                with self._lock:
                    if not slot.stop_event.is_set():
                        slot.status = new_status
                        slot.last_error = err

            reader = RTSPFrameReader(
                url=src_url,
                camera_id=camera_id,
                capture_factory=self._capture_factory,
                initial_backoff=self._rtsp_initial_backoff,
                max_backoff=self._rtsp_max_backoff,
                on_status_change=_on_reader_status,
            )
            with self._lock:
                slot.reader = reader
            reader.start()

            worker = threading.Thread(
                target=self._run_rtsp_inference_loop,
                args=(slot, reader, detector),
                name=f"infer-{camera_id}",
                daemon=True,
            )
            with self._lock:
                slot.worker_thread = worker
            worker.start()

        elif src_type in {"demo", "upload", "webcam"}:
            source = 0 if src_type == "webcam" else (src_url if src_type == "upload" else None)
            worker = threading.Thread(
                target=self._run_source_loop,
                args=(slot, detector, source),
                name=f"infer-{camera_id}",
                daemon=True,
            )
            with self._lock:
                slot.status = "online"
                slot.worker_thread = worker
            worker.start()

        elif src_type == "browser_cam":
            detector._running = True
            with self._lock:
                slot.status = "online"

        print(
            f"[CameraManager] Started {camera_id} ({slot.profile.name}) "
            f"type={src_type} url={mask_rtsp_url(src_url) if src_type == 'rtsp' else src_type}"
        )
        return self.get_camera(camera_id)

    def _run_rtsp_inference_loop(self, slot: CameraSlot, reader: RTSPFrameReader, detector: Detector):
        detector._running = True
        last_seq = 0
        try:
            while not slot.stop_event.is_set() and detector._running:
                seq, frame = reader.get_latest_frame(last_seq, timeout=0.5)
                if frame is None:
                    continue
                last_seq = seq
                detector.process_single_frame(frame)
        except Exception as exc:
            err = sanitize_text_urls(str(exc))
            print(f"[CameraManager:{slot.profile.camera_id}] inference error: {err}")
            with self._lock:
                slot.status = "error"
                slot.last_error = err
        finally:
            detector.flush_pending_clips()
            detector._running = False
            reader.stop(timeout=2.0)
            with self._lock:
                if slot.status != "error":
                    slot.status = "stopped"

    def _run_source_loop(self, slot: CameraSlot, detector: Detector, source):
        try:
            for _ in detector.process_source(source):
                if slot.stop_event.is_set() or not detector._running:
                    break
        except Exception as exc:
            err = sanitize_text_urls(str(exc))
            print(f"[CameraManager:{slot.profile.camera_id}] source error: {err}")
            with self._lock:
                slot.status = "error"
                slot.last_error = err
        finally:
            detector.flush_pending_clips()
            detector._running = False
            with self._lock:
                if slot.status != "error":
                    slot.status = "stopped"

    def stop_camera(self, camera_id: str) -> dict:
        with self._lock:
            slot = self._slots.get(camera_id)
            if slot is None:
                raise CameraNotFoundError(f"Camera '{camera_id}' not found.")
            slot.stop_event.set()
            detector = slot.detector
            reader = slot.reader
            worker = slot.worker_thread

        if detector is not None:
            detector.stop()
        if reader is not None:
            reader.stop(timeout=2.5)
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=3.0)

        with self._lock:
            slot.status = "stopped"
            slot.reader = None
            slot.worker_thread = None
            slot.profile.enabled = False
            if not slot.profile.ephemeral:
                self._save_persisted_profiles()

        return self.get_camera(camera_id)

    def start_enabled_cameras(self):
        """Auto-start persisted cameras that are marked enabled on server startup."""
        with self._lock:
            cids = [
                cid for cid, slot in self._slots.items()
                if slot.profile.enabled and not slot.is_active()
            ]
        for cid in cids:
            try:
                self.start_camera(cid)
            except CameraLimitError:
                print(f"[CameraManager] Skipping auto-start of {cid}: active limit reached.")
                break
            except Exception as exc:
                print(f"[CameraManager] Failed to auto-start {cid}: {sanitize_text_urls(str(exc))}")

    def stop_all(self):
        with self._lock:
            cids = list(self._slots.keys())
        for cid in cids:
            try:
                with self._lock:
                    slot = self._slots.get(cid)
                    if not slot or not slot.is_active():
                        continue
                    slot.stop_event.set()
                    det = slot.detector
                    reader = slot.reader
                    worker = slot.worker_thread
                if det:
                    det.stop()
                if reader:
                    reader.stop(timeout=2.0)
                if worker and worker.is_alive():
                    worker.join(timeout=2.5)
                with self._lock:
                    slot.status = "stopped"
            except Exception:
                pass

    # ── Managed non-RTSP slots (Demo / Upload / Webcam / Browser Cam) ─────────

    def start_demo_camera(self) -> dict:
        cid = "CAM-DEMO"
        with self._lock:
            exists = cid in self._slots
        if exists:
            return self.start_camera(cid)
        return self.create_camera(
            camera_id=cid,
            name="Demo Feed",
            source_type="demo",
            enabled=True,
            auto_start=True,
            ephemeral=True,
        )

    def start_webcam_camera(self) -> dict:
        cid = "CAM-WEBCAM"
        with self._lock:
            exists = cid in self._slots
        if exists:
            return self.start_camera(cid)
        return self.create_camera(
            camera_id=cid,
            name="Local Webcam",
            source_type="webcam",
            enabled=True,
            auto_start=True,
            ephemeral=True,
        )

    def start_upload_camera(self, file_path: str, filename: str) -> dict:
        with self._lock:
            cid = self._next_camera_id("UPLOAD")
        return self.create_camera(
            camera_id=cid,
            name=f"Upload · {filename}",
            source_type="upload",
            url=file_path,
            enabled=True,
            auto_start=True,
            ephemeral=True,
        )

    def attach_browser_camera(self, camera_id: str = "BROWSER-CAM", name: str = "Browser Webcam") -> CameraSlot:
        """Register/start a managed slot for /ws/stream without stopping active RTSP cameras."""
        with self._lock:
            slot = self._slots.get(camera_id)
        if slot is None:
            self.create_camera(
                camera_id=camera_id,
                name=name,
                source_type="browser_cam",
                enabled=True,
                auto_start=True,
                ephemeral=True,
            )
        else:
            if not slot.is_active():
                self.start_camera(camera_id)
        with self._lock:
            return self._slots[camera_id]

    def detach_browser_camera(self, camera_id: str = "BROWSER-CAM"):
        with self._lock:
            slot = self._slots.get(camera_id)
            if slot is None:
                return
            det = slot.detector
            slot.status = "stopped"
        if det is not None:
            det.flush_pending_clips()
            det._running = False

    # ── Streaming & Stats ─────────────────────────────────────────────────────

    def get_frame_jpeg(self, camera_id: str) -> Optional[bytes]:
        with self._lock:
            slot = self._slots.get(camera_id)
            det = slot.detector if slot else None
        if det is None:
            return None
        return det.get_annotated_frame_jpeg()

    def get_primary_camera_id(self) -> Optional[str]:
        with self._lock:
            for cid, slot in self._slots.items():
                if slot.is_active():
                    return cid
            return next(iter(self._slots.keys()), None)

    def get_stats(self) -> dict:
        with self._lock:
            cameras = [slot.to_public_dict() for slot in self._slots.values()]

        online_cams = [c for c in cameras if c["status"] == "online"]
        active_cams = [c for c in cameras if c["running"]]
        fps_values = [c["fps"] for c in online_cams if c["fps"] > 0]
        avg_fps = round(sum(fps_values) / len(fps_values), 1) if fps_values else 0.0
        total_persons = sum(c["active_persons"] for c in active_cams)
        total_frames = sum(c["frame_count"] for c in cameras)
        active_alerts_count = len(self.alert_manager.get_recent(200))

        primary = online_cams[0]["name"] if online_cams else (active_cams[0]["name"] if active_cams else "WAITING")
        return {
            "fps": avg_fps,
            "avg_fps": avg_fps,
            "active_persons": total_persons,
            "total_alerts": self.alert_manager.total_count,
            "active_alerts": active_alerts_count,
            "frame_count": total_frames,
            "source": primary,
            "running": len(active_cams) > 0,
            "cameras_online": len(online_cams),
            "cameras_active": len(active_cams),
            "cameras_total": len(cameras),
            "max_active_cameras": self.max_active_cameras,
            "cameras": cameras,
        }
