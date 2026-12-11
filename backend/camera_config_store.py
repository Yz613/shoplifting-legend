"""
Per-camera runtime configuration store (kinematic threshold & scoring mode).
Persists overrides to Supabase when configured, with thread-safe local JSON fallback.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from supabase import create_client, Client
    _SUPABASE_URL = os.environ.get("SUPABASE_URL")
    _SUPABASE_KEY = os.environ.get("SUPABASE_KEY")
    supabase: Optional[Client] = (
        create_client(_SUPABASE_URL, _SUPABASE_KEY)
        if _SUPABASE_URL and _SUPABASE_KEY
        else None
    )
except ImportError:
    supabase = None


MIN_KINEMATIC_THRESHOLD = 0.10
MAX_KINEMATIC_THRESHOLD = 0.95
VALID_SCORING_MODES = {"kinematic", "heuristic"}
DEFAULT_CONFIG_PATH = Path(__file__).parent / "data" / "camera_configs.json"


def clamp_kinematic_threshold(value: float) -> float:
    """Clamp kinematic_threshold to [0.10, 0.95] to avoid disabling detection or alert floods."""
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("kinematic_threshold must be a finite number")
    return round(max(MIN_KINEMATIC_THRESHOLD, min(MAX_KINEMATIC_THRESHOLD, parsed)), 4)


class CameraConfigStore:
    """Thread-safe store for per-camera detector threshold and scoring mode overrides."""

    def __init__(
        self,
        storage_path: Optional[Path | str] = None,
        side_effects_enabled: bool = True,
    ):
        self._lock = threading.RLock()
        self._storage_path = Path(storage_path) if storage_path is not None else DEFAULT_CONFIG_PATH
        self.side_effects_enabled = side_effects_enabled
        self._configs: dict[str, dict] = {}
        self._load_local()

    def _load_local(self) -> None:
        if not self._storage_path.exists():
            return
        try:
            raw = json.loads(self._storage_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for cam_id, cfg in raw.items():
                    if isinstance(cam_id, str) and isinstance(cfg, dict):
                        self._configs[cam_id] = dict(cfg)
        except Exception as e:
            print(f"[CameraConfigStore] Failed to load local configs: {e}")

    def _save_local(self) -> None:
        if not self.side_effects_enabled:
            return
        try:
            self._storage_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._storage_path.with_suffix(".tmp")
            tmp_path.write_text(
                json.dumps(self._configs, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            tmp_path.replace(self._storage_path)
        except Exception as e:
            print(f"[CameraConfigStore] Failed to save local configs: {e}")

    def get_camera_config(self, camera_id: str) -> Optional[dict]:
        if not camera_id:
            return None

        if self.side_effects_enabled and supabase is not None:
            try:
                res = (
                    supabase.table("camera_configs")
                    .select("*")
                    .eq("camera_id", camera_id)
                    .limit(1)
                    .execute()
                )
                if res.data:
                    row = res.data[0]
                    cfg = {
                        "camera_id": camera_id,
                        "updated_by": row.get("updated_by"),
                        "updated_at": row.get("updated_at"),
                    }
                    if row.get("kinematic_threshold") is not None:
                        cfg["kinematic_threshold"] = clamp_kinematic_threshold(
                            row["kinematic_threshold"]
                        )
                    if row.get("scoring_mode") in VALID_SCORING_MODES:
                        cfg["scoring_mode"] = row["scoring_mode"]
                    with self._lock:
                        self._configs[camera_id] = cfg
                    return dict(cfg)
            except Exception as e:
                print(f"[Supabase] camera_configs fetch failed: {e}")

        with self._lock:
            existing = self._configs.get(camera_id)
            return dict(existing) if existing is not None else None

    def set_camera_config(
        self,
        camera_id: str,
        *,
        kinematic_threshold: Optional[float] = None,
        scoring_mode: Optional[str] = None,
        updated_by: Optional[str] = None,
    ) -> dict:
        if not camera_id or not camera_id.strip():
            raise ValueError("camera_id is required")
        cam_id = camera_id.strip()

        if scoring_mode is not None:
            scoring_mode = scoring_mode.strip().lower()
            if scoring_mode not in VALID_SCORING_MODES:
                raise ValueError(f"Invalid scoring_mode: {scoring_mode!r}")

        clamped_threshold: Optional[float] = None
        if kinematic_threshold is not None:
            clamped_threshold = clamp_kinematic_threshold(kinematic_threshold)

        updated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        with self._lock:
            entry = dict(self._configs.get(cam_id, {"camera_id": cam_id}))
            entry["camera_id"] = cam_id
            if clamped_threshold is not None:
                entry["kinematic_threshold"] = clamped_threshold
            if scoring_mode is not None:
                entry["scoring_mode"] = scoring_mode
            if updated_by is not None:
                entry["updated_by"] = updated_by
            entry["updated_at"] = updated_at
            self._configs[cam_id] = entry
            self._save_local()

        if self.side_effects_enabled and supabase is not None:
            try:
                supabase.table("camera_configs").upsert(entry, on_conflict="camera_id").execute()
            except Exception as e:
                print(f"[Supabase] camera_configs upsert failed: {e}")

        return dict(entry)

    def list_camera_configs(self) -> dict[str, dict]:
        with self._lock:
            return {k: dict(v) for k, v in self._configs.items()}
