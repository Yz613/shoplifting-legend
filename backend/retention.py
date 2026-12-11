"""
Background Retention Sweeper — enforces configurable TTLs on local media
directories and Supabase Storage, plus FIFO local disk quota eviction.

Preserves alert metadata rows in the history log while clearing stale video
references so audit counts remain accurate.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

try:
    from .runtime_config import RetentionConfig, load_retention_config
except ImportError:
    from runtime_config import RetentionConfig, load_retention_config


def _parse_cloud_timestamp(obj: dict) -> Optional[float]:
    for key in ("created_at", "updated_at", "last_accessed_at"):
        raw = obj.get(key)
        if not raw:
            continue
        try:
            return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).timestamp()
        except Exception:
            continue
    return None


class RetentionSweeper:
    def __init__(
        self,
        *,
        alerts_dir: Path,
        recordings_dir: Path,
        uploads_dir: Path,
        config: Optional[RetentionConfig] = None,
        alert_manager: Optional[Any] = None,
        supabase_client: Optional[Any] = None,
        active_paths_fn: Optional[Callable[[], set[Path]]] = None,
    ):
        self.alerts_dir = Path(alerts_dir)
        self.recordings_dir = Path(recordings_dir)
        self.uploads_dir = Path(uploads_dir)
        self.config = config or load_retention_config()
        self.alert_manager = alert_manager
        self.supabase_client = supabase_client
        self.active_paths_fn = active_paths_fn

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _get_active_paths(self) -> set[Path]:
        if not self.active_paths_fn:
            return set()
        try:
            return {Path(p).resolve() for p in self.active_paths_fn() if p}
        except Exception:
            return set()

    def _clear_alert_video_ref(self, filename_or_key: str, *, update_cloud_db: bool = False):
        if self.alert_manager is not None and hasattr(self.alert_manager, "clear_video_reference"):
            try:
                self.alert_manager.clear_video_reference(filename_or_key)
            except Exception as e:
                print(f"[Retention] Failed to clear in-memory video ref for {filename_or_key}: {e}")

        if update_cloud_db and self.supabase_client is not None:
            try:
                # Keep the alert metadata row intact; only clear stale video_url.
                self.supabase_client.table("alerts").update({"video_url": None}).eq(
                    "video_url", filename_or_key
                ).execute()
            except Exception as e:
                print(f"[Retention] Failed to clear Supabase DB video_url for {filename_or_key}: {e}")

    def _sweep_local_dir(self, directory: Path, ttl_seconds: int, now: float, active_paths: set[Path], is_alerts: bool) -> list[str]:
        deleted: list[str] = []
        if not directory.exists():
            return deleted
        for entry in list(directory.iterdir()):
            if not entry.is_file() or entry.name.startswith("."):
                continue
            try:
                resolved = entry.resolve()
                if resolved in active_paths:
                    continue
                stat = entry.stat()
                if (now - stat.st_mtime) >= ttl_seconds:
                    entry.unlink(missing_ok=True)
                    deleted.append(entry.name)
                    if is_alerts:
                        self._clear_alert_video_ref(entry.name, update_cloud_db=False)
            except Exception as e:
                print(f"[Retention] Error deleting expired local file {entry}: {e}")
        return deleted

    def _sweep_supabase_storage(self, now: float) -> list[str]:
        client = self.supabase_client
        if client is None:
            return []

        bucket = self.config.supabase_alert_bucket
        ttl_seconds = self.config.alerts_ttl_seconds
        expired_names: list[str] = []

        try:
            objects = client.storage.from_(bucket).list()
        except Exception as e:
            print(f"[Retention] Failed to list Supabase bucket {bucket}: {e}")
            return []

        if not objects:
            return []

        for obj in objects:
            if not isinstance(obj, dict):
                continue
            name = obj.get("name")
            if not name or name.startswith("."):
                continue
            # Skip virtual folders if Supabase returns id=None
            if "id" in obj and obj.get("id") is None and not obj.get("created_at"):
                continue
            ts = _parse_cloud_timestamp(obj)
            if ts is not None and (now - ts) >= ttl_seconds:
                expired_names.append(name)

        if not expired_names:
            return []

        try:
            client.storage.from_(bucket).remove(expired_names)
        except Exception as e:
            print(f"[Retention] Failed to remove expired objects from Supabase bucket {bucket}: {e}")
            return []

        for name in expired_names:
            self._clear_alert_video_ref(name, update_cloud_db=True)

        return expired_names

    def _enforce_local_quota(self, active_paths: set[Path]) -> tuple[list[str], int]:
        max_bytes = self.config.max_local_storage_bytes
        entries: list[tuple[float, int, Path, bool]] = []
        total_bytes = 0

        for directory, is_alerts in (
            (self.alerts_dir, True),
            (self.recordings_dir, False),
            (self.uploads_dir, False),
        ):
            if not directory.exists():
                continue
            for entry in directory.iterdir():
                if not entry.is_file() or entry.name.startswith("."):
                    continue
                try:
                    stat = entry.stat()
                    total_bytes += stat.st_size
                    if entry.resolve() in active_paths:
                        continue
                    entries.append((stat.st_mtime, stat.st_size, entry, is_alerts))
                except OSError:
                    continue

        if total_bytes <= max_bytes:
            return [], total_bytes

        # FIFO eviction: oldest modification time first
        entries.sort(key=lambda item: (item[0], str(item[2])))
        evicted: list[str] = []
        for _mtime, size, path, is_alerts in entries:
            if total_bytes <= max_bytes:
                break
            try:
                path.unlink(missing_ok=True)
                total_bytes = max(0, total_bytes - size)
                evicted.append(path.name)
                if is_alerts:
                    self._clear_alert_video_ref(path.name, update_cloud_db=False)
            except Exception as e:
                print(f"[Retention] Quota eviction failed for {path}: {e}")

        return evicted, total_bytes

    def run_once(self, now: Optional[float] = None) -> dict:
        """Execute a single TTL + quota sweep synchronously (safe to run in a worker thread)."""
        current_time = time.time() if now is None else float(now)
        active_paths = self._get_active_paths()

        deleted_alerts = self._sweep_local_dir(
            self.alerts_dir, self.config.alerts_ttl_seconds, current_time, active_paths, is_alerts=True
        )
        deleted_recordings = self._sweep_local_dir(
            self.recordings_dir, self.config.recordings_ttl_seconds, current_time, active_paths, is_alerts=False
        )
        deleted_uploads = self._sweep_local_dir(
            self.uploads_dir, self.config.uploads_ttl_seconds, current_time, active_paths, is_alerts=False
        )
        deleted_cloud = self._sweep_supabase_storage(current_time)
        evicted_quota, remaining_bytes = self._enforce_local_quota(active_paths)

        summary = {
            "deleted_alerts": deleted_alerts,
            "deleted_recordings": deleted_recordings,
            "deleted_uploads": deleted_uploads,
            "deleted_cloud": deleted_cloud,
            "evicted_quota": evicted_quota,
            "remaining_bytes": remaining_bytes,
        }
        total_removed = (
            len(deleted_alerts)
            + len(deleted_recordings)
            + len(deleted_uploads)
            + len(deleted_cloud)
            + len(evicted_quota)
        )
        if total_removed > 0:
            print(
                "[Retention] Sweep removed "
                f"alerts={len(deleted_alerts)} recordings={len(deleted_recordings)} "
                f"uploads={len(deleted_uploads)} cloud={len(deleted_cloud)} "
                f"quota_evicted={len(evicted_quota)} remaining_mb={remaining_bytes / 1_048_576:.2f}"
            )
        return summary

    def _loop(self):
        interval = max(1, int(self.config.sweep_interval_seconds))
        while not self._stop_event.is_set():
            try:
                self.run_once()
            except Exception as e:
                print(f"[Retention] Background sweep error: {e}")
            if self._stop_event.wait(timeout=interval):
                break

    def start(self):
        """Start the non-blocking background daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="retention-sweeper", daemon=True)
        self._thread.start()
        print(
            "[Retention] Background sweeper started "
            f"(interval={self.config.sweep_interval_seconds}s, "
            f"alerts_ttl={self.config.alerts_ttl_seconds}s, "
            f"recordings_ttl={self.config.recordings_ttl_seconds}s, "
            f"uploads_ttl={self.config.uploads_ttl_seconds}s, "
            f"max_local_mb={self.config.max_local_storage_bytes / 1_048_576:.1f})"
        )

    def stop(self, timeout: float = 2.0):
        """Signal the background sweeper thread to stop."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None
