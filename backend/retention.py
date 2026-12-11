"""
Retention Manager — TTL expiration, local storage cap eviction, and safe path utilities.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional

try:
    from .runtime_config import RetentionConfig, load_retention_config
except ImportError:
    from runtime_config import RetentionConfig, load_retention_config


def resolve_safe_child(base_dir: Path, filename: str) -> Optional[Path]:
    """
    Resolve `filename` as a direct child of `base_dir`, blocking any path traversal.
    Returns the resolved Path if safe, or None if invalid/escaping `base_dir`.
    """
    if not filename or "\x00" in filename:
        return None
    if "/" in filename or "\\" in filename or filename in {".", ".."}:
        return None

    base_resolved = base_dir.resolve()
    candidate = (base_resolved / filename).resolve()
    if candidate.parent != base_resolved:
        return None
    return candidate


def _iter_regular_files(directory: Path) -> list[Path]:
    if not directory.exists() or not directory.is_dir():
        return []
    files: list[Path] = []
    for entry in directory.iterdir():
        try:
            if entry.is_file():
                files.append(entry)
        except OSError:
            continue
    return files


def _dir_usage(directory: Path) -> tuple[int, int]:
    """Return (total_bytes, file_count) for regular files in `directory`."""
    total_bytes = 0
    count = 0
    for f in _iter_regular_files(directory):
        try:
            total_bytes += f.stat().st_size
            count += 1
        except OSError:
            continue
    return total_bytes, count


class RetentionManager:
    def __init__(
        self,
        *,
        recordings_dir: Path,
        uploads_dir: Path,
        alerts_dir: Path,
        alert_manager=None,
        config_provider: Callable[[], RetentionConfig] = load_retention_config,
        active_files_provider: Optional[Callable[[], Iterable[Path]]] = None,
    ):
        self.recordings_dir = Path(recordings_dir)
        self.uploads_dir = Path(uploads_dir)
        self.alerts_dir = Path(alerts_dir)
        self.alert_manager = alert_manager
        self.config_provider = config_provider
        self.active_files_provider = active_files_provider or (lambda: set())
        self._lock = threading.Lock()
        self.last_sweep_at: Optional[float] = None
        self.last_sweep_summary: Optional[dict] = None

    def _get_active_files(self) -> set[Path]:
        active: set[Path] = set()
        try:
            for p in self.active_files_provider() or ():
                try:
                    active.add(Path(p).resolve())
                except OSError:
                    continue
        except Exception as e:
            print(f"[Retention] Error reading active files: {e}")
        return active

    def _purge_expired_dir(
        self,
        directory: Path,
        ttl_seconds: float,
        now: float,
        active_files: set[Path],
    ) -> tuple[int, int]:
        """Delete regular files older than `ttl_seconds`, skipping `active_files`."""
        deleted_count = 0
        freed_bytes = 0
        cutoff = now - ttl_seconds

        for f in _iter_regular_files(directory):
            try:
                resolved = f.resolve()
                if resolved in active_files:
                    continue
                st = f.stat()
                if st.st_mtime < cutoff:
                    size = st.st_size
                    f.unlink(missing_ok=True)
                    deleted_count += 1
                    freed_bytes += size
            except OSError as e:
                print(f"[Retention] Failed to remove expired file {f}: {e}")
        return deleted_count, freed_bytes

    def _enforce_storage_cap(
        self,
        cap_bytes: int,
        active_files: set[Path],
    ) -> tuple[int, int]:
        """Evict oldest non-active files across media directories until total <= cap_bytes."""
        all_files: list[tuple[float, int, Path]] = []
        total_bytes = 0

        for directory in (self.recordings_dir, self.uploads_dir, self.alerts_dir):
            for f in _iter_regular_files(directory):
                try:
                    st = f.stat()
                    total_bytes += st.st_size
                    resolved = f.resolve()
                    if resolved not in active_files:
                        all_files.append((st.st_mtime, st.st_size, f))
                except OSError:
                    continue

        if total_bytes <= cap_bytes:
            return 0, 0

        # Oldest first
        all_files.sort(key=lambda item: item[0])
        evicted_count = 0
        freed_bytes = 0

        for _mtime, size, path in all_files:
            if total_bytes <= cap_bytes:
                break
            try:
                path.unlink(missing_ok=True)
                total_bytes -= size
                freed_bytes += size
                evicted_count += 1
            except OSError as e:
                print(f"[Retention] Failed to evict {path} for storage cap: {e}")

        return evicted_count, freed_bytes

    def get_status(self, now: Optional[float] = None) -> dict:
        config = self.config_provider()
        rec_bytes, rec_count = _dir_usage(self.recordings_dir)
        up_bytes, up_count = _dir_usage(self.uploads_dir)
        alert_bytes, alert_count = _dir_usage(self.alerts_dir)
        total_bytes = rec_bytes + up_bytes + alert_bytes
        cap_bytes = config.local_storage_cap_mb * 1024 * 1024
        usage_pct = round((total_bytes / cap_bytes) * 100.0, 1) if cap_bytes > 0 else 0.0

        supabase_configured = False
        if self.alert_manager is not None:
            supabase_configured = bool(getattr(self.alert_manager, "is_supabase_configured", lambda: False)())

        return {
            "storage": {
                "recordings_bytes": rec_bytes,
                "recordings_count": rec_count,
                "uploads_bytes": up_bytes,
                "uploads_count": up_count,
                "alerts_bytes": alert_bytes,
                "alerts_count": alert_count,
                "total_bytes": total_bytes,
                "total_mb": round(total_bytes / (1024 * 1024), 2),
                "cap_bytes": cap_bytes,
                "cap_mb": config.local_storage_cap_mb,
                "usage_percent": usage_pct,
            },
            "policy": config.as_dict(),
            "supabase_configured": supabase_configured,
            "last_sweep_at": (
                datetime.fromtimestamp(self.last_sweep_at, tz=timezone.utc).isoformat()
                if self.last_sweep_at is not None
                else None
            ),
        }

    def sweep(self, now: Optional[float] = None) -> dict:
        with self._lock:
            ts = time.time() if now is None else now
            config = self.config_provider()
            active_files = self._get_active_files()
            errors: list[str] = []

            del_recs, freed_recs = self._purge_expired_dir(
                self.recordings_dir,
                config.recordings_ttl_hours * 3600.0,
                ts,
                active_files,
            )
            del_uploads, freed_uploads = self._purge_expired_dir(
                self.uploads_dir,
                config.uploads_ttl_hours * 3600.0,
                ts,
                active_files,
            )
            del_local_alerts, freed_alerts = self._purge_expired_dir(
                self.alerts_dir,
                config.local_alerts_ttl_hours * 3600.0,
                ts,
                active_files,
            )

            del_cloud_alerts = 0
            del_cloud_videos = 0
            del_memory_alerts = 0
            if self.alert_manager is not None:
                try:
                    alert_res = self.alert_manager.purge_expired_alerts(
                        ttl_days=config.alerts_ttl_days,
                        local_ttl_hours=config.local_alerts_ttl_hours,
                        now=ts,
                    )
                    del_cloud_alerts = alert_res.get("deleted_cloud_alerts", 0)
                    del_cloud_videos = alert_res.get("deleted_cloud_videos", 0)
                    del_memory_alerts = alert_res.get("deleted_memory_alerts", 0)
                    errors.extend(alert_res.get("errors", []))
                except Exception as e:
                    msg = f"Alert expiration sweep failed: {e}"
                    print(f"[Retention] {msg}")
                    errors.append(msg)

            cap_bytes = config.local_storage_cap_mb * 1024 * 1024
            evicted_for_cap, freed_cap = self._enforce_storage_cap(cap_bytes, active_files)

            freed_bytes = freed_recs + freed_uploads + freed_alerts + freed_cap
            self.last_sweep_at = ts

            summary = {
                "deleted_recordings": del_recs,
                "deleted_uploads": del_uploads,
                "deleted_local_alerts": del_local_alerts,
                "deleted_cloud_alerts": del_cloud_alerts,
                "deleted_cloud_videos": del_cloud_videos,
                "deleted_memory_alerts": del_memory_alerts,
                "evicted_for_cap": evicted_for_cap,
                "freed_bytes": freed_bytes,
                "errors": errors,
                "status": self.get_status(now=ts),
            }
            self.last_sweep_summary = summary
            return summary
