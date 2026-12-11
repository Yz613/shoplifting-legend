"""
Alert Manager — stores and manages triggered shoplifting alerts.
"""
import time
import threading
import uuid
from collections import deque
from dataclasses import dataclass, asdict
from typing import Any, List, Optional
import base64
import numpy as np
import cv2
import os
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

try:
    from supabase import create_client, Client
    load_dotenv()
    SUPABASE_URL = os.environ.get("SUPABASE_URL")
    SUPABASE_KEY = os.environ.get("SUPABASE_KEY")
    supabase: Optional[Client] = create_client(SUPABASE_URL, SUPABASE_KEY) if SUPABASE_URL and SUPABASE_KEY else None
except ImportError:
    supabase = None

try:
    from .notifier import NotificationService, build_dashboard_alert_url
    from .runtime_config import (
        DEFAULT_SIGNED_URL_TTL_SECONDS,
        DEFAULT_SUPABASE_ALERT_BUCKET,
        clamp_signed_url_ttl,
        load_retention_config,
    )
except ImportError:
    # Fallback for direct script execution from backend/ cwd.
    from notifier import NotificationService, build_dashboard_alert_url
    from runtime_config import (
        DEFAULT_SIGNED_URL_TTL_SECONDS,
        DEFAULT_SUPABASE_ALERT_BUCKET,
        clamp_signed_url_ttl,
        load_retention_config,
    )


def extract_storage_object_path(
    video_ref: Optional[str],
    bucket: str = DEFAULT_SUPABASE_ALERT_BUCKET,
) -> Optional[str]:
    """Extract the private Supabase object key from a stored video reference.

    Returns None for empty values or local `/alerts/...` paths.
    """
    if not video_ref:
        return None
    ref = video_ref.strip()
    if not ref or ref.startswith("/alerts/"):
        return None
    if ref.startswith("http://") or ref.startswith("https://"):
        marker = f"/{bucket}/"
        if marker in ref:
            after = ref.split(marker, 1)[1]
            return after.split("?", 1)[0].lstrip("/") or None
        return None
    return ref.lstrip("/") or None


@dataclass
class Alert:
    id: str
    person_id: int
    timestamp: float
    confidence: float
    camera_id: str
    description: str
    frame_b64: Optional[str] = None  # base64-encoded JPEG snapshot (face-blurred)
    video_url: Optional[str] = None  # Private Supabase object key or local /alerts/<file> path
    archived: bool = False
    video_expired: bool = False

    def to_dict(self):
        d = asdict(self)
        d["timestamp_str"] = time.strftime("%H:%M:%S", time.localtime(self.timestamp))
        d["time_ago"] = _time_ago(self.timestamp)
        return d


def _time_ago(ts: float) -> str:
    diff = int(time.time() - ts)
    if diff < 60:
        return f"{diff}s ago"
    elif diff < 3600:
        return f"{diff // 60}m ago"
    else:
        return f"{diff // 3600}h ago"


class AlertManager:
    def __init__(
        self,
        max_alerts: int = 200,
        side_effects_enabled: bool = True,
        supabase_client: Optional[Any] = None,
        alerts_dir: Optional[Path] = None,
        signed_url_ttl_seconds: Optional[int] = None,
        storage_bucket: Optional[str] = None,
        dashboard_base_url: Optional[str] = None,
    ):
        cfg = load_retention_config()
        self._alerts: deque[Alert] = deque(maxlen=max_alerts)
        self._lock = threading.Lock()
        self._total_count = 0
        self._callbacks = []  # async callbacks for WebSocket push
        # Per-person cooldown: don't re-alert for same person within N seconds
        self._last_alert_time: dict[int, float] = {}
        self.cooldown_seconds = 60  # increased to prevent rapid repeat alerts
        self.side_effects_enabled = side_effects_enabled
        self._supabase_override = supabase_client
        self.alerts_dir = Path(alerts_dir) if alerts_dir is not None else (Path(__file__).parent / "alerts")
        self.signed_url_ttl_seconds = clamp_signed_url_ttl(
            signed_url_ttl_seconds if signed_url_ttl_seconds is not None else cfg.signed_url_ttl_seconds
        )
        self.storage_bucket = storage_bucket or cfg.supabase_alert_bucket
        self.dashboard_base_url = (dashboard_base_url or cfg.dashboard_base_url).rstrip("/")

    @property
    def _client(self):
        return self._supabase_override if self._supabase_override is not None else supabase

    def register_callback(self, cb):
        self._callbacks.append(cb)

    def build_alert_dashboard_url(self, alert_id: Optional[str]) -> str:
        return build_dashboard_alert_url(alert_id, base_url=self.dashboard_base_url)

    def create_signed_video_url(
        self,
        object_path: str,
        expires_in: Optional[int] = None,
    ) -> Optional[str]:
        """Mint a short-lived signed URL (max 1h, default 15m) from private Supabase storage."""
        client = self._client
        if client is None or not object_path:
            return None
        ttl = clamp_signed_url_ttl(
            expires_in if expires_in is not None else self.signed_url_ttl_seconds
        )
        try:
            res = client.storage.from_(self.storage_bucket).create_signed_url(object_path, ttl)
            if isinstance(res, dict):
                return res.get("signedURL") or res.get("signedUrl") or res.get("signed_url")
            for attr in ("signedURL", "signedUrl", "signed_url"):
                val = getattr(res, attr, None)
                if val:
                    return val
            return None
        except Exception as e:
            print(f"[Supabase] Signed URL generation failed for {object_path}: {e}")
            return None

    def _resolve_alert_dict(self, alert_dict: dict, expires_in: Optional[int] = None) -> dict:
        """Resolve stored private object keys or local paths into playable authenticated URLs."""
        resolved = dict(alert_dict)
        video_ref = resolved.get("video_url")
        explicit_expired = bool(resolved.get("video_expired", False))

        if not video_ref:
            ts = float(resolved.get("timestamp") or 0.0)
            # Clips are buffered asynchronously (~6s). Treat older alerts with no
            # video reference as expired rather than still rendering.
            is_expired = explicit_expired or (ts > 0 and (time.time() - ts) > 30.0)
            resolved["video_url"] = None
            resolved["has_video"] = False
            resolved["video_expired"] = is_expired
            return resolved

        if isinstance(video_ref, str) and video_ref.startswith("/alerts/"):
            local_name = Path(video_ref).name
            if (self.alerts_dir / local_name).exists():
                resolved["video_url"] = f"/alerts/{local_name}"
                resolved["has_video"] = True
                resolved["video_expired"] = False
            else:
                resolved["video_url"] = None
                resolved["has_video"] = False
                resolved["video_expired"] = True
            return resolved

        object_path = extract_storage_object_path(video_ref, bucket=self.storage_bucket)
        if object_path and self._client is not None:
            signed_url = self.create_signed_video_url(object_path, expires_in=expires_in)
            if signed_url:
                resolved["video_url"] = signed_url
                resolved["has_video"] = True
                resolved["video_expired"] = False
                return resolved

        # Fallback to local clip if present on disk
        fallback_name = Path(object_path or str(video_ref)).name
        if fallback_name and (self.alerts_dir / fallback_name).exists():
            resolved["video_url"] = f"/alerts/{fallback_name}"
            resolved["has_video"] = True
            resolved["video_expired"] = False
        else:
            resolved["video_url"] = None
            resolved["has_video"] = False
            resolved["video_expired"] = True
        return resolved

    def try_add_alert(
        self,
        person_id: int,
        confidence: float,
        camera_id: str,
        description: str,
        frame: Optional[np.ndarray] = None,
    ) -> Optional[Alert]:
        now = time.time()
        last = self._last_alert_time.get(person_id, 0)
        if now - last < self.cooldown_seconds:
            return None  # still in cooldown

        self._last_alert_time[person_id] = now

        frame_b64 = None
        if frame is not None:
            # Encode a small thumbnail (frame is already face-blurred by Detector)
            h, w = frame.shape[:2]
            thumb = cv2.resize(frame, (min(w, 320), min(h, 240)))
            _, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 75])
            frame_b64 = base64.b64encode(buf).decode("utf-8")

        alert = Alert(
            id=str(uuid.uuid4()),
            person_id=person_id,
            timestamp=now,
            confidence=round(confidence, 2),
            camera_id=camera_id,
            description=description,
            frame_b64=frame_b64,
        )
        with self._lock:
            self._alerts.appendleft(alert)
            self._total_count += 1

        # Immediately save to Supabase DB (video_url will store private object key later)
        client = self._client
        if self.side_effects_enabled and client is not None:
            try:
                timestamp_iso = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(now))
                client.table("alerts").insert({
                    "id": alert.id,
                    "camera_id": alert.camera_id,
                    "description": alert.description,
                    "confidence": alert.confidence,
                    "timestamp": timestamp_iso,
                    "video_url": None,
                    "status": "active"
                }).execute()
                print(f"[Supabase] Inserted alert row {alert.id}")
            except Exception as e:
                print(f"[Supabase] DB Insert failed: {e}")

        # Notify all WebSocket listeners
        payload = self._resolve_alert_dict(alert.to_dict())
        for cb in self._callbacks:
            try:
                cb(payload)
            except Exception:
                pass

        # Send SMS & Email immediately (link only to authenticated dashboard, never direct media URLs)
        if self.side_effects_enabled:
            threading.Thread(
                target=self._send_notification_sync,
                args=(alert,),
                daemon=True
            ).start()

        return alert

    def _send_notification_sync(self, alert: "Alert", *, video_ready: bool = False):
        """Fire-and-forget email+SMS on a background thread — links only to dashboard."""
        try:
            dashboard_url = self.build_alert_dashboard_url(alert.id)
            subject, body = NotificationService.format_alert_message(
                alert.to_dict(),
                video_ready=video_ready,
                dashboard_url=dashboard_url,
            )
            NotificationService._send_email_sync(subject, body)
            NotificationService._send_sms_sync(body)
        except Exception as e:
            import traceback
            print(f"[AlertManager] Notification error: {e}")
            traceback.print_exc()

    def notify_video_ready(self, alert_id: str, video_filename: str):
        """Called by Detector when the asynchronous 6s MP4 finishes building."""
        video_path = self.alerts_dir / video_filename

        # 1. Upload to private Supabase Storage bucket if configured (never call get_public_url)
        cloud_object_key = None
        client = self._client
        if self.side_effects_enabled and client is not None and video_path.exists():
            try:
                with open(video_path, "rb") as f:
                    client.storage.from_(self.storage_bucket).upload(
                        video_filename,
                        f.read(),
                        file_options={"content-type": "video/mp4"},
                    )
                cloud_object_key = video_filename
                print(f"[Supabase] Uploaded private video object: {self.storage_bucket}/{cloud_object_key}")
            except Exception as e:
                print(f"[Supabase] Video upload failed: {e}")

        # 2. Find the alert and store only the private object key (or local path if no Supabase)
        target_alert: Optional[Alert] = None
        with self._lock:
            for a in self._alerts:
                if a.id == alert_id:
                    a.video_url = cloud_object_key if cloud_object_key else f"/alerts/{video_filename}"
                    a.video_expired = False
                    target_alert = a
                    break

        if target_alert is None:
            return

        # 3. Update the alert row in Supabase with the private object path
        if self.side_effects_enabled and client is not None:
            try:
                client.table("alerts").update({
                    "video_url": target_alert.video_url,
                }).eq("id", target_alert.id).execute()
                print(f"[Supabase] Updated alert {target_alert.id} with private video path")
            except Exception as e:
                print(f"[Supabase] DB Update video_url failed: {e}")

        # 4. Broadcast the update to authenticated WebSockets (frontend fetches fresh signed URL on play)
        for cb in self._callbacks:
            try:
                cb({
                    "type": "alert_video_ready",
                    "alert_id": alert_id,
                    "has_video": True,
                })
            except Exception as e:
                print(f"[AlertManager] Error dispatching ws broadcast: {e}")

        # 5. Dispatch follow-up Email & SMS with authenticated dashboard link (no direct MP4 URL)
        if self.side_effects_enabled:
            try:
                threading.Thread(
                    target=self._send_notification_sync,
                    args=(target_alert,),
                    kwargs={"video_ready": True},
                    daemon=True,
                ).start()
            except Exception as e:
                print(f"[AlertManager] Error dispatching outbound hooks: {e}")

    def clear_video_reference(self, filename_or_key: str) -> int:
        """Clear stale video_url references in memory when media expires, preserving alert rows."""
        if not filename_or_key:
            return 0
        key_clean = filename_or_key.lstrip("/")
        name_only = Path(key_clean).name
        local_ref = f"/alerts/{name_only}"
        cleared = 0
        with self._lock:
            for a in self._alerts:
                if not a.video_url:
                    continue
                if (
                    a.video_url == filename_or_key
                    or a.video_url == key_clean
                    or a.video_url == local_ref
                    or Path(a.video_url.split("?", 1)[0]).name == name_only
                ):
                    a.video_url = None
                    a.video_expired = True
                    cleared += 1
        return cleared

    def get_clip_url(self, alert_id: str, expires_in: Optional[int] = None) -> dict:
        """Return a freshly minted signed URL (or verified local URL) for a single alert."""
        ttl = clamp_signed_url_ttl(
            expires_in if expires_in is not None else self.signed_url_ttl_seconds
        )
        raw_alert: Optional[dict] = None
        client = self._client
        if client is not None:
            try:
                res = client.table("alerts").select("*").eq("id", alert_id).limit(1).execute()
                if res.data:
                    row = res.data[0]
                    ts_float = _parse_iso_timestamp(row.get("timestamp"))
                    raw_alert = {
                        "id": row["id"],
                        "timestamp": ts_float,
                        "video_url": row.get("video_url"),
                        "video_expired": row.get("video_url") is None,
                    }
            except Exception as e:
                print(f"[Supabase] DB clip lookup failed for {alert_id}: {e}")

        if raw_alert is None:
            with self._lock:
                for a in self._alerts:
                    if a.id == alert_id:
                        raw_alert = a.to_dict()
                        break

        if raw_alert is None:
            return {"found": False, "alert_id": alert_id}

        resolved = self._resolve_alert_dict(raw_alert, expires_in=ttl)
        return {
            "found": True,
            "alert_id": alert_id,
            "video_url": resolved["video_url"],
            "has_video": resolved["has_video"],
            "expired": resolved["video_expired"],
            "expires_in": ttl if resolved["has_video"] else 0,
        }

    def archive_alert(self, alert_id: str) -> bool:
        """Marks a single alert as archived."""
        client = self._client
        if self.side_effects_enabled and client is not None:
            try:
                client.table("alerts").update({"status": "archived"}).eq("id", alert_id).execute()
            except Exception as e:
                print(f"[Supabase] DB Update failed: {e}")

        with self._lock:
            for a in self._alerts:
                if a.id == alert_id:
                    if not a.archived:
                        a.archived = True
                        return True
                    return False
        return True  # Return true even if not in local memory, since we updated cloud

    def archive_all(self):
        """Marks all current alerts as archived."""
        client = self._client
        if self.side_effects_enabled and client is not None:
            try:
                client.table("alerts").update({"status": "archived"}).eq("status", "active").execute()
            except Exception as e:
                print(f"[Supabase] DB Update failed: {e}")

        count = 0
        with self._lock:
            for a in self._alerts:
                if not a.archived:
                    a.archived = True
                    count += 1
        return count

    def get_recent(self, limit: int = 50) -> List[dict]:
        # If Supabase is connected, treat it as the source of truth for history
        client = self._client
        if client is not None:
            try:
                res = client.table("alerts").select("*").eq("status", "active").order("timestamp", desc=True).limit(limit).execute()
                if res.data is not None:
                    formatted = []
                    for row in res.data:
                        ts_float = _parse_iso_timestamp(row.get("timestamp"))
                        item = {
                            "id": row["id"],
                            "person_id": 0,  # Placeholder
                            "timestamp": ts_float,
                            "timestamp_str": time.strftime("%H:%M:%S", time.localtime(ts_float)),
                            "time_ago": _time_ago(ts_float),
                            "confidence": row["confidence"],
                            "camera_id": row["camera_id"],
                            "description": row["description"],
                            "video_url": row.get("video_url"),
                            "archived": False,
                            "frame_b64": None,
                        }
                        formatted.append(self._resolve_alert_dict(item))
                    return formatted
            except Exception as e:
                print(f"[Supabase] DB Fetch failed: {e}")

        # Fallback to local memory
        with self._lock:
            active = [a.to_dict() for a in self._alerts if not a.archived][:limit]
        return [self._resolve_alert_dict(d) for d in active]

    def get_history(self, limit: int = 500) -> List[dict]:
        """Fetch all alerts including archived ones for the history tab."""
        client = self._client
        if client is not None:
            try:
                res = client.table("alerts").select("*").order("timestamp", desc=True).limit(limit).execute()
                if res.data is not None:
                    formatted = []
                    for row in res.data:
                        ts_float = _parse_iso_timestamp(row.get("timestamp"))
                        item = {
                            "id": row["id"],
                            "person_id": 0,
                            "timestamp": ts_float,
                            "timestamp_str": time.strftime("%H:%M:%S", time.localtime(ts_float)),
                            "time_ago": _time_ago(ts_float),
                            "confidence": row["confidence"],
                            "camera_id": row["camera_id"],
                            "description": row["description"],
                            "video_url": row.get("video_url"),
                            "archived": row.get("status") == "archived",
                            "frame_b64": None,
                        }
                        formatted.append(self._resolve_alert_dict(item))
                    return formatted
            except Exception as e:
                print(f"[Supabase] DB History Fetch failed: {e}")

        # Fallback
        with self._lock:
            items = [a.to_dict() for a in self._alerts][:limit]
        return [self._resolve_alert_dict(d) for d in items]

    @property
    def total_count(self) -> int:
        return self._total_count


def _parse_iso_timestamp(ts_val: Optional[str]) -> float:
    if not ts_val:
        return 0.0
    try:
        return datetime.fromisoformat(str(ts_val).replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0.0
