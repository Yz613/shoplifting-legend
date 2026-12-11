"""
Alert Manager — stores and manages triggered shoplifting alerts.
"""
from __future__ import annotations

import base64
import os
import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional
from urllib.parse import urlparse

if TYPE_CHECKING:
    import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

try:
    from supabase import Client, create_client
    load_dotenv()
    SUPABASE_URL = os.environ.get("SUPABASE_URL")
    SUPABASE_KEY = os.environ.get("SUPABASE_KEY")
    supabase: Optional[Client] = (
        create_client(SUPABASE_URL, SUPABASE_KEY) if SUPABASE_URL and SUPABASE_KEY else None
    )
except ImportError:
    supabase = None

try:
    from .notifier import NotificationService
except ImportError:
    # Fallback for direct script execution from backend/ cwd.
    from notifier import NotificationService

DEFAULT_ALERT_NOTIFY_FALLBACK_SECONDS = 15.0


def _parse_fallback_seconds(raw: Optional[str]) -> float:
    if raw is None or not str(raw).strip():
        return DEFAULT_ALERT_NOTIFY_FALLBACK_SECONDS
    try:
        value = float(str(raw).strip())
        if value > 0:
            return value
    except ValueError:
        pass
    print(
        f"[AlertManager] Invalid ALERT_NOTIFY_FALLBACK_SECONDS='{raw}', "
        f"falling back to {DEFAULT_ALERT_NOTIFY_FALLBACK_SECONDS}s"
    )
    return DEFAULT_ALERT_NOTIFY_FALLBACK_SECONDS


def resolve_outbound_video_url(
    cloud_url: Optional[str],
    video_filename: str,
    public_base_url: Optional[str] = None,
) -> Optional[str]:
    """
    Resolve an absolute clip URL suitable for outbound email/SMS notifications.

    - Keeps Supabase `cloud_url` when upload succeeds.
    - Otherwise joins `PUBLIC_BASE_URL` with `/alerts/{video_filename}` only when
      `PUBLIC_BASE_URL` starts with `http://` or `https://` and includes a host.
    - Returns `None` otherwise so relative `/alerts/...` paths are never emitted
      in outbound messages.
    """
    if cloud_url:
        return cloud_url

    raw_base = (
        public_base_url
        if public_base_url is not None
        else os.environ.get("PUBLIC_BASE_URL", "")
    )
    base = raw_base.strip()
    if not base:
        return None

    lower_base = base.lower()
    if not (lower_base.startswith("http://") or lower_base.startswith("https://")):
        return None

    parsed = urlparse(base)
    if not parsed.netloc:
        return None

    clean_filename = video_filename.lstrip("/")
    return f"{base.rstrip('/')}/alerts/{clean_filename}"


@dataclass
class Alert:
    id: str
    person_id: int
    timestamp: float
    confidence: float
    camera_id: str
    description: str
    frame_b64: Optional[str] = None  # base64-encoded JPEG snapshot
    video_url: Optional[str] = None  # URL to the 6-second MP4 clip
    archived: bool = False

    def to_dict(self):
        d = asdict(self)
        d["timestamp_str"] = time.strftime("%H:%M:%S", time.localtime(self.timestamp))
        d["time_ago"] = _time_ago(self.timestamp)
        return d


@dataclass
class _DispatchState:
    alert: Alert
    notified: bool = False
    timer: Optional[threading.Timer] = None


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
        notify_fallback_seconds: Optional[float] = None,
        public_base_url: Optional[str] = None,
    ):
        self._alerts: deque[Alert] = deque(maxlen=max_alerts)
        self._total_count = 0
        self._callbacks = []  # async callbacks for WebSocket push
        # Per-person cooldown: don't re-alert for same person within N seconds
        self._last_alert_time: dict[int, float] = {}
        self.cooldown_seconds = 60  # increased to prevent rapid repeat alerts
        self.side_effects_enabled = side_effects_enabled

        if notify_fallback_seconds is not None:
            self.notify_fallback_seconds = (
                float(notify_fallback_seconds)
                if float(notify_fallback_seconds) > 0
                else DEFAULT_ALERT_NOTIFY_FALLBACK_SECONDS
            )
        else:
            self.notify_fallback_seconds = _parse_fallback_seconds(
                os.environ.get("ALERT_NOTIFY_FALLBACK_SECONDS")
            )

        self._public_base_url = public_base_url
        self._dispatch_lock = threading.Lock()
        self._dispatch_states: dict[str, _DispatchState] = {}

    def register_callback(self, cb):
        self._callbacks.append(cb)

    def try_add_alert(
        self,
        person_id: int,
        confidence: float,
        camera_id: str,
        description: str,
        frame: Optional["np.ndarray"] = None,
    ) -> Optional[Alert]:
        now = time.time()
        last = self._last_alert_time.get(person_id, 0)
        if now - last < self.cooldown_seconds:
            return None  # still in cooldown

        self._last_alert_time[person_id] = now

        frame_b64 = None
        if frame is not None and cv2 is not None:
            # Encode a small thumbnail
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
        self._alerts.appendleft(alert)
        self._total_count += 1

        # Immediately save to Supabase DB (video_url will be updated later)
        if self.side_effects_enabled and supabase is not None:
            try:
                timestamp_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
                supabase.table("alerts").insert({
                    "id": alert.id,
                    "camera_id": alert.camera_id,
                    "description": alert.description,
                    "confidence": alert.confidence,
                    "timestamp": timestamp_iso,
                    "video_url": None,
                    "status": "active",
                }).execute()
                print(f"[Supabase] Inserted alert row {alert.id}")
            except Exception as e:
                print(f"[Supabase] DB Insert failed: {e}")

        # Notify all WebSocket listeners immediately (zero added delay)
        for cb in self._callbacks:
            try:
                cb(alert.to_dict())
            except Exception:
                pass

        # Register idempotent dispatch state and start fallback timer so we send
        # at most one consolidated email/SMS per alert (clip-ready or fallback).
        if self.side_effects_enabled:
            self._register_dispatch_timer(alert)

        return alert

    def _register_dispatch_timer(self, alert: Alert) -> None:
        timer = threading.Timer(
            self.notify_fallback_seconds,
            self._on_fallback_timeout,
            args=(alert.id,),
        )
        timer.daemon = True

        with self._dispatch_lock:
            self._dispatch_states[alert.id] = _DispatchState(
                alert=alert,
                notified=False,
                timer=timer,
            )
            self._prune_dispatch_states_locked()

        timer.start()

    def _prune_dispatch_states_locked(self) -> None:
        max_entries = (self._alerts.maxlen or 200) * 2
        if len(self._dispatch_states) <= max_entries:
            return
        active_ids = {a.id for a in self._alerts}
        stale_ids = [
            aid
            for aid, state in self._dispatch_states.items()
            if state.notified and aid not in active_ids
        ]
        for aid in stale_ids:
            self._dispatch_states.pop(aid, None)

    def _on_fallback_timeout(self, alert_id: str) -> None:
        self._dispatch_once(alert_id, video_url=None, in_background=False)

    def _dispatch_once(
        self,
        alert_id: str,
        video_url: Optional[str],
        in_background: bool = True,
    ) -> bool:
        """
        Atomically claim outbound notification dispatch for `alert_id`.
        Cancels any pending fallback timer and invokes NotificationService once.
        """
        if not self.side_effects_enabled:
            return False

        with self._dispatch_lock:
            state = self._dispatch_states.get(alert_id)
            if state is None or state.notified:
                return False
            state.notified = True
            timer = state.timer
            state.timer = None
            alert_payload = state.alert.to_dict()

        if timer is not None:
            timer.cancel()

        def _send():
            try:
                NotificationService.send_alert_notification_sync(
                    alert_payload, video_url=video_url
                )
            except Exception as e:
                import traceback
                print(f"[AlertManager] Notification error: {e}")
                traceback.print_exc()

        if in_background:
            threading.Thread(target=_send, daemon=True).start()
        else:
            _send()
        return True

    def cancel_pending_timers(self) -> None:
        """Cancel all active fallback timers (useful for shutdown and tests)."""
        with self._dispatch_lock:
            timers = [
                state.timer
                for state in self._dispatch_states.values()
                if state.timer is not None
            ]
            for state in self._dispatch_states.values():
                state.timer = None
        for timer in timers:
            timer.cancel()

    def notify_video_ready(self, alert_id: str, video_filename: str):
        """Called by Detector when the asynchronous 6s MP4 finishes building."""
        video_path = Path(__file__).parent / "alerts" / video_filename

        # 1. Upload to Supabase Storage if configured
        cloud_url = None
        if self.side_effects_enabled and supabase is not None and video_path.exists():
            try:
                with open(video_path, "rb") as f:
                    # Upload using the alert_id for consistency, keeping the .mp4 extension
                    supabase.storage.from_("alert-videos").upload(
                        video_filename,
                        f.read(),
                        file_options={"content-type": "video/mp4"},
                    )

                # Get the absolute public URL from Supabase
                cloud_url = supabase.storage.from_("alert-videos").get_public_url(
                    video_filename
                )
                print(f"[Supabase] Uploaded video: {cloud_url}")
            except Exception as e:
                print(f"[Supabase] Video upload failed: {e}")

        # 2. Find the alert and update URL
        for a in self._alerts:
            if a.id == alert_id:
                a.video_url = cloud_url if cloud_url else f"/alerts/{video_filename}"

                # 3. Update the alert row in Supabase with the video URL
                if self.side_effects_enabled and supabase is not None:
                    try:
                        supabase.table("alerts").update({
                            "video_url": a.video_url,
                        }).eq("id", a.id).execute()
                        print(f"[Supabase] Updated alert {a.id} with video URL")
                    except Exception as e:
                        print(f"[Supabase] DB Update video_url failed: {e}")

                # 4. Broadcast the update to WebSockets (keeps /alerts/{video_filename} for in-app use)
                for cb in self._callbacks:
                    try:
                        cb({
                            "type": "alert_video_ready",
                            "alert_id": alert_id,
                            "video_url": a.video_url,
                        })
                    except Exception as e:
                        print(f"[AlertManager] Error dispatching ws broadcast: {e}")

                # 5. Dispatch consolidated outbound Email/SMS once (if fallback hasn't fired)
                if self.side_effects_enabled:
                    outbound_video_url = resolve_outbound_video_url(
                        cloud_url=cloud_url,
                        video_filename=video_filename,
                        public_base_url=self._public_base_url,
                    )
                    self._dispatch_once(
                        alert_id,
                        video_url=outbound_video_url,
                        in_background=True,
                    )
                break

    def archive_alert(self, alert_id: str) -> bool:
        """Marks a single alert as archived."""
        if self.side_effects_enabled and supabase is not None:
            try:
                supabase.table("alerts").update({"status": "archived"}).eq("id", alert_id).execute()
            except Exception as e:
                print(f"[Supabase] DB Update failed: {e}")

        for a in self._alerts:
            if a.id == alert_id:
                if not a.archived:
                    a.archived = True
                    return True
                return False
        return True  # Return true even if not in local memory, since we updated cloud

    def archive_all(self):
        """Marks all current alerts as archived."""
        if self.side_effects_enabled and supabase is not None:
            try:
                supabase.table("alerts").update({"status": "archived"}).eq("status", "active").execute()
            except Exception as e:
                print(f"[Supabase] DB Update failed: {e}")

        count = 0
        for a in self._alerts:
            if not a.archived:
                a.archived = True
                count += 1
        return count

    def get_recent(self, limit: int = 50) -> List[dict]:
        # If Supabase is connected, treat it as the source of truth for history
        if supabase is not None:
            try:
                # the javascript client sends limits, let's respect it
                res = (
                    supabase.table("alerts")
                    .select("*")
                    .eq("status", "active")
                    .order("timestamp", desc=True)
                    .limit(limit)
                    .execute()
                )
                if res.data is not None:
                    formatted = []
                    for row in res.data:
                        try:
                            # Parse ISO 8601 string back to float timestamp
                            ts_str = row["timestamp"].replace("Z", "+00:00")
                            ts_float = datetime.fromisoformat(ts_str).timestamp()
                        except Exception:
                            ts_float = 0.0

                        formatted.append({
                            "id": row["id"],
                            "person_id": 0,  # Placeholder
                            "timestamp": ts_float,
                            "timestamp_str": time.strftime("%H:%M:%S", time.localtime(ts_float)),
                            "time_ago": _time_ago(ts_float),
                            "confidence": row["confidence"],
                            "camera_id": row["camera_id"],
                            "description": row["description"],
                            "video_url": row["video_url"],
                            "archived": False,
                            "frame_b64": None,
                        })
                    return formatted
            except Exception as e:
                print(f"[Supabase] DB Fetch failed: {e}")

        # Fallback to local memory
        active = [a for a in self._alerts if not a.archived]
        return [a.to_dict() for a in active[:limit]]

    def get_history(self, limit: int = 500) -> List[dict]:
        """Fetch all alerts including archived ones for the history tab."""
        if supabase is not None:
            try:
                res = (
                    supabase.table("alerts")
                    .select("*")
                    .order("timestamp", desc=True)
                    .limit(limit)
                    .execute()
                )
                if res.data is not None:
                    formatted = []
                    for row in res.data:
                        try:
                            # Parse ISO 8601 string back to float timestamp
                            ts_str = row["timestamp"].replace("Z", "+00:00")
                            ts_float = datetime.fromisoformat(ts_str).timestamp()
                        except Exception:
                            ts_float = 0.0

                        formatted.append({
                            "id": row["id"],
                            "person_id": 0,
                            "timestamp": ts_float,
                            "timestamp_str": time.strftime("%H:%M:%S", time.localtime(ts_float)),
                            "time_ago": _time_ago(ts_float),
                            "confidence": row["confidence"],
                            "camera_id": row["camera_id"],
                            "description": row["description"],
                            "video_url": row["video_url"],
                            "archived": row["status"] == "archived",
                            "frame_b64": None,
                        })
                    return formatted
            except Exception as e:
                print(f"[Supabase] DB History Fetch failed: {e}")

        # Fallback
        return [a.to_dict() for a in self._alerts][:limit]

    @property
    def total_count(self) -> int:
        return self._total_count
