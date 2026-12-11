"""
Alert Manager — stores and manages triggered shoplifting alerts.
"""
import time
import uuid
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import List, Optional
import base64
import numpy as np
import cv2
import os
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote, urlparse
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
    from .notifier import NotificationService, build_dashboard_review_notice
except ImportError:
    # Fallback for direct script execution from backend/ cwd.
    from notifier import NotificationService, build_dashboard_review_notice

ALERT_VIDEOS_BUCKET = "alert-videos"
DEFAULT_ALERT_VIDEO_URL_TTL_SECONDS = 300
ALERTS_DIR = Path(__file__).parent / "alerts"


def _get_signed_url_ttl() -> int:
    raw = os.environ.get("ALERT_VIDEO_URL_TTL_SECONDS", str(DEFAULT_ALERT_VIDEO_URL_TTL_SECONDS))
    try:
        ttl = int(raw)
        if ttl > 0:
            return ttl
    except (TypeError, ValueError):
        pass
    return DEFAULT_ALERT_VIDEO_URL_TTL_SECONDS


def _extract_alert_video_filename(video_ref: str) -> Optional[str]:
    """Extract the alert-videos object name from a stored filename or legacy Supabase URL."""
    ref = video_ref.strip()
    if not ref or ref.startswith("/alerts/"):
        return None

    if "://" not in ref and not ref.startswith("/"):
        return ref.lstrip("/") or None

    parsed = urlparse(ref)
    marker = f"/{ALERT_VIDEOS_BUCKET}/"
    idx = parsed.path.find(marker)
    if idx == -1:
        return None

    object_path = unquote(parsed.path[idx + len(marker):]).lstrip("/")
    return object_path or None


def _local_alert_video_url(video_filename: str) -> Optional[str]:
    safe_name = Path(video_filename).name
    if not safe_name:
        return None
    if (ALERTS_DIR / safe_name).is_file():
        return f"/alerts/{safe_name}"
    return None


def _create_signed_video_url(video_filename: str) -> Optional[str]:
    """Create a short-lived signed URL for an object in the private alert-videos bucket."""
    if supabase is None or not video_filename:
        return None

    ttl = _get_signed_url_ttl()
    try:
        response = supabase.storage.from_(ALERT_VIDEOS_BUCKET).create_signed_url(video_filename, ttl)
    except Exception as e:
        print(f"[Supabase] Signed URL creation failed for {video_filename}: {e}")
        return None

    if isinstance(response, str):
        return response.strip() or None

    if isinstance(response, dict):
        data = response.get("data") if isinstance(response.get("data"), dict) else response
        for key in ("signedURL", "signedUrl", "signed_url"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()

    return None


def resolve_alert_video_url(video_ref: Optional[str]) -> Optional[str]:
    """Resolve a stored object filename or legacy Supabase URL into a playable URL."""
    if not video_ref or not isinstance(video_ref, str):
        return None

    ref = video_ref.strip()
    if not ref:
        return None

    if ref.startswith("/alerts/"):
        return ref

    filename = _extract_alert_video_filename(ref)
    if not filename:
        return ref

    signed_url = _create_signed_video_url(filename)
    if signed_url:
        return signed_url

    return _local_alert_video_url(filename)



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


def _time_ago(ts: float) -> str:
    diff = int(time.time() - ts)
    if diff < 60:
        return f"{diff}s ago"
    elif diff < 3600:
        return f"{diff // 60}m ago"
    else:
        return f"{diff // 3600}h ago"


class AlertManager:
    def __init__(self, max_alerts: int = 200, side_effects_enabled: bool = True):
        self._alerts: deque[Alert] = deque(maxlen=max_alerts)
        self._total_count = 0
        self._callbacks = []  # async callbacks for WebSocket push
        # Per-person cooldown: don't re-alert for same person within N seconds
        self._last_alert_time: dict[int, float] = {}
        self.cooldown_seconds = 60  # increased to prevent rapid repeat alerts
        self.side_effects_enabled = side_effects_enabled

    def register_callback(self, cb):
        self._callbacks.append(cb)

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
                timestamp_iso = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(now))
                supabase.table("alerts").insert({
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
        for cb in self._callbacks:
            try:
                cb(alert.to_dict())
            except Exception:
                pass

        # Send SMS & Email immediately (don't wait for video clip)
        if self.side_effects_enabled:
            import threading
            threading.Thread(
                target=self._send_notification_sync,
                args=(alert,),
                daemon=True
            ).start()

        return alert

    def _send_notification_sync(self, alert: "Alert"):
        """Fire-and-forget email+SMS on a background thread — fully synchronous."""
        try:
            camera = alert.camera_id
            confidence = alert.confidence
            desc = alert.description

            subject = f"🚨 HIGH ALERT: {camera} - SentryAI 🚨"

            body = f"SENTRY-AI LOSS PREVENTION ALERT\n"
            body += f"Location: {camera}\n"
            body += f"Action: {desc}\n"
            body += f"Confidence: {int(confidence * 100)}%\n"
            body += f"\n{build_dashboard_review_notice()}\n"
            body += "\nPlease review immediately."

            # Call the synchronous methods directly — no asyncio needed
            NotificationService._send_email_sync(subject, body)
            NotificationService._send_sms_sync(body)
        except Exception as e:
            import traceback
            print(f"[AlertManager] Notification error: {e}")
            traceback.print_exc()

    def notify_video_ready(self, alert_id: str, video_filename: str):
        """Called by Detector when the asynchronous 6s MP4 finishes building."""
        video_path = ALERTS_DIR / video_filename

        # 1. Upload to private Supabase Storage bucket if configured
        uploaded_to_supabase = False
        if self.side_effects_enabled and supabase is not None and video_path.exists():
            try:
                with open(video_path, "rb") as f:
                    supabase.storage.from_(ALERT_VIDEOS_BUCKET).upload(
                        video_filename,
                        f.read(),
                        file_options={"content-type": "video/mp4"},
                    )
                uploaded_to_supabase = True
                print(f"[Supabase] Uploaded private alert video: {video_filename}")
            except Exception as e:
                print(f"[Supabase] Video upload failed: {e}")

        stored_video_ref = video_filename if uploaded_to_supabase else f"/alerts/{video_filename}"
        playable_url = (
            resolve_alert_video_url(video_filename)
            if uploaded_to_supabase
            else f"/alerts/{video_filename}"
        )

        # 2. Find the alert and update URL
        for a in self._alerts:
            if a.id == alert_id:
                a.video_url = playable_url

                # 3. Update the alert row in Supabase with the object filename (not a public URL)
                if self.side_effects_enabled and supabase is not None:
                    try:
                        supabase.table("alerts").update({
                            "video_url": stored_video_ref,
                        }).eq("id", a.id).execute()
                        print(f"[Supabase] Updated alert {a.id} with video reference")
                    except Exception as e:
                        print(f"[Supabase] DB Update video_url failed: {e}")

                # 4. Broadcast the playable URL to authenticated WebSocket clients
                for cb in self._callbacks:
                    try:
                        cb({
                            "type": "alert_video_ready",
                            "alert_id": alert_id,
                            "video_url": playable_url
                        })
                    except Exception as e:
                        print(f"[AlertManager] Error dispatching ws broadcast: {e}")

                # 5. Dispatch follow-up Email & SMS without embedding video URLs
                if self.side_effects_enabled:
                    try:
                        subject = f"📹 Incident Video Ready: {a.camera_id} - SentryAI"
                        body = f"SENTRY-AI INCIDENT VIDEO AVAILABLE\n"
                        body += f"Description: {a.description}\n"
                        body += f"Confidence: {int(a.confidence * 100)}%\n"
                        body += f"\n{build_dashboard_review_notice()}\n"
                        body += "\nPlease review immediately."

                        import threading
                        threading.Thread(
                            target=lambda: (
                                NotificationService._send_email_sync(subject, body),
                                NotificationService._send_sms_sync(body),
                            ),
                            daemon=True,
                        ).start()
                    except Exception as e:
                        print(f"[AlertManager] Error dispatching outbound hooks: {e}")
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
        return True # Return true even if not in local memory, since we updated cloud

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
                res = supabase.table("alerts").select("*").eq("status", "active").order("timestamp", desc=True).limit(limit).execute()
                if res.data is not None:
                    formatted = []
                    for row in res.data:
                        try:
                            # Parse ISO 8601 string back to float timestamp
                            ts_str = row["timestamp"].replace("Z", "+00:00")
                            ts_float = datetime.fromisoformat(ts_str).timestamp()
                        except:
                            ts_float = 0.0

                        formatted.append({
                            "id": row["id"],
                            "person_id": 0, # Placeholder
                            "timestamp": ts_float,
                            "timestamp_str": time.strftime("%H:%M:%S", time.localtime(ts_float)),
                            "time_ago": _time_ago(ts_float),
                            "confidence": row["confidence"],
                            "camera_id": row["camera_id"],
                            "description": row["description"],
                            "video_url": resolve_alert_video_url(row.get("video_url")),
                            "archived": False,
                            "frame_b64": None
                        })
                    return formatted
            except Exception as e:
                print(f"[Supabase] DB Fetch failed: {e}")

        # Fallback to local memory
        active = [a for a in self._alerts if not a.archived]
        results = []
        for a in active[:limit]:
            d = a.to_dict()
            if d.get("video_url"):
                d["video_url"] = resolve_alert_video_url(d["video_url"])
            results.append(d)
        return results

    def get_history(self, limit: int = 500) -> List[dict]:
        """Fetch all alerts including archived ones for the history tab."""
        if supabase is not None:
            try:
                res = supabase.table("alerts").select("*").order("timestamp", desc=True).limit(limit).execute()
                if res.data is not None:
                    formatted = []
                    for row in res.data:
                        try:
                            # Parse ISO 8601 string back to float timestamp
                            ts_str = row["timestamp"].replace("Z", "+00:00")
                            ts_float = datetime.fromisoformat(ts_str).timestamp()
                        except:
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
                            "video_url": resolve_alert_video_url(row.get("video_url")),
                            "archived": row["status"] == "archived",
                            "frame_b64": None
                        })
                    return formatted
            except Exception as e:
                print(f"[Supabase] DB History Fetch failed: {e}")
        
        # Fallback
        results = []
        for a in list(self._alerts)[:limit]:
            d = a.to_dict()
            if d.get("video_url"):
                d["video_url"] = resolve_alert_video_url(d["video_url"])
            results.append(d)
        return results

    @property
    def total_count(self) -> int:
        return self._total_count
