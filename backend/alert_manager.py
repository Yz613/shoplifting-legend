"""
Alert Manager — stores and manages triggered shoplifting alerts.
"""
import time
import threading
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
    from .notifier import NotificationService
except ImportError:
    # Fallback for direct script execution from backend/ cwd.
    from notifier import NotificationService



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
    email_sent: bool = False
    sms_sent: bool = False

    def to_dict(self):
        d = asdict(self)
        d.pop("email_sent", None)
        d.pop("sms_sent", None)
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
        email_fallback_delay_seconds: float = 15.0,
    ):
        self._alerts: deque[Alert] = deque(maxlen=max_alerts)
        self._total_count = 0
        self._callbacks = []  # async callbacks for WebSocket push
        # Per-person cooldown: don't re-alert for same person within N seconds
        self._last_alert_time: dict[int, float] = {}
        self.cooldown_seconds = 60  # increased to prevent rapid repeat alerts
        self.side_effects_enabled = side_effects_enabled
        self.email_fallback_delay_seconds = email_fallback_delay_seconds
        self._notification_lock = threading.Lock()
        self._email_fallback_timers: dict[str, threading.Timer] = {}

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

        # Send SMS immediately once and schedule fallback email until video clip is ready
        if self.side_effects_enabled:
            self._dispatch_sms_async(alert)
            self._schedule_email_fallback(alert)

        return alert

    def _dispatch_sms_async(self, alert: "Alert"):
        """Dispatch SMS at most once per alert on a background daemon thread."""
        with self._notification_lock:
            if alert.sms_sent:
                return
            alert.sms_sent = True

        threading.Thread(
            target=self._send_sms_notification,
            args=(alert,),
            daemon=True,
        ).start()

    def _send_sms_notification(self, alert: "Alert"):
        try:
            _, body = NotificationService.format_alert_message(
                alert.to_dict(),
                video_url=None,
            )
            NotificationService._send_sms_sync(body)
        except Exception as e:
            import traceback
            print(f"[AlertManager] SMS notification error: {e}")
            traceback.print_exc()

    def _schedule_email_fallback(self, alert: "Alert"):
        """Schedule a fallback email in case notify_video_ready never arrives."""
        timer = threading.Timer(
            self.email_fallback_delay_seconds,
            self._send_email_fallback,
            args=(alert,),
        )
        timer.daemon = True
        with self._notification_lock:
            if alert.email_sent:
                return
            existing = self._email_fallback_timers.pop(alert.id, None)
            if existing is not None:
                existing.cancel()
            self._email_fallback_timers[alert.id] = timer
        timer.start()

    def _send_email_fallback(self, alert: "Alert"):
        """Fallback timer callback: send email once without a video link."""
        with self._notification_lock:
            self._email_fallback_timers.pop(alert.id, None)
            if alert.email_sent:
                return
            alert.email_sent = True

        self._send_email_notification(alert, video_url=None)

    def _dispatch_email_async(self, alert: "Alert", video_url: Optional[str]):
        """Cancel any fallback timer and dispatch email at most once per alert."""
        with self._notification_lock:
            timer = self._email_fallback_timers.pop(alert.id, None)
            if timer is not None:
                timer.cancel()
            if alert.email_sent:
                return
            alert.email_sent = True

        threading.Thread(
            target=self._send_email_notification,
            args=(alert, video_url),
            daemon=True,
        ).start()

    def _send_email_notification(self, alert: "Alert", video_url: Optional[str]):
        try:
            subject, body = NotificationService.format_alert_message(
                alert.to_dict(),
                video_url=video_url,
            )
            NotificationService._send_email_sync(subject, body)
        except Exception as e:
            import traceback
            print(f"[AlertManager] Email notification error: {e}")
            traceback.print_exc()

    def notify_video_ready(self, alert_id: str, video_filename: str):
        """Called by Detector when the asynchronous 6s MP4 finishes building."""
        video_path = Path(__file__).parent / "alerts" / video_filename
        
        # 1. Upload to Supabase Storage if configured
        cloud_url = None
        if self.side_effects_enabled and supabase is not None and video_path.exists():
            try:
                with open(video_path, "rb") as f:
                    # Upload using the alert_id for consistency, keeping the .mp4 extension
                    supabase.storage.from_("alert-videos").upload(video_filename, f.read(), file_options={"content-type": "video/mp4"})
                
                # Get the absolute public URL from Supabase
                cloud_url = supabase.storage.from_("alert-videos").get_public_url(video_filename)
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

                # 4. Broadcast the update to WebSockets
                for cb in self._callbacks:
                    try:
                        cb({
                            "type": "alert_video_ready",
                            "alert_id": alert_id,
                            "video_url": a.video_url
                        })
                    except Exception as e:
                        print(f"[AlertManager] Error dispatching ws broadcast: {e}")
                
                # 5. Cancel fallback timer and dispatch Email once with resolved video link
                if self.side_effects_enabled:
                    try:
                        self._dispatch_email_async(a, a.video_url)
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
                            "video_url": row["video_url"],
                            "archived": False,
                            "frame_b64": None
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
                            "video_url": row["video_url"],
                            "archived": row["status"] == "archived",
                            "frame_b64": None
                        })
                    return formatted
            except Exception as e:
                print(f"[Supabase] DB History Fetch failed: {e}")
        
        # Fallback
        return [a.to_dict() for a in self._alerts][:limit]

    @property
    def total_count(self) -> int:
        return self._total_count
