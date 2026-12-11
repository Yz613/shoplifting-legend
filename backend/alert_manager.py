"""
Alert Manager — stores and manages triggered shoplifting alerts.
"""
import queue
import threading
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
        self._lock = threading.Lock()
        self._alerts: deque[Alert] = deque(maxlen=max_alerts)
        self._total_count = 0
        self._callbacks = []  # async callbacks for WebSocket push
        # Per-person cooldown: don't re-alert for same person within N seconds
        self._last_alert_time: dict[int, float] = {}
        self.cooldown_seconds = 60  # increased to prevent rapid repeat alerts
        self.side_effects_enabled = side_effects_enabled
        # Dedicated single-thread FIFO persistence worker for non-blocking Supabase inserts
        self._db_queue: queue.Queue = queue.Queue()
        self._db_worker: Optional[threading.Thread] = None
        self._pending_inserts: dict[str, threading.Event] = {}

    def _ensure_db_worker_locked(self):
        if self._db_worker is None or not self._db_worker.is_alive():
            self._db_worker = threading.Thread(
                target=self._db_worker_loop,
                name="alert-manager-db-worker",
                daemon=True,
            )
            self._db_worker.start()

    def _db_worker_loop(self):
        while True:
            item = self._db_queue.get()
            if item is None:
                self._db_queue.task_done()
                break
            fn, done_event = item
            try:
                fn()
            except Exception as e:
                print(f"[AlertManager] Persistence worker error: {e}")
            finally:
                if done_event is not None:
                    done_event.set()
                self._db_queue.task_done()

    def _enqueue_insert(self, alert: Alert, timestamp: float):
        done_event = threading.Event()
        with self._lock:
            self._pending_inserts[alert.id] = done_event
            self._ensure_db_worker_locked()

        def _do_insert():
            try:
                if supabase is not None:
                    timestamp_iso = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(timestamp))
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
            finally:
                with self._lock:
                    if self._pending_inserts.get(alert.id) is done_event:
                        self._pending_inserts.pop(alert.id, None)

        self._db_queue.put((_do_insert, done_event))

    def _wait_for_pending_insert(self, alert_id: str):
        with self._lock:
            event = self._pending_inserts.get(alert_id)
        if event is not None:
            event.wait()

    def _wait_for_all_pending_inserts(self):
        with self._lock:
            events = list(self._pending_inserts.values())
        for event in events:
            event.wait()

    def register_callback(self, cb):
        with self._lock:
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
        with self._lock:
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
        with self._lock:
            self._alerts.appendleft(alert)
            self._total_count += 1
            callbacks = list(self._callbacks)

        # Notify all WebSocket listeners immediately before persistence I/O
        alert_dict = alert.to_dict()
        for cb in callbacks:
            try:
                cb(alert_dict)
            except Exception:
                pass

        # Queue Supabase insert on dedicated FIFO worker so frame processing never stalls
        if self.side_effects_enabled and supabase is not None:
            self._enqueue_insert(alert, now)

        # Send SMS & Email immediately (don't wait for video clip)
        if self.side_effects_enabled:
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

            if alert.video_url:
                body += f"\nReview Incident Video:\n{alert.video_url}\n"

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

        # 2. Find the alert and update URL under lock
        video_url = cloud_url if cloud_url else f"/alerts/{video_filename}"
        matched = None
        callbacks = []
        with self._lock:
            for a in self._alerts:
                if a.id == alert_id:
                    a.video_url = video_url
                    matched = (a.id, a.camera_id, a.description, a.confidence, a.video_url)
                    callbacks = list(self._callbacks)
                    break

        if matched is None:
            return

        matched_id, camera_id, description, confidence, matched_video_url = matched

        # 3. Update the alert row in Supabase with the video URL after any queued insert finishes
        if self.side_effects_enabled and supabase is not None:
            self._wait_for_pending_insert(alert_id)
            try:
                supabase.table("alerts").update({
                    "video_url": matched_video_url,
                }).eq("id", matched_id).execute()
                print(f"[Supabase] Updated alert {matched_id} with video URL")
            except Exception as e:
                print(f"[Supabase] DB Update video_url failed: {e}")

        # 4. Broadcast the update to WebSockets
        for cb in callbacks:
            try:
                cb({
                    "type": "alert_video_ready",
                    "alert_id": alert_id,
                    "video_url": matched_video_url
                })
            except Exception as e:
                print(f"[AlertManager] Error dispatching ws broadcast: {e}")

        # 5. Dispatch follow-up Email with video link
        if self.side_effects_enabled:
            try:
                subject = f"📹 Incident Video Ready: {camera_id} - SentryAI"
                body = f"SENTRY-AI INCIDENT VIDEO AVAILABLE\n"
                body += f"Description: {description}\n"
                body += f"Confidence: {int(confidence * 100)}%\n"
                body += f"\nReview Video:\n{matched_video_url}\n"
                body += "\nPlease review immediately."

                threading.Thread(
                    target=lambda: (
                        NotificationService._send_email_sync(subject, body),
                        NotificationService._send_sms_sync(body),
                    ),
                    daemon=True,
                ).start()
            except Exception as e:
                print(f"[AlertManager] Error dispatching outbound hooks: {e}")

    def archive_alert(self, alert_id: str) -> bool:
        """Marks a single alert as archived."""
        if self.side_effects_enabled and supabase is not None:
            self._wait_for_pending_insert(alert_id)
            try:
                supabase.table("alerts").update({"status": "archived"}).eq("id", alert_id).execute()
            except Exception as e:
                print(f"[Supabase] DB Update failed: {e}")

        with self._lock:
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
            self._wait_for_all_pending_inserts()
            try:
                supabase.table("alerts").update({"status": "archived"}).eq("status", "active").execute()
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
        with self._lock:
            active = [a.to_dict() for a in self._alerts if not a.archived]
        return active[:limit]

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
        with self._lock:
            alerts = [a.to_dict() for a in self._alerts]
        return alerts[:limit]

    @property
    def total_count(self) -> int:
        with self._lock:
            return self._total_count
