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
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv

VALID_DISPOSITIONS = ("confirmed_theft", "false_positive", "needs_followup")

DISPOSITION_EXPORT_MAP = {
    "false_positive": {"actual_label": "normal", "outcome": "FP"},
    "confirmed_theft": {"actual_label": "shoplifting", "outcome": "TP"},
    "needs_followup": {"actual_label": "unknown", "outcome": "REVIEW"},
}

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
    disposition: Optional[str] = None
    review_notes: Optional[str] = None
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[str] = None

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
                
                # 5. Dispatch follow-up Email with video link
                if self.side_effects_enabled:
                    try:
                        subject = f"📹 Incident Video Ready: {a.camera_id} - SentryAI"
                        body = f"SENTRY-AI INCIDENT VIDEO AVAILABLE\n"
                        body += f"Description: {a.description}\n"
                        body += f"Confidence: {int(a.confidence * 100)}%\n"
                        body += f"\nReview Video:\n{a.video_url}\n"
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

    def record_disposition(
        self,
        alert_id: str,
        disposition: str,
        review_notes: Optional[str] = None,
        reviewed_by: Optional[str] = None,
    ) -> dict:
        """Records a structured operator disposition, optional notes, and reviewer attribution."""
        if disposition not in VALID_DISPOSITIONS:
            raise ValueError(f"Invalid disposition '{disposition}'. Must be one of: {', '.join(VALID_DISPOSITIONS)}")

        clean_notes = review_notes.strip() if isinstance(review_notes, str) else None
        if clean_notes == "":
            clean_notes = None
        if clean_notes and len(clean_notes) > 2000:
            clean_notes = clean_notes[:2000]

        reviewed_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        reviewer = reviewed_by.strip() if isinstance(reviewed_by, str) and reviewed_by.strip() else None

        if self.side_effects_enabled and supabase is not None:
            try:
                supabase.table("alerts").update({
                    "status": "archived",
                    "disposition": disposition,
                    "review_notes": clean_notes,
                    "reviewed_by": reviewer,
                    "reviewed_at": reviewed_at,
                }).eq("id", alert_id).execute()
            except Exception as e:
                print(f"[Supabase] DB Disposition Update failed: {e}")

        for a in self._alerts:
            if a.id == alert_id:
                a.archived = True
                a.disposition = disposition
                a.review_notes = clean_notes
                a.reviewed_by = reviewer
                a.reviewed_at = reviewed_at
                return a.to_dict()

        return {
            "id": alert_id,
            "archived": True,
            "disposition": disposition,
            "review_notes": clean_notes,
            "reviewed_by": reviewer,
            "reviewed_at": reviewed_at,
        }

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

    def _format_supabase_row(self, row: dict, archived: bool) -> dict:
        try:
            ts_str = row["timestamp"].replace("Z", "+00:00")
            ts_float = datetime.fromisoformat(ts_str).timestamp()
        except Exception:
            ts_float = 0.0

        return {
            "id": row["id"],
            "person_id": row.get("person_id", 0),
            "timestamp": ts_float,
            "timestamp_str": time.strftime("%H:%M:%S", time.localtime(ts_float)),
            "time_ago": _time_ago(ts_float),
            "confidence": row["confidence"],
            "camera_id": row["camera_id"],
            "description": row["description"],
            "video_url": row.get("video_url"),
            "archived": archived,
            "disposition": row.get("disposition"),
            "review_notes": row.get("review_notes"),
            "reviewed_by": row.get("reviewed_by"),
            "reviewed_at": row.get("reviewed_at"),
            "frame_b64": None,
        }

    def get_recent(self, limit: int = 50) -> List[dict]:
        # If Supabase is connected, treat it as the source of truth for history
        if supabase is not None:
            try:
                # the javascript client sends limits, let's respect it
                res = supabase.table("alerts").select("*").eq("status", "active").order("timestamp", desc=True).limit(limit).execute()
                if res.data is not None:
                    return [self._format_supabase_row(row, archived=False) for row in res.data]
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
                    return [
                        self._format_supabase_row(row, archived=(row.get("status") == "archived"))
                        for row in res.data
                    ]
            except Exception as e:
                print(f"[Supabase] DB History Fetch failed: {e}")
        
        # Fallback
        return [a.to_dict() for a in self._alerts][:limit]

    def get_hard_case_export(
        self,
        dispositions: Optional[List[str]] = None,
        camera_id: Optional[str] = None,
        limit: int = 500,
        exported_by: Optional[str] = None,
    ) -> dict:
        """Builds a training feedback manifest from operator-reviewed alerts."""
        target_dispositions = dispositions or ["false_positive", "confirmed_theft"]
        for d in target_dispositions:
            if d not in VALID_DISPOSITIONS:
                raise ValueError(f"Invalid disposition '{d}'. Must be one of: {', '.join(VALID_DISPOSITIONS)}")

        history = self.get_history(limit=limit)
        exported_alerts = []
        for item in history:
            disp = item.get("disposition")
            if disp not in target_dispositions:
                continue
            if camera_id and camera_id != "all" and item.get("camera_id") != camera_id:
                continue

            mapping = DISPOSITION_EXPORT_MAP[disp]
            video_url = item.get("video_url")
            local_video_path = None
            if isinstance(video_url, str) and video_url.startswith("/alerts/"):
                local_video_path = str(Path("backend") / "alerts" / Path(video_url).name)

            exported_alerts.append({
                "id": item.get("id"),
                "camera_id": item.get("camera_id"),
                "description": item.get("description"),
                "confidence": item.get("confidence"),
                "timestamp": item.get("timestamp"),
                "disposition": disp,
                "actual_label": mapping["actual_label"],
                "outcome": mapping["outcome"],
                "review_notes": item.get("review_notes"),
                "reviewed_by": item.get("reviewed_by"),
                "reviewed_at": item.get("reviewed_at"),
                "video_url": video_url,
                "local_video_path": local_video_path,
            })

        return {
            "schema_version": "1.0",
            "exported_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "exported_by": exported_by,
            "dispositions": list(target_dispositions),
            "camera_id": camera_id or "all",
            "total_alerts": len(exported_alerts),
            "alerts": exported_alerts,
        }

    @property
    def total_count(self) -> int:
        return self._total_count
