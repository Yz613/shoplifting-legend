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


UNREVIEWED_DISPOSITION = "unreviewed"
VALID_DISPOSITIONS = ("confirmed_theft", "deterred", "false_positive")
ALL_DISPOSITIONS = (UNREVIEWED_DISPOSITION, *VALID_DISPOSITIONS)

DISPOSITION_TRAINING_MAP = {
    "confirmed_theft": {"actual_label": "shoplifting", "outcome": "TP"},
    "deterred": {"actual_label": "shoplifting", "outcome": "TP"},
    "false_positive": {"actual_label": "normal", "outcome": "FP"},
}


def _parse_iso_datetime(value: str, *, end_of_day_if_date_only: bool = False) -> float:
    """Parse an ISO-8601 date or datetime string into a UTC Unix timestamp."""
    raw = value.strip()
    if not raw:
        raise ValueError("Empty date filter")
    is_date_only = len(raw) == 10 and raw[4] == "-" and raw[7] == "-"
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if is_date_only and end_of_day_if_date_only:
        dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999)
    return dt.timestamp()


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
    disposition: str = UNREVIEWED_DISPOSITION
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[str] = None
    review_note: Optional[str] = None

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
                    "status": "active",
                    "disposition": alert.disposition,
                    "reviewed_by": alert.reviewed_by,
                    "reviewed_at": alert.reviewed_at,
                    "review_note": alert.review_note,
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

    def _format_supabase_row(self, row: dict, *, archived: Optional[bool] = None) -> dict:
        try:
            ts_str = row["timestamp"].replace("Z", "+00:00")
            ts_float = datetime.fromisoformat(ts_str).timestamp()
        except Exception:
            ts_float = 0.0

        is_archived = archived if archived is not None else (row.get("status") == "archived")
        return {
            "id": row["id"],
            "person_id": row.get("person_id", 0) or 0,
            "timestamp": ts_float,
            "timestamp_str": time.strftime("%H:%M:%S", time.localtime(ts_float)),
            "time_ago": _time_ago(ts_float),
            "confidence": row["confidence"],
            "camera_id": row["camera_id"],
            "description": row["description"],
            "video_url": row.get("video_url"),
            "archived": is_archived,
            "frame_b64": None,
            "disposition": row.get("disposition") or UNREVIEWED_DISPOSITION,
            "reviewed_by": row.get("reviewed_by"),
            "reviewed_at": row.get("reviewed_at"),
            "review_note": row.get("review_note"),
        }

    def set_disposition(
        self,
        alert_id: str,
        disposition: str,
        reviewed_by: Optional[str] = None,
        review_note: Optional[str] = None,
    ) -> Optional[dict]:
        """Record or update an operator disposition verdict and archive the alert."""
        if disposition not in VALID_DISPOSITIONS:
            raise ValueError(
                f"Invalid disposition '{disposition}'. Expected one of: {', '.join(VALID_DISPOSITIONS)}"
            )

        cleaned_note = review_note.strip() if isinstance(review_note, str) else None
        if cleaned_note == "":
            cleaned_note = None

        reviewed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        supabase_updated_row = None
        if self.side_effects_enabled and supabase is not None:
            try:
                res = supabase.table("alerts").update({
                    "status": "archived",
                    "disposition": disposition,
                    "reviewed_by": reviewed_by,
                    "reviewed_at": reviewed_at,
                    "review_note": cleaned_note,
                }).eq("id", alert_id).execute()
                if getattr(res, "data", None):
                    supabase_updated_row = res.data[0]
            except Exception as e:
                print(f"[Supabase] DB Disposition Update failed: {e}")

        for a in self._alerts:
            if a.id == alert_id:
                a.archived = True
                a.disposition = disposition
                a.reviewed_by = reviewed_by
                a.reviewed_at = reviewed_at
                a.review_note = cleaned_note
                return a.to_dict()

        if supabase_updated_row is not None:
            return self._format_supabase_row(supabase_updated_row, archived=True)

        return None

    def archive_alert(self, alert_id: str) -> bool:
        """Marks a single alert as archived (backward compatible with unreviewed disposition)."""
        if self.side_effects_enabled and supabase is not None:
            try:
                supabase.table("alerts").update({
                    "status": "archived",
                    "disposition": UNREVIEWED_DISPOSITION,
                }).eq("id", alert_id).execute()
            except Exception as e:
                print(f"[Supabase] DB Update failed: {e}")

        for a in self._alerts:
            if a.id == alert_id:
                if not a.disposition:
                    a.disposition = UNREVIEWED_DISPOSITION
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
                    return [self._format_supabase_row(row) for row in res.data]
            except Exception as e:
                print(f"[Supabase] DB History Fetch failed: {e}")

        # Fallback
        return [a.to_dict() for a in self._alerts][:limit]

    def export_labeled_alerts(
        self,
        disposition: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        include_thumbnails: bool = False,
        limit: int = 10000,
    ) -> List[dict]:
        """Return labeled alerts formatted for hard-case retraining exports."""
        if disposition is not None and disposition not in VALID_DISPOSITIONS:
            raise ValueError(
                f"Invalid disposition filter '{disposition}'. Expected one of: {', '.join(VALID_DISPOSITIONS)}"
            )

        start_ts = _parse_iso_datetime(start_date, end_of_day_if_date_only=False) if start_date else None
        end_ts = _parse_iso_datetime(end_date, end_of_day_if_date_only=True) if end_date else None

        history = self.get_history(limit=limit)
        exported: List[dict] = []
        for item in history:
            item_disp = item.get("disposition") or UNREVIEWED_DISPOSITION
            if item_disp not in VALID_DISPOSITIONS:
                continue
            if disposition and item_disp != disposition:
                continue

            ts = float(item.get("timestamp") or 0.0)
            if start_ts is not None and ts < start_ts:
                continue
            if end_ts is not None and ts > end_ts:
                continue

            training_meta = DISPOSITION_TRAINING_MAP[item_disp]
            video_url = item.get("video_url") or ""
            record = {
                "alert_id": item.get("id", ""),
                "video_url": video_url,
                "video_path": video_url,
                "camera_id": item.get("camera_id", ""),
                "person_id": item.get("person_id", 0),
                "confidence": item.get("confidence", 0.0),
                "description": item.get("description", ""),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts)) if ts else "",
                "disposition": item_disp,
                "actual_label": training_meta["actual_label"],
                "outcome": training_meta["outcome"],
                "reviewed_by": item.get("reviewed_by") or "",
                "reviewed_at": item.get("reviewed_at") or "",
                "review_note": item.get("review_note") or "",
            }
            if include_thumbnails:
                record["frame_b64"] = item.get("frame_b64") or ""
            exported.append(record)

        return exported

    @property
    def total_count(self) -> int:
        return self._total_count
