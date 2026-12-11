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


VALID_DECISIONS = ("pending", "confirmed_theft", "false_positive", "dismissed")
TRIAGE_DECISIONS = ("confirmed_theft", "false_positive", "dismissed")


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
    decision: str = "pending"
    notes: str = ""
    triaged_by: Optional[str] = None
    triaged_at: Optional[str] = None

    def to_dict(self):
        d = asdict(self)
        d["timestamp_str"] = time.strftime("%H:%M:%S", time.localtime(self.timestamp))
        d["timestamp_iso"] = datetime.fromtimestamp(self.timestamp, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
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
                    "decision": alert.decision,
                    "notes": alert.notes,
                    "triaged_by": alert.triaged_by,
                    "triaged_at": alert.triaged_at,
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
            NotificationService._send_expo_push_sync(alert.to_dict())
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

    def triage_alert(
        self,
        alert_id: str,
        decision: str,
        notes: str = "",
        triaged_by: Optional[str] = None,
    ) -> Optional[dict]:
        """Record a triage decision and optional notes for a single alert."""
        if decision not in TRIAGE_DECISIONS:
            raise ValueError(f"Invalid triage decision: {decision}")

        triaged_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        clean_notes = (notes or "").strip()

        supabase_updated = False
        if self.side_effects_enabled and supabase is not None:
            try:
                supabase.table("alerts").update({
                    "status": "archived",
                    "decision": decision,
                    "notes": clean_notes,
                    "triaged_by": triaged_by,
                    "triaged_at": triaged_at,
                }).eq("id", alert_id).execute()
                supabase_updated = True
            except Exception as e:
                print(f"[Supabase] DB Triage Update failed: {e}")

        for a in self._alerts:
            if a.id == alert_id:
                a.decision = decision
                a.notes = clean_notes
                a.triaged_by = triaged_by
                a.triaged_at = triaged_at
                a.archived = True
                return a.to_dict()

        if supabase_updated:
            return {
                "id": alert_id,
                "decision": decision,
                "notes": clean_notes,
                "triaged_by": triaged_by,
                "triaged_at": triaged_at,
                "archived": True,
            }
        return None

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
                            "person_id": row.get("person_id", 0),
                            "timestamp": ts_float,
                            "timestamp_str": time.strftime("%H:%M:%S", time.localtime(ts_float)),
                            "timestamp_iso": datetime.fromtimestamp(ts_float, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if ts_float else "",
                            "time_ago": _time_ago(ts_float),
                            "confidence": row["confidence"],
                            "camera_id": row["camera_id"],
                            "description": row["description"],
                            "video_url": row["video_url"],
                            "archived": False,
                            "decision": row.get("decision") or "pending",
                            "notes": row.get("notes") or "",
                            "triaged_by": row.get("triaged_by"),
                            "triaged_at": row.get("triaged_at"),
                            "frame_b64": None
                        })
                    return formatted
            except Exception as e:
                print(f"[Supabase] DB Fetch failed: {e}")

        # Fallback to local memory
        active = [a for a in self._alerts if not a.archived]
        return [a.to_dict() for a in active[:limit]]

    @staticmethod
    def _parse_filter_timestamp(value: Optional[str], end_of_day: bool = False) -> Optional[float]:
        if not value:
            return None
        raw = value.strip()
        if not raw:
            return None
        try:
            if len(raw) == 10:  # YYYY-MM-DD
                dt = datetime.strptime(raw, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                if end_of_day:
                    dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999)
                return dt.timestamp()
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None

    @classmethod
    def _filter_alert_dicts(
        cls,
        alerts: List[dict],
        camera_id: Optional[str] = None,
        decision: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        q: Optional[str] = None,
    ) -> List[dict]:
        cam_filter = camera_id.strip().lower() if camera_id and camera_id.strip() else None
        dec_filter = decision.strip().lower() if decision and decision.strip() else None
        q_filter = q.strip().lower() if q and q.strip() else None
        from_ts = cls._parse_filter_timestamp(date_from, end_of_day=False)
        to_ts = cls._parse_filter_timestamp(date_to, end_of_day=True)

        filtered = []
        for item in alerts:
            if cam_filter and (item.get("camera_id") or "").lower() != cam_filter:
                continue
            item_decision = (item.get("decision") or ("dismissed" if item.get("archived") else "pending")).lower()
            if dec_filter and item_decision != dec_filter:
                continue
            item_ts = float(item.get("timestamp") or 0.0)
            if from_ts is not None and item_ts < from_ts:
                continue
            if to_ts is not None and item_ts > to_ts:
                continue
            if q_filter:
                haystack = " ".join([
                    str(item.get("description") or ""),
                    str(item.get("camera_id") or ""),
                    str(item.get("notes") or ""),
                    str(item.get("triaged_by") or ""),
                    str(item_decision),
                    str(item.get("id") or ""),
                ]).lower()
                if q_filter not in haystack:
                    continue
            filtered.append(item)
        return filtered

    def get_history(
        self,
        limit: int = 500,
        camera_id: Optional[str] = None,
        decision: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        q: Optional[str] = None,
    ) -> List[dict]:
        """Fetch all alerts including archived/triaged ones for the history tab with optional filters."""
        if supabase is not None:
            try:
                query = supabase.table("alerts").select("*")
                if camera_id and camera_id.strip():
                    query = query.eq("camera_id", camera_id.strip())
                if decision and decision.strip():
                    query = query.eq("decision", decision.strip())
                res = query.order("timestamp", desc=True).limit(limit).execute()
                if res.data is not None:
                    formatted = []
                    for row in res.data:
                        try:
                            # Parse ISO 8601 string back to float timestamp
                            ts_str = row["timestamp"].replace("Z", "+00:00")
                            ts_float = datetime.fromisoformat(ts_str).timestamp()
                        except Exception:
                            ts_float = 0.0

                        is_archived = row.get("status") == "archived"
                        row_decision = row.get("decision") or ("dismissed" if is_archived else "pending")
                        formatted.append({
                            "id": row["id"],
                            "person_id": row.get("person_id", 0),
                            "timestamp": ts_float,
                            "timestamp_str": time.strftime("%H:%M:%S", time.localtime(ts_float)),
                            "timestamp_iso": datetime.fromtimestamp(ts_float, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if ts_float else "",
                            "time_ago": _time_ago(ts_float),
                            "confidence": row["confidence"],
                            "camera_id": row["camera_id"],
                            "description": row["description"],
                            "video_url": row["video_url"],
                            "archived": is_archived,
                            "decision": row_decision,
                            "notes": row.get("notes") or "",
                            "triaged_by": row.get("triaged_by"),
                            "triaged_at": row.get("triaged_at"),
                            "frame_b64": None
                        })
                    return self._filter_alert_dicts(
                        formatted,
                        camera_id=camera_id,
                        decision=decision,
                        date_from=date_from,
                        date_to=date_to,
                        q=q,
                    )[:limit]
            except Exception as e:
                print(f"[Supabase] DB History Fetch failed: {e}")

        # Fallback to in-memory alerts
        all_dicts = [a.to_dict() for a in self._alerts]
        return self._filter_alert_dicts(
            all_dicts,
            camera_id=camera_id,
            decision=decision,
            date_from=date_from,
            date_to=date_to,
            q=q,
        )[:limit]

    @property
    def total_count(self) -> int:
        return self._total_count
