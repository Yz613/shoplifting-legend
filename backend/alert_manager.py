"""
Alert Manager — stores and manages triggered shoplifting alerts.
"""
import json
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

VALID_DISPOSITIONS = {"pending", "true_positive", "false_positive", "uncertain"}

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
    disposition: str = "pending"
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
    def __init__(
        self,
        max_alerts: int = 200,
        side_effects_enabled: bool = True,
        data_dir: Optional[Path | str] = None,
    ):
        self._lock = threading.RLock()
        self._alerts: deque[Alert] = deque(maxlen=max_alerts)
        self._missed_events: deque[dict] = deque(maxlen=500)
        self._total_count = 0
        self._callbacks = []  # async callbacks for WebSocket push
        # Per-person cooldown: don't re-alert for same person within N seconds
        self._last_alert_time: dict[int, float] = {}
        self.cooldown_seconds = 60  # increased to prevent rapid repeat alerts
        self.side_effects_enabled = side_effects_enabled
        self._persist_local = bool(side_effects_enabled or data_dir is not None)
        self._data_dir = Path(data_dir) if data_dir is not None else (Path(__file__).parent / "data")
        self._alerts_file = self._data_dir / "alerts.json"
        self._missed_events_file = self._data_dir / "missed_events.json"
        if self._persist_local:
            self._load_local_state()

    def _load_local_state(self) -> None:
        with self._lock:
            if self._alerts_file.exists():
                try:
                    raw = json.loads(self._alerts_file.read_text(encoding="utf-8"))
                    if isinstance(raw, list):
                        for item in raw:
                            if not isinstance(item, dict) or not item.get("id"):
                                continue
                            disp = item.get("disposition") or "pending"
                            if disp not in VALID_DISPOSITIONS:
                                disp = "pending"
                            self._alerts.append(
                                Alert(
                                    id=str(item["id"]),
                                    person_id=int(item.get("person_id", 0)),
                                    timestamp=float(item.get("timestamp", 0.0)),
                                    confidence=float(item.get("confidence", 0.0)),
                                    camera_id=str(item.get("camera_id", "CAM-01")),
                                    description=str(item.get("description", "")),
                                    frame_b64=item.get("frame_b64"),
                                    video_url=item.get("video_url"),
                                    archived=bool(item.get("archived", False)),
                                    disposition=disp,
                                    reviewed_by=item.get("reviewed_by"),
                                    reviewed_at=item.get("reviewed_at"),
                                    review_note=item.get("review_note"),
                                )
                            )
                        self._total_count = len(self._alerts)
                except Exception as e:
                    print(f"[AlertManager] Failed to load local alerts: {e}")

            if self._missed_events_file.exists():
                try:
                    raw_missed = json.loads(self._missed_events_file.read_text(encoding="utf-8"))
                    if isinstance(raw_missed, list):
                        for item in raw_missed:
                            if isinstance(item, dict) and item.get("id"):
                                self._missed_events.append(item)
                except Exception as e:
                    print(f"[AlertManager] Failed to load local missed events: {e}")

    def _save_local_alerts(self) -> None:
        if not self._persist_local:
            return
        try:
            self._data_dir.mkdir(parents=True, exist_ok=True)
            payload = [asdict(a) for a in self._alerts]
            tmp = self._alerts_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self._alerts_file)
        except Exception as e:
            print(f"[AlertManager] Failed to save local alerts: {e}")

    def _save_local_missed_events(self) -> None:
        if not self._persist_local:
            return
        try:
            self._data_dir.mkdir(parents=True, exist_ok=True)
            payload = list(self._missed_events)
            tmp = self._missed_events_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self._missed_events_file)
        except Exception as e:
            print(f"[AlertManager] Failed to save local missed events: {e}")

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
        with self._lock:
            self._alerts.appendleft(alert)
            self._total_count += 1
            self._save_local_alerts()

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
                    "reviewed_by": None,
                    "reviewed_at": None,
                    "review_note": None,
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

    def archive_alert(self, alert_id: str) -> bool:
        """Marks a single alert as archived."""
        if self.side_effects_enabled and supabase is not None:
            try:
                supabase.table("alerts").update({"status": "archived"}).eq("id", alert_id).execute()
            except Exception as e:
                print(f"[Supabase] DB Update failed: {e}")

        with self._lock:
            for a in self._alerts:
                if a.id == alert_id:
                    if not a.archived:
                        a.archived = True
                        self._save_local_alerts()
                        return True
                    return False
        return supabase is not None  # True if cloud updated, False if missing locally

    def archive_all(self):
        """Marks all current alerts as archived."""
        if self.side_effects_enabled and supabase is not None:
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
            if count > 0:
                self._save_local_alerts()
        return count

    def set_disposition(
        self,
        alert_id: str,
        disposition: str,
        reviewed_by: str,
        review_note: Optional[str] = None,
    ) -> Optional[dict]:
        """Record an operator disposition (true_positive, false_positive, uncertain, pending)."""
        if disposition not in VALID_DISPOSITIONS:
            raise ValueError(f"Invalid disposition: {disposition!r}")

        reviewed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        cleaned_note = review_note.strip() if isinstance(review_note, str) and review_note.strip() else None
        is_archived = disposition != "pending"
        db_status = "archived" if is_archived else "active"

        supabase_updated_row = None
        if self.side_effects_enabled and supabase is not None:
            try:
                res = (
                    supabase.table("alerts")
                    .update({
                        "disposition": disposition,
                        "reviewed_by": reviewed_by,
                        "reviewed_at": reviewed_at,
                        "review_note": cleaned_note,
                        "status": db_status,
                    })
                    .eq("id", alert_id)
                    .execute()
                )
                if res.data:
                    supabase_updated_row = res.data[0]
            except Exception as e:
                print(f"[Supabase] Disposition update failed: {e}")

        updated_dict = None
        with self._lock:
            for a in self._alerts:
                if a.id == alert_id:
                    a.disposition = disposition
                    a.reviewed_by = reviewed_by
                    a.reviewed_at = reviewed_at
                    a.review_note = cleaned_note
                    a.archived = is_archived
                    self._save_local_alerts()
                    updated_dict = a.to_dict()
                    break

        if updated_dict is not None:
            return updated_dict

        if supabase_updated_row is not None:
            return self._format_supabase_row(supabase_updated_row)

        if self.side_effects_enabled and supabase is not None:
            return {
                "id": alert_id,
                "disposition": disposition,
                "reviewed_by": reviewed_by,
                "reviewed_at": reviewed_at,
                "review_note": cleaned_note,
                "archived": is_archived,
            }

        return None

    def add_missed_event(
        self,
        *,
        recording_filename: str,
        camera_id: str,
        timestamp_start: float,
        timestamp_end: Optional[float],
        reported_by: str,
        note: Optional[str] = None,
    ) -> dict:
        """Persist an operator-reported missed concealment event."""
        rec_name = (recording_filename or "").strip()
        cam_id = (camera_id or "").strip() or "CAM-01"
        if not rec_name:
            raise ValueError("recording_filename is required")
        start_s = float(timestamp_start)
        end_s = float(timestamp_end) if timestamp_end is not None else start_s
        if start_s < 0 or end_s < start_s:
            raise ValueError("Invalid timestamp range")

        cleaned_note = note.strip() if isinstance(note, str) and note.strip() else None
        record = {
            "id": str(uuid.uuid4()),
            "type": "missed_event",
            "recording_filename": rec_name,
            "camera_id": cam_id,
            "timestamp_start": round(start_s, 2),
            "timestamp_end": round(end_s, 2),
            "note": cleaned_note,
            "reported_by": reported_by,
            "reported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

        with self._lock:
            self._missed_events.appendleft(record)
            self._save_local_missed_events()

        if self.side_effects_enabled and supabase is not None:
            try:
                supabase.table("missed_events").insert(record).execute()
            except Exception as e:
                print(f"[Supabase] missed_events insert failed: {e}")

        return dict(record)

    def get_missed_events(self, camera_id: Optional[str] = None, limit: int = 200) -> List[dict]:
        """Return persisted missed events, preferring Supabase when configured."""
        if supabase is not None:
            try:
                query = supabase.table("missed_events").select("*").order("reported_at", desc=True).limit(limit)
                if camera_id:
                    query = query.eq("camera_id", camera_id)
                res = query.execute()
                if res.data is not None:
                    return list(res.data)
            except Exception as e:
                print(f"[Supabase] missed_events fetch failed: {e}")

        with self._lock:
            items = list(self._missed_events)
        if camera_id:
            items = [m for m in items if m.get("camera_id") == camera_id]
        return items[:limit]

    @staticmethod
    def _format_supabase_row(row: dict) -> dict:
        try:
            ts_str = row["timestamp"].replace("Z", "+00:00")
            ts_float = datetime.fromisoformat(ts_str).timestamp()
        except Exception:
            ts_float = 0.0

        disp = row.get("disposition") or "pending"
        if disp not in VALID_DISPOSITIONS:
            disp = "pending"

        return {
            "id": row["id"],
            "person_id": row.get("person_id", 0),
            "timestamp": ts_float,
            "timestamp_str": time.strftime("%H:%M:%S", time.localtime(ts_float)),
            "time_ago": _time_ago(ts_float),
            "confidence": row.get("confidence", 0.0),
            "camera_id": row.get("camera_id", "CAM-01"),
            "description": row.get("description", ""),
            "video_url": row.get("video_url"),
            "archived": row.get("status") == "archived",
            "disposition": disp,
            "reviewed_by": row.get("reviewed_by"),
            "reviewed_at": row.get("reviewed_at"),
            "review_note": row.get("review_note"),
            "frame_b64": None,
        }

    def get_camera_metrics(self, camera_id: Optional[str] = None) -> dict:
        """Compute rolling precision and disposition counts overall and per camera."""
        history = self.get_history(limit=1000)
        missed = self.get_missed_events(limit=500)

        def _summarize(alerts_slice: List[dict], missed_slice: List[dict]) -> dict:
            tp = sum(1 for a in alerts_slice if a.get("disposition") == "true_positive")
            fp = sum(1 for a in alerts_slice if a.get("disposition") == "false_positive")
            uncertain = sum(1 for a in alerts_slice if a.get("disposition") == "uncertain")
            pending = sum(1 for a in alerts_slice if (a.get("disposition") or "pending") == "pending")
            precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
            return {
                "true_positives": tp,
                "false_positives": fp,
                "uncertain": uncertain,
                "pending": pending,
                "reviewed_total": tp + fp + uncertain,
                "total_alerts": len(alerts_slice),
                "missed_events": len(missed_slice),
                "precision": precision,
            }

        cameras = sorted({a.get("camera_id") for a in history if a.get("camera_id")} | {m.get("camera_id") for m in missed if m.get("camera_id")})
        by_camera = {
            cam: _summarize(
                [a for a in history if a.get("camera_id") == cam],
                [m for m in missed if m.get("camera_id") == cam],
            )
            for cam in cameras
        }

        if camera_id:
            selected = by_camera.get(camera_id) or _summarize([], [])
        else:
            selected = _summarize(history, missed)

        return {
            "camera_id": camera_id,
            **selected,
            "overall": _summarize(history, missed),
            "by_camera": by_camera,
        }

    def get_recent(self, limit: int = 50) -> List[dict]:
        # If Supabase is connected, treat it as the source of truth for history
        if supabase is not None:
            try:
                # the javascript client sends limits, let's respect it
                res = supabase.table("alerts").select("*").eq("status", "active").order("timestamp", desc=True).limit(limit).execute()
                if res.data is not None:
                    return [self._format_supabase_row(row) for row in res.data]
            except Exception as e:
                print(f"[Supabase] DB Fetch failed: {e}")

        # Fallback to local memory
        with self._lock:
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
        with self._lock:
            return [a.to_dict() for a in list(self._alerts)[:limit]]

    @property
    def total_count(self) -> int:
        return self._total_count
