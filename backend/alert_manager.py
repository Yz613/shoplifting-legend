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
    from .runtime_config import format_expiry_label, load_retention_config
except ImportError:
    # Fallback for direct script execution from backend/ cwd.
    from notifier import NotificationService
    from runtime_config import format_expiry_label, load_retention_config


def _extract_storage_object_name(video_url: Optional[str]) -> Optional[str]:
    """Extract the Supabase alert-videos object name from a public/signed URL."""
    if not video_url:
        return None
    clean_url = video_url.split("?", 1)[0]
    marker = "/alert-videos/"
    if marker in clean_url:
        obj_name = clean_url.split(marker, 1)[1].lstrip("/")
        return obj_name or None
    return None


def _extract_local_alert_filename(video_url: Optional[str], alert_id: str) -> str:
    """Resolve the expected local clip filename in backend/alerts/."""
    if video_url and video_url.startswith("/alerts/"):
        candidate = video_url.split("?", 1)[0][len("/alerts/"):]
        if candidate and "/" not in candidate and "\\" not in candidate and candidate not in {".", ".."}:
            return candidate
    safe_id = "".join(c for c in alert_id if c.isalnum() or c in "-_")
    return f"alert_{safe_id}.mp4"


def _compute_alert_expiry(ts: float, is_cloud: bool, now: Optional[float] = None) -> dict:
    cur = time.time() if now is None else now
    cfg = load_retention_config()
    ttl_seconds = (cfg.alerts_ttl_days * 86400.0) if is_cloud else (cfg.local_alerts_ttl_hours * 3600.0)
    expires_at = ts + ttl_seconds
    remaining = expires_at - cur
    return {
        "expires_at": expires_at,
        "expires_in_seconds": max(0, int(remaining)),
        "expires_in_label": format_expiry_label(remaining),
    }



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

    def to_dict(self, is_cloud: bool = False):
        d = asdict(self)
        d["timestamp_str"] = time.strftime("%H:%M:%S", time.localtime(self.timestamp))
        d["time_ago"] = _time_ago(self.timestamp)
        d.update(_compute_alert_expiry(self.timestamp, is_cloud=is_cloud))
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

    def is_supabase_configured(self) -> bool:
        return supabase is not None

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
                # Remove duplicate local clip once cloud upload is confirmed
                try:
                    video_path.unlink(missing_ok=True)
                    print(f"[Retention] Deleted local alert clip after cloud upload: {video_filename}")
                except OSError as cleanup_err:
                    print(f"[Retention] Failed to delete local alert clip {video_filename}: {cleanup_err}")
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

    def delete_alert(self, alert_id: str, alerts_dir: Optional[Path] = None) -> dict:
        """Permanently delete an alert from local disk, Supabase Storage, Supabase DB, and memory."""
        base_alerts_dir = Path(alerts_dir) if alerts_dir is not None else (Path(__file__).parent / "alerts")
        found_in_memory = False
        found_in_cloud = False
        video_url: Optional[str] = None
        errors: list[str] = []
        deleted_local_file = False
        deleted_cloud_video = False
        deleted_cloud_row = False

        # 1. Check in-memory alerts
        for a in list(self._alerts):
            if a.id == alert_id:
                found_in_memory = True
                video_url = a.video_url
                break

        # 2. Look up in Supabase if configured
        if supabase is not None:
            try:
                res = supabase.table("alerts").select("id, video_url").eq("id", alert_id).execute()
                if res.data:
                    found_in_cloud = True
                    if not video_url:
                        video_url = res.data[0].get("video_url")
            except Exception as e:
                msg = f"Supabase lookup failed for alert {alert_id}: {e}"
                print(f"[Supabase] {msg}")
                errors.append(msg)

        # 3. Check local clip file
        local_filename = _extract_local_alert_filename(video_url, alert_id)
        local_path = (base_alerts_dir / local_filename).resolve()
        local_exists = local_path.parent == base_alerts_dir.resolve() and local_path.is_file()

        if not found_in_memory and not found_in_cloud and not local_exists and not errors:
            return {
                "found": False,
                "deleted": False,
                "deleted_local_file": False,
                "deleted_cloud_video": False,
                "deleted_cloud_row": False,
                "errors": [],
            }

        # 4. Delete local clip if present
        if local_exists:
            try:
                local_path.unlink(missing_ok=True)
                deleted_local_file = True
            except OSError as e:
                msg = f"Failed to delete local alert clip {local_filename}: {e}"
                print(f"[Retention] {msg}")
                errors.append(msg)

        # 5. Delete Supabase storage object and DB row
        if supabase is not None:
            obj_name = _extract_storage_object_name(video_url)
            if obj_name:
                try:
                    supabase.storage.from_("alert-videos").remove([obj_name])
                    deleted_cloud_video = True
                except Exception as e:
                    msg = f"Supabase storage delete failed for {obj_name}: {e}"
                    print(f"[Supabase] {msg}")
                    errors.append(msg)

            if found_in_cloud or not errors:
                try:
                    supabase.table("alerts").delete().eq("id", alert_id).execute()
                    deleted_cloud_row = True
                except Exception as e:
                    msg = f"Supabase DB delete failed for alert {alert_id}: {e}"
                    print(f"[Supabase] {msg}")
                    errors.append(msg)

        # 6. Remove from in-memory deque
        if found_in_memory:
            self._alerts = deque(
                (a for a in self._alerts if a.id != alert_id),
                maxlen=self._alerts.maxlen,
            )

        return {
            "found": True,
            "deleted": len(errors) == 0,
            "deleted_local_file": deleted_local_file,
            "deleted_cloud_video": deleted_cloud_video,
            "deleted_cloud_row": deleted_cloud_row,
            "errors": errors,
        }

    def purge_expired_alerts(
        self,
        ttl_days: float = 30.0,
        local_ttl_hours: float = 24.0,
        now: Optional[float] = None,
    ) -> dict:
        """Delete expired alerts from memory and (if configured) Supabase DB & alert-videos bucket."""
        ts = time.time() if now is None else now
        deleted_memory_alerts = 0
        deleted_cloud_alerts = 0
        deleted_cloud_videos = 0
        errors: list[str] = []

        # 1. Purge expired in-memory alerts
        mem_ttl_seconds = (ttl_days * 86400.0) if supabase is not None else (local_ttl_hours * 3600.0)
        mem_cutoff = ts - mem_ttl_seconds
        kept = []
        for a in self._alerts:
            if a.timestamp < mem_cutoff:
                deleted_memory_alerts += 1
            else:
                kept.append(a)
        if deleted_memory_alerts:
            self._alerts = deque(kept, maxlen=self._alerts.maxlen)

        # 2. Purge expired Supabase rows and storage objects
        if supabase is not None:
            cutoff_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts - ttl_days * 86400.0))
            try:
                res = (
                    supabase.table("alerts")
                    .select("id, video_url, timestamp")
                    .lt("timestamp", cutoff_iso)
                    .execute()
                )
                expired_rows = res.data or []
            except Exception as e:
                msg = f"Supabase expired alerts query failed: {e}"
                print(f"[Supabase] {msg}")
                errors.append(msg)
                expired_rows = []

            for row in expired_rows:
                row_id = row.get("id")
                obj_name = _extract_storage_object_name(row.get("video_url"))
                if obj_name:
                    try:
                        supabase.storage.from_("alert-videos").remove([obj_name])
                        deleted_cloud_videos += 1
                    except Exception as e:
                        msg = f"Supabase storage delete failed for {obj_name}: {e}"
                        print(f"[Supabase] {msg}")
                        errors.append(msg)
                        # Keep DB row so the next sweep retries storage deletion
                        continue
                try:
                    supabase.table("alerts").delete().eq("id", row_id).execute()
                    deleted_cloud_alerts += 1
                except Exception as e:
                    msg = f"Supabase DB delete failed for expired alert {row_id}: {e}"
                    print(f"[Supabase] {msg}")
                    errors.append(msg)

        return {
            "deleted_memory_alerts": deleted_memory_alerts,
            "deleted_cloud_alerts": deleted_cloud_alerts,
            "deleted_cloud_videos": deleted_cloud_videos,
            "errors": errors,
        }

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
                            "frame_b64": None,
                            **_compute_alert_expiry(ts_float, is_cloud=True),
                        })
                    return formatted
            except Exception as e:
                print(f"[Supabase] DB Fetch failed: {e}")

        # Fallback to local memory
        active = [a for a in self._alerts if not a.archived]
        return [a.to_dict(is_cloud=supabase is not None) for a in active[:limit]]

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
                            "frame_b64": None,
                            **_compute_alert_expiry(ts_float, is_cloud=True),
                        })
                    return formatted
            except Exception as e:
                print(f"[Supabase] DB History Fetch failed: {e}")
        
        # Fallback
        return [a.to_dict(is_cloud=supabase is not None) for a in self._alerts][:limit]

    @property
    def total_count(self) -> int:
        return self._total_count
