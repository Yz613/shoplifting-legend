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
except ImportError:
    # Fallback for direct script execution from backend/ cwd.
    from notifier import NotificationService



VALID_SEVERITIES = ("watch", "caution", "critical")
VALID_INTERVENTIONS = ("none", "greet_shopper", "play_chime", "dismissed")


@dataclass
class Alert:
    id: str
    person_id: int
    timestamp: float
    confidence: float
    camera_id: str
    description: str
    severity: str = "critical"             # "watch" | "caution" | "critical"
    risk_trend: str = "stable"             # "rising" | "falling" | "stable"
    intervention_status: str = "none"      # "none" | "greet_shopper" | "play_chime" | "dismissed"
    frame_b64: Optional[str] = None        # base64-encoded JPEG snapshot
    video_url: Optional[str] = None        # URL to the 6-second MP4 clip
    archived: bool = False

    def to_dict(self):
        d = asdict(self)
        d["timestamp_str"] = time.strftime("%H:%M:%S", time.localtime(self.timestamp))
        d["time_ago"] = _time_ago(self.timestamp)
        return d


def _time_ago(ts: float) -> str:
    diff = max(0, int(time.time() - ts))
    if diff < 5:
        return "Just now"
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
        # Separate per-person cooldowns per severity tier so escalating
        # Watch -> Caution -> Critical is never suppressed by a lower tier.
        self._last_alert_time: dict[tuple[int, str], float] = {}
        self.cooldown_seconds = 60  # default/critical cooldown
        self.tier_cooldowns: dict[str, int] = {
            "watch": 30,
            "caution": 45,
            "critical": 60,
        }
        self.side_effects_enabled = side_effects_enabled

    def register_callback(self, cb):
        self._callbacks.append(cb)

    def _normalize_severity(self, severity: Optional[str]) -> str:
        sev = (severity or "critical").strip().lower()
        return sev if sev in VALID_SEVERITIES else "critical"

    def try_add_alert(
        self,
        person_id: int,
        confidence: float,
        camera_id: str,
        description: str,
        frame: Optional[np.ndarray] = None,
        severity: str = "critical",
        risk_trend: str = "stable",
    ) -> Optional[Alert]:
        sev = self._normalize_severity(severity)
        trend = (risk_trend or "stable").strip().lower()
        if trend not in {"rising", "falling", "stable"}:
            trend = "stable"

        now = time.time()
        cooldown = self.tier_cooldowns.get(sev, self.cooldown_seconds)
        cooldown_key = (person_id, sev)
        last = self._last_alert_time.get(cooldown_key, 0.0)
        if now - last < cooldown:
            return None  # still in cooldown for this person & tier

        self._last_alert_time[cooldown_key] = now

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
            severity=sev,
            risk_trend=trend,
            intervention_status="none",
            frame_b64=frame_b64,
        )
        self._alerts.appendleft(alert)
        self._total_count += 1

        # Immediately save to Supabase DB (video_url will be updated later)
        if self.side_effects_enabled and supabase is not None:
            timestamp_iso = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(now))
            base_row = {
                "id": alert.id,
                "camera_id": alert.camera_id,
                "description": alert.description,
                "confidence": alert.confidence,
                "timestamp": timestamp_iso,
                "video_url": None,
                "status": "active",
            }
            tiered_row = {
                **base_row,
                "severity": alert.severity,
                "risk_trend": alert.risk_trend,
                "intervention_status": alert.intervention_status,
            }
            try:
                supabase.table("alerts").insert(tiered_row).execute()
                print(f"[Supabase] Inserted {alert.severity} alert row {alert.id}")
            except Exception as e:
                print(f"[Supabase] Tiered DB insert failed ({e}), retrying legacy schema...")
                try:
                    supabase.table("alerts").insert(base_row).execute()
                except Exception as e2:
                    print(f"[Supabase] DB Insert failed: {e2}")

        # Notify all WebSocket listeners
        for cb in self._callbacks:
            try:
                cb(alert.to_dict())
            except Exception:
                pass

        # Route outbound notifications by tier (Watch stays UI-only)
        if self.side_effects_enabled and sev in {"caution", "critical"}:
            import threading
            threading.Thread(
                target=self._send_notification_sync,
                args=(alert,),
                daemon=True
            ).start()

        return alert

    def _send_notification_sync(self, alert: "Alert"):
        """Route outbound notifications by severity tier on a background thread."""
        try:
            sev = self._normalize_severity(alert.severity)
            if sev == "watch":
                return

            if sev == "caution":
                NotificationService.send_caution_webhook_sync(alert.to_dict())
                return

            camera = alert.camera_id
            confidence = alert.confidence
            desc = alert.description

            subject = f"🚨 CRITICAL ALERT: {camera} - SentryAI 🚨"

            body = f"SENTRY-AI LOSS PREVENTION ALERT (CRITICAL)\n"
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
                
                # 5. Dispatch follow-up Email/SMS only for Critical alerts
                if self.side_effects_enabled and self._normalize_severity(a.severity) == "critical":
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

    def record_intervention(
        self,
        alert_id: str,
        action: str,
        notes: Optional[str] = None,
        operator: Optional[str] = None,
    ) -> Optional[dict]:
        """Record an operator deterrence action or dismissal on an alert."""
        normalized = "dismissed" if action == "dismiss" else action
        if normalized not in VALID_INTERVENTIONS:
            raise ValueError(f"Unsupported intervention action: {action}")

        updated_dict: Optional[dict] = None
        for a in self._alerts:
            if a.id == alert_id:
                a.intervention_status = normalized
                if normalized == "dismissed":
                    a.archived = True
                updated_dict = a.to_dict()
                break

        if self.side_effects_enabled and supabase is not None:
            update_payload = {"intervention_status": normalized}
            if normalized == "dismissed":
                update_payload["status"] = "archived"
            try:
                supabase.table("alerts").update(update_payload).eq("id", alert_id).execute()
            except Exception as e:
                print(f"[Supabase] Intervention update failed ({e})")
                if normalized == "dismissed":
                    try:
                        supabase.table("alerts").update({"status": "archived"}).eq("id", alert_id).execute()
                    except Exception as e2:
                        print(f"[Supabase] Legacy archive fallback failed: {e2}")

        if updated_dict is None:
            updated_dict = {
                "id": alert_id,
                "intervention_status": normalized,
                "archived": normalized == "dismissed",
            }

        for cb in self._callbacks:
            try:
                cb({
                    "type": "alert_updated",
                    "data": updated_dict,
                })
            except Exception:
                pass

        return updated_dict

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

    @staticmethod
    def _format_supabase_row(row: dict, archived: bool) -> dict:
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
            "confidence": row.get("confidence", 0.0),
            "camera_id": row.get("camera_id", "CAM-001"),
            "description": row.get("description", ""),
            "severity": row.get("severity") or "critical",
            "risk_trend": row.get("risk_trend") or "stable",
            "intervention_status": row.get("intervention_status") or "none",
            "video_url": row.get("video_url"),
            "archived": archived,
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

    @property
    def total_count(self) -> int:
        return self._total_count
