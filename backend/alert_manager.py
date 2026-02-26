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
    def __init__(self, max_alerts: int = 200):
        self._alerts: deque[Alert] = deque(maxlen=max_alerts)
        self._total_count = 0
        self._callbacks = []  # async callbacks for WebSocket push
        # Per-person cooldown: don't re-alert for same person within N seconds
        self._last_alert_time: dict[int, float] = {}
        self.cooldown_seconds = 8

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
            id=str(uuid.uuid4())[:8],
            person_id=person_id,
            timestamp=now,
            confidence=round(confidence, 2),
            camera_id=camera_id,
            description=description,
            frame_b64=frame_b64,
        )
        self._alerts.appendleft(alert)
        self._total_count += 1

        # Notify all WebSocket listeners
        for cb in self._callbacks:
            try:
                import asyncio
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    loop.create_task(cb(alert.to_dict()))
            except Exception:
                pass

        return alert

    def notify_video_ready(self, alert_id: str, video_filename: str):
        """Called by Detector when the asynchronous 6s MP4 finishes building."""
        # Find the alert
        for a in self._alerts:
            if a.id == alert_id:
                a.video_url = f"/alerts/{video_filename}"
                # Broadcast the update
                for cb in self._callbacks:
                    try:
                        import asyncio
                        loop = asyncio.get_event_loop()
                        if loop.is_running():
                            loop.create_task(cb({
                                "type": "alert_video_ready",
                                "alert_id": alert_id,
                                "video_url": a.video_url
                            }))
                    except Exception:
                        pass
                break

    def archive_alert(self, alert_id: str) -> bool:
        """Marks a single alert as archived."""
        for a in self._alerts:
            if a.id == alert_id:
                if not a.archived:
                    a.archived = True
                    return True
                return False
        return False

    def archive_all(self):
        """Marks all current alerts as archived."""
        count = 0
        for a in self._alerts:
            if not a.archived:
                a.archived = True
                count += 1
        return count

    def get_recent(self, limit: int = 50) -> List[dict]:
        # Only return unarchived alerts to the frontend
        active = [a for a in self._alerts if not a.archived]
        return [a.to_dict() for a in active[:limit]]

    @property
    def total_count(self) -> int:
        return self._total_count
