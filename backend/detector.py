"""
Detector — YOLOv8-based person/bag/hand detection with ByteTrack tracking
and heuristic suspicious-action recognition.

Suspicious action heuristic:
  - Track each person across frames
  - Estimate hand region (lower half of torso bounding box)
  - Estimate bag region (detected bag bbox)
  - When IoU(hand_region, bag_region) > threshold for N consecutive frames
    → flag as suspicious (concealment behavior)
"""

import time
import threading
from collections import defaultdict, deque
from typing import Optional, Generator
import cv2
import numpy as np

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

from alert_manager import AlertManager


# ─── YOLO class IDs (COCO) ─────────────────────────────────────────────────
PERSON_CLASS = 0
BAG_CLASSES = {24, 26, 28}  # handbag, backpack, suitcase
# ────────────────────────────────────────────────────────────────────────────

SUSPICIOUS_FRAMES_THRESHOLD = 12   # consecutive frames before alert
SUSPICIOUS_IOU_THRESHOLD = 0.08   # IoU between hand region and bag


def _iou(boxA, boxB) -> float:
    """Intersection over Union of two [x1,y1,x2,y2] boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / float(areaA + areaB - inter)


def _hand_region(person_box):
    """Approximate the hand region as the bottom-40% of the person bbox."""
    x1, y1, x2, y2 = person_box
    h = y2 - y1
    w = x2 - x1
    # hands are in the lower middle portion
    hx1 = x1 + w * 0.15
    hy1 = y1 + h * 0.55
    hx2 = x2 - w * 0.15
    hy2 = y2
    return (hx1, hy1, hx2, hy2)


def _expand_box(box, pct: float, frame_shape):
    """Expand a bounding box by pct% in each direction (clamped to frame)."""
    x1, y1, x2, y2 = box
    H, W = frame_shape[:2]
    dx = (x2 - x1) * pct
    dy = (y2 - y1) * pct
    return (
        max(0, x1 - dx),
        max(0, y1 - dy),
        min(W, x2 + dx),
        min(H, y2 + dy),
    )


class Detector:
    def __init__(
        self,
        alert_manager: AlertManager,
        camera_id: str = "CAM-01",
        model_size: str = "yolov8n",  # nano for speed; swap to 'yolov8m' for accuracy
        confidence: float = 0.35,
        use_demo_mode: bool = False,
    ):
        self.alert_manager = alert_manager
        self.camera_id = camera_id
        self.confidence = confidence
        self.use_demo_mode = use_demo_mode

        # Tracking state
        self._suspicious_counter: dict[int, int] = defaultdict(int)
        self._alerted_ids: set[int] = set()
        self._person_colors: dict[int, tuple] = {}

        # Stats
        self.frame_count = 0
        self.active_persons: int = 0
        self.fps_display: float = 0.0
        self._fps_times: deque = deque(maxlen=30)

        self._lock = threading.Lock()
        self._running = False
        self._current_frame: Optional[np.ndarray] = None
        self._annotated_frame: Optional[np.ndarray] = None

        if YOLO_AVAILABLE and not use_demo_mode:
            print(f"[Detector] Loading {model_size}.pt ...")
            self.model = YOLO(f"{model_size}.pt")
            self.model.fuse()
            print("[Detector] Model loaded.")
        else:
            self.model = None
            if use_demo_mode:
                print("[Detector] Running in DEMO mode (synthetic detections).")
            else:
                print("[Detector] ultralytics not installed – DEMO mode forced.")
                self.use_demo_mode = True

    # ── Public interface ─────────────────────────────────────────────────────

    def get_annotated_frame_jpeg(self) -> Optional[bytes]:
        with self._lock:
            frame = self._annotated_frame
        if frame is None:
            return None
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return bytes(buf)

    def process_source(self, source) -> Generator[np.ndarray, None, None]:
        """
        Generator: yields annotated frames from a video source.
        In demo mode generates synthetic frames without any camera.
        source: 0 (webcam), path to video file, or RTSP URL.
        """
        if self.use_demo_mode:
            yield from self._process_demo_loop()
            return

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source: {source}")

        self._running = True
        try:
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    # Loop video files
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue

                annotated = self._process_frame(frame)
                with self._lock:
                    self._current_frame = frame
                    self._annotated_frame = annotated

                yield annotated
        finally:
            cap.release()
            self._running = False

    def _process_demo_loop(self) -> Generator[np.ndarray, None, None]:
        """Generate an infinite stream of synthetic store-scene frames."""
        self._running = True
        W, H = 960, 540
        try:
            while self._running:
                frame = self._make_store_background(W, H)
                annotated = self._process_frame(frame)
                with self._lock:
                    self._current_frame = frame
                    self._annotated_frame = annotated
                yield annotated
                time.sleep(1 / 25)  # simulate ~25fps
        finally:
            self._running = False

    def _make_store_background(self, W: int, H: int) -> np.ndarray:
        """Create a synthetic store aisle scene as a numpy array."""
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        # Floor gradient (warm grey)
        for y in range(H):
            v = int(55 + (y / H) * 60)
            frame[y, :] = (v, v - 5, v - 10)

        # Ceiling (dark)
        frame[:60, :] = (25, 25, 30)

        # Shelving units (left + right)
        t = self.frame_count
        for shelf_x in [60, 140, 220, W - 80, W - 160, W - 240]:
            for shelf_y in [80, 140, 200, 260]:
                cv2.rectangle(frame, (shelf_x - 40, shelf_y), (shelf_x + 40, shelf_y + 50), (80, 70, 60), -1)
                cv2.rectangle(frame, (shelf_x - 40, shelf_y), (shelf_x + 40, shelf_y + 50), (100, 90, 80), 1)
                # Products (colorful boxes on shelves)
                colors = [(180, 60, 60), (60, 120, 180), (60, 180, 90), (180, 150, 40)]
                for i, c in enumerate(colors):
                    px = shelf_x - 32 + i * 18
                    cv2.rectangle(frame, (px, shelf_y + 5), (px + 14, shelf_y + 44), c, -1)

        # Overhead lights
        for lx in [W // 4, W // 2, 3 * W // 4]:
            pts = np.array([[lx - 20, 60], [lx + 20, 60], [lx + 30, 90], [lx - 30, 90]], np.int32)
            cv2.fillPoly(frame, [pts], (220, 215, 200))
            # Light glow
            overlay = frame.copy()
            cv2.ellipse(overlay, (lx, 80), (60, 90), 0, 0, 360, (200, 200, 180), -1)
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

        # CCTV timestamp watermark
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, f"CAM-01  {ts}", (10, H - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1)
        return frame

    def stop(self):
        self._running = False

    # ── Internal ─────────────────────────────────────────────────────────────

    def _get_color(self, track_id: int) -> tuple:
        if track_id not in self._person_colors:
            rng = np.random.default_rng(track_id * 31337)
            r, g, b = rng.integers(80, 230, size=3)
            self._person_colors[track_id] = (int(b), int(g), int(r))
        return self._person_colors[track_id]

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        t0 = time.time()
        self.frame_count += 1
        annotated = frame.copy()

        if self.use_demo_mode or self.model is None:
            self._apply_demo_detections(annotated)
        else:
            self._apply_yolo_detections(frame, annotated)

        # FPS
        self._fps_times.append(time.time() - t0)
        if len(self._fps_times) == self._fps_times.maxlen:
            self.fps_display = round(1.0 / (sum(self._fps_times) / len(self._fps_times)), 1)

        # HUD overlay
        self._draw_hud(annotated)
        return annotated

    def _apply_yolo_detections(self, frame: np.ndarray, annotated: np.ndarray):
        results = self.model.track(
            frame,
            persist=True,
            conf=self.confidence,
            iou=0.45,
            classes=[PERSON_CLASS] + list(BAG_CLASSES),
            tracker="botsort.yaml",
            verbose=False,
        )

        persons = []   # (track_id, box)
        bags = []      # box

        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            for i, cls_id in enumerate(boxes.cls.tolist()):
                cls_id = int(cls_id)
                conf = float(boxes.conf[i])
                xyxy = boxes.xyxy[i].tolist()

                track_id = None
                if boxes.id is not None:
                    track_id = int(boxes.id[i])

                if cls_id == PERSON_CLASS:
                    persons.append((track_id, xyxy, conf))
                elif cls_id in BAG_CLASSES:
                    bags.append(xyxy)

        self.active_persons = len(persons)

        # Draw detections and check suspicious behavior
        for track_id, pbox, conf in persons:
            color = self._get_color(track_id or 0)
            is_suspicious = self._check_suspicious(track_id, pbox, bags, annotated.copy())

            # Draw person bbox
            x1, y1, x2, y2 = [int(v) for v in pbox]
            border_color = (0, 0, 220) if is_suspicious else color

            if is_suspicious:
                # Flashing thick border
                cv2.rectangle(annotated, (x1-2, y1-2), (x2+2, y2+2), (0, 0, 255), 3)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), border_color, 2)

            label = f"P-{track_id}" if track_id else "Person"
            if is_suspicious:
                label += " ⚠ SUSPICIOUS"
            cv2.putText(annotated, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, border_color, 2)

            # Draw hand region (debug visualization)
            hx1, hy1, hx2, hy2 = [int(v) for v in _hand_region(pbox)]
            cv2.rectangle(annotated, (hx1, hy1), (hx2, hy2), (255, 200, 0), 1)

        # Draw bag detections
        for bbox in bags:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 215, 255), 2)
            cv2.putText(annotated, "Bag", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 215, 255), 1)

    def _check_suspicious(self, track_id, person_box, bags: list, frame_snapshot: np.ndarray) -> bool:
        if track_id is None:
            return False

        hand_region = _hand_region(person_box)

        # Check overlap of hand region with any detected bag
        max_iou = 0.0
        for bag_box in bags:
            iou = _iou(hand_region, bag_box)
            max_iou = max(max_iou, iou)

        if max_iou >= SUSPICIOUS_IOU_THRESHOLD:
            self._suspicious_counter[track_id] += 1
        else:
            self._suspicious_counter[track_id] = max(0, self._suspicious_counter[track_id] - 1)

        count = self._suspicious_counter[track_id]

        if count >= SUSPICIOUS_FRAMES_THRESHOLD:
            confidence = min(0.95, 0.5 + count * 0.02)
            self.alert_manager.try_add_alert(
                person_id=track_id,
                confidence=confidence,
                camera_id=self.camera_id,
                description=f"Person #{track_id} may be concealing merchandise",
                frame=frame_snapshot,
            )
            return True

        return False

    # ── Demo mode (synthetic detections for testing without GPU) ─────────────

    def _apply_demo_detections(self, annotated: np.ndarray):
        H, W = annotated.shape[:2]
        t = self.frame_count / 30.0

        demo_persons = [
            {"id": 1, "x": int(W * 0.2 + W * 0.05 * np.sin(t * 0.5)), "y": int(H * 0.3), "w": 80, "h": 200},
            {"id": 2, "x": int(W * 0.55 + W * 0.04 * np.cos(t * 0.3)), "y": int(H * 0.25), "w": 90, "h": 220},
            {"id": 3, "x": int(W * 0.78), "y": int(H * 0.35 + H * 0.03 * np.sin(t * 0.7)), "w": 75, "h": 190},
        ]

        # Demo bags near person 2 to trigger alert
        bags = []
        p2 = demo_persons[1]
        bag_x = p2["x"] + 10
        bag_y = p2["y"] + p2["h"] // 2
        bags.append((bag_x, bag_y, bag_x + 50, bag_y + 60))

        self.active_persons = len(demo_persons)

        for p in demo_persons:
            x1, y1 = p["x"], p["y"]
            x2, y2 = x1 + p["w"], y1 + p["h"]
            pid = p["id"]

            pbox = (x1, y1, x2, y2)
            hand = _hand_region(pbox)
            hand_iou = max(_iou(hand, b) for b in bags) if bags else 0

            if hand_iou >= SUSPICIOUS_IOU_THRESHOLD:
                self._suspicious_counter[pid] += 1
            else:
                self._suspicious_counter[pid] = max(0, self._suspicious_counter[pid] - 1)

            is_suspicious = self._suspicious_counter[pid] >= SUSPICIOUS_FRAMES_THRESHOLD

            if is_suspicious:
                conf = min(0.95, 0.5 + self._suspicious_counter[pid] * 0.02)
                self.alert_manager.try_add_alert(
                    person_id=pid,
                    confidence=conf,
                    camera_id=self.camera_id,
                    description=f"Person #{pid} may be concealing merchandise",
                    frame=annotated,
                )

            color = self._get_color(pid)
            border = (0, 0, 220) if is_suspicious else color
            cv2.rectangle(annotated, (x1, y1), (x2, y2), border, 2 if not is_suspicious else 3)

            label = f"P-{pid}" + (" ⚠ SUSPICIOUS" if is_suspicious else "")
            cv2.putText(annotated, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, border, 2)

            # Hand region debug
            hx1, hy1, hx2, hy2 = [int(v) for v in _hand_region(pbox)]
            cv2.rectangle(annotated, (hx1, hy1), (hx2, hy2), (255, 200, 0), 1)

        # Draw bags
        for (bx1, by1, bx2, by2) in bags:
            cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 215, 255), 2)
            cv2.putText(annotated, "Bag", (bx1, by1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 215, 255), 1)

    def _draw_hud(self, frame: np.ndarray):
        H, W = frame.shape[:2]
        # Semi-transparent top bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (W, 36), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        mode = "DEMO" if self.use_demo_mode else "LIVE"
        cv2.putText(frame, f"ShopliftGuard  [{mode}]  FPS:{self.fps_display}  Persons:{self.active_persons}  Alerts:{self.alert_manager.total_count}",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 120), 1)

        # Camera label
        cv2.putText(frame, self.camera_id, (W - 90, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
