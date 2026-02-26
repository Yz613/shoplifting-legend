"""
Detector — YOLOv8 person/bag/hand detection + BoTSORT tracking
+ hand-concealment suspicious action recognition
+ flashing hand highlight + video recording output
"""

import time
import threading
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional, Generator
import cv2
import numpy as np

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

from alert_manager import AlertManager

# ── COCO class IDs ────────────────────────────────────────────────────────────
PERSON_CLASS = 0
BAG_CLASSES   = {24, 26, 28}   # handbag, backpack, suitcase

# ── Tuning ────────────────────────────────────────────────────────────────────
SUSPICIOUS_FRAMES_THRESHOLD = 10    # frames before alert
SUSPICIOUS_IOU_THRESHOLD    = 0.07  # hand/bag IoU
FLASH_PERIOD                = 5     # frames per flash cycle


# ── Geometry helpers ──────────────────────────────────────────────────────────
def _iou(a, b) -> float:
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (a[2] - a[0]) * (a[3] - a[1])
    areaB = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(areaA + areaB - inter + 1e-6)


def _hand_region(pbox):
    """Bottom-middle 45% of person bbox ≈ hand/arm zone."""
    x1, y1, x2, y2 = pbox
    h, w = y2 - y1, x2 - x1
    return (x1 + w * 0.12, y1 + h * 0.52, x2 - w * 0.12, y2)


class Detector:
    def __init__(
        self,
        alert_manager: AlertManager,
        camera_id:  str = "CAM-01",
        model_size: str = "yolo11n",
        confidence: float = 0.35,
        use_demo_mode: bool = False,
        recording_path: Optional[str] = None,  # if set, save annotated MP4 here
    ):
        self.alert_manager  = alert_manager
        self.camera_id      = camera_id
        self.confidence     = confidence
        self.use_demo_mode  = use_demo_mode
        self.recording_path = recording_path

        # Per-track state
        self._suspicious_counter: dict[int, int] = defaultdict(int)
        self._person_colors:      dict[int, tuple] = {}
        # hand boxes currently active for suspicious persons {person_id: box}
        self.active_hand_boxes:   dict[int, tuple] = {}

        # Rolling Buffer for 6-second alert clips (~25fps * 6 = 150 frames)
        self._frame_buffer: deque = deque(maxlen=150)
        self._pending_clips: list[dict] = []

        # Stats
        self.frame_count    = 0
        self.active_persons = 0
        self.fps_display    = 0.0
        self._fps_times: deque = deque(maxlen=30)

        self._lock           = threading.Lock()
        self._running        = False
        self._annotated_frame: Optional[np.ndarray] = None
        self._video_writer:   Optional[cv2.VideoWriter] = None

        # Load model
        if YOLO_AVAILABLE and not use_demo_mode:
            print(f"[Detector] Loading {model_size}.pt and {model_size}-pose.pt …")
            self.model_bag = YOLO(f"{model_size}.pt")
            self.model_pose = YOLO(f"{model_size}-pose.pt")
            self.model_bag.fuse()
            self.model_pose.fuse()
            self.model = True # Backward compatibility check
            print("[Detector] Models ready.")
        else:
            self.model = None
            self.model_bag = None
            self.model_pose = None
            if not use_demo_mode:
                print("[Detector] ultralytics missing — demo mode forced.")
                self.use_demo_mode = True
            else:
                print("[Detector] DEMO mode.")

    # ── Public ────────────────────────────────────────────────────────────────

    def get_annotated_frame_jpeg(self) -> Optional[bytes]:
        with self._lock:
            frame = self._annotated_frame
        if frame is None:
            return None
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return bytes(buf)

    def get_suspicious_hand_boxes(self) -> dict:
        """Return current suspicious hand regions {pid: [x1,y1,x2,y2]}."""
        with self._lock:
            return dict(self.active_hand_boxes)

    def process_source(self, source) -> Generator[np.ndarray, None, None]:
        if self.use_demo_mode:
            yield from self._demo_loop()
            return

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source: {source}")

        # Init recorder
        if self.recording_path:
            fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._video_writer = cv2.VideoWriter(
                self.recording_path, fourcc, fps_src, (w, h)
            )
            print(f"[Detector] Recording → {self.recording_path} ({w}×{h} @ {fps_src:.1f}fps)")

        self._running = True
        try:
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    break

                annotated = self._process_frame(frame)

                if self._video_writer:
                    self._video_writer.write(annotated)

                with self._lock:
                    self._annotated_frame = annotated
                yield annotated
        finally:
            cap.release()
            if self._video_writer:
                self._video_writer.release()
                self._video_writer = None
                print("[Detector] Recording saved.")
            self._running = False

    def stop(self):
        self._running = False

    # ── Core frame processing ─────────────────────────────────────────────────

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        t0 = time.time()
        self.frame_count += 1
        annotated = frame.copy()

        if self.use_demo_mode or self.model is None:
            self._run_demo_detections(annotated)
        else:
            self._run_yolo_detections(frame, annotated)

        self._fps_times.append(time.time() - t0)
        if len(self._fps_times) == self._fps_times.maxlen:
            self.fps_display = round(
                1.0 / (sum(self._fps_times) / len(self._fps_times)), 1
            )

        self._draw_hud(annotated)
        self._frame_buffer.append(annotated.copy())

        # Update pending 6s clips
        completed = []
        for clip in self._pending_clips:
            if clip["frames_needed"] > 0:
                clip["frames_collected"].append(annotated.copy())
                clip["frames_needed"] -= 1
            if clip["frames_needed"] == 0:
                completed.append(clip)
        
        for clip in completed:
            self._pending_clips.remove(clip)
            threading.Thread(target=self._save_clip, args=(clip,), daemon=True).start()

        return annotated

    def _save_clip(self, clip: dict):
        alert_id = clip["alert_id"]
        frames = clip["frames_collected"]
        fps = clip["fps"]
        w, h = clip["w"], clip["h"]

        alerts_dir = Path(__file__).parent / "alerts"
        alerts_dir.mkdir(exist_ok=True)
        filename = f"alert_{alert_id}.mp4"
        out_path = str(alerts_dir / filename)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
        for f in frames:
            writer.write(f)
        writer.release()
        
        self.alert_manager.notify_video_ready(alert_id, filename)

    # ── YOLOv8 + BoTSORT ──────────────────────────────────────────────────────

    def _run_yolo_detections(self, frame: np.ndarray, annotated: np.ndarray):
        results_pose = self.model_pose.track(
            frame,
            persist=True,
            conf=self.confidence,
            iou=0.45,
            classes=[PERSON_CLASS],
            tracker="botsort.yaml",
            verbose=False,
        )

        results_bags = self.model_bag(
            frame,
            conf=self.confidence,
            iou=0.45,
            classes=list(BAG_CLASSES),
            verbose=False,
        )

        bags = []
        if results_bags and results_bags[0].boxes is not None:
            boxes = results_bags[0].boxes
            for i in range(len(boxes)):
                bags.append(boxes.xyxy[i].tolist())

        persons = []
        if results_pose and results_pose[0].boxes is not None:
            boxes = results_pose[0].boxes
            keypoints = results_pose[0].keypoints
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].tolist()
                tid  = int(boxes.id[i]) if boxes.id is not None else None
                conf = float(boxes.conf[i])
                
                wrists = []
                hips = []
                if keypoints is not None and keypoints.xy is not None:
                    kpts = keypoints.xy[i]
                    if len(kpts) > 12: # YOLO pose has 17 keypoints
                        lw = kpts[9].tolist()
                        rw = kpts[10].tolist()
                        lh = kpts[11].tolist()
                        rh = kpts[12].tolist()
                        # Only use valid points
                        if lw[0] > 0 and lw[1] > 0: wrists.append(lw)
                        if rw[0] > 0 and rw[1] > 0: wrists.append(rw)
                        if lh[0] > 0 and lh[1] > 0: hips.append(lh)
                        if rh[0] > 0 and rh[1] > 0: hips.append(rh)
                persons.append((tid, xyxy, conf, wrists, hips))

        self.active_persons = len(persons)
        new_hand_boxes: dict[int, tuple] = {}

        for tid, pbox, conf, wrists, hips in persons:
            color = self._color(tid or 0)
            
            # Form hand box from wrists for UI fallback if needed
            hand_box = None
            if wrists:
                wx, wy = wrists[0]
                hand_box = (wx - 20, wy - 20, wx + 20, wy + 20)
            else:
                hand_box = _hand_region(pbox)
                
            is_susp  = self._evaluate_suspicious(tid, wrists, hips, hand_box, bags, annotated.copy())

            x1, y1, x2, y2 = map(int, pbox)
            hx1, hy1, hx2, hy2 = map(int, hand_box)

            border = (0, 0, 220) if is_susp else color
            thickness = 3 if is_susp else 2
            
            if is_susp:
                cv2.rectangle(annotated, (x1-2, y1-2), (x2+2, y2+2), (0, 0, 255), 3)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), border, thickness)

            label = f"P-{tid}" if tid else "Person"
            if is_susp:
                label += "  WARNING"
            cv2.putText(annotated, label, (x1, max(y1-8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, border, 2)

            self._draw_hand_box(annotated, (hx1, hy1, hx2, hy2), is_susp)

            if is_susp and tid:
                new_hand_boxes[tid] = (hx1, hy1, hx2, hy2)

            if wrists:
                for wx, wy in wrists:
                    cv2.circle(annotated, (int(wx), int(wy)), 5, (0, 255, 0), -1)

        for bbox in bags:
            bx1, by1, bx2, by2 = map(int, bbox)
            cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 215, 255), 2)
            cv2.putText(annotated, "Bag", (bx1, by1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 215, 255), 1)

        with self._lock:
            self.active_hand_boxes = new_hand_boxes

    # ── Suspicious action evaluator ────────────────────────────────────────────

    def _evaluate_suspicious(self, tid, wrists, hips, hand_box, bags, snap) -> bool:
        if tid is None:
            return False
            
        intersect = False
        # Phase 7 State-of-the-Art Logic: Check if exact wrist (X,Y) falls inside bag box OR is very close to a hip (pocket)
        if wrists:
            for wx, wy in wrists:
                # 1. Bag Check
                for bx1, by1, bx2, by2 in bags:
                    pad = 15
                    if (bx1 - pad) <= wx <= (bx2 + pad) and (by1 - pad) <= wy <= (by2 + pad):
                        intersect = True
                        break
                if intersect: break
                
                # 2. Pocket Check (Hip Proximity)
                if not intersect and hips:
                    for hx, hy in hips:
                        dist = ((wx - hx)**2 + (wy - hy)**2) ** 0.5
                        if dist < 45:  # roughly 45 pixels threshold for "hand in pocket"
                            intersect = True
                            break
                    if intersect: break
        else:
            # Fallback naive logic
            max_iou = max((_iou(hand_box, b) for b in bags), default=0.0)
            if max_iou >= SUSPICIOUS_IOU_THRESHOLD:
                intersect = True

        if intersect:
            self._suspicious_counter[tid] += 1
        else:
            self._suspicious_counter[tid] = max(0, self._suspicious_counter[tid] - 1)

        count = self._suspicious_counter[tid]
        if count >= SUSPICIOUS_FRAMES_THRESHOLD:
            conf = min(0.97, 0.50 + count * 0.015)
            alert = self.alert_manager.try_add_alert(
                person_id=tid,
                confidence=conf,
                camera_id=self.camera_id,
                description=f"Person #{tid} detected concealing merchandise",
                frame=snap,
            )
            # If a new alert was successfully registered, queue a video clip
            if alert:
                self._pending_clips.append({
                    "alert_id": alert.id,
                    "frames_collected": list(self._frame_buffer),
                    "frames_needed": 75,  # 3 seconds at ~25fps
                    "fps": 25.0,
                    "w": snap.shape[1],
                    "h": snap.shape[0]
                })
            return True
        return False

    # ── Hand box drawing (flashing when suspicious) ───────────────────────────

    def _draw_hand_box(self, frame, hbox, suspicious: bool):
        hx1, hy1, hx2, hy2 = hbox
        flash_on = (self.frame_count // FLASH_PERIOD) % 2 == 0

        if suspicious:
            # Thick red flashing box
            if flash_on:
                # Filled semi-transparent red overlay
                overlay = frame.copy()
                cv2.rectangle(overlay, (hx1, hy1), (hx2, hy2), (0, 0, 255), -1)
                cv2.addWeighted(overlay, 0.30, frame, 0.70, 0, frame)
                cv2.rectangle(frame, (hx1-2, hy1-2), (hx2+2, hy2+2), (0, 0, 255), 4)
            else:
                cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (0, 80, 255), 2)

            # Label
            cv2.putText(frame, "HAND ⚠", (hx1, hy1-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        else:
            # Subtle cyan box (always drawn for debug transparency)
            cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (200, 200, 40), 1)

    # ── Demo loop ─────────────────────────────────────────────────────────────

    def _demo_loop(self):
        self._running = True
        W, H = 960, 540
        try:
            while self._running:
                frame    = self._make_store_bg(W, H)
                annotated = self._process_frame(frame)
                with self._lock:
                    self._annotated_frame = annotated
                yield annotated
                time.sleep(1 / 25)
        finally:
            self._running = False

    def _run_demo_detections(self, annotated: np.ndarray):
        H, W = annotated.shape[:2]
        t = self.frame_count / 30.0

        persons = [
            {"id": 1, "x": int(W*.18 + W*.05*np.sin(t*.5)), "y": int(H*.28), "w": 85,  "h": 210},
            {"id": 2, "x": int(W*.52 + W*.03*np.cos(t*.3)), "y": int(H*.24), "w": 92,  "h": 225},
            {"id": 3, "x": int(W*.77),                       "y": int(H*.32 + H*.03*np.sin(t*.7)), "w": 78, "h": 195},
        ]
        p2 = persons[1]
        bag_box = (p2["x"]+12, p2["y"]+p2["h"]//2, p2["x"]+62, p2["y"]+p2["h"]//2+65)
        bags = [bag_box]

        self.active_persons = len(persons)
        new_hand: dict[int, tuple] = {}

        for p in persons:
            x1, y1, x2, y2 = p["x"], p["y"], p["x"]+p["w"], p["y"]+p["h"]
            pid  = p["id"]
            pbox = (x1, y1, x2, y2)
            hbox = tuple(map(int, _hand_region(pbox)))
            
            # Generate dummy wrists for demo
            wx = hbox[0] + (hbox[2] - hbox[0])/2
            wy = hbox[1] + (hbox[3] - hbox[1])/2
            wrists = [[wx, wy]]
            
            is_s = self._evaluate_suspicious(pid, wrists, [], hbox, bags, annotated.copy())

            color  = self._color(pid)
            border = (0, 0, 220) if is_s else color
            thick  = 3 if is_s else 2

            if is_s:
                cv2.rectangle(annotated, (x1-2, y1-2), (x2+2, y2+2), (0,0,255), 3)
                new_hand[pid] = hbox

            cv2.rectangle(annotated, (x1, y1), (x2, y2), border, thick)
            label = f"P-{pid}" + ("  WARNING" if is_s else "")
            cv2.putText(annotated, label, (x1, max(y1-8,12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, border, 2)
            self._draw_hand_box(annotated, hbox, is_s)
            
            for wx, wy in wrists:
                cv2.circle(annotated, (int(wx), int(wy)), 5, (0, 255, 0), -1)

        for bx1, by1, bx2, by2 in bags:
            cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0,215,255), 2)
            cv2.putText(annotated, "Bag", (bx1, by1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,215,255), 1)

        with self._lock:
            self.active_hand_boxes = new_hand

    def _make_store_bg(self, W, H) -> np.ndarray:
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        for y in range(H):
            v = int(52 + (y/H)*58)
            frame[y, :] = (v, max(0, v-5), max(0, v-12))
        frame[:58, :] = (22, 22, 28)
        for sx in [60, 145, 230, W-75, W-160, W-245]:
            for sy in [78, 138, 198, 258]:
                cv2.rectangle(frame, (sx-42, sy), (sx+42, sy+50), (75, 65, 55), -1)
                cv2.rectangle(frame, (sx-42, sy), (sx+42, sy+50), (95, 85, 75), 1)
                for i, c in enumerate([(175,55,55),(55,115,175),(55,175,85),(175,145,35)]):
                    px = sx - 34 + i*19
                    cv2.rectangle(frame, (px, sy+4), (px+15, sy+44), c, -1)
        for lx in [W//4, W//2, 3*W//4]:
            cv2.fillPoly(frame, [np.array([[lx-20,58],[lx+20,58],[lx+30,88],[lx-30,88]],np.int32)], (215,210,195))
            ov = frame.copy()
            cv2.ellipse(ov, (lx, 80), (58, 88), 0, 0, 360, (198,195,175), -1)
            cv2.addWeighted(ov, 0.14, frame, 0.86, 0, frame)
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, f"CAM-01  {ts}", (10, H-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (155,155,155), 1)
        return frame

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _color(self, track_id: int) -> tuple:
        if track_id not in self._person_colors:
            rng = np.random.default_rng(track_id * 31337)
            r, g, b = rng.integers(80, 230, size=3)
            self._person_colors[track_id] = (int(b), int(g), int(r))
        return self._person_colors[track_id]

    def _draw_hud(self, frame: np.ndarray):
        H, W = frame.shape[:2]
        ov = frame.copy()
        cv2.rectangle(ov, (0, 0), (W, 36), (16, 18, 24), -1)
        cv2.addWeighted(ov, 0.72, frame, 0.28, 0, frame)
        mode = "DEMO" if self.use_demo_mode else "LIVE"
        cv2.putText(
            frame,
            f"ShopliftGuard  [{mode}]  FPS:{self.fps_display}  "
            f"Persons:{self.active_persons}  Alerts:{self.alert_manager.total_count}",
            (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 218, 115), 1
        )
        cv2.putText(frame, self.camera_id, (W-88, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (175, 175, 175), 1)
