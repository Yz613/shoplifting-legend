"""
Detector — YOLOv8 person/bag/hand detection + BoTSORT tracking
+ hand-concealment suspicious action recognition
+ flashing hand highlight + video recording output
"""

import time
import math
import threading
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional, Generator
import cv2
import numpy as np
import torch

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

try:
    from .alert_manager import AlertManager
except ImportError:
    # Fallback for direct script execution from backend/ cwd.
    from alert_manager import AlertManager

# ── COCO class IDs ────────────────────────────────────────────────────────────
PERSON_CLASS  = 0
BAG_CLASSES   = {24, 26, 28}   # backpack, handbag, suitcase
MERCH_CLASSES = {39, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 64, 65, 67, 73, 74, 75, 76, 77, 79}
# Includes: bottle, cup, fork, knife, spoon, bowl, banana, apple, sandwich, orange, broccoli, carrot, hot dog, 
# pizza, donut, cake, mouse, remote, cell phone, book, clock, vase, scissors, teddy bear, toothbrush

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

def _distance(a, b) -> float:
    return ((a[0] - b[0])**2 + (a[1] - b[1])**2)**0.5

def _angle_3pt(a, b, c) -> float:
    """Calculate the inner angle at b between lines ab and bc."""
    if not all((a, b, c)):
        return 180.0
    ab = (a[0] - b[0], a[1] - b[1])
    cb = (c[0] - b[0], c[1] - b[1])
    norm_ab = (ab[0]**2 + ab[1]**2)**0.5
    norm_cb = (cb[0]**2 + cb[1]**2)**0.5
    if norm_ab * norm_cb == 0:
        return 180.0
    val = (ab[0]*cb[0] + ab[1]*cb[1]) / (norm_ab * norm_cb)
    val = max(-1.0, min(1.0, val))  # clamp for acos
    return math.degrees(math.acos(val))

class Detector:
    def __init__(
        self,
        alert_manager: AlertManager,
        camera_id:  str = "CAM-01",
        model_size: str = "yolo11n",
        confidence: float = 0.35,
        use_demo_mode: bool = False,
        recording_path: Optional[str] = None,  # if set, save annotated MP4 here
        custom_zone: Optional[list] = None,
    ):
        self.alert_manager  = alert_manager
        self.camera_id      = camera_id
        self.confidence     = confidence
        self.use_demo_mode  = use_demo_mode
        self.recording_path = recording_path
        self.custom_zone = custom_zone

        # Per-track state
        self._suspicious_counter: dict[int, int] = defaultdict(int)
        self._person_colors:      dict[int, tuple] = {}
        # Historical sliding window for calculating velocity {person_id: [(wx, wy), ...]}
        self._wrist_history:      dict[int, deque] = defaultdict(lambda: deque(maxlen=10))
        # FSM and Flow 1 state
        self._person_state:       dict[int, str] = defaultdict(lambda: "IDLE") # FSM
        self._person_bag_binding: dict[int, int] = {} # {tid: obj_id}
        self._item_history:       dict[int, deque] = defaultdict(lambda: deque(maxlen=30)) # {obj_id: [cx, cy, ...]}
        self._head_history:       dict[int, deque] = defaultdict(lambda: deque(maxlen=15))
        self._loiter_data:        dict[int, tuple] = {} # {tid: (time_started, cx, cy)}
        self._intersect_ema:      dict[int, float] = defaultdict(float)

        # Rolling Buffer for alert clips (pre-alert frames)
        self._frame_buffer: deque = deque(maxlen=30)
        self._pending_clips: list[dict] = []

        # Stats
        self.frame_count    = 0
        self.active_persons = 0
        self.fps_display    = 0.0
        self._fps_times: deque = deque(maxlen=30)

        self._lock           = threading.Lock()
        self._running        = False
        self._demo_alerts_sent: set[int] = set()
        self._annotated_frame: Optional[np.ndarray] = None
        self._video_writer:   Optional[cv2.VideoWriter] = None

        # Load model
        if YOLO_AVAILABLE and not use_demo_mode:
            print(f"[Detector] Loading {model_size}.pt and {model_size}-pose.pt …")
            
            if getattr(torch, "has_mps", False) or (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
                self.device = "mps"
                self.use_half = True
            elif torch.cuda.is_available():
                self.device = "cuda"
                self.use_half = True
            else:
                self.device = "cpu"
                self.use_half = False
                
            print(f"[Detector] Compute Device: {self.device.upper()} (FP16: {self.use_half})")

            self.model_bag = YOLO(f"{model_size}.pt")
            self.model_pose = YOLO(f"{model_size}-pose.pt")
            self.model_bag.to(self.device)
            self.model_pose.to(self.device)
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

    def set_custom_zone(self, zone: Optional[list]):
        with self._lock:
            self.custom_zone = zone

    def get_annotated_frame_jpeg(self) -> Optional[bytes]:
        with self._lock:
            frame = self._annotated_frame
            # Draw the custom zone onto the stream so the user can verify it's active
            if frame is not None and self.custom_zone and len(self.custom_zone) > 2:
                frame = frame.copy()
                H, W = frame.shape[:2]
                pts = np.array([[(p['x']*W), (p['y']*H)] for p in self.custom_zone], np.int32)
                cv2.polylines(frame, [pts], isClosed=True, color=(217, 70, 239), thickness=2)
                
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

        if self.recording_path:
            fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*"avc1")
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
            try:
                self._pending_clips.remove(clip)
            except ValueError:
                pass
            threading.Thread(target=self._save_clip, args=(clip,), daemon=True).start()

        return annotated

    def flush_pending_clips(self):
        """Immediately save any clips that were waiting for more frames."""
        with self._lock:
            for clip in list(self._pending_clips):
                try:
                    self._pending_clips.remove(clip)
                except ValueError:
                    pass
                threading.Thread(target=self._save_clip, args=(clip,), daemon=True).start()

    def _save_clip(self, clip: dict):
        alert_id = clip["alert_id"]
        frames = clip["frames_collected"]
        fps = clip["fps"]
        w, h = clip["w"], clip["h"]

        alerts_dir = Path(__file__).parent / "alerts"
        alerts_dir.mkdir(exist_ok=True)
        filename = f"alert_{alert_id}.mp4"
        out_path = str(alerts_dir / filename)

        fourcc = cv2.VideoWriter_fourcc(*"avc1")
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
            device=self.device,
            half=self.use_half,
            imgsz=480,
        )

        results_bags = self.model_bag.track(
            frame,
            persist=True,
            tracker="botsort.yaml",
            conf=min(0.20, self.confidence - 0.1), # Lower threshold to catch small items
            iou=0.45,
            classes=list(BAG_CLASSES | MERCH_CLASSES),
            verbose=False,
            device=self.device,
            half=self.use_half,
            imgsz=480,
        )

        bags = []
        merch = []
        if results_bags and results_bags[0].boxes is not None:
            boxes = results_bags[0].boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i])
                box = boxes.xyxy[i].tolist()
                obj_id = int(boxes.id[i]) if boxes.id is not None else -1
                if cls_id in BAG_CLASSES:
                    bags.append((obj_id, box))
                elif cls_id in MERCH_CLASSES:
                    merch.append((obj_id, box))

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
                arms = []
                head = None
                if keypoints is not None and keypoints.xy is not None:
                    kpts = keypoints.xy[i]
                    if len(kpts) > 12: # YOLO pose has 17 keypoints
                        nose = kpts[0].tolist()
                        ls = kpts[5].tolist()
                        rs = kpts[6].tolist()
                        le = kpts[7].tolist()
                        re = kpts[8].tolist()
                        lw = kpts[9].tolist()
                        rw = kpts[10].tolist()
                        lh = kpts[11].tolist()
                        rh = kpts[12].tolist()
                        
                        if nose[0] > 0 and nose[1] > 0: head = nose
                        
                        # Only use valid points
                        if lw[0] > 0 and lw[1] > 0: wrists.append(lw)
                        if rw[0] > 0 and rw[1] > 0: wrists.append(rw)
                        if lh[0] > 0 and lh[1] > 0: hips.append(lh)
                        if rh[0] > 0 and rh[1] > 0: hips.append(rh)
                        
                        if ls[0] > 0 and le[0] > 0 and lw[0] > 0: arms.append((ls, le, lw))
                        if rs[0] > 0 and re[0] > 0 and rw[0] > 0: arms.append((rs, re, rw))
                persons.append((tid, xyxy, conf, wrists, hips, arms, head))

        self.active_persons = len(persons)

        # Cleanup lost tracks from loiter data
        active_tids = {p[0] for p in persons if p[0] is not None}
        for abandoned_tid in list(self._loiter_data.keys()):
            if abandoned_tid not in active_tids:
                del self._loiter_data[abandoned_tid]

        for tid, pbox, conf, wrists, hips, arms, head in persons:
            color = self._color(tid or 0)
            
            is_susp  = self._evaluate_suspicious(tid, pbox, wrists, hips, arms, head, bags, merch, annotated.copy())

            x1, y1, x2, y2 = map(int, pbox)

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

            if wrists:
                for wx, wy in wrists:
                    # Flash wrists if suspicious
                    wc = (0, 0, 255) if (is_susp and (self.frame_count // FLASH_PERIOD) % 2 == 0) else (0, 255, 0)
                    cv2.circle(annotated, (int(wx), int(wy)), 6, wc, -1)

        for bid, bbox in bags:
            bx1, by1, bx2, by2 = map(int, bbox)
            cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 215, 255), 2)
            cv2.putText(annotated, f"Bag-{bid}", (bx1, by1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 215, 255), 1)

        for mid, mbox in merch:
            mx1, my1, mx2, my2 = map(int, mbox)
            cv2.rectangle(annotated, (mx1, my1), (mx2, my2), (255, 100, 200), 1)
            cv2.putText(annotated, f"Item-{mid}", (mx1, my1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 100, 200), 1)

        with self._lock:
            # Removed active_hand_boxes usage, we don't need to report it externally
            pass

    # ── Suspicious action evaluator ────────────────────────────────────────────

    def _evaluate_suspicious(self, tid, pbox, wrists, hips, arms, head, bags, merch, snap) -> bool:
        if tid is None or not wrists:
            return False
            
        intersect = False
        
        # --- FLOW 3: Context Zones & Spatial Scaling ---
        px_center, py_center = (pbox[0] + pbox[2]) / 2, (pbox[1] + pbox[3]) / 2
        p_width = pbox[2] - pbox[0]
        p_height = pbox[3] - pbox[1]
        
        # 1. Checkout Zone Suppression
        # Use custom drawn zone if available, otherwise fallback to mock zone
        is_in_checkout = False
        if getattr(self, 'custom_zone', None) and len(self.custom_zone) > 2:
            H, W = snap.shape[:2]
            pts = np.array([[(p['x']*W), (p['y']*H)] for p in self.custom_zone], np.int32)
            is_in_checkout = cv2.pointPolygonTest(pts, (px_center, py_center), False) >= 0
        else:
            is_in_checkout = (px_center < 400 and py_center > 400)
        
        # Scale the "Pocket Region" threshold dynamically based on how far away the person is.
        dynamic_pocket_dist = max(15.0, min(80.0, p_width * 0.18))

        # --- FLOW 1: Container Binding (Person -> Bag ID) ---
        bound_bag_id = self._person_bag_binding.get(tid)
        bound_bag = None
        
        if bound_bag_id is not None:
            # Check if this bag is still tracked this frame
            for bid, bbox in bags:
                if bid == bound_bag_id:
                    bound_bag = bbox
                    break
                    
        # If no bag is bound, or bound bag is lost, look for a new one intersecting the person
        if bound_bag is None:
            best_iou = 0.0
            for bid, bbox in bags:
                iou = _iou(pbox, bbox)
                if iou > best_iou and iou > 0.0:
                    best_iou = iou
                    bound_bag = bbox
                    if bid != -1:
                        self._person_bag_binding[tid] = bid
        
        associated_bags = [bound_bag] if bound_bag else []

        # 2. Check High-Fidelity Pose Triggers (Wrists into Bag or Pocket)
        for wx, wy in wrists:
            # 2a. Bag concealment check
            for bx1, by1, bx2, by2 in associated_bags:
                pad = 12
                if (bx1 - pad) <= wx <= (bx2 + pad) and (by1 - pad) <= wy <= (by2 + pad):
                    intersect = True
                    break
            if intersect: break
            
            # 2b. Pocket concealment check (wrist in extreme proximity to hip)
            if hips:
                for hx, hy in hips:
                    # Flow 3: Use dynamic width-based bounding scaling instead of hard 40px
                    if _distance((wx, wy), (hx, hy)) < dynamic_pocket_dist:
                        intersect = True
                        break
                if intersect: break

        # 2.5 Explicit Merchandise Tracking & FSM Transitions
        
        # Track items for disappearances
        visible_merch_ids = set()
        for mid, mbox in merch:
            if mid != -1:
                cx, cy = (mbox[0] + mbox[2]) / 2, (mbox[1] + mbox[3]) / 2
                self._item_history[mid].append((cx, cy))
                visible_merch_ids.add(mid)
        
        holding_item_id = None
        for wx, wy in wrists:
            for mid, mbox in merch:
                pad = 10
                if (mbox[0] - pad) <= wx <= (mbox[2] + pad) and (mbox[1] - pad) <= wy <= (mbox[3] + pad):
                    holding_item_id = mid
                    break
            if holding_item_id: break

        # Time-Series Smoothing: Exponential Moving Average
        alpha = 0.35
        current_val = 1.0 if intersect else 0.0
        self._intersect_ema[tid] = (alpha * current_val) + ((1.0 - alpha) * self._intersect_ema[tid])
        
        # Consider it effectively intersecting if EMA > 0.4 (allows 2-3 dropped frames without resetting)
        effective_intersect = self._intersect_ema[tid] > 0.4

        # FSM State Transitions
        current_state = self._person_state[tid]
        
        # IDLE -> HAS_ITEM
        if current_state == "IDLE" and holding_item_id is not None:
            # E.g. Require holding for N frames (simplified here to instant for demonstration)
            self._person_state[tid] = "HAS_ITEM"
            current_state = "HAS_ITEM"
            
        # HAS_ITEM -> ATTEMPT_CONCEAL
        if current_state == "HAS_ITEM" and effective_intersect:
            # E.g. Require M frames of intersection (simplified to instant)
            self._person_state[tid] = "ATTEMPT_CONCEAL"
            current_state = "ATTEMPT_CONCEAL"
            
        # ATTEMPT_CONCEAL -> CONCEAL_LIKELY (or revert to IDLE/HAS_ITEM)
        if current_state == "ATTEMPT_CONCEAL":
            if not effective_intersect:
                if holding_item_id is not None:
                    self._person_state[tid] = "HAS_ITEM" # Item came back out
                else:
                    # Item disappeared after entering bag!
                    self._person_state[tid] = "CONCEAL_LIKELY"
                    current_state = "CONCEAL_LIKELY"
                    
        # Return to normal suppression
        if current_state == "CONCEAL_LIKELY" and holding_item_id is not None:
            self._person_state[tid] = "HAS_ITEM" # False alarm, item reappeared
            current_state = "HAS_ITEM"

        # 3. Behavioral Heuristics (Loitering & Checking)
        behavioral_score = 0.0
        now = time.time()
        cx, cy = (pbox[0] + pbox[2]) / 2, (pbox[1] + pbox[3]) / 2
        
        # Loitering Check
        if tid not in self._loiter_data:
            self._loiter_data[tid] = (now, cx, cy)
        else:
            start_time, start_cx, start_cy = self._loiter_data[tid]
            # Reset anchor if they moved significantly (>100px)
            if _distance((cx, cy), (start_cx, start_cy)) > 100:
                self._loiter_data[tid] = (now, cx, cy)
            else:
                loiter_duration = now - start_time
                if loiter_duration > 8.0: # 8 seconds relatively stationary
                    behavioral_score += 0.3

        # Checking behavior (Head scanning)
        if head:
            self._head_history[tid].append(head)
        h_hist = self._head_history[tid]
        if len(h_hist) >= 10:
            # Sum of head movement distance over last 10 frames
            head_travel = sum(_distance(h_hist[i], h_hist[i-1]) for i in range(1, len(h_hist)))
            # If head is swiveling rapidly but body is loitering (classic scanning for cameras)
            if head_travel > 60.0 and behavioral_score > 0:
                behavioral_score += 0.4

        # 4. Kinematic Heuristics (Velocity & Angle)
        kinematic_score = 0.0
        
        # Update hand history
        if wrists:
            self._wrist_history[tid].append(wrists[0])
            
        history = self._wrist_history[tid]
        if len(history) >= 5:
            # Calculate velocity over the last 5 frames
            dist_moved = _distance(history[-1], history[-5])
            # If hand moved fast recently (>45px per 5 frames) right before concealment
            if dist_moved > 45.0:
                kinematic_score += 0.4
                
        # Calculate arm angle
        if arms:
            for s, e, w in arms:
                angle = _angle_3pt(s, e, w)
                # If arm is bent sharply (e.g. less than 135 degrees)
                if angle < 135.0:
                    kinematic_score += 0.4

        total_multiplier = kinematic_score + behavioral_score

        # Flow 3: Heavily penalize the counter if the person is in the checkout zone
        if is_in_checkout:
            self._suspicious_counter[tid] = max(0, self._suspicious_counter[tid] - 3)
            return False

        # Flow 1: We trigger if there's a concealment intersection AND FSM says CONCEAL_LIKELY
        if current_state == "CONCEAL_LIKELY":
            self._suspicious_counter[tid] += 2 + math.floor(total_multiplier)
        elif current_state == "ATTEMPT_CONCEAL":
            self._suspicious_counter[tid] += 1
        else:
            # Huge penalty for empty-handed motions (False Positives) or returning to IDLE
            self._suspicious_counter[tid] = max(0, self._suspicious_counter[tid] - 2)

        count = self._suspicious_counter[tid]
        if count >= SUSPICIOUS_FRAMES_THRESHOLD:
            conf = min(0.98, 0.50 + (count - SUSPICIOUS_FRAMES_THRESHOLD) * 0.02 + total_multiplier * 0.1)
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
                    "frames_needed": 15,  # ~3-5 seconds of post-alert footage at ~3-5fps
                    "fps": max(self.fps_display, 5.0),  # use actual fps, minimum 5
                    "w": snap.shape[1],
                    "h": snap.shape[0]
                })
            return True
        return False

        # Removed legacy fallback `_draw_hand_box` and unused store BG generators

    # ── Demo loop ─────────────────────────────────────────────────────────────

    def _demo_loop(self):
        self._running = True
        W, H = 960, 540
        try:
            while self._running:
                # Minimal blank canvas for demo loops
                frame = np.zeros((H, W, 3), dtype=np.uint8)
                cv2.putText(frame, "DEMO MODE ACTIVE", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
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
        ]
        p2 = persons[1]
        bag_box = (p2["x"]+12, p2["y"]+p2["h"]//2, p2["x"]+62, p2["y"]+p2["h"]//2+65)
        bags = [(1, bag_box)]

        self.active_persons = len(persons)

        for p in persons:
            x1, y1, x2, y2 = p["x"], p["y"], p["x"]+p["w"], p["y"]+p["h"]
            pid  = p["id"]
            pbox = (x1, y1, x2, y2)
            
            # Generate dummy wrists for demo
            wx = x1 + (x2 - x1)/2
            wy = y1 + (y2 - y1)/2
            wrists = [[wx, wy]]
            hips = [[wx, wy + 40]]
            arms = [[[wx, wy - 40], [wx + 20, wy - 20], [wx, wy]]]
            head = [wx, wy - 80]
            
            merch = []
            # Demo: after frame 60, person 2 is shown concealing an item
            if pid == 2 and self.frame_count > 60:
                bx1, by1, bx2, by2 = bag_box
                wx = (bx1 + bx2) / 2
                wy = (by1 + by2) / 2
                wrists = [[wx, wy]]
                # Only send one alert per incident for this person
                if pid not in getattr(self, "_demo_alerts_sent", set()):
                    self._demo_alerts_sent = getattr(self, "_demo_alerts_sent", set()) # Ensure it exists
                    self._demo_alerts_sent.add(pid)
                    alert = self.alert_manager.try_add_alert(
                        person_id=pid,
                        confidence=0.91,
                        camera_id=self.camera_id,
                        description="Person concealing item in bag (DEMO)",
                        frame=annotated,
                    )
                    # Queue a video clip so it gets saved to Supabase + triggers notify_video_ready
                    if alert:
                        self._pending_clips.append({
                            "alert_id": alert.id,
                            "frames_collected": list(self._frame_buffer),
                            "frames_needed": 15,
                            "fps": max(self.fps_display, 5.0),
                            "w": annotated.shape[1],
                            "h": annotated.shape[0],
                        })
                is_s = True
            else:
                is_s = self._evaluate_suspicious(pid, pbox, wrists, hips, arms, head, bags, merch, annotated.copy())

            color  = self._color(pid)
            border = (0, 0, 220) if is_s else color
            thick  = 3 if is_s else 2

            if is_s:
                cv2.rectangle(annotated, (x1-2, y1-2), (x2+2, y2+2), (0,0,255), 3)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), border, thick)
            label = f"P-{pid}" + ("  ⚠ CONCEALING" if is_s else "")
            cv2.putText(annotated, label, (x1, max(y1-8,12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, border, 2)
            
            for rx, ry in wrists:
                cv2.circle(annotated, (int(rx), int(ry)), 5, (0, 255, 0), -1)

        for _, (bx1, by1, bx2, by2) in bags:
            cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0,215,255), 2)
            cv2.putText(annotated, "Bag", (bx1, by1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,215,255), 1)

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
