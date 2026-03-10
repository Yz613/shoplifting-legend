"""
Detector — YOLO11 person/pose/object detection + BoTSORT tracking
+ pickup-chain suspicious action logic:
  empty hand reaches source -> hand returns with item -> conceal to bag/pocket
+ flashing hand highlight + video recording output
"""

import time
import threading
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional, Generator, Any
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
FRIDGE_CLASS = 72
COCO_CLASS_COUNT = 80
# "Something in hand" logic: treat any non-person/non-bag/non-fridge class as a potential item.
HAND_ITEM_CLASSES = set(range(COCO_CLASS_COUNT)) - {PERSON_CLASS} - BAG_CLASSES - {FRIDGE_CLASS}
SOURCE_FIXTURE_CLASSES = {FRIDGE_CLASS}

# ── Pickup-chain tuning ───────────────────────────────────────────────────────
REACH_EMPTY_FRAMES = 2
HOLD_CONFIRM_FRAMES = 2
RETURN_CONFIRM_FRAMES = 2
CONCEAL_CONFIRM_FRAMES = 4
CONCEAL_FORCE_FRAMES = 10
CHAIN_TIMEOUT_FRAMES = 120
HOLD_EMA_ALPHA = 0.45
HOLD_CONF_HIGH = 0.45
HOLD_CONF_LOW = 0.20
RECENT_SOURCE_WINDOW = 90
RECENT_HOLD_WINDOW = 90
POCKET_EXTRA_CONFIRM_FRAMES = 2
FLASH_PERIOD = 5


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

class Detector:
    def __init__(
        self,
        alert_manager: AlertManager,
        camera_id:  str = "CAM-01",
        model_size: str = "yolo11s",
        confidence: float = 0.35,
        use_demo_mode: bool = False,
        recording_path: Optional[str] = None,  # if set, save annotated MP4 here
        custom_zone: Optional[list] = None,
        benchmark_debug: bool = False,
    ):
        self.alert_manager  = alert_manager
        self.camera_id      = camera_id
        self.confidence     = confidence
        self.use_demo_mode  = use_demo_mode
        self.recording_path = recording_path
        self.custom_zone = custom_zone
        self.benchmark_debug = benchmark_debug

        # Per-track state
        self._person_colors:      dict[int, tuple] = {}
        self._person_state:       dict[int, str] = defaultdict(lambda: "IDLE")
        self._state_age:          dict[int, int] = defaultdict(int)
        self._empty_source_hits:  dict[int, int] = defaultdict(int)
        self._hold_hits:          dict[int, int] = defaultdict(int)
        self._return_hits:        dict[int, int] = defaultdict(int)
        self._conceal_hits:       dict[int, int] = defaultdict(int)
        self._bag_conceal_hits:   dict[int, int] = defaultdict(int)
        self._pocket_conceal_hits: dict[int, int] = defaultdict(int)
        self._hold_ema:           dict[int, float] = defaultdict(float)
        self._recent_source_age:  dict[int, int] = defaultdict(lambda: CHAIN_TIMEOUT_FRAMES + 1)
        self._recent_explicit_source_age: dict[int, int] = defaultdict(lambda: CHAIN_TIMEOUT_FRAMES + 1)
        self._recent_hold_age:    dict[int, int] = defaultdict(lambda: CHAIN_TIMEOUT_FRAMES + 1)
        # Keep bag/person binding so concealment is tied to a specific carried bag.
        self._person_bag_binding: dict[int, int] = {} # {tid: obj_id}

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
        self._debug_context: str = ""
        self._debug_events: dict[str, int] = defaultdict(int)
        self._debug_state_frames: dict[str, int] = defaultdict(int)
        self._debug_transitions: dict[str, int] = defaultdict(int)
        self._debug_unique_tids: set[int] = set()
        self._debug_track_peaks: dict[int, dict[str, float]] = {}

        # Load model
        if YOLO_AVAILABLE and not use_demo_mode:
            print(f"[Detector] Loading {model_size}.pt and {model_size}-pose.pt …")
            
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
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

    def _reset_debug_state(self, debug_context: Optional[str] = None):
        self._debug_context = debug_context or ""
        self._debug_events = defaultdict(int)
        self._debug_state_frames = defaultdict(int)
        self._debug_transitions = defaultdict(int)
        self._debug_unique_tids = set()
        self._debug_track_peaks = {}

    def _debug_inc(self, key: str, amount: int = 1):
        if not self.benchmark_debug:
            return
        self._debug_events[key] += amount

    def _debug_update_track_peaks(self, tid: int):
        if not self.benchmark_debug:
            return
        peak = self._debug_track_peaks.setdefault(
            tid,
            {
                "hold_hits": 0,
                "return_hits": 0,
                "conceal_hits": 0,
                "bag_conceal_hits": 0,
                "pocket_conceal_hits": 0,
                "hold_ema": 0.0,
            },
        )
        peak["hold_hits"] = max(peak["hold_hits"], int(self._hold_hits[tid]))
        peak["return_hits"] = max(peak["return_hits"], int(self._return_hits[tid]))
        peak["conceal_hits"] = max(peak["conceal_hits"], int(self._conceal_hits[tid]))
        peak["bag_conceal_hits"] = max(peak["bag_conceal_hits"], int(self._bag_conceal_hits[tid]))
        peak["pocket_conceal_hits"] = max(peak["pocket_conceal_hits"], int(self._pocket_conceal_hits[tid]))
        peak["hold_ema"] = max(peak["hold_ema"], float(self._hold_ema[tid]))

    def get_debug_snapshot(self) -> dict[str, Any]:
        if not self.benchmark_debug:
            return {}
        return {
            "context": self._debug_context,
            "frame_count": int(self.frame_count),
            "active_persons_last_frame": int(self.active_persons),
            "unique_tids": len(self._debug_unique_tids),
            "events": dict(self._debug_events),
            "state_frame_counts": dict(self._debug_state_frames),
            "state_transitions": dict(self._debug_transitions),
            "track_peaks": self._debug_track_peaks,
        }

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
        if self.benchmark_debug and not self._debug_context:
            self._debug_context = str(source)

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

    def reset_for_new_source(
        self,
        alert_manager: Optional[AlertManager] = None,
        camera_id: Optional[str] = None,
        debug_context: Optional[str] = None,
    ):
        """Reset per-video runtime state while keeping loaded models in memory."""
        if alert_manager is not None:
            self.alert_manager = alert_manager
        if camera_id is not None:
            self.camera_id = camera_id

        self._person_colors.clear()
        self._person_state.clear()
        self._state_age.clear()
        self._empty_source_hits.clear()
        self._hold_hits.clear()
        self._return_hits.clear()
        self._conceal_hits.clear()
        self._bag_conceal_hits.clear()
        self._pocket_conceal_hits.clear()
        self._hold_ema.clear()
        self._recent_source_age.clear()
        self._recent_hold_age.clear()
        self._person_bag_binding.clear()
        self._frame_buffer.clear()
        self._pending_clips.clear()
        self._fps_times.clear()
        self._demo_alerts_sent.clear()
        self.frame_count = 0
        self.active_persons = 0
        self.fps_display = 0.0
        self._annotated_frame = None
        self._running = False
        self._reset_debug_state(debug_context=debug_context)

        # BoTSORT state persists on the predictor; reset it so clips remain independent.
        for model in (self.model_bag, self.model_pose):
            predictor = getattr(model, "predictor", None)
            trackers = getattr(predictor, "trackers", None)
            if not trackers:
                continue
            for tracker in trackers:
                if hasattr(tracker, "reset"):
                    tracker.reset()

    def _cleanup_track_state(self, active_tids: set[int]):
        tracked_maps = [
            self._person_state,
            self._state_age,
            self._empty_source_hits,
            self._hold_hits,
            self._return_hits,
            self._conceal_hits,
            self._bag_conceal_hits,
            self._pocket_conceal_hits,
            self._hold_ema,
            self._recent_source_age,
            self._recent_explicit_source_age,
            self._recent_hold_age,
            self._person_bag_binding,
        ]
        for mapping in tracked_maps:
            for tid in list(mapping.keys()):
                if tid not in active_tids:
                    del mapping[tid]

    # ── Core frame processing ─────────────────────────────────────────────────

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        t0 = time.time()
        self.frame_count += 1
        self._debug_inc("frames_processed")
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
            classes=sorted(list(BAG_CLASSES | SOURCE_FIXTURE_CLASSES | HAND_ITEM_CLASSES)),
            verbose=False,
            device=self.device,
            half=self.use_half,
            imgsz=480,
        )

        bags = []
        hand_items = []
        source_fixtures = []
        if results_bags and results_bags[0].boxes is not None:
            boxes = results_bags[0].boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i])
                box = boxes.xyxy[i].tolist()
                obj_id = int(boxes.id[i]) if boxes.id is not None else -1
                if cls_id in BAG_CLASSES:
                    bags.append((obj_id, box))
                elif cls_id in SOURCE_FIXTURE_CLASSES:
                    source_fixtures.append((obj_id, cls_id, box))
                elif cls_id in HAND_ITEM_CLASSES:
                    hand_items.append((obj_id, cls_id, box))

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
        if self.benchmark_debug:
            if persons:
                self._debug_inc("frames_with_person")
            self._debug_inc("person_detections", len(persons))
            for tid, *_ in persons:
                if tid is not None:
                    self._debug_unique_tids.add(tid)

        active_tids = {p[0] for p in persons if p[0] is not None}
        self._cleanup_track_state(active_tids)

        for tid, pbox, conf, wrists, hips, arms, head in persons:
            color = self._color(tid or 0)
            
            is_susp  = self._evaluate_suspicious(
                tid=tid,
                pbox=pbox,
                wrists=wrists,
                hips=hips,
                bags=bags,
                hand_items=hand_items,
                source_fixtures=source_fixtures,
                snap=annotated.copy(),
            )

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

        for mid, _, mbox in hand_items:
            mx1, my1, mx2, my2 = map(int, mbox)
            cv2.rectangle(annotated, (mx1, my1), (mx2, my2), (255, 100, 200), 1)
            cv2.putText(annotated, f"Item-{mid}", (mx1, my1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 100, 200), 1)

        with self._lock:
            # Removed active_hand_boxes usage, we don't need to report it externally
            pass

    # ── Suspicious action evaluator ────────────────────────────────────────────

    def _evaluate_suspicious(
        self,
        tid,
        pbox,
        wrists,
        hips,
        bags,
        hand_items,
        source_fixtures,
        snap,
    ) -> bool:
        """
        Pickup-chain logic:
        1) Hand reaches a source area while empty
        2) Hand returns holding something
        3) Hand goes to pocket or bag and item disappears (or remains concealed long enough)
        """
        if tid is None or not wrists:
            self._debug_inc("frames_without_valid_tid_or_wrists")
            return False

        def wrist_in_box(wx, wy, box, pad=0.0):
            x1, y1, x2, y2 = box
            return (x1 - pad) <= wx <= (x2 + pad) and (y1 - pad) <= wy <= (y2 + pad)

        def set_state(new_state: str):
            old_state = self._person_state[tid]
            if self.benchmark_debug and old_state != new_state:
                trans_key = f"{old_state}->{new_state}"
                self._debug_transitions[trans_key] += 1
                self._debug_inc(f"transition_{old_state}_to_{new_state}")
            self._person_state[tid] = new_state
            self._state_age[tid] = 0

        p_width = pbox[2] - pbox[0]
        dynamic_pocket_dist = max(12.0, min(56.0, p_width * 0.14))

        # Keep bag/person association stable across frames.
        bound_bag_id = self._person_bag_binding.get(tid)
        bound_bag = None
        if bound_bag_id is not None:
            for bid, bbox in bags:
                if bid == bound_bag_id:
                    bound_bag = bbox
                    break
        if bound_bag is None:
            best_iou = 0.0
            for bid, bbox in bags:
                iou = _iou(pbox, bbox)
                if iou > best_iou and iou > 0.0:
                    best_iou = iou
                    bound_bag = bbox
                    if bid != -1:
                        self._person_bag_binding[tid] = bid
        associated_bags = [bound_bag] if bound_bag is not None else []

        source_touch = False
        holding_now = False

        # Custom zone can be used as a "source zone" (shelves/freezers/racks).
        zone_pts = None
        if getattr(self, "custom_zone", None) and len(self.custom_zone) > 2:
            H, W = snap.shape[:2]
            zone_pts = np.array([[(p["x"] * W), (p["y"] * H)] for p in self.custom_zone], np.int32)

        for wx, wy in wrists:
            if zone_pts is not None and cv2.pointPolygonTest(zone_pts, (wx, wy), False) >= 0:
                source_touch = True

            for _, _, fixture_box in source_fixtures:
                if wrist_in_box(wx, wy, fixture_box, pad=16):
                    source_touch = True
                    break

            for _, _, item_box in hand_items:
                if not wrist_in_box(wx, wy, item_box, pad=14):
                    continue
                # If the item overlaps the person's body, treat it as "being carried".
                if _iou(item_box, pbox) > 0.04:
                    holding_now = True

        bag_conceal_touch = False
        pocket_conceal_touch = False
        for wx, wy in wrists:
            # Into associated bag
            for bx1, by1, bx2, by2 in associated_bags:
                if wrist_in_box(wx, wy, (bx1, by1, bx2, by2), pad=8):
                    bag_conceal_touch = True
                    break
            if bag_conceal_touch:
                break

            # Into pocket region (close to either hip)
            for hx, hy in hips:
                if _distance((wx, wy), (hx, hy)) < dynamic_pocket_dist:
                    pocket_conceal_touch = True
                    break
            if pocket_conceal_touch:
                break
        conceal_touch = bag_conceal_touch or pocket_conceal_touch

        body_cx = (pbox[0] + pbox[2]) * 0.5
        body_cy = (pbox[1] + pbox[3]) * 0.5
        p_height = pbox[3] - pbox[1]
        avg_hip_y = (sum(h[1] for h in hips) / len(hips)) if hips else (pbox[1] + 0.72 * p_height)
        torso_box = (
            pbox[0] + (0.22 * p_width),
            pbox[1] + (0.18 * p_height),
            pbox[2] - (0.22 * p_width),
            pbox[3] - (0.10 * p_height),
        )
        reach_like = False
        return_to_body = False
        for wx, wy in wrists:
            if wrist_in_box(wx, wy, torso_box, pad=8):
                return_to_body = True
            if _distance((wx, wy), (body_cx, body_cy)) > (0.48 * p_width) and wy < avg_hip_y:
                reach_like = True

        if self.benchmark_debug:
            self._debug_unique_tids.add(tid)
            self._debug_state_frames[self._person_state[tid]] += 1
            self._debug_inc("frames_with_wrists")
            if source_touch:
                self._debug_inc("source_touch_frames")
            if holding_now:
                self._debug_inc("holding_now_frames")
            if bag_conceal_touch:
                self._debug_inc("bag_conceal_touch_frames")
            if pocket_conceal_touch:
                self._debug_inc("pocket_conceal_touch_frames")
            if conceal_touch:
                self._debug_inc("conceal_touch_frames")
            if return_to_body:
                self._debug_inc("return_to_body_frames")
            if reach_like:
                self._debug_inc("reach_like_frames")

        # Smooth held-item signal so brief detector drops don't instantly flip state.
        prev_hold = self._hold_ema[tid]
        self._hold_ema[tid] = (HOLD_EMA_ALPHA * (1.0 if holding_now else 0.0)) + ((1.0 - HOLD_EMA_ALPHA) * prev_hold)
        holding_conf = self._hold_ema[tid] >= HOLD_CONF_HIGH
        empty_conf = self._hold_ema[tid] <= HOLD_CONF_LOW
        if holding_conf:
            self._debug_inc("holding_conf_frames")
        if empty_conf:
            self._debug_inc("empty_conf_frames")

        # Keep short recency windows so we can tolerate a few dropped detections.
        # Balanced low-FP mode:
        # keep high-recall source evidence, but rely on stricter conceal confirmation later
        # to prevent spurious alerts.
        source_evidence = source_touch or (reach_like and not conceal_touch)
        if source_evidence:
            self._debug_inc("source_evidence_frames")
        if source_evidence:
            self._recent_source_age[tid] = 0
        else:
            self._recent_source_age[tid] = min(CHAIN_TIMEOUT_FRAMES + 1, self._recent_source_age[tid] + 1)
        if source_touch:
            self._recent_explicit_source_age[tid] = 0
        else:
            self._recent_explicit_source_age[tid] = min(CHAIN_TIMEOUT_FRAMES + 1, self._recent_explicit_source_age[tid] + 1)

        if holding_now or holding_conf:
            self._recent_hold_age[tid] = 0
        else:
            self._recent_hold_age[tid] = min(CHAIN_TIMEOUT_FRAMES + 1, self._recent_hold_age[tid] + 1)

        state = self._person_state[tid]
        if state not in {"IDLE", "REACH_EMPTY", "HAS_ITEM"}:
            set_state("IDLE")
            state = "IDLE"

        self._state_age[tid] += 1
        state_age = self._state_age[tid]

        if state == "IDLE":
            self._conceal_hits[tid] = 0
            self._bag_conceal_hits[tid] = 0
            self._pocket_conceal_hits[tid] = 0
            self._hold_hits[tid] = max(0, self._hold_hits[tid] - 1)
            self._return_hits[tid] = max(0, self._return_hits[tid] - 1)
            if source_evidence and empty_conf:
                self._empty_source_hits[tid] += 1
                if self._empty_source_hits[tid] >= REACH_EMPTY_FRAMES:
                    set_state("REACH_EMPTY")
                    self._hold_hits[tid] = 0
                    self._return_hits[tid] = 0
            else:
                self._empty_source_hits[tid] = max(0, self._empty_source_hits[tid] - 1)
            self._debug_update_track_peaks(tid)
            return False

        if state == "REACH_EMPTY":
            if holding_now or holding_conf:
                self._hold_hits[tid] += 1
            else:
                self._hold_hits[tid] = max(0, self._hold_hits[tid] - 1)

            if return_to_body:
                self._return_hits[tid] += 1
            else:
                self._return_hits[tid] = max(0, self._return_hits[tid] - 1)

            if self._hold_hits[tid] >= HOLD_CONFIRM_FRAMES or self._return_hits[tid] >= RETURN_CONFIRM_FRAMES:
                set_state("HAS_ITEM")
                self._conceal_hits[tid] = 0
            elif state_age > CHAIN_TIMEOUT_FRAMES or (not source_evidence and empty_conf and self._hold_hits[tid] == 0 and self._return_hits[tid] == 0):
                self._debug_inc("reset_reach_empty_timeout_or_decay")
                set_state("IDLE")
                self._empty_source_hits[tid] = 0
                self._hold_hits[tid] = 0
                self._return_hits[tid] = 0
            self._debug_update_track_peaks(tid)
            return False

        # HAS_ITEM stage
        if conceal_touch:
            self._conceal_hits[tid] += 1
        else:
            self._conceal_hits[tid] = max(0, self._conceal_hits[tid] - 1)

        if bag_conceal_touch:
            self._bag_conceal_hits[tid] += 1
        else:
            self._bag_conceal_hits[tid] = max(0, self._bag_conceal_hits[tid] - 1)

        if pocket_conceal_touch:
            self._pocket_conceal_hits[tid] += 1
        else:
            self._pocket_conceal_hits[tid] = max(0, self._pocket_conceal_hits[tid] - 1)

        if holding_now or holding_conf:
            self._hold_hits[tid] = min(self._hold_hits[tid] + 1, CONCEAL_FORCE_FRAMES + 2)
        else:
            self._hold_hits[tid] = max(0, self._hold_hits[tid] - 1)

        if return_to_body and not conceal_touch:
            self._return_hits[tid] = min(self._return_hits[tid] + 1, CONCEAL_FORCE_FRAMES + 2)
        else:
            self._return_hits[tid] = max(0, self._return_hits[tid] - 1)

        recent_source = self._recent_source_age[tid] <= RECENT_SOURCE_WINDOW
        recent_hold = (
            self._recent_hold_age[tid] <= RECENT_HOLD_WINDOW
            or self._hold_hits[tid] >= HOLD_CONFIRM_FRAMES
            or self._hold_ema[tid] >= 0.35
        )
        recent_return = self._return_hits[tid] >= RETURN_CONFIRM_FRAMES
        bag_conceal_confirmed = self._bag_conceal_hits[tid] >= CONCEAL_CONFIRM_FRAMES
        bag_force_confirmed = self._bag_conceal_hits[tid] >= CONCEAL_FORCE_FRAMES
        pocket_conceal_confirmed = self._pocket_conceal_hits[tid] >= (CONCEAL_FORCE_FRAMES + POCKET_EXTRA_CONFIRM_FRAMES)
        item_disappeared = self._hold_ema[tid] <= HOLD_CONF_LOW
        recent_explicit_source = self._recent_explicit_source_age[tid] <= (RECENT_SOURCE_WINDOW // 2)
        if recent_source:
            self._debug_inc("recent_source_frames")
        if recent_hold:
            self._debug_inc("recent_hold_frames")
        if recent_return:
            self._debug_inc("recent_return_frames")
        if recent_explicit_source:
            self._debug_inc("recent_explicit_source_frames")
        if bag_conceal_confirmed:
            self._debug_inc("bag_conceal_confirmed_frames")
        if bag_force_confirmed:
            self._debug_inc("bag_force_confirmed_frames")
        if pocket_conceal_confirmed:
            self._debug_inc("pocket_conceal_confirmed_frames")
        if item_disappeared:
            self._debug_inc("item_disappeared_frames")

        chain_evidence = recent_source and (recent_hold or recent_return)
        bag_conceal_evidence = (
            bag_conceal_confirmed
            and (item_disappeared or bag_force_confirmed)
            and (recent_explicit_source or recent_return)
        )
        pocket_conceal_evidence = pocket_conceal_confirmed and item_disappeared and recent_explicit_source and recent_hold
        conceal_evidence = bag_conceal_evidence or pocket_conceal_evidence
        if chain_evidence:
            self._debug_inc("chain_evidence_frames")
        if bag_conceal_evidence:
            self._debug_inc("bag_conceal_evidence_frames")
        if pocket_conceal_evidence:
            self._debug_inc("pocket_conceal_evidence_frames")
        if chain_evidence and not conceal_evidence:
            self._debug_inc("chain_without_conceal_frames")
        if conceal_evidence and not chain_evidence:
            self._debug_inc("conceal_without_chain_frames")
        if chain_evidence and conceal_evidence:
            self._debug_inc("chain_and_conceal_frames")
        conceal_mode = "bag" if bag_conceal_evidence else ("pocket" if pocket_conceal_evidence else None)
        if chain_evidence and conceal_evidence:
            conf = min(0.96, 0.56 + (0.025 * self._conceal_hits[tid]))
            alert = self.alert_manager.try_add_alert(
                person_id=tid,
                confidence=conf,
                camera_id=self.camera_id,
                description=f"Person #{tid}: empty-hand shelf reach -> item pickup -> conceal in {conceal_mode or 'bag/pocket'}",
                frame=snap,
            )
            if alert:
                self._debug_inc("alerts_emitted")
                self._debug_update_track_peaks(tid)
                self._pending_clips.append({
                    "alert_id": alert.id,
                    "frames_collected": list(self._frame_buffer),
                    "frames_needed": 15,
                    "fps": max(self.fps_display, 5.0),
                    "w": snap.shape[1],
                    "h": snap.shape[0],
                })
                set_state("IDLE")
                self._empty_source_hits[tid] = 0
                self._hold_hits[tid] = 0
                self._return_hits[tid] = 0
                self._conceal_hits[tid] = 0
                self._bag_conceal_hits[tid] = 0
                self._pocket_conceal_hits[tid] = 0
                self._hold_ema[tid] = 0.0
                self._recent_source_age[tid] = CHAIN_TIMEOUT_FRAMES + 1
                self._recent_explicit_source_age[tid] = CHAIN_TIMEOUT_FRAMES + 1
                self._recent_hold_age[tid] = CHAIN_TIMEOUT_FRAMES + 1
                return True
            self._debug_inc("alert_candidates_blocked")

        if state_age > CHAIN_TIMEOUT_FRAMES and not conceal_touch:
            self._debug_inc("reset_has_item_timeout")
            set_state("IDLE")
            self._empty_source_hits[tid] = 0
            self._hold_hits[tid] = 0
            self._return_hits[tid] = 0
            self._conceal_hits[tid] = 0
            self._bag_conceal_hits[tid] = 0
            self._pocket_conceal_hits[tid] = 0
            self._debug_update_track_peaks(tid)
            return False

        if empty_conf and not conceal_touch and state_age > 35:
            self._debug_inc("reset_empty_conf_decay")
            set_state("IDLE")
            self._conceal_hits[tid] = 0
            self._bag_conceal_hits[tid] = 0
            self._pocket_conceal_hits[tid] = 0
            self._debug_update_track_peaks(tid)
            return False
        self._debug_update_track_peaks(tid)
        return conceal_touch and self._conceal_hits[tid] >= 2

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
            
            hand_items = []
            source_fixtures = []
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
                is_s = self._evaluate_suspicious(
                    tid=pid,
                    pbox=pbox,
                    wrists=wrists,
                    hips=hips,
                    bags=bags,
                    hand_items=hand_items,
                    source_fixtures=source_fixtures,
                    snap=annotated.copy(),
                )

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
