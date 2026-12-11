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
from typing import Optional, Generator
import os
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

try:
    from .kinematic_classifier import (
        TemporalConfirmationTracker,
        compute_frame_kinematic_vector,
        sequence_from_track_observations,
    )
except ImportError:
    from kinematic_classifier import (
        TemporalConfirmationTracker,
        compute_frame_kinematic_vector,
        sequence_from_track_observations,
    )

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


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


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


def _segments_intersect(a1, a2, b1, b2) -> bool:
    """Return True if 2D line segments a1-a2 and b1-b2 intersect."""
    def _orient(p, q, r) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def _on_segment(p, q, r) -> bool:
        return (
            min(p[0], r[0]) - 1e-6 <= q[0] <= max(p[0], r[0]) + 1e-6
            and min(p[1], r[1]) - 1e-6 <= q[1] <= max(p[1], r[1]) + 1e-6
        )

    o1 = _orient(a1, a2, b1)
    o2 = _orient(a1, a2, b2)
    o3 = _orient(b1, b2, a1)
    o4 = _orient(b1, b2, a2)

    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    if abs(o1) <= 1e-6 and _on_segment(a1, b1, a2):
        return True
    if abs(o2) <= 1e-6 and _on_segment(a1, b2, a2):
        return True
    if abs(o3) <= 1e-6 and _on_segment(b1, a1, b2):
        return True
    if abs(o4) <= 1e-6 and _on_segment(b1, a2, b2):
        return True
    return False


def _zone_polygon_pts(custom_zone: Optional[list], height: int, width: int) -> Optional[np.ndarray]:
    """Convert normalized custom_zone dicts to pixel polygon points, or None if inactive."""
    if not custom_zone or len(custom_zone) < 3:
        return None
    pts = np.array(
        [[float(p["x"]) * width, float(p["y"]) * height] for p in custom_zone],
        dtype=np.float32,
    )
    return pts


def _track_intersects_zone(
    pbox: tuple | list,
    wrists: list,
    zone_pts: Optional[np.ndarray],
) -> bool:
    """Return True if a shopper's wrist or bounding box enters/intersects `zone_pts`."""
    if zone_pts is None or len(zone_pts) < 3:
        return True

    # 1. Check wrists inside polygon
    for wx, wy in wrists:
        if cv2.pointPolygonTest(zone_pts, (float(wx), float(wy)), False) >= 0:
            return True

    # 2. Check bbox corners & center inside polygon
    x1, y1, x2, y2 = float(pbox[0]), float(pbox[1]), float(pbox[2]), float(pbox[3])
    bbox_corners = [
        (x1, y1),
        (x2, y1),
        (x2, y2),
        (x1, y2),
        (0.5 * (x1 + x2), 0.5 * (y1 + y2)),
    ]
    for pt in bbox_corners:
        if cv2.pointPolygonTest(zone_pts, pt, False) >= 0:
            return True

    # 3. Check polygon vertices inside bbox
    for px, py in zone_pts:
        if x1 <= float(px) <= x2 and y1 <= float(py) <= y2:
            return True

    # 4. Check bbox edges intersecting polygon edges
    bbox_edges = [
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ]
    n_pts = len(zone_pts)
    for i in range(n_pts):
        p1 = (float(zone_pts[i][0]), float(zone_pts[i][1]))
        p2 = (float(zone_pts[(i + 1) % n_pts][0]), float(zone_pts[(i + 1) % n_pts][1]))
        for e1, e2 in bbox_edges:
            if _segments_intersect(p1, p2, e1, e2):
                return True

    return False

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
        detector_weights: Optional[str] = None,
        pose_weights: Optional[str] = None,
        tracker_config: str = "botsort.yaml",
        detector_imgsz: int = 480,
        pose_imgsz: int = 480,
        benchmark_mode: bool = False,
        scoring_mode: str = "kinematic",
        kinematic_threshold: float = 0.50,
        kinematic_score_every_frames: int = 30,
        kinematic_min_frames: int = 16,
        kinematic_confirm_windows: int = 2,
        kinematic_confirm_history: int = 3,
        kinematic_calibration_scale: float = 1.0,
        kinematic_calibration_bias: float = 0.0,
    ):
        self.alert_manager  = alert_manager
        self.camera_id      = camera_id
        self.confidence     = confidence
        self.use_demo_mode  = use_demo_mode
        self.recording_path = recording_path
        self.custom_zone = custom_zone
        self.tracker_config = tracker_config
        self.detector_imgsz = detector_imgsz
        self.pose_imgsz = pose_imgsz
        self.benchmark_mode = benchmark_mode
        self.reach_empty_frames = _env_int("DETECTOR_REACH_EMPTY_FRAMES", REACH_EMPTY_FRAMES)
        self.hold_confirm_frames = _env_int("DETECTOR_HOLD_CONFIRM_FRAMES", HOLD_CONFIRM_FRAMES)
        self.return_confirm_frames = _env_int("DETECTOR_RETURN_CONFIRM_FRAMES", RETURN_CONFIRM_FRAMES)
        self.conceal_confirm_frames = _env_int("DETECTOR_CONCEAL_CONFIRM_FRAMES", CONCEAL_CONFIRM_FRAMES)
        self.conceal_force_frames = _env_int("DETECTOR_CONCEAL_FORCE_FRAMES", CONCEAL_FORCE_FRAMES)
        self.chain_timeout_frames = _env_int("DETECTOR_CHAIN_TIMEOUT_FRAMES", CHAIN_TIMEOUT_FRAMES)
        self.hold_ema_alpha = _env_float("DETECTOR_HOLD_EMA_ALPHA", HOLD_EMA_ALPHA)
        self.hold_conf_high = _env_float("DETECTOR_HOLD_CONF_HIGH", HOLD_CONF_HIGH)
        self.hold_conf_low = _env_float("DETECTOR_HOLD_CONF_LOW", HOLD_CONF_LOW)
        self.recent_source_window = _env_int("DETECTOR_RECENT_SOURCE_WINDOW", RECENT_SOURCE_WINDOW)
        self.recent_hold_window = _env_int("DETECTOR_RECENT_HOLD_WINDOW", RECENT_HOLD_WINDOW)
        self.pocket_extra_confirm_frames = _env_int(
            "DETECTOR_POCKET_EXTRA_CONFIRM_FRAMES",
            POCKET_EXTRA_CONFIRM_FRAMES,
        )
        # Live scoring mode: "kinematic" (default) scores a rolling 32-frame
        # window with the trained ensemble; "heuristic" uses the pickup-chain
        # FSM in _evaluate_suspicious. Env fallback for direct construction.
        self.scoring_mode = (scoring_mode or os.environ.get("DETECTOR_SCORING_MODE") or "kinematic").strip().lower()
        if self.scoring_mode not in {"kinematic", "heuristic"}:
            print(f"[Detector] Unknown DETECTOR_SCORING_MODE={self.scoring_mode!r} — falling back to 'kinematic'.")
            self.scoring_mode = "kinematic"
        try:
            self.kinematic_threshold = max(0.0, min(1.0, float(kinematic_threshold)))
        except (TypeError, ValueError):
            self.kinematic_threshold = _env_float("KINEMATIC_THRESHOLD", 0.50)
        try:
            self.kinematic_score_every_frames = max(1, int(kinematic_score_every_frames))
        except (TypeError, ValueError):
            self.kinematic_score_every_frames = max(1, _env_int("KINEMATIC_SCORE_EVERY_FRAMES", 30))
        try:
            self.kinematic_min_frames = max(2, min(32, int(kinematic_min_frames)))
        except (TypeError, ValueError):
            self.kinematic_min_frames = max(2, min(32, _env_int("KINEMATIC_MIN_FRAMES", 16)))
        try:
            self.kinematic_confirm_windows = max(1, int(kinematic_confirm_windows))
        except (TypeError, ValueError):
            self.kinematic_confirm_windows = max(1, _env_int("KINEMATIC_CONFIRM_WINDOWS", 2))
        try:
            self.kinematic_confirm_history = max(
                self.kinematic_confirm_windows, int(kinematic_confirm_history)
            )
        except (TypeError, ValueError):
            self.kinematic_confirm_history = max(
                self.kinematic_confirm_windows, _env_int("KINEMATIC_CONFIRM_HISTORY", 3)
            )
        try:
            self.kinematic_calibration_scale = max(0.05, float(kinematic_calibration_scale))
        except (TypeError, ValueError):
            self.kinematic_calibration_scale = max(0.05, _env_float("KINEMATIC_CALIBRATION_SCALE", 1.0))
        try:
            self.kinematic_calibration_bias = float(kinematic_calibration_bias)
        except (TypeError, ValueError):
            self.kinematic_calibration_bias = _env_float("KINEMATIC_CALIBRATION_BIAS", 0.0)
        self.detector_weights = self._normalize_weights_reference(detector_weights or model_size)
        self.pose_weights = self._normalize_weights_reference(
            pose_weights or self._default_pose_weights(self.detector_weights)
        )
        self.runtime_config = {
            "requested_model": model_size,
            "detector_weights": self.detector_weights,
            "pose_weights": self.pose_weights,
            "tracker_config": self.tracker_config,
            "detector_imgsz": self.detector_imgsz,
            "pose_imgsz": self.pose_imgsz,
            "confidence": self.confidence,
            "benchmark_mode": self.benchmark_mode,
            "scoring_mode": self.scoring_mode,
            "kinematic_threshold": self.kinematic_threshold,
            "kinematic_score_every_frames": self.kinematic_score_every_frames,
            "kinematic_min_frames": self.kinematic_min_frames,
            "kinematic_confirm_windows": self.kinematic_confirm_windows,
            "kinematic_confirm_history": self.kinematic_confirm_history,
            "kinematic_calibration_scale": self.kinematic_calibration_scale,
            "kinematic_calibration_bias": self.kinematic_calibration_bias,
            "reach_empty_frames": self.reach_empty_frames,
            "hold_confirm_frames": self.hold_confirm_frames,
            "return_confirm_frames": self.return_confirm_frames,
            "conceal_confirm_frames": self.conceal_confirm_frames,
            "conceal_force_frames": self.conceal_force_frames,
            "chain_timeout_frames": self.chain_timeout_frames,
            "hold_conf_low": self.hold_conf_low,
            "recent_source_window": self.recent_source_window,
            "recent_hold_window": self.recent_hold_window,
        }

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
        self._recent_source_age:  dict[int, int] = defaultdict(lambda: self.chain_timeout_frames + 1)
        self._recent_explicit_source_age: dict[int, int] = defaultdict(lambda: self.chain_timeout_frames + 1)
        self._recent_hold_age:    dict[int, int] = defaultdict(lambda: self.chain_timeout_frames + 1)
        # Keep bag/person binding so concealment is tied to a specific carried bag.
        self._person_bag_binding: dict[int, int] = {} # {tid: obj_id}

        # Rolling Buffer for alert clips (pre-alert frames)
        self._frame_buffer: deque = deque(maxlen=30)
        self._pending_clips: list[dict] = []

        # Per-track kinematic live scoring: rolling 32-frame feature buffer per
        # active tracked shopper, sampled every 3rd frame from live pose tracker
        # outputs (no duplicate pose inference). Scored in a background thread
        # every kinematic_score_every_frames frames.
        self._track_kinematic_obs: dict[int, deque] = {}
        self._track_last_box: dict[int, np.ndarray] = {}
        self._track_last_seen_frame: dict[int, int] = {}
        self._track_kinematic_scores: dict[int, dict] = {}
        self._track_kinematic_suspicious: dict[int, bool] = {}
        self._kinematic_prev_gray: Optional[np.ndarray] = None
        self._kinematic_sample_step: int = 0
        self._kinematic_track_stale_frames: int = 45
        self._kinematic_confirm = TemporalConfirmationTracker(
            confirm_windows=self.kinematic_confirm_windows,
            confirm_history=self.kinematic_confirm_history,
        )
        self._kinematic_last_probability: Optional[float] = None
        self._kinematic_last_scores: Optional[dict] = None
        self._kinematic_scoring: bool = False
        self._kinematic_thread: Optional[threading.Thread] = None
        self._kinematic_lock = threading.Lock()
        self._kinematic_classifier = None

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
            print(
                "[Detector] Loading "
                f"detector={self.detector_weights} pose={self.pose_weights} "
                f"tracker={self.tracker_config} det_imgsz={self.detector_imgsz} "
                f"pose_imgsz={self.pose_imgsz} benchmark={self.benchmark_mode} …"
            )
            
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

            self.model_bag = YOLO(self.detector_weights)
            self.model_pose = YOLO(self.pose_weights)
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

        # Load the kinematic ensemble lazily, only in kinematic mode and not
        # in demo mode. On any failure (missing weights, bad checkpoint),
        # warn and fall back to the heuristic FSM for this Detector instance.
        if self.scoring_mode == "kinematic" and not self.use_demo_mode:
            self._load_kinematic_classifier()

    def _load_kinematic_classifier(self):
        repo_root = Path(__file__).resolve().parent.parent
        nn_path = repo_root / "models" / "kinematic_sequence_nn.pt"
        tree_path = repo_root / "models" / "kinematic_multiwindow_trees.joblib"
        if not nn_path.exists() or not tree_path.exists():
            print(
                "[Detector] Kinematic weights missing "
                f"({nn_path.name} / {tree_path.name}) — "
                "falling back to heuristic scoring."
            )
            self.scoring_mode = "heuristic"
            return
        try:
            try:
                from .kinematic_classifier import KinematicShopliftingClassifier
            except ImportError:
                from kinematic_classifier import KinematicShopliftingClassifier
            self._kinematic_classifier = KinematicShopliftingClassifier(
                nn_checkpoint_path=str(nn_path),
                tree_checkpoint_path=str(tree_path),
                pose_weights=None,
                nn_weight=0.50,
                load_pose_model=False,
                calibration_scale=self.kinematic_calibration_scale,
                calibration_bias=self.kinematic_calibration_bias,
            )
            print(
                "[Detector] Kinematic ensemble ready (reusing live pose tracker, "
                f"threshold={self.kinematic_threshold:.2f}, "
                f"score_every={self.kinematic_score_every_frames} frames, "
                f"min_frames={self.kinematic_min_frames}, "
                f"confirm={self.kinematic_confirm_windows}/{self.kinematic_confirm_history})."
            )
        except Exception as e:
            print(f"[Detector] WARNING: kinematic ensemble failed to load ({e}) — falling back to heuristic scoring.")
            self._kinematic_classifier = None
            self.scoring_mode = "heuristic"

    @staticmethod
    def _normalize_weights_reference(reference: str) -> str:
        ref = reference.strip()
        if ref.endswith((".pt", ".engine", ".onnx", ".torchscript", ".mlpackage", ".tflite")):
            return ref
        return f"{ref}.pt"

    @classmethod
    def _default_pose_weights(cls, detector_weights: str) -> str:
        stem = Path(detector_weights).stem
        for suffix in ("-seg", "-obb", "-cls", "-pose"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        return cls._normalize_weights_reference(f"{stem}-pose")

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
        exhausted = False
        try:
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    exhausted = True
                    break

                annotated = self._process_frame(frame)

                if self._video_writer:
                    self._video_writer.write(annotated)

                with self._lock:
                    self._annotated_frame = annotated
                yield annotated
            # Video file exhausted (not stopped early): one final synchronous
            # kinematic score on the buffered window, so the tail of an
            # uploaded video is not missed.
            if exhausted:
                self._final_kinematic_score()
        finally:
            cap.release()
            if self._video_writer:
                self._video_writer.release()
                self._video_writer = None
                print("[Detector] Recording saved.")
            self._running = False

    def stop(self):
        self._running = False

    def reset_for_new_source(self, alert_manager: Optional[AlertManager] = None, camera_id: Optional[str] = None):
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
        self._recent_explicit_source_age.clear()
        self._recent_hold_age.clear()
        self._person_bag_binding.clear()
        self._frame_buffer.clear()
        self._pending_clips.clear()
        with self._kinematic_lock:
            self._track_kinematic_obs.clear()
            self._track_last_box.clear()
            self._track_last_seen_frame.clear()
            self._track_kinematic_scores.clear()
            self._track_kinematic_suspicious.clear()
            self._kinematic_confirm.clear()
            self._kinematic_prev_gray = None
            self._kinematic_sample_step = 0
            self._kinematic_last_probability = None
            self._kinematic_last_scores = None
            self._kinematic_scoring = False
            self._kinematic_thread = None
        self._fps_times.clear()
        self._demo_alerts_sent.clear()
        self.frame_count = 0
        self.active_persons = 0
        self.fps_display = 0.0
        self._annotated_frame = None
        self._running = False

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
        annotated = frame.copy()

        if self.use_demo_mode or self.model is None:
            self._run_demo_detections(annotated)
        else:
            self._run_yolo_detections(frame, annotated)

        # Kinematic live scoring: per-track observations are recorded inside
        # _run_yolo_detections from the live pose tracker; trigger background
        # scoring when due.
        if self.scoring_mode == "kinematic" and self._kinematic_classifier is not None:
            self._maybe_trigger_kinematic_score(annotated)

        self._fps_times.append(time.time() - t0)
        if len(self._fps_times) == self._fps_times.maxlen:
            self.fps_display = round(
                1.0 / (sum(self._fps_times) / len(self._fps_times)), 1
            )

        self._draw_hud(annotated)
        if not self.benchmark_mode:
            self._frame_buffer.append(annotated.copy())

        # Update pending 6s clips
        if not self.benchmark_mode:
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

    # ── Kinematic live scoring ────────────────────────────────────────────────

    def _record_kinematic_observations(self, frame: np.ndarray, persons: list):
        """Record per-track kinematic features from live pose tracker outputs."""
        gray_curr = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._kinematic_sample_step += 1
        step = self._kinematic_sample_step
        n_people = float(len(persons))
        gray_prev = self._kinematic_prev_gray

        with self._kinematic_lock:
            for tid, xyxy, _conf, wrists, _hips, _arms, _head, kxy, kcf in persons:
                if tid is None:
                    continue
                box_arr = np.asarray(xyxy, dtype=np.float32)
                prev_box = self._track_last_box.get(tid)
                vec = compute_frame_kinematic_vector(
                    box=box_arr,
                    kxy=kxy,
                    kcf=kcf,
                    gray_curr=gray_curr,
                    gray_prev=gray_prev,
                    n_people=n_people,
                    prev_box=prev_box,
                )
                self._track_last_box[tid] = box_arr
                buf = self._track_kinematic_obs.get(tid)
                if buf is None:
                    buf = deque(maxlen=32)
                    self._track_kinematic_obs[tid] = buf
                buf.append(
                    {
                        "step": step,
                        "vec": vec,
                        "box": (float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                        "wrists": [(float(w[0]), float(w[1])) for w in wrists],
                    }
                )
        self._kinematic_prev_gray = gray_curr

    def _evict_stale_kinematic_tracks(self):
        """Drop kinematic buffers for tracks unseen longer than the grace window."""
        stale_tids = [
            tid
            for tid, last_f in self._track_last_seen_frame.items()
            if (self.frame_count - last_f) > self._kinematic_track_stale_frames
        ]
        if not stale_tids:
            return
        with self._kinematic_lock:
            for tid in stale_tids:
                self._track_last_seen_frame.pop(tid, None)
                self._track_kinematic_obs.pop(tid, None)
                self._track_last_box.pop(tid, None)
                self._track_kinematic_scores.pop(tid, None)
                self._track_kinematic_suspicious.pop(tid, None)
                self._kinematic_confirm.remove(tid)

    def _snapshot_eligible_tracks(self) -> dict[int, list]:
        with self._kinematic_lock:
            return {
                tid: list(obs)
                for tid, obs in self._track_kinematic_obs.items()
                if len(obs) >= self.kinematic_min_frames
            }

    def _maybe_trigger_kinematic_score(self, annotated: np.ndarray):
        """Start a background per-track kinematic score when due.

        Scoring runs in a background thread so it never blocks the per-frame
        YOLO loop. Only one score cycle runs at a time; if a cycle is already
        running, this frame's trigger is skipped.
        """
        if self._kinematic_classifier is None:
            return
        if self.frame_count % self.kinematic_score_every_frames != 0:
            return
        with self._kinematic_lock:
            if self._kinematic_scoring:
                return
            track_snapshots = {
                tid: list(obs)
                for tid, obs in self._track_kinematic_obs.items()
                if len(obs) >= self.kinematic_min_frames
            }
            if not track_snapshots:
                return
            self._kinematic_scoring = True

        with self._lock:
            zone_snapshot = list(self.custom_zone) if self.custom_zone else None
        snap = annotated.copy()
        thread = threading.Thread(
            target=self._run_kinematic_score,
            args=(track_snapshots, snap, zone_snapshot),
            daemon=True,
        )
        self._kinematic_thread = thread
        thread.start()

    def _run_kinematic_score(
        self,
        track_snapshots: dict[int, list],
        snap: np.ndarray,
        zone_snapshot: Optional[list],
    ):
        try:
            self._score_kinematic_once(track_snapshots, snap, zone_snapshot)
        except Exception as e:
            print(f"[Detector] Kinematic scoring failed: {e}")
        finally:
            with self._kinematic_lock:
                self._kinematic_scoring = False

    def _score_kinematic_once(
        self,
        track_snapshots: dict[int, list],
        snap: np.ndarray,
        zone_snapshot: Optional[list],
    ):
        """Score every eligible shopper track independently with zone gating and confirmation."""
        if self._kinematic_classifier is None or not track_snapshots:
            return

        h_img, w_img = snap.shape[:2]
        zone_pts = _zone_polygon_pts(zone_snapshot, h_img, w_img)
        n_frames = getattr(self._kinematic_classifier, "n_frames", 32)

        cycle_max_prob: Optional[float] = None
        cycle_scores: dict[int, dict] = {}

        for tid, obs_list in track_snapshots.items():
            # Active custom_zone gating: skip tracks whose rolling window never
            # entered the polygon (wrist or bounding box).
            if zone_pts is not None:
                entered_zone = any(
                    _track_intersects_zone(o["box"], o["wrists"], zone_pts)
                    for o in obs_list
                )
                if not entered_zone:
                    with self._kinematic_lock:
                        self._kinematic_confirm.reset(tid)
                        self._track_kinematic_suspicious[tid] = False
                    continue

            seq = sequence_from_track_observations(
                [(o["step"], o["vec"]) for o in obs_list],
                n_frames=n_frames,
            )
            scores = self._kinematic_classifier.predict_sequence(
                seq, threshold=self.kinematic_threshold
            )
            prob = float(scores["probability"])
            raw_prob = float(scores.get("raw_probability", prob))

            with self._kinematic_lock:
                confirmed, hits, required = self._kinematic_confirm.update(
                    tid, prob, self.kinematic_threshold
                )
                scores["confirmed"] = confirmed
                scores["confirm_hits"] = hits
                scores["confirm_required"] = required
                self._track_kinematic_scores[tid] = scores
                self._track_kinematic_suspicious[tid] = confirmed
                if confirmed:
                    self._kinematic_confirm.reset(tid)

            cycle_scores[tid] = scores
            cycle_max_prob = prob if cycle_max_prob is None else max(cycle_max_prob, prob)

            if not confirmed:
                continue

            alert = self.alert_manager.try_add_alert(
                person_id=tid,
                confidence=prob,
                camera_id=self.camera_id,
                description=(
                    f"Person #{tid}: Kinematic ensemble shoplifting p={prob:.2f} "
                    f"(raw={raw_prob:.2f}, nn={scores['nn_probability']:.2f}, "
                    f"tree={scores['tree_probability']:.2f}, confirm={hits}/{required})"
                ),
                frame=snap,
            )
            if alert and not self.benchmark_mode:
                with self._lock:
                    frames_collected = list(self._frame_buffer)
                self._pending_clips.append({
                    "alert_id": alert.id,
                    "frames_collected": frames_collected,
                    "frames_needed": 15,
                    "fps": max(self.fps_display, 5.0),
                    "w": snap.shape[1],
                    "h": snap.shape[0],
                })

        with self._kinematic_lock:
            if cycle_max_prob is not None:
                self._kinematic_last_probability = cycle_max_prob
                self._kinematic_last_scores = cycle_scores

    def _final_kinematic_score(self):
        """Synchronous final per-track score on buffered windows at end of a video.

        Called by process_source only when the source was exhausted (not when
        stopped early), so uploaded videos get their tail scored.
        """
        if self.scoring_mode != "kinematic" or self._kinematic_classifier is None:
            return
        thread = self._kinematic_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        track_snapshots = self._snapshot_eligible_tracks()
        if not track_snapshots:
            return
        snap = self._annotated_frame.copy() if self._annotated_frame is not None else None
        if snap is None:
            return
        with self._lock:
            zone_snapshot = list(self.custom_zone) if self.custom_zone else None
        try:
            self._score_kinematic_once(track_snapshots, snap, zone_snapshot)
        except Exception as e:
            print(f"[Detector] Final kinematic scoring failed: {e}")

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
            tracker=self.tracker_config,
            verbose=False,
            device=self.device,
            half=self.use_half,
            imgsz=self.pose_imgsz,
        )

        results_bags = self.model_bag.track(
            frame,
            persist=True,
            tracker=self.tracker_config,
            conf=min(0.20, self.confidence - 0.1), # Lower threshold to catch small items
            iou=0.45,
            classes=sorted(list(BAG_CLASSES | SOURCE_FIXTURE_CLASSES | HAND_ITEM_CLASSES)),
            verbose=False,
            device=self.device,
            half=self.use_half,
            imgsz=self.detector_imgsz,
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
                kxy = np.zeros((17, 2), dtype=np.float32)
                kcf = np.zeros((17,), dtype=np.float32)
                if keypoints is not None and keypoints.xy is not None and len(keypoints.xy) > i:
                    kpts = keypoints.xy[i]
                    kpts_np = kpts.cpu().numpy() if hasattr(kpts, "cpu") else np.asarray(kpts, dtype=np.float32)
                    n_kp = min(17, len(kpts_np))
                    kxy[:n_kp] = kpts_np[:n_kp]
                    if keypoints.conf is not None and len(keypoints.conf) > i:
                        conf_i = keypoints.conf[i]
                        conf_np = conf_i.cpu().numpy() if hasattr(conf_i, "cpu") else np.asarray(conf_i, dtype=np.float32)
                        kcf[: min(17, len(conf_np))] = conf_np[: min(17, len(conf_np))]
                    else:
                        kcf[:n_kp] = ((kxy[:n_kp, 0] > 0) & (kxy[:n_kp, 1] > 0)).astype(np.float32)

                    if len(kpts) > 12: # YOLO pose has 17 keypoints
                        nose = kxy[0].tolist()
                        ls = kxy[5].tolist()
                        rs = kxy[6].tolist()
                        le = kxy[7].tolist()
                        re = kxy[8].tolist()
                        lw = kxy[9].tolist()
                        rw = kxy[10].tolist()
                        lh = kxy[11].tolist()
                        rh = kxy[12].tolist()
                        
                        if nose[0] > 0 and nose[1] > 0: head = nose
                        
                        # Only use valid points
                        if lw[0] > 0 and lw[1] > 0: wrists.append(lw)
                        if rw[0] > 0 and rw[1] > 0: wrists.append(rw)
                        if lh[0] > 0 and lh[1] > 0: hips.append(lh)
                        if rh[0] > 0 and rh[1] > 0: hips.append(rh)
                        
                        if ls[0] > 0 and le[0] > 0 and lw[0] > 0: arms.append((ls, le, lw))
                        if rs[0] > 0 and re[0] > 0 and rw[0] > 0: arms.append((rs, re, rw))
                persons.append((tid, xyxy, conf, wrists, hips, arms, head, kxy, kcf))

        self.active_persons = len(persons)

        active_tids = {p[0] for p in persons if p[0] is not None}
        self._cleanup_track_state(active_tids)

        if self.scoring_mode == "kinematic" and self._kinematic_classifier is not None:
            for tid in active_tids:
                self._track_last_seen_frame[tid] = self.frame_count
            if self.frame_count % 3 == 0:
                self._record_kinematic_observations(frame, persons)
            self._evict_stale_kinematic_tracks()

        for tid, pbox, conf, wrists, hips, arms, head, _kxy, _kcf in persons:
            color = self._color(tid or 0)
            
            if self.scoring_mode == "kinematic":
                with self._kinematic_lock:
                    is_susp = bool(self._track_kinematic_suspicious.get(tid, False)) if tid is not None else False
            else:
                is_susp = self._evaluate_suspicious(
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
        # In kinematic mode the ensemble is the scorer: the heuristic FSM must
        # not fire alerts. Return early so its state is not advanced either.
        if getattr(self, "scoring_mode", "heuristic") == "kinematic":
            return False
        if tid is None or not wrists:
            return False

        def wrist_in_box(wx, wy, box, pad=0.0):
            x1, y1, x2, y2 = box
            return (x1 - pad) <= wx <= (x2 + pad) and (y1 - pad) <= wy <= (y2 + pad)

        def set_state(new_state: str):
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

        # Smooth held-item signal so brief detector drops don't instantly flip state.
        prev_hold = self._hold_ema[tid]
        self._hold_ema[tid] = (
            self.hold_ema_alpha * (1.0 if holding_now else 0.0)
        ) + ((1.0 - self.hold_ema_alpha) * prev_hold)
        holding_conf = self._hold_ema[tid] >= self.hold_conf_high
        empty_conf = self._hold_ema[tid] <= self.hold_conf_low

        # Keep short recency windows so we can tolerate a few dropped detections.
        # Balanced low-FP mode:
        # keep high-recall source evidence, but rely on stricter conceal confirmation later
        # to prevent spurious alerts.
        source_evidence = source_touch or (reach_like and not conceal_touch)
        if source_evidence:
            self._recent_source_age[tid] = 0
        else:
            self._recent_source_age[tid] = min(self.chain_timeout_frames + 1, self._recent_source_age[tid] + 1)
        if source_touch:
            self._recent_explicit_source_age[tid] = 0
        else:
            self._recent_explicit_source_age[tid] = min(
                self.chain_timeout_frames + 1,
                self._recent_explicit_source_age[tid] + 1,
            )

        if holding_now or holding_conf:
            self._recent_hold_age[tid] = 0
        else:
            self._recent_hold_age[tid] = min(self.chain_timeout_frames + 1, self._recent_hold_age[tid] + 1)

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
                if self._empty_source_hits[tid] >= self.reach_empty_frames:
                    set_state("REACH_EMPTY")
                    self._hold_hits[tid] = 0
                    self._return_hits[tid] = 0
            else:
                self._empty_source_hits[tid] = max(0, self._empty_source_hits[tid] - 1)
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

            if (
                self._hold_hits[tid] >= self.hold_confirm_frames
                or self._return_hits[tid] >= self.return_confirm_frames
            ):
                set_state("HAS_ITEM")
                self._conceal_hits[tid] = 0
            elif state_age > self.chain_timeout_frames or (
                not source_evidence and empty_conf and self._hold_hits[tid] == 0 and self._return_hits[tid] == 0
            ):
                set_state("IDLE")
                self._empty_source_hits[tid] = 0
                self._hold_hits[tid] = 0
                self._return_hits[tid] = 0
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
            self._hold_hits[tid] = min(self._hold_hits[tid] + 1, self.conceal_force_frames + 2)
        else:
            self._hold_hits[tid] = max(0, self._hold_hits[tid] - 1)

        if return_to_body and not conceal_touch:
            self._return_hits[tid] = min(self._return_hits[tid] + 1, self.conceal_force_frames + 2)
        else:
            self._return_hits[tid] = max(0, self._return_hits[tid] - 1)

        recent_source = self._recent_source_age[tid] <= self.recent_source_window
        recent_hold = (
            self._recent_hold_age[tid] <= self.recent_hold_window
            or self._hold_hits[tid] >= self.hold_confirm_frames
            or self._hold_ema[tid] >= 0.35
        )
        recent_return = self._return_hits[tid] >= self.return_confirm_frames
        bag_conceal_confirmed = self._bag_conceal_hits[tid] >= self.conceal_confirm_frames
        bag_force_confirmed = self._bag_conceal_hits[tid] >= self.conceal_force_frames
        pocket_conceal_confirmed = self._pocket_conceal_hits[tid] >= (
            self.conceal_force_frames + self.pocket_extra_confirm_frames
        )
        item_disappeared = self._hold_ema[tid] <= self.hold_conf_low
        recent_explicit_source = self._recent_explicit_source_age[tid] <= (self.recent_source_window // 2)

        chain_evidence = recent_source and (recent_hold or recent_return)
        bag_conceal_evidence = (
            bag_conceal_confirmed
            and (item_disappeared or bag_force_confirmed)
            and (recent_explicit_source or recent_return)
        )
        pocket_conceal_evidence = pocket_conceal_confirmed and item_disappeared and recent_explicit_source and recent_hold
        conceal_evidence = bag_conceal_evidence or pocket_conceal_evidence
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
                if not self.benchmark_mode:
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
                self._recent_source_age[tid] = self.chain_timeout_frames + 1
                self._recent_explicit_source_age[tid] = self.chain_timeout_frames + 1
                self._recent_hold_age[tid] = self.chain_timeout_frames + 1
                return True

        if state_age > self.chain_timeout_frames and not conceal_touch:
            set_state("IDLE")
            self._empty_source_hits[tid] = 0
            self._hold_hits[tid] = 0
            self._return_hits[tid] = 0
            self._conceal_hits[tid] = 0
            self._bag_conceal_hits[tid] = 0
            self._pocket_conceal_hits[tid] = 0
            return False

        if empty_conf and not conceal_touch and state_age > 35:
            set_state("IDLE")
            self._conceal_hits[tid] = 0
            self._bag_conceal_hits[tid] = 0
            self._pocket_conceal_hits[tid] = 0
            return False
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
        # Live scoring mode + last kinematic probability (if any).
        if getattr(self, "scoring_mode", None) == "kinematic":
            prob = getattr(self, "_kinematic_last_probability", None)
            prob_txt = f"{prob:.2f}" if prob is not None else "--"
            scoring_txt = f"Scoring: kinematic  Last p: {prob_txt}"
        else:
            scoring_txt = f"Scoring: {getattr(self, 'scoring_mode', 'heuristic')}"
        cv2.putText(frame, scoring_txt, (8, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 218, 115), 1)
