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
try:
    import torch
except ImportError:
    torch = None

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


VALID_ZONE_TYPES = ("merchandise", "checkout")


def _normalize_zone_points(points) -> list[dict]:
    if not isinstance(points, list):
        return []
    normalized = []
    for pt in points:
        if not isinstance(pt, dict):
            continue
        if "x" not in pt or "y" not in pt:
            continue
        try:
            x = max(0.0, min(1.0, float(pt["x"])))
            y = max(0.0, min(1.0, float(pt["y"])))
        except (TypeError, ValueError):
            continue
        normalized.append({"x": x, "y": y})
    return normalized


def normalize_zones(zones_payload) -> list[dict]:
    """Normalize either a typed zone list or a legacy single polygon into typed zone dicts."""
    if not zones_payload or not isinstance(zones_payload, list):
        return []

    # Legacy single-polygon format: [{"x": ..., "y": ...}, ...]
    if all(isinstance(item, dict) and "x" in item and "y" in item and "points" not in item for item in zones_payload):
        pts = _normalize_zone_points(zones_payload)
        if len(pts) < 3:
            return []
        return [{"id": "zone-1", "type": "merchandise", "name": "Merchandise 1", "points": pts}]

    normalized = []
    for idx, item in enumerate(zones_payload, start=1):
        if not isinstance(item, dict):
            continue
        ztype = str(item.get("type") or "merchandise").strip().lower()
        if ztype not in VALID_ZONE_TYPES:
            continue
        pts = _normalize_zone_points(item.get("points") or item.get("zone") or [])
        if len(pts) < 3:
            continue
        zid = str(item.get("id") or f"zone-{idx}")
        default_name = f"{ztype.capitalize()} {idx}"
        zname = str(item.get("name") or default_name)
        normalized.append({
            "id": zid,
            "type": ztype,
            "name": zname,
            "points": pts,
        })
    return normalized


def _point_in_normalized_polygon(x_norm: float, y_norm: float, points: list[dict]) -> bool:
    if len(points) < 3:
        return False
    poly = np.array([[p["x"] * 1000.0, p["y"] * 1000.0] for p in points], dtype=np.float32)
    return cv2.pointPolygonTest(poly, (float(x_norm) * 1000.0, float(y_norm) * 1000.0), False) >= 0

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
        zones: Optional[list] = None,
        detector_weights: Optional[str] = None,
        pose_weights: Optional[str] = None,
        tracker_config: str = "botsort.yaml",
        detector_imgsz: int = 480,
        pose_imgsz: int = 480,
        benchmark_mode: bool = False,
        scoring_mode: str = "kinematic",
        kinematic_threshold: float = 0.50,
        kinematic_score_every_frames: int = 30,
        context_gating_enabled: bool = True,
        context_no_object_threshold_offset: float = 0.15,
        context_checkout_min_ratio: float = 0.50,
        context_require_merchandise_contact: bool = True,
    ):
        self.alert_manager  = alert_manager
        self.camera_id      = camera_id
        self.confidence     = confidence
        self.use_demo_mode  = use_demo_mode
        self.recording_path = recording_path
        initial_zones = zones if zones is not None else custom_zone
        self.zones: list[dict] = normalize_zones(initial_zones)
        self.custom_zone = self._first_merchandise_points(self.zones)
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
        self.context_gating_enabled = bool(context_gating_enabled)
        try:
            self.context_no_object_threshold_offset = max(0.0, min(1.0, float(context_no_object_threshold_offset)))
        except (TypeError, ValueError):
            self.context_no_object_threshold_offset = max(0.0, min(1.0, _env_float("CONTEXT_NO_OBJECT_THRESHOLD_OFFSET", 0.15)))
        try:
            self.context_checkout_min_ratio = max(0.0, min(1.0, float(context_checkout_min_ratio)))
        except (TypeError, ValueError):
            self.context_checkout_min_ratio = max(0.0, min(1.0, _env_float("CONTEXT_CHECKOUT_MIN_RATIO", 0.50)))
        self.context_require_merchandise_contact = bool(context_require_merchandise_contact)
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
            "context_gating_enabled": self.context_gating_enabled,
            "context_no_object_threshold_offset": self.context_no_object_threshold_offset,
            "context_checkout_min_ratio": self.context_checkout_min_ratio,
            "context_require_merchandise_contact": self.context_require_merchandise_contact,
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

        # Kinematic live scoring: rolling window of raw frames, sampled every
        # 3rd frame (32 frames ≈ 3.8s at 25fps). Scored in a background thread
        # every kinematic_score_every_frames frames, only when full.
        self._kinematic_frames: deque = deque(maxlen=32)
        self._kinematic_contexts: deque = deque(maxlen=32)
        self._latest_frame_context: Optional[dict] = None
        self._kinematic_last_probability: Optional[float] = None
        self._kinematic_last_scores: Optional[dict] = None
        self._kinematic_last_gate: Optional[dict] = None
        self._kinematic_scoring: bool = False
        self._kinematic_thread: Optional[threading.Thread] = None
        self._kinematic_lock = threading.Lock()
        self._kinematic_classifier = None
        self._last_active_person_id: Optional[int] = None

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
        if YOLO_AVAILABLE and torch is not None and not use_demo_mode:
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
                pose_weights=self.pose_weights,
                nn_weight=0.50,
            )
            print(
                "[Detector] Kinematic ensemble ready "
                f"(threshold={self.kinematic_threshold:.2f}, "
                f"score_every={self.kinematic_score_every_frames} frames)."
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

    @staticmethod
    def _first_merchandise_points(zones: list[dict]) -> Optional[list]:
        for z in zones:
            if z.get("type") == "merchandise" and len(z.get("points", [])) > 2:
                return z["points"]
        return None

    def set_zones(self, zones: Optional[list]):
        normalized = normalize_zones(zones)
        with self._lock:
            self.zones = normalized
            self.custom_zone = self._first_merchandise_points(normalized)

    def get_zones(self) -> list[dict]:
        with self._lock:
            return list(self.zones)

    def set_custom_zone(self, zone: Optional[list]):
        self.set_zones(zone)

    def get_annotated_frame_jpeg(self) -> Optional[bytes]:
        with self._lock:
            frame = self._annotated_frame
            zones_snapshot = list(self.zones)
            # Draw all configured zones onto the stream so the user can verify they are active
            if frame is not None and zones_snapshot:
                frame = frame.copy()
                H, W = frame.shape[:2]
                for z in zones_snapshot:
                    pts_list = z.get("points") or []
                    if len(pts_list) <= 2:
                        continue
                    pts = np.array([[(p["x"] * W), (p["y"] * H)] for p in pts_list], np.int32)
                    ztype = z.get("type", "merchandise")
                    color = (235, 206, 0) if ztype == "checkout" else (217, 70, 239)
                    overlay = frame.copy()
                    cv2.fillPoly(overlay, [pts], color)
                    cv2.addWeighted(overlay, 0.14, frame, 0.86, 0, frame)
                    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
                    label = z.get("name") or ztype.upper()
                    lx, ly = int(pts[0][0]), max(18, int(pts[0][1]) - 6)
                    cv2.putText(frame, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)
                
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
        self._kinematic_frames.clear()
        self._kinematic_contexts.clear()
        self._latest_frame_context = None
        self._kinematic_last_probability = None
        self._kinematic_last_scores = None
        self._kinematic_last_gate = None
        self._kinematic_scoring = False
        self._kinematic_thread = None
        self._last_active_person_id = None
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

        # Kinematic live scoring: sample every 3rd raw frame into the rolling
        # 32-frame window, and score in a background thread when due.
        if self.scoring_mode == "kinematic" and self._kinematic_classifier is not None:
            if self.frame_count % 3 == 0:
                self._kinematic_frames.append(frame.copy())
                self._kinematic_contexts.append(self._latest_frame_context or {})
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

    @staticmethod
    def _build_frame_context(
        frame_shape: tuple,
        persons: list,
        bags: list,
        hand_items: list,
        source_fixtures: list,
    ) -> dict:
        """Build a lightweight per-frame context summary from existing YOLO outputs."""
        H, W = frame_shape[:2]
        inv_w = 1.0 / max(1, W)
        inv_h = 1.0 / max(1, H)

        def _wrist_in_box(wx: float, wy: float, box, pad: float = 0.0) -> bool:
            x1, y1, x2, y2 = box
            return (x1 - pad) <= wx <= (x2 + pad) and (y1 - pad) <= wy <= (y2 + pad)

        wrists_norm: list[tuple[float, float]] = []
        centroids_norm: dict[int, tuple[float, float]] = {}
        untracked_centroids_norm: list[tuple[float, float]] = []
        carried_bag_proximity = False
        handheld_item_present = False
        source_fixture_present = False

        for tid, pbox, _conf, wrists, _hips, _arms, _head in persons:
            cx_norm = ((pbox[0] + pbox[2]) * 0.5) * inv_w
            cy_norm = ((pbox[1] + pbox[3]) * 0.5) * inv_h
            if tid is not None:
                centroids_norm[int(tid)] = (cx_norm, cy_norm)
            else:
                untracked_centroids_norm.append((cx_norm, cy_norm))

            if not carried_bag_proximity:
                for _bid, bbox in bags:
                    if _iou(pbox, bbox) > 0.0:
                        carried_bag_proximity = True
                        break

            for wx, wy in wrists:
                wrists_norm.append((float(wx) * inv_w, float(wy) * inv_h))
                if not carried_bag_proximity:
                    for _bid, bbox in bags:
                        if _wrist_in_box(wx, wy, bbox, pad=16.0):
                            carried_bag_proximity = True
                            break
                if not handheld_item_present:
                    for _iid, _cls, ibox in hand_items:
                        if _wrist_in_box(wx, wy, ibox, pad=18.0) and _iou(ibox, pbox) > 0.02:
                            handheld_item_present = True
                            break
                if not source_fixture_present:
                    for _fid, _cls, fbox in source_fixtures:
                        if _wrist_in_box(wx, wy, fbox, pad=20.0):
                            source_fixture_present = True
                            break

            if not handheld_item_present:
                for _iid, _cls, ibox in hand_items:
                    if _iou(ibox, pbox) > 0.04:
                        handheld_item_present = True
                        break

        return {
            "person_count": len(persons),
            "wrists_norm": wrists_norm,
            "centroids_norm": centroids_norm,
            "untracked_centroids_norm": untracked_centroids_norm,
            "carried_bag_proximity": carried_bag_proximity,
            "handheld_item_present": handheld_item_present,
            "source_fixture_present": source_fixture_present,
        }

    def _summarize_window_context(
        self,
        contexts: list[dict],
        person_id: int,
        zones: list[dict],
    ) -> dict:
        """Aggregate per-frame context summaries across the 32-frame kinematic window."""
        merchandise_zones = [z for z in zones if z.get("type") == "merchandise" and len(z.get("points", [])) > 2]
        checkout_zones = [z for z in zones if z.get("type") == "checkout" and len(z.get("points", [])) > 2]

        merchandise_contact_frames = 0
        checkout_inside_frames = 0
        person_frames = 0
        carried_bag_proximity = False
        handheld_item_present = False
        source_fixture_present = False

        for ctx in contexts:
            if not ctx:
                continue
            if ctx.get("carried_bag_proximity"):
                carried_bag_proximity = True
            if ctx.get("handheld_item_present"):
                handheld_item_present = True
            if ctx.get("source_fixture_present"):
                source_fixture_present = True

            if merchandise_zones:
                if ctx.get("merchandise_wrist_contact"):
                    merchandise_contact_frames += 1
                else:
                    hit = False
                    for wx, wy in ctx.get("wrists_norm", ()):
                        for z in merchandise_zones:
                            if _point_in_normalized_polygon(wx, wy, z["points"]):
                                hit = True
                                break
                        if hit:
                            break
                    if hit:
                        merchandise_contact_frames += 1

            if checkout_zones:
                centroids_map = ctx.get("centroids_norm") or {}
                untracked = ctx.get("untracked_centroids_norm") or []
                target_centroids = []
                if person_id in centroids_map:
                    target_centroids = [centroids_map[person_id]]
                elif centroids_map:
                    target_centroids = list(centroids_map.values())
                elif untracked:
                    target_centroids = list(untracked)

                if target_centroids:
                    person_frames += 1
                    inside = False
                    for cx, cy in target_centroids:
                        for z in checkout_zones:
                            if _point_in_normalized_polygon(cx, cy, z["points"]):
                                inside = True
                                break
                        if inside:
                            break
                    if inside:
                        checkout_inside_frames += 1

        checkout_containment_ratio = (
            (checkout_inside_frames / float(person_frames)) if person_frames > 0 else 0.0
        )
        checkout_person_contained = (
            bool(checkout_zones)
            and person_frames > 0
            and checkout_containment_ratio >= self.context_checkout_min_ratio
        )
        merchandise_wrist_contact = merchandise_contact_frames > 0
        has_object_context = (
            carried_bag_proximity or handheld_item_present or source_fixture_present
        )

        return {
            "window_frames": len(contexts),
            "has_merchandise_zones": bool(merchandise_zones),
            "merchandise_zone_count": len(merchandise_zones),
            "merchandise_wrist_contact": merchandise_wrist_contact,
            "merchandise_contact_frames": merchandise_contact_frames,
            "has_checkout_zones": bool(checkout_zones),
            "checkout_zone_count": len(checkout_zones),
            "checkout_person_contained": checkout_person_contained,
            "checkout_inside_frames": checkout_inside_frames,
            "checkout_person_frames": person_frames,
            "checkout_containment_ratio": round(checkout_containment_ratio, 3),
            "carried_bag_proximity": carried_bag_proximity,
            "handheld_item_present": handheld_item_present,
            "source_fixture_present": source_fixture_present,
            "has_object_context": has_object_context,
        }

    def _evaluate_context_gate(self, probability: float, window_context: dict) -> dict:
        """Deterministic post-scoring gate combining zones and object detections."""
        base_thr = self.kinematic_threshold
        if not self.context_gating_enabled:
            allow = probability >= base_thr
            return {
                "enabled": False,
                "allow_alert": allow,
                "reason": "gate_disabled_pass" if allow else "gate_disabled_below_threshold",
                "effective_threshold": base_thr,
                "threshold_offset": 0.0,
                "probability": probability,
                "window_context": window_context,
            }

        has_obj = bool(window_context.get("has_object_context"))
        offset = 0.0 if has_obj else self.context_no_object_threshold_offset
        effective_thr = min(1.0, max(0.0, base_thr + offset))

        if window_context.get("checkout_person_contained"):
            return {
                "enabled": True,
                "allow_alert": False,
                "reason": "suppressed_checkout_zone",
                "effective_threshold": effective_thr,
                "threshold_offset": offset,
                "probability": probability,
                "window_context": window_context,
            }

        if (
            window_context.get("has_merchandise_zones")
            and self.context_require_merchandise_contact
            and not window_context.get("merchandise_wrist_contact")
        ):
            return {
                "enabled": True,
                "allow_alert": False,
                "reason": "suppressed_no_merchandise_contact",
                "effective_threshold": effective_thr,
                "threshold_offset": offset,
                "probability": probability,
                "window_context": window_context,
            }

        if probability < base_thr:
            return {
                "enabled": True,
                "allow_alert": False,
                "reason": "below_threshold",
                "effective_threshold": effective_thr,
                "threshold_offset": offset,
                "probability": probability,
                "window_context": window_context,
            }

        if probability < effective_thr:
            return {
                "enabled": True,
                "allow_alert": False,
                "reason": "suppressed_no_object_context",
                "effective_threshold": effective_thr,
                "threshold_offset": offset,
                "probability": probability,
                "window_context": window_context,
            }

        return {
            "enabled": True,
            "allow_alert": True,
            "reason": "pass",
            "effective_threshold": effective_thr,
            "threshold_offset": offset,
            "probability": probability,
            "window_context": window_context,
        }

    def _maybe_trigger_kinematic_score(self, annotated: np.ndarray):
        """Start a background kinematic score when the window is full and due.

        Scoring runs in a thread so the ~1s pose+ensemble pass never blocks
        the per-frame YOLO loop. Only one score runs at a time; if a score is
        already running, this frame's trigger is skipped.
        """
        if self._kinematic_classifier is None:
            return
        if len(self._kinematic_frames) < 32:
            return
        if self.frame_count % self.kinematic_score_every_frames != 0:
            return
        with self._kinematic_lock:
            if self._kinematic_scoring:
                return
            self._kinematic_scoring = True
        frames = list(self._kinematic_frames)
        contexts = list(self._kinematic_contexts)
        snap = annotated.copy()
        person_id = self._last_active_person_id if self._last_active_person_id is not None else 0
        t = threading.Thread(
            target=self._run_kinematic_score,
            args=(frames, snap, person_id, contexts),
            daemon=True,
        )
        self._kinematic_thread = t
        t.start()

    def _run_kinematic_score(
        self,
        frames: list,
        snap: np.ndarray,
        person_id: int,
        contexts: Optional[list] = None,
    ):
        try:
            self._score_kinematic_once(frames, snap, person_id, contexts=contexts)
        except Exception as e:
            print(f"[Detector] Kinematic scoring failed: {e}")
        finally:
            with self._kinematic_lock:
                self._kinematic_scoring = False

    def _score_kinematic_once(
        self,
        frames: list,
        snap: np.ndarray,
        person_id: int,
        contexts: Optional[list] = None,
    ):
        """Score one 32-frame window; apply post-scoring context gate before alerting.

        Attribution compromise: the ensemble scores the whole window, not a
        single person, so the alert is attributed to the most recently active
        tracked person (or 0 if none was seen). AlertManager's 60s per-person
        cooldown still applies.
        """
        if self._kinematic_classifier is None:
            return
        scores = self._kinematic_classifier.predict_frames(
            frames, threshold=self.kinematic_threshold
        )
        prob = float(scores["probability"])
        window_contexts = list(self._kinematic_contexts) if contexts is None else list(contexts)
        zones_snapshot = self.get_zones()
        window_context = self._summarize_window_context(window_contexts, person_id, zones_snapshot)
        gate = self._evaluate_context_gate(prob, window_context)

        with self._kinematic_lock:
            self._kinematic_last_probability = prob
            self._kinematic_last_scores = scores
            self._kinematic_last_gate = gate

        if not gate["allow_alert"]:
            if prob >= self.kinematic_threshold and gate["reason"].startswith("suppressed_"):
                print(
                    f"[Detector] Kinematic alert suppressed ({gate['reason']}): "
                    f"p={prob:.2f} eff_thr={gate['effective_threshold']:.2f} "
                    f"person={person_id}"
                )
            return

        ctx_tags = []
        if window_context["merchandise_wrist_contact"]:
            ctx_tags.append("merch_zone")
        if window_context["carried_bag_proximity"]:
            ctx_tags.append("bag")
        if window_context["handheld_item_present"]:
            ctx_tags.append("item")
        if window_context["source_fixture_present"]:
            ctx_tags.append("fixture")
        ctx_str = ",".join(ctx_tags) if ctx_tags else "none"
        gate_str = f"gate={gate['reason']} eff_thr={gate['effective_threshold']:.2f} ctx=[{ctx_str}]"

        alert = self.alert_manager.try_add_alert(
            person_id=person_id,
            confidence=prob,
            camera_id=self.camera_id,
            description=(
                f"Kinematic ensemble: shoplifting p={prob:.2f} "
                f"(nn={scores['nn_probability']:.2f}, tree={scores['tree_probability']:.2f}; {gate_str})"
            ),
            frame=snap,
        )
        if alert and not self.benchmark_mode:
            self._pending_clips.append({
                "alert_id": alert.id,
                "frames_collected": list(self._frame_buffer),
                "frames_needed": 15,
                "fps": max(self.fps_display, 5.0),
                "w": snap.shape[1],
                "h": snap.shape[0],
            })

    def _final_kinematic_score(self):
        """Synchronous final score on the buffered window at end of a video.

        Called by process_source only when the source was exhausted (not when
        stopped early), so uploaded videos get their tail scored.
        """
        if self.scoring_mode != "kinematic" or self._kinematic_classifier is None:
            return
        if self._kinematic_thread is not None and self._kinematic_thread.is_alive():
            self._kinematic_thread.join(timeout=15.0)
        if len(self._kinematic_frames) < 32:
            return
        with self._kinematic_lock:
            if self._kinematic_scoring:
                return
        frames = list(self._kinematic_frames)
        contexts = list(self._kinematic_contexts)
        snap = self._annotated_frame.copy() if self._annotated_frame is not None else None
        if snap is None:
            return
        person_id = self._last_active_person_id if self._last_active_person_id is not None else 0
        try:
            self._score_kinematic_once(frames, snap, person_id, contexts=contexts)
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

        # Most recent active tracked person, for kinematic alert attribution
        # (the ensemble scores the whole window, not a single person).
        for _tid, *_rest in persons:
            if _tid is not None:
                self._last_active_person_id = _tid

        active_tids = {p[0] for p in persons if p[0] is not None}
        self._cleanup_track_state(active_tids)

        # Record lightweight per-frame object/pose context for kinematic post-scoring gating
        # without adding any extra model inference.
        self._latest_frame_context = self._build_frame_context(
            frame.shape[:2],
            persons,
            bags,
            hand_items,
            source_fixtures,
        )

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
        # Live scoring mode + last kinematic probability + context gate status.
        if getattr(self, "scoring_mode", None) == "kinematic":
            prob = getattr(self, "_kinematic_last_probability", None)
            prob_txt = f"{prob:.2f}" if prob is not None else "--"
            gate_enabled = getattr(self, "context_gating_enabled", True)
            zones_list = getattr(self, "zones", [])
            merch_cnt = sum(1 for z in zones_list if z.get("type") == "merchandise")
            chk_cnt = sum(1 for z in zones_list if z.get("type") == "checkout")
            gate_mode_txt = f"ON(M:{merch_cnt} C:{chk_cnt})" if gate_enabled else "OFF"
            scoring_txt = f"Scoring: kinematic  Last p: {prob_txt}  Gate: {gate_mode_txt}"
            cv2.putText(frame, scoring_txt, (8, 56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 218, 115), 1)
            last_gate = getattr(self, "_kinematic_last_gate", None)
            if last_gate:
                reason = last_gate.get("reason", "--")
                eff_thr = last_gate.get("effective_threshold", getattr(self, "kinematic_threshold", 0.50))
                gate_color = (0, 180, 255) if str(reason).startswith("suppressed_") else (0, 218, 115)
                cv2.putText(
                    frame,
                    f"Gate outcome: {reason} (eff_thr={eff_thr:.2f})",
                    (8, 76),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    gate_color,
                    1,
                )
        else:
            scoring_txt = f"Scoring: {getattr(self, 'scoring_mode', 'heuristic')}"
            cv2.putText(frame, scoring_txt, (8, 56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 218, 115), 1)
