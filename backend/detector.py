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


def _to_numpy_f32(arr) -> np.ndarray:
    """Convert a tensor, ndarray, or sequence to a float32 numpy array."""
    if hasattr(arr, "detach"):
        arr = arr.detach()
    if hasattr(arr, "cpu"):
        arr = arr.cpu()
    if hasattr(arr, "numpy"):
        arr = arr.numpy()
    return np.asarray(arr, dtype=np.float32)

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

        # Kinematic live scoring: 32-slot rolling window of grayscale frames,
        # person counts, and per-track pose observations sampled every 3rd
        # frame (32 slots ≈ 3.8s at 25fps). Scored in a background thread
        # every kinematic_score_every_frames frames without re-running YOLO-Pose.
        self.kinematic_min_obs = max(2, _env_int("KINEMATIC_MIN_OBS", 6))
        self.kinematic_max_tracks = max(1, _env_int("KINEMATIC_MAX_TRACKS", 8))
        self.kinematic_warning_hold_seconds = max(
            0.5, _env_float("KINEMATIC_WARNING_HOLD_SECONDS", 5.0)
        )
        self._kinematic_slot_seq: int = 0
        self._kinematic_slot_ids: deque[int] = deque(maxlen=32)
        self._kinematic_grays: deque[np.ndarray] = deque(maxlen=32)
        self._kinematic_person_counts: deque[int] = deque(maxlen=32)
        self._kinematic_track_obs: dict[int, deque] = {}
        self._kinematic_track_probs: dict[int, float] = {}
        self._kinematic_warning_until: dict[int, float] = {}
        self._kinematic_last_probability: Optional[float] = None
        self._kinematic_last_scores: Optional[dict] = None
        self._kinematic_scoring: bool = False
        self._kinematic_thread: Optional[threading.Thread] = None
        self._kinematic_generation: int = 0
        self._kinematic_lock = threading.Lock()
        self._kinematic_classifier = None
        self._active_tids: set[int] = set()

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
        with self._lock:
            self._frame_buffer.clear()
            self._pending_clips.clear()
            self._annotated_frame = None

        with self._kinematic_lock:
            self._kinematic_generation += 1
            bg_thread = self._kinematic_thread
        if bg_thread is not None and bg_thread.is_alive():
            bg_thread.join(timeout=2.0)

        with self._kinematic_lock:
            self._kinematic_slot_seq = 0
            self._kinematic_slot_ids.clear()
            self._kinematic_grays.clear()
            self._kinematic_person_counts.clear()
            self._kinematic_track_obs.clear()
            self._kinematic_track_probs.clear()
            self._kinematic_warning_until.clear()
            self._kinematic_last_probability = None
            self._kinematic_last_scores = None
            self._kinematic_scoring = False
            self._kinematic_thread = None
            self._active_tids.clear()

        self._fps_times.clear()
        self._demo_alerts_sent.clear()
        self.frame_count = 0
        self.active_persons = 0
        self.fps_display = 0.0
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

        with self._kinematic_lock:
            for kmapping in (
                self._kinematic_track_obs,
                self._kinematic_track_probs,
                self._kinematic_warning_until,
            ):
                for tid in list(kmapping.keys()):
                    if tid not in active_tids:
                        del kmapping[tid]

    # ── Core frame processing ─────────────────────────────────────────────────

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        t0 = time.time()
        self.frame_count += 1
        annotated = frame.copy()

        if self.use_demo_mode or self.model is None:
            self._run_demo_detections(annotated)
        else:
            self._run_yolo_detections(frame, annotated)

        # Kinematic live scoring: pose observations are captured in
        # _run_yolo_detections every 3rd frame; trigger background scoring when due.
        if self.scoring_mode == "kinematic" and self._kinematic_classifier is not None:
            self._maybe_trigger_kinematic_score(annotated)

        self._fps_times.append(time.time() - t0)
        if len(self._fps_times) == self._fps_times.maxlen:
            self.fps_display = round(
                1.0 / (sum(self._fps_times) / len(self._fps_times)), 1
            )

        self._draw_hud(annotated)
        if not self.benchmark_mode:
            completed = []
            with self._lock:
                self._frame_buffer.append(annotated.copy())
                for clip in list(self._pending_clips):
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
            for clip in completed:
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

    def _record_kinematic_observations(
        self,
        frame: np.ndarray,
        track_entries: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
        total_persons: int,
    ):
        """Convert frame to grayscale once and append per-track pose observations
        into the 32-slot ring buffers."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        with self._kinematic_lock:
            slot_seq = self._kinematic_slot_seq
            self._kinematic_slot_seq += 1
            self._kinematic_slot_ids.append(slot_seq)
            self._kinematic_grays.append(gray)
            self._kinematic_person_counts.append(int(total_persons))

            for tid, box_np, kxy_np, kcf_np in track_entries:
                if tid is None:
                    continue
                dq = self._kinematic_track_obs.get(tid)
                if dq is None:
                    dq = deque(maxlen=32)
                    self._kinematic_track_obs[tid] = dq
                dq.append((slot_seq, box_np, kxy_np, kcf_np))

            oldest_slot = self._kinematic_slot_ids[0]
            for tid in list(self._kinematic_track_obs.keys()):
                dq = self._kinematic_track_obs[tid]
                if not dq or dq[-1][0] < oldest_slot:
                    del self._kinematic_track_obs[tid]

    def _snapshot_kinematic_window_locked(
        self, min_slots: int
    ) -> Optional[tuple[dict, list[np.ndarray], list[int], int]]:
        """Build a lightweight copy of the buffered per-track window.
        Caller must hold self._kinematic_lock."""
        if len(self._kinematic_grays) < min_slots:
            return None
        slot_ids = list(self._kinematic_slot_ids)
        grays = list(self._kinematic_grays)
        person_counts = list(self._kinematic_person_counts)
        generation = self._kinematic_generation
        slot_to_t = {sid: t for t, sid in enumerate(slot_ids)}

        track_obs: dict[int, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        for tid, dq in self._kinematic_track_obs.items():
            obs = {
                slot_to_t[sid]: (box, kxy, kcf)
                for sid, box, kxy, kcf in dq
                if sid in slot_to_t
            }
            if obs:
                track_obs[tid] = obs
        if not track_obs:
            return None
        return track_obs, grays, person_counts, generation

    def _maybe_trigger_kinematic_score(self, annotated: np.ndarray):
        """Start a background per-track kinematic score when the window is full and due.

        Scoring runs in a thread using the already-tracked poses so it never
        blocks the per-frame YOLO loop and never re-runs YOLO-Pose.
        """
        if self._kinematic_classifier is None:
            return
        if self.frame_count % self.kinematic_score_every_frames != 0:
            return
        with self._kinematic_lock:
            if self._kinematic_scoring:
                return
            snapshot = self._snapshot_kinematic_window_locked(min_slots=32)
            if snapshot is None:
                return
            self._kinematic_scoring = True
            track_obs, grays, person_counts, generation = snapshot
        snap = annotated.copy()
        thread = threading.Thread(
            target=self._run_kinematic_score,
            args=(track_obs, grays, person_counts, snap, generation),
            daemon=True,
        )
        with self._kinematic_lock:
            self._kinematic_thread = thread
        thread.start()

    def _run_kinematic_score(
        self,
        track_obs: dict,
        grays: list[np.ndarray],
        person_counts: list[int],
        snap: np.ndarray,
        generation: int,
    ):
        try:
            self._score_kinematic_once(track_obs, grays, person_counts, snap, generation)
        except Exception as e:
            print(f"[Detector] Kinematic scoring failed: {e}")
        finally:
            with self._kinematic_lock:
                self._kinematic_scoring = False

    def _score_kinematic_once(
        self,
        track_obs: dict,
        grays: list[np.ndarray],
        person_counts: list[int],
        snap: np.ndarray,
        generation: int,
    ):
        """Score all eligible tracks in one batched pass; attribute alerts and
        warning overlays independently per tracked tid."""
        if self._kinematic_classifier is None:
            return
        results = self._kinematic_classifier.predict_tracks(
            track_obs,
            grays,
            person_counts,
            threshold=self.kinematic_threshold,
            min_obs=self.kinematic_min_obs,
            max_tracks=self.kinematic_max_tracks,
        )
        if not results:
            return

        now = time.time()
        with self._kinematic_lock:
            if generation != self._kinematic_generation:
                return
            for tid, scores in results.items():
                prob = float(scores["probability"])
                self._kinematic_track_probs[tid] = prob
                if scores["is_shoplifting"]:
                    self._kinematic_warning_until[tid] = (
                        now + self.kinematic_warning_hold_seconds
                    )
            self._kinematic_last_scores = results
            self._kinematic_last_probability = max(
                float(s["probability"]) for s in results.values()
            )

        for tid, scores in results.items():
            if not scores["is_shoplifting"]:
                continue
            alert = self.alert_manager.try_add_alert(
                person_id=tid,
                confidence=float(scores["probability"]),
                camera_id=self.camera_id,
                description=(
                    f"Person #{tid} kinematic ensemble: shoplifting p={scores['probability']:.2f} "
                    f"(nn={scores['nn_probability']:.2f}, tree={scores['tree_probability']:.2f})"
                ),
                frame=snap,
            )
            if alert and not self.benchmark_mode:
                with self._lock:
                    self._pending_clips.append({
                        "alert_id": alert.id,
                        "frames_collected": list(self._frame_buffer),
                        "frames_needed": 15,
                        "fps": max(self.fps_display, 5.0),
                        "w": snap.shape[1],
                        "h": snap.shape[0],
                    })

    def _final_kinematic_score(self):
        """Synchronous final score on buffered per-track windows at end of a video.

        Called by process_source only when the source was exhausted (not when
        stopped early), so uploaded videos get their tail scored.
        """
        if self.scoring_mode != "kinematic" or self._kinematic_classifier is None:
            return
        with self._kinematic_lock:
            bg_thread = self._kinematic_thread
        if bg_thread is not None and bg_thread.is_alive():
            bg_thread.join(timeout=10.0)
        with self._kinematic_lock:
            if self._kinematic_scoring:
                return
            snapshot = self._snapshot_kinematic_window_locked(
                min_slots=self.kinematic_min_obs
            )
        if snapshot is None:
            return
        with self._lock:
            snap = self._annotated_frame.copy() if self._annotated_frame is not None else None
        if snap is None:
            return
        track_obs, grays, person_counts, generation = snapshot
        try:
            self._score_kinematic_once(track_obs, grays, person_counts, snap, generation)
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

        capture_kinematic = (
            self.scoring_mode == "kinematic"
            and self._kinematic_classifier is not None
            and self.frame_count % 3 == 0
        )
        kinematic_entries: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []

        persons = []
        if results_pose and results_pose[0].boxes is not None:
            boxes = results_pose[0].boxes
            keypoints = results_pose[0].keypoints
            boxes_np = _to_numpy_f32(boxes.xyxy) if (capture_kinematic and len(boxes) > 0) else None
            kpts_xy_np = (
                _to_numpy_f32(keypoints.xy)
                if (capture_kinematic and keypoints is not None and keypoints.xy is not None and len(keypoints.xy) > 0)
                else None
            )
            kpts_cf_np = (
                _to_numpy_f32(keypoints.conf)
                if (capture_kinematic and keypoints is not None and keypoints.conf is not None and len(keypoints.conf) > 0)
                else None
            )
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

                if capture_kinematic and tid is not None and boxes_np is not None and i < len(boxes_np):
                    if kpts_xy_np is not None and i < len(kpts_xy_np) and kpts_xy_np[i].shape == (17, 2):
                        kxy_i = kpts_xy_np[i]
                        if kpts_cf_np is not None and i < len(kpts_cf_np) and kpts_cf_np[i].shape == (17,):
                            kcf_i = kpts_cf_np[i]
                        else:
                            kcf_i = np.ones((17,), dtype=np.float32)
                        kinematic_entries.append((tid, boxes_np[i], kxy_i, kcf_i))

                persons.append((tid, xyxy, conf, wrists, hips, arms, head))

        self.active_persons = len(persons)

        active_tids = {p[0] for p in persons if p[0] is not None}
        with self._kinematic_lock:
            self._active_tids = set(active_tids)
        self._cleanup_track_state(active_tids)

        if capture_kinematic:
            self._record_kinematic_observations(frame, kinematic_entries, len(persons))

        kin_probs: dict[int, float] = {}
        kin_warnings: dict[int, float] = {}
        now_ts = time.time()
        if self.scoring_mode == "kinematic":
            with self._kinematic_lock:
                kin_probs = dict(self._kinematic_track_probs)
                kin_warnings = dict(self._kinematic_warning_until)

        for tid, pbox, conf, wrists, hips, arms, head in persons:
            color = self._color(tid or 0)

            track_prob: Optional[float] = None
            if self.scoring_mode == "kinematic":
                if tid is not None:
                    track_prob = kin_probs.get(tid)
                    is_susp = kin_warnings.get(tid, 0.0) > now_ts
                else:
                    is_susp = False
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

            label = f"P-{tid}" if tid is not None else "Person"
            if is_susp:
                if track_prob is not None:
                    label += f"  WARNING {track_prob:.2f}"
                else:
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
                    with self._lock:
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
                        with self._lock:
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
        # Live scoring mode + highest active track probability & flagged count.
        scoring_color = (0, 218, 115)
        if getattr(self, "scoring_mode", None) == "kinematic":
            now_ts = time.time()
            with self._kinematic_lock:
                active_tids = set(self._active_tids)
                active_probs = [
                    self._kinematic_track_probs[tid]
                    for tid in active_tids
                    if tid in self._kinematic_track_probs
                ]
                flagged_count = sum(
                    1
                    for tid in active_tids
                    if self._kinematic_warning_until.get(tid, 0.0) > now_ts
                )
            max_prob = max(active_probs) if active_probs else None
            prob_txt = f"{max_prob:.2f}" if max_prob is not None else "--"
            scoring_txt = f"Scoring: kinematic  Max p: {prob_txt}  Flagged: {flagged_count}"
            if flagged_count > 0:
                scoring_color = (0, 80, 255)
        else:
            scoring_txt = f"Scoring: {getattr(self, 'scoring_mode', 'heuristic')}"
        cv2.putText(frame, scoring_txt, (8, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, scoring_color, 1)
