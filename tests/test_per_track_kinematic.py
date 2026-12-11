import tempfile
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
import torch

from backend.alert_manager import AlertManager
from backend.detector import Detector
from backend.kinematic_classifier import (
    BASE_DIM,
    L_ELBOW,
    L_HIP,
    L_SHOULDER,
    L_WRIST,
    NOSE,
    R_ELBOW,
    R_HIP,
    R_SHOULDER,
    R_WRIST,
    SEQ_DIM,
    KinematicShopliftingClassifier,
    _track_priority_score,
    build_sequence_from_observations,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NN_CKPT = REPO_ROOT / "models" / "kinematic_sequence_nn.pt"
TREE_CKPT = REPO_ROOT / "models" / "kinematic_multiwindow_trees.joblib"


def _make_pose_keypoints(
    box: np.ndarray,
    *,
    wrist_offset_x: float = 0.0,
    wrist_offset_y: float = 0.0,
    conf: float = 0.9,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic 17-keypoint COCO pose inside `box`."""
    x1, y1, x2, y2 = box
    cx = 0.5 * (x1 + x2)
    w = x2 - x1
    h = y2 - y1
    kxy = np.zeros((17, 2), dtype=np.float32)
    kcf = np.full(17, conf, dtype=np.float32)

    kxy[NOSE] = [cx, y1 + 0.12 * h]
    kxy[L_SHOULDER] = [cx - 0.20 * w, y1 + 0.25 * h]
    kxy[R_SHOULDER] = [cx + 0.20 * w, y1 + 0.25 * h]
    kxy[L_ELBOW] = [cx - 0.28 * w, y1 + 0.42 * h]
    kxy[R_ELBOW] = [cx + 0.28 * w, y1 + 0.42 * h]
    kxy[L_WRIST] = [cx - 0.22 * w + wrist_offset_x, y1 + 0.55 * h + wrist_offset_y]
    kxy[R_WRIST] = [cx + 0.22 * w + wrist_offset_x, y1 + 0.55 * h + wrist_offset_y]
    kxy[L_HIP] = [cx - 0.15 * w, y1 + 0.60 * h]
    kxy[R_HIP] = [cx + 0.15 * w, y1 + 0.60 * h]
    return kxy, kcf


class _FakeTensor:
    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr, dtype=np.float32)

    def cpu(self):
        return self

    def detach(self):
        return self

    def numpy(self):
        return self._arr

    def tolist(self):
        return self._arr.tolist()

    def __len__(self):
        return len(self._arr)

    def __getitem__(self, idx):
        val = self._arr[idx]
        if isinstance(val, np.ndarray):
            return _FakeTensor(val)
        return val


class _FakePoseResult:
    def __init__(self, boxes, tids, kxy, kcf):
        if len(boxes) == 0:
            self.boxes = None
            self.keypoints = None
        else:
            self.boxes = SimpleNamespace(
                xyxy=_FakeTensor(np.asarray(boxes, dtype=np.float32)),
                id=_FakeTensor(np.asarray(tids, dtype=np.float32)) if tids is not None else None,
                conf=_FakeTensor(np.full(len(boxes), 0.9, dtype=np.float32)),
                __len__=lambda _self=None: len(boxes),
            )
            self.keypoints = SimpleNamespace(
                xy=_FakeTensor(np.asarray(kxy, dtype=np.float32)),
                conf=_FakeTensor(np.asarray(kcf, dtype=np.float32)),
                __len__=lambda _self=None: len(kxy),
            )


class _FakeBoxes:
    def __init__(self, xyxy, ids=None, confs=None):
        self.xyxy = _FakeTensor(np.asarray(xyxy, dtype=np.float32))
        self.id = _FakeTensor(np.asarray(ids, dtype=np.float32)) if ids is not None else None
        self.conf = _FakeTensor(
            np.asarray(confs, dtype=np.float32)
            if confs is not None
            else np.full(len(xyxy), 0.9, dtype=np.float32)
        )

    def __len__(self):
        return len(self.xyxy)


class _FakeKeypoints:
    def __init__(self, xy, conf):
        self.xy = _FakeTensor(np.asarray(xy, dtype=np.float32))
        self.conf = _FakeTensor(np.asarray(conf, dtype=np.float32))

    def __len__(self):
        return len(self.xy)


def _make_yolo_result(boxes, tids, kxy, kcf):
    if len(boxes) == 0:
        return SimpleNamespace(boxes=None, keypoints=None)
    return SimpleNamespace(
        boxes=_FakeBoxes(boxes, ids=tids),
        keypoints=_FakeKeypoints(kxy, kcf),
    )


class _FakePoseModel:
    def __init__(self, frame_generator):
        self._gen = frame_generator
        self.predict_calls = 0
        self.track_calls = 0

    def track(self, frame, **kwargs):
        self.track_calls += 1
        return [self._gen(self.track_calls)]

    def predict(self, batch, **kwargs):
        self.predict_calls += 1
        return [self._gen(i + 1) for i in range(len(batch))]


class _EmptyBagModel:
    def track(self, frame, **kwargs):
        return [SimpleNamespace(boxes=None)]


def _build_classifier_for_tests() -> KinematicShopliftingClassifier:
    """Load the real PyTorch NN checkpoint and pair it with either the real
    tree checkpoint (when sklearn ABI matches) or an in-memory sklearn tree
    ensemble so CI passes across scikit-learn versions."""
    try:
        return KinematicShopliftingClassifier(
            nn_checkpoint_path=str(NN_CKPT),
            tree_checkpoint_path=str(TREE_CKPT),
            pose_weights=None,
            nn_weight=0.50,
        )
    except Exception:
        # Fallback when sklearn version cannot unpickle older joblib trees:
        # still load the real PyTorch checkpoint and fit deterministic trees.
        from backend.kinematic_classifier import KinematicSequenceNet, sequence_to_multiwindow_features

        clf = object.__new__(KinematicShopliftingClassifier)
        clf.nn_weight = 0.50
        clf.imgsz = 384
        clf.n_frames = 32
        clf.pose_model = None

        ckpt = torch.load(str(NN_CKPT), map_location="cpu", weights_only=False)
        clf.nn_folds = []
        for fold_item in ckpt["folds"]:
            model = KinematicSequenceNet(
                in_dim=int(ckpt.get("in_dim", SEQ_DIM)),
                hidden_dim=int(ckpt.get("hidden_dim", 96)),
                dropout=float(ckpt.get("dropout", 0.30)),
            )
            model.load_state_dict(fold_item["state_dict"])
            model.eval()
            clf.nn_folds.append(
                {
                    "model": model,
                    "mean": fold_item["mean"].astype(np.float32),
                    "std": fold_item["std"].astype(np.float32),
                }
            )

        rng = np.random.default_rng(42)
        sample_dim = sequence_to_multiwindow_features(np.zeros((32, SEQ_DIM), dtype=np.float32)).shape[0]
        X = rng.normal(size=(24, sample_dim)).astype(np.float32)
        y = np.array([0, 1] * 12)
        et = ExtraTreesClassifier(n_estimators=10, random_state=42).fit(X, y)
        rf = RandomForestClassifier(n_estimators=10, random_state=42).fit(X, y)
        clf.tree_folds = [{"et": et, "rf": rf}]
        return clf


class PerTrackKinematicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clf = _build_classifier_for_tests()

    def test_no_last_active_person_id_in_detector(self):
        detector_src = (REPO_ROOT / "backend" / "detector.py").read_text()
        self.assertNotIn("_last_active_person_id", detector_src)

    def test_build_sequence_and_batched_inference_parity(self):
        grays = [
            np.full((240, 320), (t * 7) % 255, dtype=np.uint8)
            for t in range(32)
        ]
        obs1 = {}
        obs2 = {}
        for t in range(32):
            b1 = np.array([20.0 + t * 2.0, 40.0, 120.0 + t * 2.0, 220.0], dtype=np.float32)
            kxy1, kcf1 = _make_pose_keypoints(b1, wrist_offset_x=float(np.sin(t) * 5.0))
            obs1[t] = (b1, kxy1, kcf1, 2)

            if t != 10:  # simulate 1-step occlusion
                b2 = np.array([200.0, 60.0, 260.0, 180.0], dtype=np.float32)
                kxy2, kcf2 = _make_pose_keypoints(
                    b2,
                    wrist_offset_x=float(np.cos(t * 0.5) * 20.0),
                    wrist_offset_y=-15.0 if t > 16 else 5.0,
                )
                obs2[t] = (b2, kxy2, kcf2, 2)

        seq1 = build_sequence_from_observations(obs1, grays, n_frames=32)
        seq2 = build_sequence_from_observations(obs2, grays, n_frames=32)
        self.assertEqual(seq1.shape, (32, SEQ_DIM))
        self.assertEqual(seq2.shape, (32, SEQ_DIM))
        self.assertEqual(seq1.dtype, np.float32)
        # Check occlusion decay on t=10 for obs2
        self.assertEqual(seq2[10, 35], 0.0)
        np.testing.assert_allclose(seq2[10, :35], seq2[9, :35] * 0.92, atol=1e-5)
        # Check n_people / 5.0 channel (index 33)
        self.assertAlmostEqual(float(seq1[0, 33]), 2.0 / 5.0, places=5)
        # Check delta channels equal base[1:] - base[:-1]
        np.testing.assert_allclose(seq1[1:, BASE_DIM:], seq1[1:, :BASE_DIM] - seq1[:-1, :BASE_DIM], atol=1e-6)

        # Batched NN + tree scoring must match single-sequence scoring
        batched = self.clf.predict_proba_from_sequences([seq1, seq2])
        single1 = self.clf.predict_proba_from_sequence(seq1)
        single2 = self.clf.predict_proba_from_sequence(seq2)
        for key in ("probability", "nn_probability", "tree_probability"):
            self.assertAlmostEqual(batched[0][key], single1[key], places=5)
            self.assertAlmostEqual(batched[1][key], single2[key], places=5)

    def test_max_tracks_latency_guardrail_ranks_by_obs_and_wrist_motion(self):
        grays = [np.zeros((240, 320), dtype=np.uint8) for _ in range(32)]
        track_obs = {}
        # Create 12 tracks: tracks 1..4 are huge static bystanders (32 obs, 0 wrist motion);
        # tracks 5..12 are smaller shoppers with active wrist motion (32 obs, high wrist motion).
        for tid in range(1, 13):
            obs = {}
            is_active = tid >= 5
            box = np.array([10.0, 10.0, 200.0, 230.0], dtype=np.float32) if not is_active else np.array([220.0, 80.0, 260.0, 160.0], dtype=np.float32)
            for t in range(32):
                wx = (25.0 * (1 if t % 2 == 0 else -1)) if is_active else 0.0
                kxy, kcf = _make_pose_keypoints(box, wrist_offset_x=wx)
                obs[t] = (box, kxy, kcf, 12)
            track_obs[tid] = obs

        # Verify active smaller tracks rank higher than large static bystanders
        self.assertGreater(_track_priority_score(track_obs[5]), _track_priority_score(track_obs[1]))

        scores = self.clf.predict_track_sequences(track_obs, grays, threshold=0.50, max_tracks=8)
        self.assertEqual(len(scores), 8)
        self.assertEqual(set(scores.keys()), set(range(5, 13)))

    def test_live_two_person_scene_attributes_background_concealer_and_skips_pose_predict(self):
        alert_manager = AlertManager(side_effects_enabled=False)
        detector = Detector(
            alert_manager=alert_manager,
            camera_id="CAM-TEST",
            use_demo_mode=True,
            scoring_mode="kinematic",
            kinematic_threshold=0.50,
            kinematic_score_every_frames=96,
            kinematic_max_tracks=8,
            benchmark_mode=False,
        )
        # Switch out of demo mode with mocked YOLO models & a stubbed kinematic classifier
        detector.use_demo_mode = False
        detector.model = True
        detector.device = "cpu"
        detector.use_half = False

        def frame_gen(frame_idx):
            # Foreground large normal shopper tid=10 + background small concealer tid=25
            fg_box = np.array([20.0 + frame_idx * 0.5, 20.0, 220.0 + frame_idx * 0.5, 230.0], dtype=np.float32)
            bg_box = np.array([240.0, 70.0, 290.0, 170.0], dtype=np.float32)
            fg_kxy, fg_kcf = _make_pose_keypoints(fg_box)
            bg_kxy, bg_kcf = _make_pose_keypoints(bg_box, wrist_offset_x=10.0 * np.sin(frame_idx))
            return _make_yolo_result(
                [fg_box, bg_box],
                [10, 25],
                [fg_kxy, bg_kxy],
                [fg_kcf, bg_kcf],
            )

        fake_pose = _FakePoseModel(frame_gen)
        detector.model_pose = fake_pose
        detector.model_bag = _EmptyBagModel()

        scored_calls = []

        class _StubClassifier:
            pose_model = fake_pose

            def predict_track_sequences(self, track_obs, grays, threshold=0.50, max_tracks=None, min_obs=1):
                scored_calls.append((set(track_obs.keys()), len(grays), max_tracks))
                return {
                    10: {
                        "track_id": 10,
                        "probability": 0.12,
                        "nn_probability": 0.10,
                        "tree_probability": 0.14,
                        "is_shoplifting": False,
                        "threshold": threshold,
                        "num_observations": len(track_obs[10]),
                    },
                    25: {
                        "track_id": 25,
                        "probability": 0.88,
                        "nn_probability": 0.90,
                        "tree_probability": 0.86,
                        "is_shoplifting": True,
                        "threshold": threshold,
                        "num_observations": len(track_obs[25]),
                    },
                }

        detector._kinematic_classifier = _StubClassifier()

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        for _ in range(96):
            detector._process_frame(frame)

        # Wait for the background scoring thread to complete
        deadline = time.time() + 5.0
        while detector._kinematic_scoring and time.time() < deadline:
            time.sleep(0.01)

        self.assertEqual(len(scored_calls), 1)
        self.assertEqual(scored_calls[0][0], {10, 25})
        self.assertEqual(scored_calls[0][1], 32)
        self.assertEqual(scored_calls[0][2], 8)
        # Never invokes pose_model.predict in the background thread
        self.assertEqual(fake_pose.predict_calls, 0)

        # Exactly one alert attributed to background shopper tid=25 (never 0 or 10)
        recent = alert_manager.get_recent()
        self.assertEqual(len(recent), 1)
        self.assertEqual(recent[0]["person_id"], 25)
        self.assertAlmostEqual(recent[0]["confidence"], 0.88, places=2)

        # Overlay marks only tid=25 as suspicious
        self.assertTrue(detector._evaluate_suspicious(25, [0, 0, 10, 10], [], [], [], [], [], frame))
        self.assertFalse(detector._evaluate_suspicious(10, [0, 0, 10, 10], [], [], [], [], [], frame))
        self.assertFalse(detector._evaluate_suspicious(None, [0, 0, 10, 10], [], [], [], [], [], frame))

        # One 6-second clip queued for the accepted alert
        self.assertEqual(len(detector._pending_clips), 1)
        self.assertEqual(detector._pending_clips[0]["alert_id"], recent[0]["id"])

    def test_two_shoppers_independent_cooldowns_within_60s(self):
        alert_manager = AlertManager(side_effects_enabled=False)
        detector = Detector(
            alert_manager=alert_manager,
            camera_id="CAM-COOLDOWN",
            use_demo_mode=True,
            scoring_mode="kinematic",
            kinematic_threshold=0.50,
            benchmark_mode=False,
        )

        class _BothHighClassifier:
            def predict_track_sequences(self, track_obs, grays, threshold=0.50, max_tracks=None, min_obs=1):
                return {
                    tid: {
                        "track_id": tid,
                        "probability": 0.91,
                        "nn_probability": 0.90,
                        "tree_probability": 0.92,
                        "is_shoplifting": True,
                        "threshold": threshold,
                        "num_observations": len(obs),
                    }
                    for tid, obs in track_obs.items()
                }

        detector._kinematic_classifier = _BothHighClassifier()
        snap = np.zeros((240, 320, 3), dtype=np.uint8)
        grays = [np.zeros((240, 320), dtype=np.uint8) for _ in range(32)]
        dummy_box = np.array([10.0, 10.0, 60.0, 120.0], dtype=np.float32)
        dummy_kxy, dummy_kcf = _make_pose_keypoints(dummy_box)
        obs = {t: (dummy_box, dummy_kxy, dummy_kcf, 2) for t in range(10)}

        # First scoring pass: both T1=101 and T2=202 trigger independent alerts
        detector._score_kinematic_once({101: obs, 202: obs}, grays, snap)
        recent = alert_manager.get_recent()
        self.assertEqual(len(recent), 2)
        self.assertEqual({a["person_id"] for a in recent}, {101, 202})
        self.assertEqual(len(detector._pending_clips), 2)

        # Second scoring pass immediately within 60s: both suppressed by per-person cooldown
        detector._score_kinematic_once({101: obs, 202: obs}, grays, snap)
        self.assertEqual(alert_manager.total_count, 2)
        self.assertEqual(len(detector._pending_clips), 2)

    def test_cleanup_and_reset_evict_expired_kinematic_buffers(self):
        alert_manager = AlertManager(side_effects_enabled=False)
        detector = Detector(
            alert_manager=alert_manager,
            use_demo_mode=True,
            scoring_mode="kinematic",
        )
        gray = np.zeros((120, 160), dtype=np.uint8)
        box = np.array([10.0, 10.0, 50.0, 90.0], dtype=np.float32)
        kxy, kcf = _make_pose_keypoints(box)

        # Active grayscale window covers steps 10..41
        for step in range(10, 42):
            detector._kinematic_grays.append((step, gray))

        # Track 1 has only expired steps (1..5); track 2 has recent steps (35..41)
        detector._kinematic_track_obs[1] = deque([(s, box, kxy, kcf, 2) for s in range(1, 6)], maxlen=32)
        detector._kinematic_track_obs[2] = deque([(s, box, kxy, kcf, 2) for s in range(35, 42)], maxlen=32)
        detector._kinematic_suspicious_tids.update({1, 2})

        # Track 2 is briefly occluded on this frame (not in active_tids), track 1 is expired
        detector._cleanup_track_state(active_tids=set())
        self.assertNotIn(1, detector._kinematic_track_obs)
        self.assertNotIn(1, detector._kinematic_suspicious_tids)
        self.assertIn(2, detector._kinematic_track_obs)
        self.assertIn(2, detector._kinematic_suspicious_tids)

        # reset_for_new_source clears everything unconditionally
        detector.reset_for_new_source()
        self.assertEqual(len(detector._kinematic_grays), 0)
        self.assertEqual(len(detector._kinematic_track_obs), 0)
        self.assertEqual(len(detector._kinematic_suspicious_tids), 0)
        self.assertIsNone(detector._kinematic_last_probability)
        self.assertIsNone(detector._kinematic_last_scores)

    def test_final_kinematic_score_runs_synchronously_for_short_tail(self):
        alert_manager = AlertManager(side_effects_enabled=False)
        detector = Detector(
            alert_manager=alert_manager,
            camera_id="CAM-FINAL",
            use_demo_mode=True,
            scoring_mode="kinematic",
            kinematic_threshold=0.50,
            benchmark_mode=True,
        )

        class _TailClassifier:
            def predict_track_sequences(self, track_obs, grays, threshold=0.50, max_tracks=None, min_obs=1):
                return {
                    tid: {
                        "track_id": tid,
                        "probability": 0.77 if tid == 42 else 0.15,
                        "nn_probability": 0.75 if tid == 42 else 0.10,
                        "tree_probability": 0.79 if tid == 42 else 0.20,
                        "is_shoplifting": tid == 42,
                        "threshold": threshold,
                        "num_observations": len(obs),
                    }
                    for tid, obs in track_obs.items()
                }

        detector._kinematic_classifier = _TailClassifier()
        detector._annotated_frame = np.zeros((120, 160, 3), dtype=np.uint8)
        gray = np.zeros((120, 160), dtype=np.uint8)
        box = np.array([10.0, 10.0, 50.0, 90.0], dtype=np.float32)
        kxy, kcf = _make_pose_keypoints(box)

        # Only 8 sampled frames (shorter than 32, simulating tail of a short uploaded video)
        for step in range(1, 9):
            detector._kinematic_grays.append((step, gray))
        detector._kinematic_track_obs[7] = deque([(s, box, kxy, kcf, 2) for s in range(1, 9)], maxlen=32)
        detector._kinematic_track_obs[42] = deque([(s, box, kxy, kcf, 2) for s in range(1, 9)], maxlen=32)

        detector._final_kinematic_score()
        recent = alert_manager.get_recent()
        self.assertEqual(len(recent), 1)
        self.assertEqual(recent[0]["person_id"], 42)
        self.assertAlmostEqual(detector._kinematic_last_probability, 0.77, places=2)

    def test_predict_video_backward_compatible_and_returns_tracks_list(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = Path(tmpdir) / "two_shoppers.mp4"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                10.0,
                (320, 240),
            )
            for t in range(16):
                img = np.full((240, 320, 3), (t * 10) % 255, dtype=np.uint8)
                writer.write(img)
            writer.release()

            def video_pose_gen(frame_idx):
                b1 = np.array([20.0, 20.0, 120.0, 220.0], dtype=np.float32)
                b2 = np.array([200.0, 50.0, 270.0, 190.0], dtype=np.float32)
                kxy1, kcf1 = _make_pose_keypoints(b1)
                kxy2, kcf2 = _make_pose_keypoints(b2, wrist_offset_x=15.0 * np.sin(frame_idx))
                return _make_yolo_result([b1, b2], None, [kxy1, kxy2], [kcf1, kcf2])

            self.clf.pose_model = _FakePoseModel(video_pose_gen)
            try:
                res = self.clf.predict_video(str(video_path), threshold=0.50)
            finally:
                self.clf.pose_model = None

            for key in (
                "probability",
                "nn_probability",
                "tree_probability",
                "is_shoplifting",
                "threshold",
                "video_path",
                "tracks",
            ):
                self.assertIn(key, res)

            self.assertEqual(len(res["tracks"]), 2)
            self.assertAlmostEqual(
                res["probability"],
                max(t["probability"] for t in res["tracks"]),
                places=6,
            )
            self.assertEqual(res["is_shoplifting"], res["probability"] >= 0.50)

            # Also verify 0-person video returns valid keys and empty tracks list
            self.clf.pose_model = _FakePoseModel(lambda _i: _make_yolo_result([], None, [], []))
            try:
                empty_res = self.clf.predict_video(str(video_path), threshold=0.50)
            finally:
                self.clf.pose_model = None
            self.assertEqual(empty_res["tracks"], [])
            self.assertIn("probability", empty_res)
            self.assertIn("is_shoplifting", empty_res)


if __name__ == "__main__":
    unittest.main()
