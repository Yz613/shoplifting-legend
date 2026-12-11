import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import torch

from backend.alert_manager import AlertManager
from backend.detector import Detector
from backend.kinematic_classifier import (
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
    KinematicSequenceNet,
    KinematicShopliftingClassifier,
    _select_tracks_for_scoring,
    build_track_sequence,
)


def _make_pose_obs(
    box: tuple[float, float, float, float],
    lw_offset: tuple[float, float] = (-25.0, 0.0),
    rw_offset: tuple[float, float] = (25.0, 0.0),
    conf: float = 0.9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic (box, kpts_xy, kpts_conf) for a person."""
    x1, y1, x2, y2 = box
    cx = 0.5 * (x1 + x2)
    bh = y2 - y1
    bw = x2 - x1

    kxy = np.zeros((17, 2), dtype=np.float32)
    kcf = np.full((17,), conf, dtype=np.float32)

    kxy[NOSE] = [cx, y1 + 0.12 * bh]
    kxy[L_SHOULDER] = [cx - 0.20 * bw, y1 + 0.25 * bh]
    kxy[R_SHOULDER] = [cx + 0.20 * bw, y1 + 0.25 * bh]
    kxy[L_ELBOW] = [cx - 0.25 * bw, y1 + 0.42 * bh]
    kxy[R_ELBOW] = [cx + 0.25 * bw, y1 + 0.42 * bh]
    kxy[L_WRIST] = [cx + lw_offset[0], y1 + 0.45 * bh + lw_offset[1]]
    kxy[R_WRIST] = [cx + rw_offset[0], y1 + 0.45 * bh + rw_offset[1]]
    kxy[L_HIP] = [cx - 0.16 * bw, y1 + 0.58 * bh]
    kxy[R_HIP] = [cx + 0.16 * bw, y1 + 0.58 * bh]
    return np.asarray(box, dtype=np.float32), kxy, kcf


class _DummyTreeClf:
    """Deterministic lightweight classifier compatible with predict_proba."""

    def __init__(self, bias: float = 0.0):
        self.bias = bias

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        # Use simple deterministic projection so different sequences get distinct scores.
        s = np.clip(0.5 + self.bias + 0.02 * np.mean(x, axis=1), 0.01, 0.99)
        return np.column_stack([1.0 - s, s])


def _make_stub_classifier(nn_weight: float = 0.50) -> KinematicShopliftingClassifier:
    """Construct a KinematicShopliftingClassifier without disk checkpoints or YOLO."""
    clf = KinematicShopliftingClassifier.__new__(KinematicShopliftingClassifier)
    clf.nn_weight = nn_weight
    clf.imgsz = 384
    clf.n_frames = 32
    clf.pose_model = None

    torch.manual_seed(0)
    model = KinematicSequenceNet(in_dim=SEQ_DIM, hidden_dim=16, dropout=0.0)
    model.eval()
    clf.nn_folds = [
        {
            "model": model,
            "mean": np.zeros((1, SEQ_DIM), dtype=np.float32),
            "std": np.ones((1, SEQ_DIM), dtype=np.float32),
        }
    ]
    clf.tree_folds = [{"et": _DummyTreeClf(0.05), "rf": _DummyTreeClf(-0.05)}]
    return clf


def _make_fake_yolo_pose_result(
    tracks: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]
):
    """Build a minimal ultralytics-like pose tracking result."""
    if not tracks:
        return [SimpleNamespace(boxes=None, keypoints=None)]
    xyxy = torch.tensor(np.stack([t[1] for t in tracks], axis=0), dtype=torch.float32)
    ids = torch.tensor([t[0] for t in tracks], dtype=torch.float32)
    confs = torch.full((len(tracks),), 0.92, dtype=torch.float32)
    kxy = torch.tensor(np.stack([t[2] for t in tracks], axis=0), dtype=torch.float32)
    kcf = torch.tensor(np.stack([t[3] for t in tracks], axis=0), dtype=torch.float32)

    class _Boxes:
        def __init__(self):
            self.xyxy = xyxy
            self.id = ids
            self.conf = confs

        def __len__(self):
            return len(tracks)

    keypoints = SimpleNamespace(xy=kxy, conf=kcf)
    return [SimpleNamespace(boxes=_Boxes(), keypoints=keypoints)]


def _make_fake_yolo_bag_result():
    return [SimpleNamespace(boxes=None)]


def _make_detector_for_test(
    classifier,
    *,
    threshold: float = 0.50,
    score_every: int = 30,
    benchmark_mode: bool = True,
) -> tuple[Detector, AlertManager]:
    """Create a Detector in kinematic mode with mocked YOLO models."""
    manager = AlertManager(side_effects_enabled=False)
    with patch.object(Detector, "_load_kinematic_classifier", lambda self: None):
        det = Detector(
            alert_manager=manager,
            camera_id="CAM-TEST",
            use_demo_mode=True,
            benchmark_mode=benchmark_mode,
            scoring_mode="kinematic",
            kinematic_threshold=threshold,
            kinematic_score_every_frames=score_every,
        )
    det.use_demo_mode = False
    det.model = True
    det.device = "cpu"
    det.use_half = False
    det.model_pose = MagicMock()
    det.model_bag = MagicMock()
    det.model_bag.track.return_value = _make_fake_yolo_bag_result()
    det._kinematic_classifier = classifier
    return det, manager


class KinematicFeatureAndClassifierTests(unittest.TestCase):
    def test_build_track_sequence_shape_occlusion_and_padding(self):
        grays = [np.full((240, 320), i * 5, dtype=np.uint8) for i in range(10)]
        obs = {}
        for t in range(10):
            if t == 4:
                continue  # brief occlusion
            obs[t] = _make_pose_obs((80 + t, 40, 160 + t, 200), lw_offset=(-20 + t, 0))
        person_counts = [2] * 10

        seq = build_track_sequence(obs, grays, person_counts, n_frames=32)
        self.assertEqual(seq.shape, (32, SEQ_DIM))
        self.assertEqual(seq.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(seq)))
        # Slot 4 was occluded -> person_present channel (35) is 0.0
        self.assertEqual(seq[4, 35], 0.0)
        # Slot 3 was present -> person_present channel (35) is 1.0
        self.assertEqual(seq[3, 35], 1.0)
        # Padded tail repeats last valid base features
        np.testing.assert_allclose(seq[10, :36], seq[9, :36])

    def test_build_track_sequence_empty_grays(self):
        seq = build_track_sequence({}, [], [], n_frames=32)
        self.assertEqual(seq.shape, (32, SEQ_DIM))
        self.assertTrue(np.all(seq == 0.0))

    def test_batched_predict_matches_single_predict(self):
        clf = _make_stub_classifier()
        rng = np.random.default_rng(7)
        seqs = [rng.normal(size=(32, SEQ_DIM)).astype(np.float32) for _ in range(4)]

        batched = clf.predict_proba_from_sequences(seqs)
        singles = [clf.predict_proba_from_sequence(s) for s in seqs]

        self.assertEqual(len(batched), len(singles))
        for b, s in zip(batched, singles):
            self.assertAlmostEqual(b["probability"], s["probability"], places=5)
            self.assertAlmostEqual(b["nn_probability"], s["nn_probability"], places=5)
            self.assertAlmostEqual(b["tree_probability"], s["tree_probability"], places=5)

    def test_predict_tracks_enforces_min_obs_and_max_tracks(self):
        clf = _make_stub_classifier()
        grays = [np.zeros((240, 320), dtype=np.uint8) for _ in range(32)]
        counts = [12] * 32

        track_obs = {}
        # Track 1 has only 3 observations (< min_obs=6) -> must be excluded
        track_obs[1] = {t: _make_pose_obs((10, 10, 60, 150)) for t in range(3)}
        # Tracks 2..12 have >= 6 observations; cap max_tracks=8
        for tid in range(2, 13):
            track_obs[tid] = {
                t: _make_pose_obs(
                    (20 + tid * 5, 20, 80 + tid * 5, 160),
                    lw_offset=(-10 + t * (tid % 4), 0),
                )
                for t in range(10)
            }

        selected = _select_tracks_for_scoring(track_obs, min_obs=6, max_tracks=8)
        self.assertEqual(len(selected), 8)
        self.assertNotIn(1, [tid for tid, _ in selected])

        res = clf.predict_tracks(track_obs, grays, counts, threshold=0.50, min_obs=6, max_tracks=8)
        self.assertEqual(len(res), 8)
        self.assertNotIn(1, res)
        for tid, scores in res.items():
            self.assertIn("probability", scores)
            self.assertIn("is_shoplifting", scores)
            self.assertEqual(scores["obs_count"], 10)

    def test_optional_pose_model_raises_only_on_raw_frame_apis(self):
        clf = _make_stub_classifier()
        self.assertIsNone(clf.pose_model)
        with self.assertRaises(RuntimeError):
            clf.predict_video("nonexistent.mp4")
        with self.assertRaises(RuntimeError):
            clf.predict_frames([])

    def test_real_checkpoints_load_without_yolo_and_batch_score(self):
        repo_root = Path(__file__).resolve().parent.parent
        nn_path = repo_root / "models" / "kinematic_sequence_nn.pt"
        tree_path = repo_root / "models" / "kinematic_multiwindow_trees.joblib"
        if not nn_path.exists() or not tree_path.exists():
            self.skipTest("Model checkpoints not present")

        with patch("backend.kinematic_classifier.YOLO") as mock_yolo:
            try:
                clf = KinematicShopliftingClassifier(
                    nn_checkpoint_path=str(nn_path),
                    tree_checkpoint_path=str(tree_path),
                    pose_weights=None,
                )
            except TypeError as exc:
                self.skipTest(f"scikit-learn pickle ABI mismatch in environment: {exc}")
            mock_yolo.assert_not_called()
            self.assertIsNone(clf.pose_model)

        grays = [np.full((240, 320), (t * 7) % 255, dtype=np.uint8) for t in range(32)]
        counts = [2] * 32
        track_obs = {
            10: {t: _make_pose_obs((20, 20, 140, 220), lw_offset=(-25, 0)) for t in range(32)},
            20: {t: _make_pose_obs((220, 60, 265, 160), lw_offset=(0, 5)) for t in range(32)},
        }

        t0 = time.perf_counter()
        results = clf.predict_tracks(track_obs, grays, counts, threshold=0.50)
        elapsed = time.perf_counter() - t0

        self.assertEqual(set(results.keys()), {10, 20})
        # Single-track consistency check against batched output
        seq_10 = build_track_sequence(track_obs[10], grays, counts)
        single_10 = clf.predict_proba_from_sequence(seq_10)
        self.assertAlmostEqual(results[10]["probability"], single_10["probability"], places=5)
        # Batched scoring without YOLO-Pose should be well under 1.0s
        self.assertLess(elapsed, 2.0)


class DetectorPerTrackKinematicTests(unittest.TestCase):
    def test_detector_loads_classifier_without_duplicate_yolo(self):
        with patch("backend.kinematic_classifier.KinematicShopliftingClassifier") as mock_cls:
            det = Detector(
                alert_manager=AlertManager(side_effects_enabled=False),
                use_demo_mode=True,
                scoring_mode="kinematic",
            )
            det.use_demo_mode = False
            det._load_kinematic_classifier()
            mock_cls.assert_called_once()
            _, kwargs = mock_cls.call_args
            self.assertIsNone(kwargs["pose_weights"])

    def test_multi_shopper_independent_scoring_attribution_and_cooldown(self):
        """Distant/small thief (tid=7) and foreground bystander (tid=3) are scored
        independently; alerting on tid=7 does not block tid=9 within 60s."""
        scores_by_tid = {
            3: {"probability": 0.12, "nn_probability": 0.10, "tree_probability": 0.14, "is_shoplifting": False, "threshold": 0.50, "obs_count": 32},
            7: {"probability": 0.88, "nn_probability": 0.90, "tree_probability": 0.86, "is_shoplifting": True, "threshold": 0.50, "obs_count": 32},
            9: {"probability": 0.79, "nn_probability": 0.80, "tree_probability": 0.78, "is_shoplifting": True, "threshold": 0.50, "obs_count": 32},
        }
        fake_clf = MagicMock()
        fake_clf.predict_tracks.side_effect = lambda track_obs, *a, **kw: {
            tid: scores_by_tid[tid] for tid in track_obs if tid in scores_by_tid
        }

        det, manager = _make_detector_for_test(fake_clf, threshold=0.50, score_every=96)
        frame = np.full((360, 640, 3), 40, dtype=np.uint8)

        # Track 3: large foreground bystander; Track 7: smaller distant thief
        t3 = (3, *_make_pose_obs((40, 40, 220, 340), lw_offset=(-35, 0)))
        t7 = (7, *_make_pose_obs((440, 90, 500, 210), lw_offset=(0, 5)))
        det.model_pose.track.return_value = _make_fake_yolo_pose_result([t3, t7])

        # Run 96 frames -> 32 sampled slots (every 3rd frame) -> triggers background score on frame 96
        for _ in range(96):
            det._process_frame(frame)

        if det._kinematic_thread is not None:
            det._kinematic_thread.join(timeout=5.0)

        # Pose model was never called via .predict() by kinematic scoring
        det.model_pose.predict.assert_not_called()
        fake_clf.predict_frames.assert_not_called()
        self.assertGreaterEqual(fake_clf.predict_tracks.call_count, 1)

        # Only tid=7 triggered an alert (not bystander tid=3)
        alerts = list(manager._alerts)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].person_id, 7)
        self.assertAlmostEqual(alerts[0].confidence, 0.88, places=2)

        # Now another shopper (tid=9) triggers within 60s -> must NOT be suppressed by tid=7's cooldown
        t9 = (9, *_make_pose_obs((260, 80, 340, 250), lw_offset=(0, 5)))
        det.model_pose.track.return_value = _make_fake_yolo_pose_result([t3, t7, t9])
        for _ in range(30):
            annotated = det._process_frame(frame)
            with det._lock:
                det._annotated_frame = annotated
        det._final_kinematic_score()

        # We should now have 2 alerts: one for tid=7 and one for tid=9 (tid=7 repeat suppressed by cooldown)
        alert_pids = {a.person_id for a in manager._alerts}
        self.assertEqual(alert_pids, {7, 9})
        self.assertEqual(len(manager._alerts), 2)

    def test_warning_overlay_and_hud_only_highlight_flagged_track(self):
        fake_clf = MagicMock()
        det, _ = _make_detector_for_test(fake_clf, threshold=0.50, score_every=999)

        t3 = (3, *_make_pose_obs((50, 80, 190, 320), lw_offset=(-25, 0), rw_offset=(25, 0)))
        t7 = (7, *_make_pose_obs((380, 90, 500, 300), lw_offset=(-15, 10), rw_offset=(15, 10)))
        det.model_pose.track.return_value = _make_fake_yolo_pose_result([t3, t7])

        # Pre-seed kinematic per-track state: tid=7 flagged, tid=3 normal
        with det._kinematic_lock:
            det._kinematic_track_probs = {3: 0.14, 7: 0.89}
            det._kinematic_warning_until = {7: time.time() + 10.0}

        # Frame 1 -> (frame_count // FLASH_PERIOD) % 2 == 0 -> red flashing wrists on flagged track
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        annotated = det._process_frame(frame)

        # Check outer red warning border drawn around tid=7 (x1-2=378, y1-2=88)
        b_flag, g_flag, r_flag = annotated[88, 378]
        self.assertEqual((int(b_flag), int(g_flag), int(r_flag)), (0, 0, 255))

        # Bystander tid=3 must NOT have the (0, 0, 255) outer warning border at (x1-2=48, y1-2=78)
        b_ok, g_ok, r_ok = annotated[78, 48]
        self.assertNotEqual((int(b_ok), int(g_ok), int(r_ok)), (0, 0, 255))

        # Check flashing red wrist circle on tid=7 vs green wrist circle on tid=3
        lx7, ly7 = map(int, t7[2][L_WRIST])
        self.assertEqual(tuple(int(c) for c in annotated[ly7, lx7]), (0, 0, 255))
        lx3, ly3 = map(int, t3[2][L_WRIST])
        self.assertEqual(tuple(int(c) for c in annotated[ly3, lx3]), (0, 255, 0))

    def test_cleanup_and_reset_clear_per_track_kinematic_state(self):
        fake_clf = MagicMock()
        det, _ = _make_detector_for_test(fake_clf, threshold=0.50, score_every=999)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        t1 = (1, *_make_pose_obs((20, 20, 100, 180)))
        t2 = (2, *_make_pose_obs((150, 20, 230, 180)))
        det.model_pose.track.return_value = _make_fake_yolo_pose_result([t1, t2])
        for _ in range(9):  # 3 sampled slots
            det._process_frame(frame)

        with det._kinematic_lock:
            det._kinematic_track_probs[1] = 0.20
            det._kinematic_track_probs[2] = 0.85
            det._kinematic_warning_until[2] = time.time() + 10.0

        # Track 2 departs -> _cleanup_track_state({1}) removes track 2 completely
        det._cleanup_track_state({1})
        self.assertIn(1, det._kinematic_track_obs)
        self.assertNotIn(2, det._kinematic_track_obs)
        self.assertNotIn(2, det._kinematic_track_probs)
        self.assertNotIn(2, det._kinematic_warning_until)

        # reset_for_new_source clears everything
        det.reset_for_new_source()
        self.assertEqual(len(det._kinematic_grays), 0)
        self.assertEqual(len(det._kinematic_slot_ids), 0)
        self.assertEqual(len(det._kinematic_person_counts), 0)
        self.assertEqual(len(det._kinematic_track_obs), 0)
        self.assertEqual(len(det._kinematic_track_probs), 0)
        self.assertEqual(len(det._kinematic_warning_until), 0)
        self.assertEqual(det._kinematic_slot_seq, 0)
        self.assertIsNone(det._kinematic_last_probability)
        self.assertEqual(len(det._active_tids), 0)

    def test_final_kinematic_score_scores_tail_and_queues_clip(self):
        fake_clf = MagicMock()
        fake_clf.predict_tracks.return_value = {
            5: {
                "probability": 0.91,
                "nn_probability": 0.92,
                "tree_probability": 0.90,
                "is_shoplifting": True,
                "threshold": 0.50,
                "obs_count": 8,
            }
        }
        det, manager = _make_detector_for_test(
            fake_clf, threshold=0.50, score_every=999, benchmark_mode=False
        )
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        t5 = (5, *_make_pose_obs((60, 30, 140, 210)))
        det.model_pose.track.return_value = _make_fake_yolo_pose_result([t5])

        # Short clip: 24 frames -> 8 sampled slots (>= min_obs=6, < 32)
        for _ in range(24):
            annotated = det._process_frame(frame)
            with det._lock:
                det._annotated_frame = annotated

        self.assertEqual(manager.total_count, 0)
        det._final_kinematic_score()

        self.assertEqual(manager.total_count, 1)
        self.assertEqual(manager._alerts[0].person_id, 5)
        with det._lock:
            self.assertEqual(len(det._pending_clips), 1)
            self.assertEqual(det._pending_clips[0]["alert_id"], manager._alerts[0].id)


if __name__ == "__main__":
    unittest.main()
