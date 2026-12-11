import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from backend.alert_manager import AlertManager
from backend.detector import Detector
from backend.kinematic_classifier import (
    SEQ_DIM,
    KinematicSequenceNet,
    KinematicShopliftingClassifier,
    _sequence_from_frames,
    _sequence_from_pose_observations,
)


def _make_fake_tensor(arr: np.ndarray):
    """Minimal tensor-like wrapper exposing .cpu().numpy() and .shape."""

    class _TensorWrap:
        def __init__(self, data: np.ndarray):
            self._data = np.asarray(data, dtype=np.float32)
            self.shape = self._data.shape

        def cpu(self):
            return self

        def numpy(self):
            return self._data

        def __len__(self):
            return len(self._data)

    return _TensorWrap(arr)


def _make_pose_result(boxes: np.ndarray, kpts_xy: np.ndarray, kpts_conf=None):
    class _Boxes:
        def __init__(self, b):
            self.xyxy = _make_fake_tensor(b)
            self._n = len(b)

        def __len__(self):
            return self._n

    class _Keypoints:
        def __init__(self, xy, conf):
            self.xy = _make_fake_tensor(xy)
            self.conf = _make_fake_tensor(conf) if conf is not None else None
            self._n = len(xy)

        def __len__(self):
            return self._n

    return SimpleNamespace(
        boxes=_Boxes(boxes),
        keypoints=_Keypoints(kpts_xy, kpts_conf),
    )


def _synthetic_pose_frame(idx: int, height: int = 120, width: int = 160):
    """Generate a deterministic BGR frame plus a single moving shopper pose."""
    frame = np.full((height, width, 3), (idx * 7) % 200, dtype=np.uint8)
    cv2.rectangle(frame, (20 + idx % 10, 20), (80 + idx % 10, 100), (255, 128, 64), -1)

    x1 = 30.0 + 0.5 * idx
    y1 = 15.0
    x2 = x1 + 50.0
    y2 = 105.0
    boxes = np.array([[x1, y1, x2, y2]], dtype=np.float32)

    kpts = np.zeros((1, 17, 2), dtype=np.float32)
    cx = 0.5 * (x1 + x2)
    kpts[0, 0] = [cx, y1 + 10.0]         # nose
    kpts[0, 5] = [cx - 12.0, y1 + 25.0]  # l_shoulder
    kpts[0, 6] = [cx + 12.0, y1 + 25.0]  # r_shoulder
    kpts[0, 7] = [cx - 16.0, y1 + 45.0]  # l_elbow
    kpts[0, 8] = [cx + 16.0, y1 + 45.0]  # r_elbow
    kpts[0, 9] = [cx - 10.0 + (idx % 5), y1 + 55.0]   # l_wrist
    kpts[0, 10] = [cx + 10.0 - (idx % 5), y1 + 55.0]  # r_wrist
    kpts[0, 11] = [cx - 10.0, y1 + 60.0]  # l_hip
    kpts[0, 12] = [cx + 10.0, y1 + 60.0]  # r_hip

    conf = np.full((1, 17), 0.9, dtype=np.float32)
    return frame, boxes, kpts, conf


class _DummyTreeClf:
    def __init__(self, p: float = 0.72):
        self._p = p

    def predict_proba(self, x):
        return np.array([[1.0 - self._p, self._p]], dtype=np.float32)


def _build_mock_checkpoints():
    net = KinematicSequenceNet(in_dim=SEQ_DIM, hidden_dim=16, dropout=0.1)
    nn_ckpt = {
        "in_dim": SEQ_DIM,
        "hidden_dim": 16,
        "dropout": 0.1,
        "folds": [
            {
                "state_dict": net.state_dict(),
                "mean": np.zeros((1, SEQ_DIM), dtype=np.float32),
                "std": np.ones((1, SEQ_DIM), dtype=np.float32),
            }
        ],
    }
    tree_bundle = {"folds": [{"et": _DummyTreeClf(0.75)}]}
    return nn_ckpt, tree_bundle


class KinematicClassifierPoseReuseTests(unittest.TestCase):
    def test_pose_weights_none_skips_yolo_and_guards_frame_video_methods(self):
        nn_ckpt, tree_bundle = _build_mock_checkpoints()
        with (
            patch("backend.kinematic_classifier.YOLO") as mock_yolo,
            patch("backend.kinematic_classifier.torch.load", return_value=nn_ckpt),
            patch("backend.kinematic_classifier.joblib.load", return_value=tree_bundle),
        ):
            clf = KinematicShopliftingClassifier(
                nn_checkpoint_path="unused.pt",
                tree_checkpoint_path="unused.joblib",
                pose_weights=None,
            )
            mock_yolo.assert_not_called()
            self.assertIsNone(clf.pose_model)

            with self.assertRaises(ValueError):
                clf.predict_video("clip.mp4")

            dummy_frame = np.zeros((64, 64, 3), dtype=np.uint8)
            with self.assertRaises(ValueError):
                clf.predict_frames([dummy_frame])

            obs = []
            for i in range(32):
                frame, boxes, kpts, conf = _synthetic_pose_frame(i)
                obs.append((boxes, kpts, conf, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))

            scores = clf.predict_pose_observations(obs, threshold=0.50)
            self.assertIn("probability", scores)
            self.assertIn("nn_probability", scores)
            self.assertIn("tree_probability", scores)
            self.assertIn("is_shoplifting", scores)
            self.assertEqual(scores["threshold"], 0.50)
            self.assertGreaterEqual(scores["probability"], 0.0)
            self.assertLessEqual(scores["probability"], 1.0)

    def test_sequence_from_pose_observations_matches_sequence_from_frames(self):
        n_total = 40
        frames = []
        observations = []
        per_frame_results = []

        for i in range(n_total):
            frame, boxes, kpts, conf = _synthetic_pose_frame(i)
            if i == 10:
                # Zero detections frame
                boxes = np.zeros((0, 4), dtype=np.float32)
                kpts = np.zeros((0, 17, 2), dtype=np.float32)
                conf_in = np.zeros((0, 17), dtype=np.float32)
            elif i == 20:
                # Missing keypoints.conf -> defaults to ones
                conf_in = None
            else:
                conf_in = conf

            frames.append(frame)
            observations.append((boxes, kpts, conf_in, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
            per_frame_results.append(_make_pose_result(boxes, kpts, conf_in))

        # Match the exact resampling that _sequence_from_frames performs before calling pose_model.predict
        sampled_idxs = np.linspace(0, n_total - 1, 32).round().astype(int)
        sampled_results = [per_frame_results[int(i)] for i in sampled_idxs]

        cursor = {"pos": 0}

        class _FakePoseModel:
            def predict(self, batch, imgsz=384, conf=0.20, verbose=False):
                start = cursor["pos"]
                end = start + len(batch)
                cursor["pos"] = end
                return sampled_results[start:end]

        seq_frames = _sequence_from_frames(frames, _FakePoseModel(), n_frames=32)
        seq_obs = _sequence_from_pose_observations(observations, n_frames=32)

        self.assertEqual(seq_frames.shape, (32, SEQ_DIM))
        self.assertEqual(seq_obs.shape, (32, SEQ_DIM))
        np.testing.assert_allclose(seq_obs, seq_frames, atol=1e-6)

    def test_sequence_from_pose_observations_handles_edge_cases(self):
        # Empty observations
        empty_seq = _sequence_from_pose_observations([], n_frames=32)
        self.assertEqual(empty_seq.shape, (32, SEQ_DIM))
        self.assertTrue(np.all(empty_seq == 0.0))

        # Zero detections across all frames
        gray = np.zeros((64, 64), dtype=np.uint8)
        zero_obs = [
            (np.zeros((0, 4), dtype=np.float32), np.zeros((0, 17, 2), dtype=np.float32), None, gray)
            for _ in range(10)
        ]
        zero_seq = _sequence_from_pose_observations(zero_obs, n_frames=32)
        self.assertEqual(zero_seq.shape, (32, SEQ_DIM))
        self.assertTrue(np.all(np.isfinite(zero_seq)))

        # Fewer than 32 frames with missing conf pads tail with last_valid
        short_obs = []
        for i in range(5):
            frame, boxes, kpts, _ = _synthetic_pose_frame(i)
            short_obs.append((boxes, kpts, None, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
        short_seq = _sequence_from_pose_observations(short_obs, n_frames=32)
        self.assertEqual(short_seq.shape, (32, SEQ_DIM))
        self.assertEqual(short_seq[0, 35], 1.0)
        self.assertEqual(short_seq[31, 35], 1.0)
        np.testing.assert_allclose(short_seq[31, :36], short_seq[4, :36])


class DetectorKinematicTriggerTests(unittest.TestCase):
    def _make_detector(self, score_every: int = 10) -> Detector:
        am = AlertManager()
        det = Detector(
            alert_manager=am,
            use_demo_mode=True,
            scoring_mode="kinematic",
            kinematic_threshold=0.50,
            kinematic_score_every_frames=score_every,
            benchmark_mode=True,
        )
        return det

    def test_load_kinematic_classifier_passes_pose_weights_none(self):
        det = self._make_detector()
        with (
            patch("backend.detector.Path.exists", return_value=True),
            patch("backend.kinematic_classifier.KinematicShopliftingClassifier") as mock_cls,
        ):
            det._load_kinematic_classifier()
            mock_cls.assert_called_once()
            _, kwargs = mock_cls.call_args
            self.assertIsNone(kwargs["pose_weights"])

    def test_triggers_at_32_frames_then_every_n_frames(self):
        det = self._make_detector(score_every=10)
        calls = []
        done = threading.Event()

        class _FakeClassifier:
            def predict_pose_observations(self, observations, threshold=0.50):
                calls.append((det.frame_count, len(observations)))
                done.set()
                return {
                    "probability": 0.25,
                    "nn_probability": 0.25,
                    "tree_probability": 0.25,
                    "is_shoplifting": False,
                    "threshold": threshold,
                }

        det._kinematic_classifier = _FakeClassifier()
        dummy_frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame0, boxes0, kpts0, conf0 = _synthetic_pose_frame(0, height=64, width=64)
        pose_res = [_make_pose_result(boxes0, kpts0, conf0)]

        triggered_at = []
        for f in range(1, 55):
            det.frame_count = f
            det._record_kinematic_pose_observation(pose_res, frame0)
            prev_count = len(calls)
            done.clear()
            det._maybe_trigger_kinematic_score(dummy_frame)
            worker = det._kinematic_worker_thread
            if worker is not None:
                worker.join(timeout=2.0)
            if len(calls) > prev_count:
                triggered_at.append((f, calls[-1][1]))

        # First trigger at frame 32, then every 10 frames: 42, 52.
        self.assertEqual(triggered_at, [(32, 32), (42, 42), (52, 52)])

    def test_coalesces_busy_triggers_into_single_followup_pass(self):
        det = self._make_detector(score_every=10)
        first_started = threading.Event()
        release_first = threading.Event()
        call_lengths = []

        class _BlockingClassifier:
            def predict_pose_observations(self, observations, threshold=0.50):
                call_lengths.append(len(observations))
                if len(call_lengths) == 1:
                    first_started.set()
                    release_first.wait(timeout=5.0)
                return {
                    "probability": 0.30,
                    "nn_probability": 0.30,
                    "tree_probability": 0.30,
                    "is_shoplifting": False,
                    "threshold": threshold,
                }

        det._kinematic_classifier = _BlockingClassifier()
        dummy_frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame0, boxes0, kpts0, conf0 = _synthetic_pose_frame(0, height=64, width=64)
        pose_res = [_make_pose_result(boxes0, kpts0, conf0)]

        # Buffer 32 frames and trigger first worker
        for f in range(1, 33):
            det.frame_count = f
            det._record_kinematic_pose_observation(pose_res, frame0)
        det._maybe_trigger_kinematic_score(dummy_frame)
        self.assertTrue(first_started.wait(timeout=2.0))

        # While worker is busy, advance through frames 33..52 (triggers at 42 and 52)
        for f in range(33, 53):
            det.frame_count = f
            det._record_kinematic_pose_observation(pose_res, frame0)
            det._maybe_trigger_kinematic_score(dummy_frame)

        self.assertTrue(det._kinematic_rescore_pending)
        worker = det._kinematic_worker_thread
        self.assertIsNotNone(worker)

        release_first.set()
        worker.join(timeout=5.0)

        # Initial pass at 32 frames + exactly ONE coalesced follow-up pass on the 52-frame buffer
        self.assertEqual(call_lengths, [32, 52])
        self.assertFalse(det._kinematic_scoring)
        self.assertFalse(det._kinematic_rescore_pending)
        self.assertIsNone(det._kinematic_worker_thread)

    def test_final_kinematic_score_joins_active_worker_and_scores_tail(self):
        det = self._make_detector(score_every=30)
        first_started = threading.Event()
        release_first = threading.Event()
        call_lengths = []

        class _BlockingClassifier:
            def predict_pose_observations(self, observations, threshold=0.50):
                call_lengths.append(len(observations))
                if len(call_lengths) == 1:
                    first_started.set()
                    release_first.wait(timeout=5.0)
                return {
                    "probability": 0.85,
                    "nn_probability": 0.85,
                    "tree_probability": 0.85,
                    "is_shoplifting": True,
                    "threshold": threshold,
                }

        det._kinematic_classifier = _BlockingClassifier()
        dummy_frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame0, boxes0, kpts0, conf0 = _synthetic_pose_frame(0, height=64, width=64)
        pose_res = [_make_pose_result(boxes0, kpts0, conf0)]

        for f in range(1, 33):
            det.frame_count = f
            det._record_kinematic_pose_observation(pose_res, frame0)
        det._maybe_trigger_kinematic_score(dummy_frame)
        self.assertTrue(first_started.wait(timeout=2.0))

        # Append tail frames while worker is still running
        for f in range(33, 41):
            det.frame_count = f
            det._record_kinematic_pose_observation(pose_res, frame0)
        det._annotated_frame = dummy_frame.copy()

        final_done = threading.Event()

        def _run_final():
            det._final_kinematic_score()
            final_done.set()

        final_thread = threading.Thread(target=_run_final)
        final_thread.start()

        # _final_kinematic_score must wait for the active worker before scoring the tail
        time.sleep(0.05)
        self.assertFalse(final_done.is_set())

        release_first.set()
        final_thread.join(timeout=5.0)
        self.assertTrue(final_done.is_set())

        # Worker finished its 32-frame pass, then _final_kinematic_score scored the 40-frame tail
        self.assertEqual(call_lengths, [32, 40])
        self.assertEqual(det._kinematic_last_probability, 0.85)

    def test_reset_for_new_source_clears_pose_buffer_and_pending_state(self):
        det = self._make_detector()
        frame0, boxes0, kpts0, conf0 = _synthetic_pose_frame(0, height=64, width=64)
        det._record_kinematic_pose_observation([_make_pose_result(boxes0, kpts0, conf0)], frame0)
        det._kinematic_last_triggered_frame = 32
        det._kinematic_rescore_pending = True
        det._kinematic_last_probability = 0.7

        det.reset_for_new_source()

        self.assertEqual(len(det._kinematic_pose_obs), 0)
        self.assertIsNone(det._kinematic_last_triggered_frame)
        self.assertFalse(det._kinematic_rescore_pending)
        self.assertFalse(det._kinematic_scoring)
        self.assertIsNone(det._kinematic_last_probability)
        self.assertIsNone(det._kinematic_worker_thread)

    def test_record_kinematic_pose_observation_handles_empty_and_missing_conf(self):
        det = self._make_detector()
        frame = np.zeros((64, 64, 3), dtype=np.uint8)

        # Empty results list
        det._record_kinematic_pose_observation([], frame)
        boxes, kxy, kcf, gray = det._kinematic_pose_obs[-1]
        self.assertEqual(boxes.shape, (0, 4))
        self.assertEqual(kxy.shape, (0, 17, 2))
        self.assertEqual(kcf.shape, (0, 17))
        self.assertEqual(gray.shape, (64, 64))

        # Valid boxes/keypoints but missing keypoints.conf
        _, boxes0, kpts0, _ = _synthetic_pose_frame(0, height=64, width=64)
        det._record_kinematic_pose_observation([_make_pose_result(boxes0, kpts0, None)], frame)
        boxes, kxy, kcf, gray = det._kinematic_pose_obs[-1]
        self.assertEqual(boxes.shape, (1, 4))
        self.assertEqual(kxy.shape, (1, 17, 2))
        self.assertEqual(kcf.shape, (1, 17))
        self.assertTrue(np.all(kcf == 1.0))


if __name__ == "__main__":
    unittest.main()
