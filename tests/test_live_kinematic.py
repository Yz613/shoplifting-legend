import io
import json
import os
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cv2
import joblib
import numpy as np
import torch

from backend.alert_manager import AlertManager
from backend.detector import Detector
from backend.kinematic_classifier import (
    KinematicSequenceNet,
    KinematicShopliftingClassifier,
    PoseFrameObservation,
    SEQ_DIM,
    _sequence_from_frames,
    downsample_gray_frame,
    sequence_from_pose_observations,
)
from backend.runtime_config import load_runtime_config


class _FakeTensor:
    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr, dtype=np.float32)

    def cpu(self):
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


class _FakeBoxes:
    def __init__(self, xyxy: np.ndarray, ids=None, conf=None, cls=None):
        self.xyxy = _FakeTensor(xyxy)
        n = len(xyxy)
        self.id = _FakeTensor(np.arange(1, n + 1, dtype=np.float32) if ids is None else ids)
        self.conf = _FakeTensor(np.full((n,), 0.9, dtype=np.float32) if conf is None else conf)
        self.cls = _FakeTensor(np.zeros((n,), dtype=np.float32) if cls is None else cls)

    def __len__(self):
        return len(self.xyxy)


class _FakeKeypoints:
    def __init__(self, xy: np.ndarray, conf: np.ndarray):
        self.xy = _FakeTensor(xy)
        self.conf = _FakeTensor(conf)

    def __len__(self):
        return len(self.xy)


class _FakeYoloResult:
    def __init__(self, boxes=None, keypoints=None):
        self.boxes = boxes
        self.keypoints = keypoints


def _make_person_pose(frame_idx: int, width: int = 320, height: int = 240):
    """Build deterministic synthetic person box + 17 COCO keypoints."""
    box = np.array([[80.0, 30.0, 200.0, 210.0]], dtype=np.float32)
    kxy = np.zeros((1, 17, 2), dtype=np.float32)
    kxy[0, 0] = [140.0, 50.0]   # nose
    kxy[0, 5] = [120.0, 80.0]   # l_shoulder
    kxy[0, 6] = [160.0, 80.0]   # r_shoulder
    kxy[0, 7] = [108.0, 115.0]  # l_elbow
    kxy[0, 8] = [172.0, 115.0]  # r_elbow
    # Move wrists over time so temporal deltas are non-trivial
    dx = float((frame_idx % 10) * 3)
    kxy[0, 9] = [100.0 + dx, 140.0]   # l_wrist
    kxy[0, 10] = [180.0 - dx, 140.0]  # r_wrist
    kxy[0, 11] = [125.0, 145.0]       # l_hip
    kxy[0, 12] = [155.0, 145.0]       # r_hip
    kcf = np.full((1, 17), 0.9, dtype=np.float32)
    return box, kxy, kcf


class _FakePoseModel:
    def __init__(self):
        self.predict_calls = 0
        self.track_calls = 0

    def to(self, device):
        return self

    def fuse(self):
        return self

    def track(self, frame, **kwargs):
        self.track_calls += 1
        h, w = frame.shape[:2]
        box, kxy, kcf = _make_person_pose(self.track_calls, w, h)
        return [_FakeYoloResult(boxes=_FakeBoxes(box), keypoints=_FakeKeypoints(kxy, kcf))]

    def predict(self, batch, **kwargs):
        self.predict_calls += 1
        out = []
        for idx, frame in enumerate(batch):
            h, w = frame.shape[:2]
            box, kxy, kcf = _make_person_pose(idx + 1, w, h)
            out.append(_FakeYoloResult(boxes=_FakeBoxes(box), keypoints=_FakeKeypoints(kxy, kcf)))
        return out


class _FakeBagModel:
    def to(self, device):
        return self

    def fuse(self):
        return self

    def track(self, frame, **kwargs):
        return [_FakeYoloResult(boxes=None, keypoints=None)]


class _DummyTreeModel:
    def __init__(self, prob: float = 0.85):
        self.prob = float(prob)

    def predict_proba(self, X):
        n = len(X)
        return np.tile(np.array([[1.0 - self.prob, self.prob]], dtype=np.float32), (n, 1))


def _write_synthetic_video(path: Path, n_frames: int, fps: float = 25.0, width: int = 320, height: int = 240):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    for i in range(n_frames):
        frame = np.full((height, width, 3), (i * 5) % 255, dtype=np.uint8)
        cv2.rectangle(frame, (80 + (i % 15), 30), (200, 210), (200, 120, 60), -1)
        writer.write(frame)
    writer.release()


def _create_synthetic_checkpoints(tmpdir: Path, pose_weights: str = "yolo11n-pose.pt", tree_prob: float = 0.85):
    nn_path = tmpdir / "kinematic_sequence_nn.pt"
    tree_path = tmpdir / "kinematic_multiwindow_trees.joblib"

    model = KinematicSequenceNet(in_dim=SEQ_DIM, hidden_dim=16, dropout=0.1)
    torch.save(
        {
            "in_dim": SEQ_DIM,
            "hidden_dim": 16,
            "dropout": 0.1,
            "n_frames": 32,
            "imgsz": 384,
            "pose_weights": pose_weights,
            "nn_weight": 0.50,
            "folds": [
                {
                    "state_dict": model.state_dict(),
                    "mean": np.zeros((1, SEQ_DIM), dtype=np.float32),
                    "std": np.ones((1, SEQ_DIM), dtype=np.float32),
                }
            ],
        },
        nn_path,
    )
    joblib.dump(
        {"folds": [{"dummy": _DummyTreeModel(prob=tree_prob)}], "pose_weights": pose_weights},
        tree_path,
    )
    return nn_path, tree_path


class LiveKinematicClassifierTests(unittest.TestCase):
    def test_load_pose_model_false_skips_yolo_and_scores_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            nn_path, tree_path = _create_synthetic_checkpoints(Path(tmp), pose_weights="yolo11n-pose.pt")
            with mock.patch("backend.kinematic_classifier.YOLO") as mock_yolo:
                clf = KinematicShopliftingClassifier(
                    nn_checkpoint_path=str(nn_path),
                    tree_checkpoint_path=str(tree_path),
                    pose_weights="yolo11n-pose.pt",
                    load_pose_model=False,
                )
                mock_yolo.assert_not_called()
                self.assertIsNone(clf.pose_model)
                self.assertEqual(clf.checkpoint_pose_weights, "yolo11n-pose.pt")

                with self.assertRaises(RuntimeError):
                    clf.predict_frames([])
                with self.assertRaises(RuntimeError):
                    clf.predict_video("nonexistent.mp4")

                observations = []
                for t in range(10):
                    frame = np.full((240, 320, 3), t * 15, dtype=np.uint8)
                    gray, shape = downsample_gray_frame(frame, max_dim=160)
                    box, kxy, kcf = _make_person_pose(t + 1, 320, 240)
                    observations.append(
                        PoseFrameObservation(
                            boxes=box,
                            keypoints_xy=kxy,
                            keypoints_conf=kcf,
                            gray=gray,
                            frame_shape=shape,
                            timestamp=t / 25.0,
                        )
                    )

                result = clf.predict_pose_observations(observations, threshold=0.50)
                self.assertIn("probability", result)
                self.assertIn("nn_probability", result)
                self.assertIn("tree_probability", result)
                self.assertIn("is_shoplifting", result)
                self.assertGreaterEqual(result["probability"], 0.0)
                self.assertLessEqual(result["probability"], 1.0)

    def test_sequence_from_pose_observations_matches_sequence_from_frames(self):
        frames = [np.full((240, 320, 3), (i * 11) % 255, dtype=np.uint8) for i in range(8)]
        fake_pose = _FakePoseModel()
        seq_from_frames = _sequence_from_frames(frames, fake_pose, n_frames=32, imgsz=384)

        observations = []
        for idx, frame in enumerate(frames):
            box, kxy, kcf = _make_person_pose(idx + 1, 320, 240)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            observations.append(
                PoseFrameObservation(
                    boxes=box,
                    keypoints_xy=kxy,
                    keypoints_conf=kcf,
                    gray=gray,
                    frame_shape=gray.shape,
                    timestamp=float(idx),
                )
            )
        seq_from_obs = sequence_from_pose_observations(observations, n_frames=32)

        self.assertEqual(seq_from_obs.shape, (32, SEQ_DIM))
        np.testing.assert_allclose(seq_from_obs, seq_from_frames, atol=1e-6)


class DetectorLiveKinematicTests(unittest.TestCase):
    def _build_mocked_detector(self, classifier, pose_weights=None, **kwargs):
        fake_pose = _FakePoseModel()
        fake_bag = _FakeBagModel()

        def _fake_yolo(weights):
            if "pose" in str(weights):
                return fake_pose
            return fake_bag

        with mock.patch("backend.detector.YOLO", side_effect=_fake_yolo):
            with mock.patch.object(Detector, "_load_kinematic_classifier", lambda self: None):
                det = Detector(
                    alert_manager=AlertManager(side_effects_enabled=False),
                    camera_id="TEST",
                    pose_weights=pose_weights,
                    benchmark_mode=True,
                    scoring_mode="kinematic",
                    **kwargs,
                )
        det._kinematic_classifier = classifier
        return det, fake_pose

    def test_short_45_frame_clip_executes_final_kinematic_score(self):
        """A 45-frame clip (< 96 frames) must be scored at end-of-stream instead of skipped."""
        calls = []

        class _StubClassifier:
            n_frames = 32
            checkpoint_pose_weights = "yolo11n-pose.pt"

            def predict_pose_observations(self, observations, threshold=0.50):
                calls.append(len(observations))
                return {
                    "probability": 0.91,
                    "nn_probability": 0.90,
                    "tree_probability": 0.92,
                    "is_shoplifting": 0.91 >= threshold,
                    "threshold": threshold,
                }

        det, fake_pose = self._build_mocked_detector(
            _StubClassifier(),
            kinematic_threshold=0.50,
            kinematic_score_every_frames=100,  # ensure periodic trigger does not fire during 45 frames
            kinematic_window_seconds=10.0,
            kinematic_min_frames=4,
        )

        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "short_45.mp4"
            _write_synthetic_video(video_path, n_frames=45, fps=25.0)
            frame_count = sum(1 for _ in det.process_source(str(video_path)))

        self.assertEqual(frame_count, 45)
        self.assertEqual(fake_pose.track_calls, 45)
        self.assertEqual(fake_pose.predict_calls, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], 32)  # uniformly resampled from 45 observations to 32
        self.assertAlmostEqual(det._kinematic_last_probability, 0.91, places=4)
        self.assertEqual(det.alert_manager.total_count, 1)

    def test_final_kinematic_score_waits_for_slow_background_score(self):
        """When a background score is still running at EOS, _final_kinematic_score joins it
        and then scores the final buffered window."""
        bg_started = threading.Event()
        release_bg = threading.Event()
        scored_last_timestamps = []

        class _SlowThenFastClassifier:
            n_frames = 32
            checkpoint_pose_weights = "yolo11n-pose.pt"

            def __init__(self):
                self._count = 0

            def predict_pose_observations(self, observations, threshold=0.50):
                self._count += 1
                call_num = self._count
                if call_num == 1:
                    bg_started.set()
                    release_bg.wait(timeout=5.0)
                    prob = 0.20
                else:
                    prob = 0.88
                scored_last_timestamps.append(observations[-1].timestamp)
                return {
                    "probability": prob,
                    "nn_probability": prob,
                    "tree_probability": prob,
                    "is_shoplifting": prob >= threshold,
                    "threshold": threshold,
                }

        det, _ = self._build_mocked_detector(
            _SlowThenFastClassifier(),
            kinematic_threshold=0.50,
            kinematic_score_every_frames=30,
            kinematic_window_seconds=10.0,
            kinematic_min_frames=4,
            kinematic_join_timeout=5.0,
        )

        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "tail_40.mp4"
            _write_synthetic_video(video_path, n_frames=40, fps=25.0)

            def _release_soon():
                bg_started.wait(timeout=5.0)
                time.sleep(0.15)
                release_bg.set()

            releaser = threading.Thread(target=_release_soon, daemon=True)
            releaser.start()
            for _ in det.process_source(str(video_path)):
                pass
            releaser.join(timeout=5.0)

        self.assertEqual(len(scored_last_timestamps), 2)
        # First score was at frame 30 (t=1.2s); final score waited and scored tail at frame 40 (t=1.6s)
        self.assertAlmostEqual(scored_last_timestamps[0], 30 / 25.0, places=3)
        self.assertAlmostEqual(scored_last_timestamps[1], 40 / 25.0, places=3)
        self.assertAlmostEqual(det._kinematic_last_probability, 0.88, places=4)
        self.assertEqual(det.alert_manager.total_count, 1)

    def test_rolling_window_prunes_old_observations_and_uniformly_samples(self):
        det, _ = self._build_mocked_detector(
            object(),
            kinematic_window_seconds=2.0,
            kinematic_min_frames=4,
        )
        det._source_fps = 25.0
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        fake_pose = _FakePoseModel()
        # 100 frames at 25fps = 4.0s; 2.0s window should retain ~51 frames (t=2.0..4.0)
        for i in range(1, 101):
            det.frame_count = i
            res = fake_pose.track(frame)
            det._record_kinematic_observation(frame, res)

        with det._kinematic_lock:
            buf = list(det._kinematic_observations)
            sampled = det._sample_observations_locked(n_frames=32)

        self.assertGreaterEqual(len(buf), 50)
        self.assertLessEqual(len(buf), 52)
        self.assertAlmostEqual(buf[0].timestamp, 2.0, places=2)
        self.assertAlmostEqual(buf[-1].timestamp, 4.0, places=2)
        # Grayscale frame is downsampled (<= 384px max dim) instead of full 640x480 BGR
        self.assertLessEqual(max(buf[0].gray.shape), 384)
        self.assertEqual(buf[0].frame_shape, (480, 640))
        self.assertEqual(len(sampled), 32)
        self.assertEqual(sampled[0].timestamp, buf[0].timestamp)
        self.assertEqual(sampled[-1].timestamp, buf[-1].timestamp)

    def test_pose_weights_alignment_logging_and_mismatch_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            models_dir = tmpdir / "models"
            models_dir.mkdir()
            _create_synthetic_checkpoints(models_dir, pose_weights="yolo11n-pose.pt")

            fake_pose = _FakePoseModel()
            fake_bag = _FakeBagModel()

            def _fake_yolo(weights):
                return fake_pose if "pose" in str(weights) else fake_bag

            # 1. Default kinematic startup aligns with yolo11n-pose.pt and loads zero secondary YOLO pose
            fake_detector_file = tmpdir / "backend" / "detector.py"
            fake_detector_file.parent.mkdir()
            fake_detector_file.touch()

            buf_aligned = io.StringIO()
            with mock.patch("backend.detector.__file__", str(fake_detector_file)):
                with mock.patch("backend.detector.YOLO", side_effect=_fake_yolo):
                    with mock.patch("backend.kinematic_classifier.YOLO") as mock_clf_yolo:
                        with redirect_stdout(buf_aligned):
                            det_aligned = Detector(
                                alert_manager=AlertManager(side_effects_enabled=False),
                                benchmark_mode=True,
                                scoring_mode="kinematic",
                            )
                        mock_clf_yolo.assert_not_called()

            self.assertEqual(det_aligned.pose_weights, "yolo11n-pose.pt")
            self.assertIn("Kinematic pose weights aligned", buf_aligned.getvalue())
            self.assertNotIn("WARNING: live pose weights", buf_aligned.getvalue())

            # 2. Explicit mismatched pose_weights logs WARNING
            buf_mismatch = io.StringIO()
            with mock.patch("backend.detector.__file__", str(fake_detector_file)):
                with mock.patch("backend.detector.YOLO", side_effect=_fake_yolo):
                    with mock.patch("backend.kinematic_classifier.YOLO") as mock_clf_yolo:
                        with redirect_stdout(buf_mismatch):
                            det_mismatch = Detector(
                                alert_manager=AlertManager(side_effects_enabled=False),
                                pose_weights="yolo11s-pose.pt",
                                benchmark_mode=True,
                                scoring_mode="kinematic",
                            )
                        mock_clf_yolo.assert_not_called()

            self.assertEqual(det_mismatch.pose_weights, "yolo11s-pose.pt")
            self.assertIn("WARNING: live pose weights", buf_mismatch.getvalue())


class RuntimeConfigKinematicDefaultsTests(unittest.TestCase):
    def test_default_kinematic_runtime_aligns_pose_to_yolo11n(self):
        cfg = load_runtime_config({})
        self.assertEqual(cfg.scoring_mode, "kinematic")
        self.assertEqual(cfg.detector_weights, "yolo11s.pt")
        self.assertEqual(cfg.pose_weights, "yolo11n-pose.pt")
        self.assertEqual(cfg.kinematic_window_seconds, 10.0)
        self.assertEqual(cfg.kinematic_min_frames, 4)

    def test_env_overrides_window_and_min_frames(self):
        cfg = load_runtime_config(
            {
                "KINEMATIC_WINDOW_SECONDS": "12.5",
                "KINEMATIC_MIN_FRAMES": "6",
            }
        )
        self.assertEqual(cfg.kinematic_window_seconds, 12.5)
        self.assertEqual(cfg.kinematic_min_frames, 6)


class EvalDatasetLiveKinematicTests(unittest.TestCase):
    def test_live_kinematic_mode_executes_process_source_and_reports_metrics(self):
        import eval_dataset

        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            pos_dir = tmpdir / "dataset" / "shoplifting"
            neg_dir = tmpdir / "dataset" / "normal"
            pos_dir.mkdir(parents=True)
            neg_dir.mkdir(parents=True)
            pos_vid = pos_dir / "theft_01.mp4"
            neg_vid = neg_dir / "normal_01.mp4"
            _write_synthetic_video(pos_vid, n_frames=20, fps=25.0)
            _write_synthetic_video(neg_vid, n_frames=20, fps=25.0)
            out_json = tmpdir / "summary.json"

            process_source_calls = []

            class _FakeEvalDetector:
                def __init__(self, **kwargs):
                    self.init_kwargs = kwargs
                    self.benchmark_mode = kwargs.get("benchmark_mode", True)
                    self.alert_manager = kwargs["alert_manager"]

                def reset_for_new_source(self, alert_manager=None, camera_id=None):
                    if alert_manager is not None:
                        self.alert_manager = alert_manager

                def process_source(self, source):
                    process_source_calls.append(str(source))
                    if "shoplifting" in str(source):
                        self.alert_manager.try_add_alert(
                            person_id=1,
                            confidence=0.92,
                            camera_id="EVAL",
                            description="test",
                        )
                    yield np.zeros((16, 16, 3), dtype=np.uint8)

            created_detectors = []

            def _make_detector(**kwargs):
                d = _FakeEvalDetector(**kwargs)
                created_detectors.append(d)
                return d

            env_updates = {
                "EVAL_MODE": "live_kinematic",
                "EVAL_OUTPUT_JSON": str(out_json),
            }
            orig_cwd = os.getcwd()
            stdout_buf = io.StringIO()
            try:
                # Copy benchmark metrics json into temp dir so offline benchmark prints
                metrics_dst = tmpdir / "models" / "kinematic_cv_metrics.json"
                metrics_dst.parent.mkdir(parents=True, exist_ok=True)
                metrics_src = Path(orig_cwd) / "models" / "kinematic_cv_metrics.json"
                if metrics_src.exists():
                    metrics_dst.write_text(metrics_src.read_text())

                os.chdir(tmpdir)
                with mock.patch.dict(os.environ, env_updates, clear=False):
                    with mock.patch.object(eval_dataset, "Detector", side_effect=_make_detector):
                        with redirect_stdout(stdout_buf):
                            eval_dataset.run_evaluation()
            finally:
                os.chdir(orig_cwd)

            self.assertEqual(len(created_detectors), 1)
            self.assertEqual(created_detectors[0].init_kwargs["scoring_mode"], "kinematic")
            self.assertEqual(created_detectors[0].init_kwargs["pose_weights"], "yolo11n-pose.pt")
            self.assertEqual(len(process_source_calls), 2)

            summary = json.loads(out_json.read_text())
            self.assertEqual(summary["eval_mode"], "live_kinematic")
            self.assertEqual(summary["f1"], 1.0)
            self.assertEqual(summary["precision"], 1.0)
            self.assertEqual(summary["recall"], 1.0)
            self.assertIn("mean_latency_seconds", summary)
            self.assertIn("Offline CV Benchmark", stdout_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
