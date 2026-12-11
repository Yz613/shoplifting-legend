import logging
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import joblib
import numpy as np
import torch

from backend import detector as detector_mod
from backend.detector import Detector
from backend.kinematic_classifier import (
    SEQ_DIM,
    KinematicSequenceNet,
    KinematicShopliftingClassifier,
    extract_frames_sequence,
    sequence_from_pose_observations,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
NN_CKPT = REPO_ROOT / "models" / "kinematic_sequence_nn.pt"


class _FakeTreeEstimator:
    """Deterministic sklearn-compatible binary classifier for pickle-safe tests."""

    def __init__(self, bias: float = 0.0):
        self.bias = float(bias)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        score = float(np.tanh(np.mean(arr) * 0.05 + self.bias) * 0.5 + 0.5)
        score = max(0.0, min(1.0, score))
        return np.array([[1.0 - score, score]], dtype=np.float32)


def _create_test_checkpoints(tmpdir: Path, n_folds: int = 5) -> tuple[Path, Path]:
    """Write real KinematicSequenceNet + tree bundle checkpoints into tmpdir."""
    torch.manual_seed(42)
    nn_folds = []
    tree_folds = []
    for f in range(n_folds):
        net = KinematicSequenceNet(in_dim=SEQ_DIM, hidden_dim=16, dropout=0.1)
        net.eval()
        nn_folds.append(
            {
                "state_dict": net.state_dict(),
                "mean": np.zeros((SEQ_DIM,), dtype=np.float32),
                "std": np.ones((SEQ_DIM,), dtype=np.float32),
            }
        )
        tree_folds.append(
            {
                "et": _FakeTreeEstimator(bias=0.05 * f),
                "gb": _FakeTreeEstimator(bias=-0.03 * f),
                "rf": _FakeTreeEstimator(bias=0.02 * f),
                "hgb": _FakeTreeEstimator(bias=0.01 * f),
            }
        )

    nn_path = tmpdir / "kinematic_sequence_nn.pt"
    tree_path = tmpdir / "kinematic_multiwindow_trees.joblib"
    torch.save(
        {
            "in_dim": SEQ_DIM,
            "hidden_dim": 16,
            "dropout": 0.1,
            "folds": nn_folds,
        },
        nn_path,
    )
    joblib.dump({"folds": tree_folds}, tree_path)
    return nn_path, tree_path


class _FakeAlert:
    def __init__(self, alert_id: str):
        self.id = alert_id


class _FakeAlertManager:
    def __init__(self):
        self._lock = threading.Lock()
        self.alerts = []
        self.total_count = 0

    def try_add_alert(self, person_id, confidence, camera_id, description, frame):
        with self._lock:
            self.total_count += 1
            alert = _FakeAlert(f"alert-{self.total_count}")
            self.alerts.append(
                {
                    "id": alert.id,
                    "person_id": person_id,
                    "confidence": confidence,
                    "camera_id": camera_id,
                    "description": description,
                }
            )
            return alert

    def notify_video_ready(self, alert_id, filename):
        pass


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
    def __init__(self, xyxy, ids=None, confs=None, clss=None):
        arr = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.xyxy = _FakeTensor(arr)
        n = len(arr)
        self.id = _FakeTensor(
            np.arange(1, n + 1, dtype=np.float32) if ids is None else np.asarray(ids, dtype=np.float32)
        )
        self.conf = _FakeTensor(
            np.full(n, 0.9, dtype=np.float32) if confs is None else np.asarray(confs, dtype=np.float32)
        )
        self.cls = _FakeTensor(
            np.zeros(n, dtype=np.float32) if clss is None else np.asarray(clss, dtype=np.float32)
        )

    def __len__(self):
        return len(self.xyxy)


class _FakeKeypoints:
    def __init__(self, xy, conf=None):
        arr = np.asarray(xy, dtype=np.float32).reshape(-1, 17, 2)
        self.xy = _FakeTensor(arr)
        if conf is None:
            self.conf = _FakeTensor(np.full((len(arr), 17), 0.9, dtype=np.float32))
        else:
            self.conf = _FakeTensor(np.asarray(conf, dtype=np.float32).reshape(-1, 17))

    def __len__(self):
        return len(self.xy)


def _make_pose_result(t: int):
    """Create a deterministic synthetic single-person pose result for frame t."""
    x1 = 100.0 + (t % 10) * 2.0
    y1 = 80.0
    x2 = x1 + 120.0
    y2 = 340.0
    kpts = np.zeros((1, 17, 2), dtype=np.float32)
    kpts[0, 0] = [x1 + 60.0, y1 + 30.0]
    kpts[0, 5] = [x1 + 40.0, y1 + 70.0]
    kpts[0, 6] = [x1 + 80.0, y1 + 70.0]
    kpts[0, 7] = [x1 + 30.0, y1 + 120.0]
    kpts[0, 8] = [x1 + 90.0, y1 + 120.0]
    kpts[0, 9] = [x1 + 25.0 + (t % 5) * 4.0, y1 + 165.0 - (t % 4) * 5.0]
    kpts[0, 10] = [x1 + 95.0 - (t % 6) * 3.0, y1 + 160.0]
    kpts[0, 11] = [x1 + 45.0, y1 + 180.0]
    kpts[0, 12] = [x1 + 75.0, y1 + 180.0]
    conf = np.full((1, 17), 0.85, dtype=np.float32)
    return SimpleNamespace(
        boxes=_FakeBoxes([[x1, y1, x2, y2]], ids=[1], confs=[0.92]),
        keypoints=_FakeKeypoints(kpts, conf),
    )


def _make_fake_yolo_factory():
    created = []

    def _factory(weights):
        m = MagicMock(name=f"YOLO({weights})")
        m.weights = weights
        m.to.return_value = m
        m.fuse.return_value = m
        call_counter = {"n": 0}

        def _track(frame, **kwargs):
            idx = call_counter["n"]
            call_counter["n"] += 1
            if "pose" in str(weights):
                return [_make_pose_result(idx)]
            return [SimpleNamespace(boxes=_FakeBoxes([], ids=[], confs=[], clss=[]))]

        m.track.side_effect = _track
        created.append(m)
        return m

    return _factory, created


class SinglePassPosePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.nn_ckpt, cls.tree_ckpt = _create_test_checkpoints(Path(cls._tmpdir.name), n_folds=5)

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def _patch_classifier_ckpts(self):
        orig_cls = KinematicShopliftingClassifier

        def _factory(*args, **kwargs):
            kwargs["nn_checkpoint_path"] = str(self.nn_ckpt)
            kwargs["tree_checkpoint_path"] = str(self.tree_ckpt)
            return orig_cls(*args, **kwargs)

        return patch("backend.kinematic_classifier.KinematicShopliftingClassifier", side_effect=_factory)

    def test_kinematic_mode_skips_bag_model_and_duplicate_pose_model(self):
        yolo_factory, created = _make_fake_yolo_factory()
        with (
            patch.object(detector_mod, "YOLO_AVAILABLE", True),
            patch.object(detector_mod, "YOLO", side_effect=yolo_factory),
            patch("backend.kinematic_classifier.YOLO", side_effect=AssertionError("duplicate YOLO pose model loaded")),
            self._patch_classifier_ckpts(),
        ):
            det = Detector(
                alert_manager=_FakeAlertManager(),
                scoring_mode="kinematic",
                use_demo_mode=False,
                kinematic_enable_tta=False,
                kinematic_max_folds=1,
            )

        self.assertEqual(det.scoring_mode, "kinematic")
        self.assertIsNone(det.model_bag)
        self.assertIsNotNone(det.model_pose)
        self.assertEqual(len(created), 1)
        self.assertIn("pose", created[0].weights)
        created[0].fuse.assert_called_once()
        self.assertIsNotNone(det._kinematic_classifier)
        self.assertIsNone(det._kinematic_classifier.pose_model)

    def test_heuristic_mode_loads_bag_model_and_tracks_objects(self):
        yolo_factory, created = _make_fake_yolo_factory()
        with (
            patch.object(detector_mod, "YOLO_AVAILABLE", True),
            patch.object(detector_mod, "YOLO", side_effect=yolo_factory),
        ):
            det = Detector(
                alert_manager=_FakeAlertManager(),
                scoring_mode="heuristic",
                use_demo_mode=False,
                benchmark_mode=True,
            )
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            det._process_frame(frame)

        self.assertIsNotNone(det.model_bag)
        self.assertIsNotNone(det.model_pose)
        self.assertEqual(len(created), 2)
        det.model_pose.track.assert_called_once()
        det.model_bag.track.assert_called_once()

    def test_kinematic_fallback_loads_bag_model_lazily(self):
        yolo_factory, created = _make_fake_yolo_factory()
        orig_exists = Path.exists

        def _fake_exists(p: Path):
            if p.name in {"kinematic_sequence_nn.pt", "kinematic_multiwindow_trees.joblib"}:
                return False
            return orig_exists(p)

        with (
            patch.object(detector_mod, "YOLO_AVAILABLE", True),
            patch.object(detector_mod, "YOLO", side_effect=yolo_factory),
            patch.object(Path, "exists", _fake_exists),
        ):
            det = Detector(
                alert_manager=_FakeAlertManager(),
                scoring_mode="kinematic",
                use_demo_mode=False,
                benchmark_mode=True,
            )

        self.assertEqual(det.scoring_mode, "heuristic")
        self.assertEqual(det.runtime_config["scoring_mode"], "heuristic")
        self.assertIsNone(det._kinematic_classifier)
        self.assertIsNotNone(det.model_bag)
        self.assertEqual(len(created), 2)

        # Verify object tracking runs after fallback to heuristic mode
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        det._process_frame(frame)
        det.model_pose.track.assert_called_once()
        det.model_bag.track.assert_called_once()

    def test_live_kinematic_pipeline_single_pose_pass_zero_background_re_inference(self):
        yolo_factory, created = _make_fake_yolo_factory()
        with (
            patch.object(detector_mod, "YOLO_AVAILABLE", True),
            patch.object(detector_mod, "YOLO", side_effect=yolo_factory),
            patch("backend.kinematic_classifier.YOLO", side_effect=AssertionError("must not load pose model")),
            self._patch_classifier_ckpts(),
        ):
            det = Detector(
                alert_manager=_FakeAlertManager(),
                scoring_mode="kinematic",
                use_demo_mode=False,
                benchmark_mode=True,
                kinematic_score_every_frames=30,
                kinematic_enable_tta=False,
                kinematic_max_folds=1,
            )

            for i in range(120):
                frame = np.full((480, 640, 3), (i * 3) % 255, dtype=np.uint8)
                det._process_frame(frame)

            deadline = time.time() + 10.0
            while time.time() < deadline:
                with det._kinematic_lock:
                    if not det._kinematic_scoring and det._kinematic_last_probability is not None:
                        break
                time.sleep(0.02)

        self.assertEqual(det.model_pose.track.call_count, 120)
        self.assertIsNone(det.model_bag)
        self.assertIsNone(det._kinematic_classifier.pose_model)
        self.assertEqual(len(det._kinematic_frames), 32)
        for obs in det._kinematic_frames:
            self.assertIsInstance(obs, dict)
            self.assertIn("boxes", obs)
            self.assertIn("keypoints_xy", obs)
            self.assertIn("keypoints_conf", obs)
            self.assertIn("gray", obs)
            self.assertEqual(obs["gray"].ndim, 2)
        self.assertIsNotNone(det._kinematic_last_probability)
        self.assertGreaterEqual(det._kinematic_last_probability, 0.0)
        self.assertLessEqual(det._kinematic_last_probability, 1.0)

    def test_predict_pose_observations_matches_predict_frames(self):
        n = 32
        frames = [np.full((480, 640, 3), (t * 7) % 255, dtype=np.uint8) for t in range(n)]
        pose_results = [_make_pose_result(t) for t in range(n)]

        observations = []
        for frame, res in zip(frames, pose_results):
            observations.append(
                {
                    "boxes": res.boxes.xyxy.numpy().copy(),
                    "keypoints_xy": res.keypoints.xy.numpy().copy(),
                    "keypoints_conf": res.keypoints.conf.numpy().copy(),
                    "gray": cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                }
            )

        cursor = {"idx": 0}
        mock_pose = MagicMock()

        def _predict(batch, **kwargs):
            start = cursor["idx"]
            end = start + len(batch)
            cursor["idx"] = end
            return pose_results[start:end]

        mock_pose.predict.side_effect = _predict

        seq_frames = extract_frames_sequence(frames, pose_model=mock_pose, n_frames=n)
        seq_obs = sequence_from_pose_observations(observations, n_frames=n)
        self.assertEqual(seq_obs.shape, (32, 72))
        np.testing.assert_allclose(seq_obs, seq_frames, atol=1e-6, rtol=1e-6)

        clf = KinematicShopliftingClassifier(
            nn_checkpoint_path=str(self.nn_ckpt),
            tree_checkpoint_path=str(self.tree_ckpt),
            load_pose_model=False,
            enable_tta=True,
            max_folds=2,
        )
        self.assertIsNone(clf.pose_model)
        with self.assertRaises(RuntimeError):
            clf.predict_frames(frames)

        # Attach mock pose model to verify predict_pose_observations == predict_frames
        cursor["idx"] = 0
        clf.pose_model = mock_pose
        res_frames = clf.predict_frames(frames, threshold=0.50)
        res_obs = clf.predict_pose_observations(observations, threshold=0.50)

        self.assertAlmostEqual(res_obs["probability"], res_frames["probability"], places=6)
        self.assertAlmostEqual(res_obs["nn_probability"], res_frames["nn_probability"], places=6)
        self.assertAlmostEqual(res_obs["tree_probability"], res_frames["tree_probability"], places=6)
        self.assertEqual(res_obs["is_shoplifting"], res_frames["is_shoplifting"])

    def test_real_nn_checkpoint_compatibility(self):
        if not NN_CKPT.exists():
            self.skipTest("models/kinematic_sequence_nn.pt not present")
        clf = KinematicShopliftingClassifier(
            nn_checkpoint_path=str(NN_CKPT),
            tree_checkpoint_path=str(self.tree_ckpt),
            load_pose_model=False,
            enable_tta=False,
            max_folds=1,
        )
        self.assertGreater(len(clf.nn_folds), 0)
        seq = np.zeros((32, 72), dtype=np.float32)
        scores = clf.predict_proba_from_sequence(seq)
        self.assertGreaterEqual(scores["nn_probability"], 0.0)
        self.assertLessEqual(scores["nn_probability"], 1.0)

    def test_cpu_budget_controls_tta_and_max_folds(self):
        seq = np.zeros((32, 72), dtype=np.float32)

        def _count_calls(enable_tta: bool, max_folds):
            clf = KinematicShopliftingClassifier(
                nn_checkpoint_path=str(self.nn_ckpt),
                tree_checkpoint_path=str(self.tree_ckpt),
                load_pose_model=False,
                enable_tta=enable_tta,
                max_folds=max_folds,
            )
            counts = {"nn_calls": 0, "nn_batch_sizes": [], "tree_calls": 0}
            for item in clf.nn_folds:
                orig_model = item["model"]

                def _make_nn_wrapper(m):
                    def _wrapped(xb):
                        counts["nn_calls"] += 1
                        counts["nn_batch_sizes"].append(int(xb.shape[0]))
                        return m(xb)

                    return _wrapped

                item["model"] = _make_nn_wrapper(orig_model)

            for fold_models in clf.tree_folds:
                for est in fold_models.values():
                    orig_predict = est.predict_proba

                    def _make_tree_wrapper(fn):
                        def _wrapped(x):
                            counts["tree_calls"] += 1
                            return fn(x)

                        return _wrapped

                    est.predict_proba = _make_tree_wrapper(orig_predict)

            clf.predict_proba_from_sequence(seq)
            return counts

        full = _count_calls(enable_tta=True, max_folds=None)
        no_tta = _count_calls(enable_tta=False, max_folds=None)
        one_fold = _count_calls(enable_tta=False, max_folds=1)

        self.assertEqual(full["nn_calls"], 5)
        self.assertEqual(full["nn_batch_sizes"], [2, 2, 2, 2, 2])
        self.assertEqual(full["tree_calls"], 40)

        self.assertEqual(no_tta["nn_calls"], 5)
        self.assertEqual(no_tta["nn_batch_sizes"], [1, 1, 1, 1, 1])
        self.assertEqual(no_tta["tree_calls"], 20)

        self.assertEqual(one_fold["nn_calls"], 1)
        self.assertEqual(one_fold["nn_batch_sizes"], [1])
        self.assertEqual(one_fold["tree_calls"], 4)

    def test_concurrent_frame_buffer_and_pending_clips_thread_safety(self):
        det = Detector(
            alert_manager=_FakeAlertManager(),
            use_demo_mode=True,
            benchmark_mode=False,
        )
        mock_clf = MagicMock()
        mock_clf.predict_pose_observations.return_value = {
            "probability": 0.95,
            "nn_probability": 0.95,
            "tree_probability": 0.95,
            "is_shoplifting": True,
            "threshold": 0.50,
        }
        det._kinematic_classifier = mock_clf

        saved_clips = []
        saved_lock = threading.Lock()
        lock_held_during_save = []
        errors = []

        def _fake_save_clip(clip):
            acquired = det._lock.acquire(blocking=False)
            if acquired:
                det._lock.release()
            else:
                lock_held_during_save.append(True)
            with saved_lock:
                saved_clips.append(clip)

        det._save_clip = _fake_save_clip

        stop_event = threading.Event()
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        obs = [
            {
                "boxes": np.zeros((0, 4), dtype=np.float32),
                "keypoints_xy": np.zeros((0, 17, 2), dtype=np.float32),
                "keypoints_conf": np.zeros((0, 17), dtype=np.float32),
                "gray": np.zeros((120, 160), dtype=np.uint8),
            }
        ]

        def _producer():
            try:
                for _ in range(80):
                    det._process_frame(frame)
                    time.sleep(0.0005)
            except Exception as e:
                errors.append(e)
            finally:
                stop_event.set()

        def _scorer():
            try:
                for _ in range(40):
                    if stop_event.is_set():
                        break
                    det._score_kinematic_once(obs, frame.copy(), 1)
                    time.sleep(0.001)
            except Exception as e:
                errors.append(e)

        def _flusher():
            try:
                while not stop_event.is_set():
                    det.flush_pending_clips()
                    time.sleep(0.003)
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=_producer),
            threading.Thread(target=_scorer),
            threading.Thread(target=_flusher),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

        det.flush_pending_clips()
        time.sleep(0.1)

        self.assertEqual(errors, [])
        self.assertEqual(lock_held_during_save, [])
        self.assertGreater(len(saved_clips), 0)
        for clip in saved_clips:
            self.assertIsInstance(clip["frames_collected"], list)

    def test_slow_scoring_coalesces_overlapping_triggers_and_logs_warning(self):
        det = Detector(
            alert_manager=_FakeAlertManager(),
            use_demo_mode=True,
            benchmark_mode=True,
            scoring_mode="kinematic",
            kinematic_score_every_frames=1,
        )

        first_started = threading.Event()
        release_first = threading.Event()
        scored_tags = []
        all_done = threading.Event()

        class _SlowClassifier:
            def predict_pose_observations(self, observations, threshold=0.50):
                tag = observations[-1]["tag"]
                scored_tags.append(tag)
                if len(scored_tags) == 1:
                    first_started.set()
                    release_first.wait(timeout=5.0)
                else:
                    all_done.set()
                return {
                    "probability": 0.10,
                    "nn_probability": 0.10,
                    "tree_probability": 0.10,
                    "is_shoplifting": False,
                    "threshold": threshold,
                }

        det._kinematic_classifier = _SlowClassifier()

        for i in range(32):
            det._kinematic_frames.append({"tag": f"init-{i}"})

        snap = np.zeros((64, 64, 3), dtype=np.uint8)

        det.frame_count = 1
        det._maybe_trigger_kinematic_score(snap)
        self.assertTrue(first_started.wait(timeout=2.0))

        with self.assertLogs(detector_mod.logger, level=logging.WARNING) as cm:
            for k in (2, 3, 4):
                det.frame_count = k
                det._kinematic_frames.append({"tag": f"win-{k}"})
                det._maybe_trigger_kinematic_score(snap)

        self.assertEqual(det._kinematic_coalesced_count, 3)
        self.assertTrue(any("kinematic_window_coalesced" in msg for msg in cm.output))

        release_first.set()
        self.assertTrue(all_done.wait(timeout=5.0))

        deadline = time.time() + 2.0
        while time.time() < deadline:
            with det._kinematic_lock:
                if not det._kinematic_scoring:
                    break
            time.sleep(0.01)

        self.assertEqual(scored_tags, ["init-31", "win-4"])
        self.assertFalse(det._kinematic_scoring)
        self.assertIsNone(det._kinematic_pending_window)

    def test_render_yaml_declares_demo_mode_and_live_inference_guidance(self):
        render_text = (REPO_ROOT / "render.yaml").read_text(encoding="utf-8")
        self.assertIn("key: DEMO_MODE", render_text)
        self.assertIn('value: "true"', render_text)
        self.assertIn("docker-compose.yml", render_text)

        compose_text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("DETECTOR_SCORING_MODE", compose_text)
        self.assertIn("KINEMATIC_ENABLE_TTA", compose_text)
        self.assertIn("KINEMATIC_MAX_FOLDS", compose_text)


if __name__ == "__main__":
    unittest.main()
