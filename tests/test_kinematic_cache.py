import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
import torch

from backend.alert_manager import AlertManager
from backend.detector import Detector
from backend.kinematic_classifier import (
    KinematicObservation,
    KinematicSequenceNet,
    KinematicShopliftingClassifier,
    SEQ_DIM,
    _sequence_from_frames,
    _sequence_from_observations,
    observation_from_pose_result,
    sequence_to_multiwindow_features,
)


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
        self.id = _FakeTensor(ids) if ids is not None else None
        self.conf = _FakeTensor(conf) if conf is not None else _FakeTensor(np.full((len(xyxy),), 0.9, dtype=np.float32))
        self.cls = _FakeTensor(cls) if cls is not None else _FakeTensor(np.zeros((len(xyxy),), dtype=np.float32))

    def __len__(self):
        return len(self.xyxy)


class _FakeKeypoints:
    def __init__(self, xy: np.ndarray, conf=None):
        self.xy = _FakeTensor(xy)
        self.conf = _FakeTensor(conf) if conf is not None else None

    def __len__(self):
        return len(self.xy)


class _FakeResult:
    def __init__(self, xyxy=None, kpts_xy=None, kpts_cf=None, ids=None):
        self.boxes = _FakeBoxes(xyxy, ids=ids) if xyxy is not None else None
        self.keypoints = _FakeKeypoints(kpts_xy, kpts_cf) if kpts_xy is not None else None


def _make_synthetic_frames_and_results(n_frames: int = 32, height: int = 240, width: int = 320):
    rng = np.random.default_rng(42)
    frames = []
    results = []
    for t in range(n_frames):
        frame = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
        frames.append(frame)

        # Two people: person 0 moves wrists actively, person 1 stays mostly still
        x_shift = t * 1.5
        boxes = np.array(
            [
                [60.0 + x_shift, 40.0, 140.0 + x_shift, 210.0],
                [200.0, 50.0, 270.0, 200.0],
            ],
            dtype=np.float32,
        )
        kxy = np.zeros((2, 17, 2), dtype=np.float32)
        kcf = np.full((2, 17), 0.85, dtype=np.float32)
        for p in range(2):
            bx1, by1, bx2, by2 = boxes[p]
            cx = 0.5 * (bx1 + bx2)
            kxy[p, 0] = [cx, by1 + 20.0]  # nose
            kxy[p, 5] = [cx - 20.0, by1 + 50.0]  # l_shoulder
            kxy[p, 6] = [cx + 20.0, by1 + 50.0]  # r_shoulder
            kxy[p, 7] = [cx - 28.0, by1 + 85.0]  # l_elbow
            kxy[p, 8] = [cx + 28.0, by1 + 85.0]  # r_elbow
            w_dx = 15.0 * np.sin(t * 0.4) if p == 0 else 1.0
            kxy[p, 9] = [cx - 22.0 + w_dx, by1 + 115.0]  # l_wrist
            kxy[p, 10] = [cx + 22.0 - w_dx, by1 + 115.0]  # r_wrist
            kxy[p, 11] = [cx - 15.0, by1 + 110.0]  # l_hip
            kxy[p, 12] = [cx + 15.0, by1 + 110.0]  # r_hip
        results.append(_FakeResult(boxes, kxy, kcf, ids=np.array([1, 2], dtype=np.float32)))
    return frames, results


class _FakePoseModel:
    def __init__(self, results_by_idx: list):
        self._results = results_by_idx
        self._cursor = 0
        self.predict_calls = 0

    def predict(self, batch, imgsz=384, conf=0.20, verbose=False):
        self.predict_calls += 1
        out = self._results[self._cursor : self._cursor + len(batch)]
        self._cursor += len(batch)
        return out


class KinematicSequenceParityTests(unittest.TestCase):
    def test_sequence_from_observations_matches_sequence_from_frames_bit_for_bit(self):
        for n_input in (32, 18, 45):
            with self.subTest(n_input=n_input):
                frames, all_results = _make_synthetic_frames_and_results(n_input)
                if n_input > 32:
                    idxs = np.linspace(0, n_input - 1, 32).round().astype(int)
                    sampled_results = [all_results[int(i)] for i in idxs]
                else:
                    sampled_results = all_results

                fake_pose = _FakePoseModel(sampled_results)
                seq_frames = _sequence_from_frames(frames, fake_pose, n_frames=32, imgsz=384)

                observations = [
                    observation_from_pose_result(res, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                    for res, frame in zip(all_results, frames)
                ]
                seq_obs = _sequence_from_observations(observations, n_frames=32)

                self.assertEqual(seq_frames.shape, (32, SEQ_DIM))
                self.assertEqual(seq_obs.shape, (32, SEQ_DIM))
                np.testing.assert_array_equal(seq_obs, seq_frames)

    def test_empty_and_missing_pose_fields_handled_identically(self):
        self.assertTrue(np.array_equal(_sequence_from_observations([], n_frames=32), np.zeros((32, SEQ_DIM), dtype=np.float32)))

        gray = np.zeros((120, 160), dtype=np.uint8)
        obs_none = observation_from_pose_result(None, gray)
        self.assertEqual(obs_none.n_people, 0)
        self.assertEqual(obs_none.boxes_xyxy.shape, (0, 4))
        self.assertEqual(obs_none.kpts_xy.shape, (0, 17, 2))
        self.assertEqual(obs_none.kpts_cf.shape, (0, 17))

        # Result with keypoints.conf = None falls back to ones
        boxes = np.array([[10.0, 10.0, 80.0, 110.0]], dtype=np.float32)
        kxy = np.ones((1, 17, 2), dtype=np.float32) * 40.0
        obs_no_conf = observation_from_pose_result(_FakeResult(boxes, kxy, None), gray)
        self.assertEqual(obs_no_conf.n_people, 1)
        np.testing.assert_array_equal(obs_no_conf.kpts_cf, np.ones((1, 17), dtype=np.float32))

        # KinematicObservation is immutable
        with self.assertRaises(Exception):
            obs_no_conf.n_people = 5  # type: ignore[misc]

    def test_classifier_load_pose_model_false_and_predict_observations_parity(self):
        frames, results = _make_synthetic_frames_and_results(32)
        fake_pose = _FakePoseModel(results)

        with tempfile.TemporaryDirectory() as tmpdir:
            nn_path = Path(tmpdir) / "nn.pt"
            tree_path = Path(tmpdir) / "trees.joblib"

            torch.manual_seed(0)
            net = KinematicSequenceNet(in_dim=SEQ_DIM, hidden_dim=16, dropout=0.1)
            torch.save(
                {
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
                },
                nn_path,
            )

            feat_dim = len(sequence_to_multiwindow_features(np.zeros((32, SEQ_DIM), dtype=np.float32)))
            tree_clf = DummyClassifier(strategy="prior")
            tree_clf.fit(np.zeros((4, feat_dim), dtype=np.float32), np.array([0, 1, 0, 1]))
            joblib.dump({"folds": [{"dummy": tree_clf}]}, tree_path)

            with mock.patch("backend.kinematic_classifier.YOLO", return_value=fake_pose) as yolo_cls:
                clf_with_pose = KinematicShopliftingClassifier(
                    nn_checkpoint_path=str(nn_path),
                    tree_checkpoint_path=str(tree_path),
                    pose_weights="yolo11n-pose.pt",
                    load_pose_model=True,
                )
                self.assertEqual(yolo_cls.call_count, 1)

                clf_no_pose = KinematicShopliftingClassifier(
                    nn_checkpoint_path=str(nn_path),
                    tree_checkpoint_path=str(tree_path),
                    pose_weights="yolo11n-pose.pt",
                    load_pose_model=False,
                )
                # Must not load a second YOLO pose model
                self.assertEqual(yolo_cls.call_count, 1)
                self.assertIsNone(clf_no_pose.pose_model)

            scores_frames = clf_with_pose.predict_frames(frames, threshold=0.50)
            observations = [
                observation_from_pose_result(res, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                for res, frame in zip(results, frames)
            ]
            scores_obs = clf_no_pose.predict_observations(observations, threshold=0.50)

            self.assertEqual(scores_obs["probability"], scores_frames["probability"])
            self.assertEqual(scores_obs["nn_probability"], scores_frames["nn_probability"])
            self.assertEqual(scores_obs["tree_probability"], scores_frames["tree_probability"])
            self.assertEqual(scores_obs["is_shoplifting"], scores_frames["is_shoplifting"])
            self.assertEqual(scores_obs["threshold"], scores_frames["threshold"])

            with self.assertRaises(RuntimeError):
                clf_no_pose.predict_frames(frames)
            with self.assertRaises(RuntimeError):
                clf_no_pose.predict_video("nonexistent.mp4")


class _StubYOLO:
    created_weights: list[str] = []
    pose_track_calls: int = 0
    pose_predict_calls: int = 0

    def __init__(self, weights: str):
        self.weights = str(weights)
        self.is_pose = "pose" in self.weights
        _StubYOLO.created_weights.append(self.weights)
        self._frame_idx = 0

    def to(self, device):
        return self

    def fuse(self):
        return self

    def track(self, frame, **kwargs):
        if self.is_pose:
            _StubYOLO.pose_track_calls += 1
            self._frame_idx += 1
            boxes = np.array([[50.0, 40.0, 130.0, 200.0]], dtype=np.float32)
            kxy = np.full((1, 17, 2), 90.0, dtype=np.float32)
            kcf = np.full((1, 17), 0.9, dtype=np.float32)
            return [_FakeResult(boxes, kxy, kcf, ids=np.array([7], dtype=np.float32))]
        return [_FakeResult(None, None, None)]

    def predict(self, *args, **kwargs):
        if self.is_pose:
            _StubYOLO.pose_predict_calls += 1
        raise AssertionError("pose_model.predict must never be invoked during live kinematic scoring")


class DetectorKinematicCacheRegressionTests(unittest.TestCase):
    def setUp(self):
        _StubYOLO.created_weights = []
        _StubYOLO.pose_track_calls = 0
        _StubYOLO.pose_predict_calls = 0

    def test_detector_loads_single_pose_model_and_reuses_observations_over_120_frames(self):
        # Create a 120-frame temporary video
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = Path(tmpdir) / "clip120.mp4"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                25.0,
                (160, 120),
            )
            for i in range(120):
                frame = np.full((120, 160, 3), i % 255, dtype=np.uint8)
                writer.write(frame)
            writer.release()

            orig_cvt = cv2.cvtColor
            gray_calls = 0

            def counting_cvt(src, code, *args, **kwargs):
                nonlocal gray_calls
                if code == cv2.COLOR_BGR2GRAY:
                    gray_calls += 1
                return orig_cvt(src, code, *args, **kwargs)

            predict_obs_calls = []

            class _StubClassifier:
                def __init__(self, **kwargs):
                    self.init_kwargs = kwargs
                    self.pose_model = None if not kwargs.get("load_pose_model", True) else _StubYOLO(kwargs["pose_weights"])

                def predict_observations(self, observations, threshold=0.50):
                    predict_obs_calls.append(len(observations))
                    return {
                        "probability": 0.25,
                        "nn_probability": 0.20,
                        "tree_probability": 0.30,
                        "is_shoplifting": False,
                        "threshold": float(threshold),
                    }

                def predict_frames(self, *args, **kwargs):
                    raise AssertionError("predict_frames must not be called in live kinematic mode")

            with (
                mock.patch("backend.detector.YOLO", _StubYOLO),
                mock.patch("backend.detector.YOLO_AVAILABLE", True),
                mock.patch("backend.kinematic_classifier.KinematicShopliftingClassifier", _StubClassifier),
                mock.patch("backend.detector.cv2.cvtColor", side_effect=counting_cvt),
            ):
                am = AlertManager(side_effects_enabled=False)
                det = Detector(
                    alert_manager=am,
                    camera_id="TEST-CAM",
                    model_size="yolo11n",
                    use_demo_mode=False,
                    benchmark_mode=True,
                    scoring_mode="kinematic",
                    kinematic_score_every_frames=30,
                )

                # Exactly one YOLO pose model load (detector_weights + pose_weights = 2 total, 1 pose)
                pose_loads = [w for w in _StubYOLO.created_weights if "pose" in w]
                self.assertEqual(pose_loads, ["yolo11n-pose.pt"])
                self.assertIsNotNone(det._kinematic_classifier)
                self.assertFalse(det._kinematic_classifier.init_kwargs["load_pose_model"])
                self.assertIsNone(det._kinematic_classifier.pose_model)

                # Process all 120 frames
                frames_yielded = 0
                for _ in det.process_source(str(video_path)):
                    frames_yielded += 1

                # Wait briefly for any background thread started on frame 120
                import time

                deadline = time.time() + 2.0
                while det._kinematic_scoring and time.time() < deadline:
                    time.sleep(0.01)

                self.assertEqual(frames_yielded, 120)
                self.assertEqual(_StubYOLO.pose_track_calls, 120)
                self.assertEqual(_StubYOLO.pose_predict_calls, 0)
                self.assertEqual(gray_calls, 40)
                self.assertEqual(len(det._kinematic_observations), 32)
                self.assertTrue(all(isinstance(o, KinematicObservation) for o in det._kinematic_observations))
                self.assertGreaterEqual(len(predict_obs_calls), 1)
                self.assertTrue(all(n == 32 for n in predict_obs_calls))

                # Explicit final score on cached window adds zero pose inferences and zero gray conversions
                before_calls = len(predict_obs_calls)
                det._final_kinematic_score()
                self.assertEqual(len(predict_obs_calls), before_calls + 1)
                self.assertEqual(_StubYOLO.pose_track_calls, 120)
                self.assertEqual(_StubYOLO.pose_predict_calls, 0)
                self.assertEqual(gray_calls, 40)

                # Reset clears rolling observation cache for source isolation
                det.reset_for_new_source()
                self.assertEqual(len(det._kinematic_observations), 0)
                self.assertIsNone(det._kinematic_last_probability)
                self.assertIsNone(det._kinematic_last_scores)


if __name__ == "__main__":
    unittest.main()
