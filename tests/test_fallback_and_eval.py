import asyncio
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from backend.alert_manager import AlertManager
from backend import detector as detector_mod
from backend.detector import Detector
import eval_dataset


class _FakeYOLO:
    def __init__(self, weights):
        self.weights = weights

    def to(self, device):
        return self

    def fuse(self):
        return self


class DetectorFallbackAndBenchmarkTests(unittest.TestCase):
    def _build_live_detector(self, env_overrides=None, **kwargs):
        env = env_overrides or {}
        with mock.patch.dict(os.environ, env, clear=False), \
             mock.patch.object(detector_mod, "YOLO_AVAILABLE", True), \
             mock.patch.object(detector_mod, "YOLO", _FakeYOLO, create=True):
            return Detector(
                alert_manager=AlertManager(side_effects_enabled=False),
                camera_id="TEST-CAM",
                use_demo_mode=False,
                **kwargs,
            )

    def test_missing_weights_syncs_runtime_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_nn = str(Path(tmpdir) / "missing_nn.pt")
            missing_tree = str(Path(tmpdir) / "missing_tree.joblib")
            det = self._build_live_detector(
                env_overrides={
                    "KINEMATIC_NN_CKPT": missing_nn,
                    "KINEMATIC_TREE_CKPT": missing_tree,
                },
                scoring_mode="kinematic",
            )

            self.assertEqual(det.requested_scoring_mode, "kinematic")
            self.assertEqual(det.scoring_mode, "heuristic")
            self.assertTrue(det.fallback_active)
            self.assertTrue(det.fallback_reason)
            self.assertIn("missing_nn.pt", det.fallback_reason)

            cfg = det.runtime_config
            self.assertEqual(cfg["requested_scoring_mode"], "kinematic")
            self.assertEqual(cfg["scoring_mode"], "heuristic")
            self.assertTrue(cfg["fallback_active"])
            self.assertEqual(cfg["fallback_reason"], det.fallback_reason)

    def test_load_exception_syncs_runtime_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            nn_path = Path(tmpdir) / "nn.pt"
            tree_path = Path(tmpdir) / "tree.joblib"
            nn_path.write_bytes(b"fake")
            tree_path.write_bytes(b"fake")

            fake_module = types.ModuleType("backend.kinematic_classifier")

            class _BrokenClassifier:
                def __init__(self, **kwargs):
                    raise RuntimeError("corrupt checkpoint")

            fake_module.KinematicShopliftingClassifier = _BrokenClassifier

            with mock.patch.dict(sys.modules, {"backend.kinematic_classifier": fake_module}):
                det = self._build_live_detector(
                    env_overrides={
                        "KINEMATIC_NN_CKPT": str(nn_path),
                        "KINEMATIC_TREE_CKPT": str(tree_path),
                    },
                    scoring_mode="kinematic",
                )

            self.assertEqual(det.requested_scoring_mode, "kinematic")
            self.assertEqual(det.scoring_mode, "heuristic")
            self.assertTrue(det.fallback_active)
            self.assertIn("corrupt checkpoint", det.fallback_reason)
            self.assertEqual(det.runtime_config["scoring_mode"], "heuristic")
            self.assertEqual(det.runtime_config["requested_scoring_mode"], "kinematic")
            self.assertTrue(det.runtime_config["fallback_active"])
            self.assertEqual(det.runtime_config["fallback_reason"], det.fallback_reason)

    def test_successful_load_keeps_kinematic_and_clears_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            nn_path = Path(tmpdir) / "nn.pt"
            tree_path = Path(tmpdir) / "tree.joblib"
            nn_path.write_bytes(b"fake")
            tree_path.write_bytes(b"fake")

            fake_module = types.ModuleType("backend.kinematic_classifier")

            class _OkClassifier:
                def __init__(self, **kwargs):
                    self.kwargs = kwargs

            fake_module.KinematicShopliftingClassifier = _OkClassifier

            with mock.patch.dict(sys.modules, {"backend.kinematic_classifier": fake_module}):
                det = self._build_live_detector(
                    env_overrides={
                        "KINEMATIC_NN_CKPT": str(nn_path),
                        "KINEMATIC_TREE_CKPT": str(tree_path),
                    },
                    scoring_mode="kinematic",
                )

            self.assertEqual(det.requested_scoring_mode, "kinematic")
            self.assertEqual(det.scoring_mode, "kinematic")
            self.assertFalse(det.fallback_active)
            self.assertIsNone(det.fallback_reason)
            self.assertEqual(det.runtime_config["scoring_mode"], "kinematic")
            self.assertFalse(det.runtime_config["fallback_active"])
            self.assertIsNone(det.runtime_config["fallback_reason"])

    def test_hud_fallback_status_and_rendering(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            det = self._build_live_detector(
                env_overrides={
                    "KINEMATIC_NN_CKPT": str(Path(tmpdir) / "missing_nn.pt"),
                    "KINEMATIC_TREE_CKPT": str(Path(tmpdir) / "missing_tree.joblib"),
                },
                scoring_mode="kinematic",
            )

        status_text, color, is_degraded = det._hud_scoring_status()
        self.assertTrue(is_degraded)
        self.assertIn("DEGRADED FALLBACK", status_text)
        self.assertIn("heuristic", status_text)
        self.assertIn("kinematic", status_text)
        self.assertNotEqual(color, (0, 218, 115))

        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        det._draw_hud(frame)
        # Degraded banner occupies rows 36..66 and must draw visible non-zero pixels
        banner_region = frame[36:67, :, :]
        self.assertGreater(int(banner_region.sum()), 0)
        # Banner background has strong red channel (BGR index 2)
        self.assertGreater(float(banner_region[:, :, 2].mean()), float(banner_region[:, :, 0].mean()))

        # Compare with non-degraded kinematic status
        det.fallback_active = False
        det.fallback_reason = None
        det.scoring_mode = "kinematic"
        det._kinematic_last_probability = 0.42
        ok_text, ok_color, ok_degraded = det._hud_scoring_status()
        self.assertFalse(ok_degraded)
        self.assertEqual(ok_text, "Scoring: kinematic  Last p: 0.42")
        self.assertEqual(ok_color, (0, 218, 115))

    def test_benchmark_mode_window_scoring_is_synchronous(self):
        det = Detector(
            alert_manager=AlertManager(side_effects_enabled=False),
            camera_id="EVAL",
            use_demo_mode=True,
            benchmark_mode=True,
            scoring_mode="kinematic",
            kinematic_threshold=0.50,
            kinematic_score_every_frames=30,
        )
        caller_tid = threading.get_ident()
        seen_tids = []

        class _FakeClassifier:
            def predict_frames(self, frames, threshold=0.50):
                seen_tids.append(threading.get_ident())
                time.sleep(0.02)
                return {
                    "probability": 0.88,
                    "nn_probability": 0.85,
                    "tree_probability": 0.91,
                    "is_shoplifting": True,
                }

        det._kinematic_classifier = _FakeClassifier()
        dummy_frame = np.zeros((64, 64, 3), dtype=np.uint8)
        for _ in range(32):
            det._kinematic_frames.append(dummy_frame)
        det.frame_count = 30

        det._maybe_trigger_kinematic_score(dummy_frame)

        self.assertEqual(seen_tids, [caller_tid])
        self.assertFalse(det._kinematic_scoring)
        self.assertEqual(det.alert_manager.total_count, 1)
        self.assertAlmostEqual(det._kinematic_last_probability, 0.88, places=4)

    def test_final_kinematic_score_joins_active_thread_in_benchmark_mode(self):
        det = Detector(
            alert_manager=AlertManager(side_effects_enabled=False),
            camera_id="EVAL",
            use_demo_mode=True,
            benchmark_mode=True,
            scoring_mode="kinematic",
            kinematic_threshold=0.50,
        )
        events = []

        class _FakeClassifier:
            def predict_frames(self, frames, threshold=0.50):
                events.append("final_scored")
                return {
                    "probability": 0.77,
                    "nn_probability": 0.75,
                    "tree_probability": 0.79,
                    "is_shoplifting": True,
                }

        det._kinematic_classifier = _FakeClassifier()
        dummy_frame = np.zeros((64, 64, 3), dtype=np.uint8)
        det._annotated_frame = dummy_frame
        for _ in range(32):
            det._kinematic_frames.append(dummy_frame)

        def _bg_worker():
            time.sleep(0.05)
            events.append("bg_finished")
            with det._kinematic_lock:
                det._kinematic_scoring = False
                det._kinematic_thread = None

        t = threading.Thread(target=_bg_worker, daemon=True)
        with det._kinematic_lock:
            det._kinematic_scoring = True
            det._kinematic_thread = t
        t.start()

        det._final_kinematic_score()

        self.assertEqual(events, ["bg_finished", "final_scored"])
        self.assertEqual(det.alert_manager.total_count, 1)


class ApiDetectorConfigTests(unittest.TestCase):
    def test_api_detector_config_surfaces_fallback_state(self):
        backend_dir = str(Path(__file__).resolve().parent.parent / "backend")
        added_path = False
        if backend_dir not in sys.path:
            sys.path.insert(0, backend_dir)
            added_path = True
        try:
            import importlib
            app_mod = importlib.import_module("app")

            fake_detector = types.SimpleNamespace(
                scoring_mode="heuristic",
                requested_scoring_mode="kinematic",
                fallback_active=True,
                fallback_reason="Kinematic weights missing: kinematic_sequence_nn.pt",
                runtime_config={
                    "requested_model": "yolo11s",
                    "requested_scoring_mode": "kinematic",
                    "scoring_mode": "heuristic",
                    "fallback_active": True,
                    "fallback_reason": "Kinematic weights missing: kinematic_sequence_nn.pt",
                },
            )
            with mock.patch.object(app_mod, "detector", fake_detector):
                resp = asyncio.run(app_mod.get_detector_config(user={"email": "ops@test"}))
                body = json.loads(resp.body.decode("utf-8"))
                self.assertEqual(body["scoring_mode"], "heuristic")
                self.assertEqual(body["requested_scoring_mode"], "kinematic")
                self.assertTrue(body["fallback_active"])
                self.assertIn("Kinematic weights missing", body["fallback_reason"])

            with mock.patch.object(app_mod, "detector", None):
                resp_idle = asyncio.run(app_mod.get_detector_config(user={"email": "ops@test"}))
                body_idle = json.loads(resp_idle.body.decode("utf-8"))
                self.assertIn("requested_scoring_mode", body_idle)
                self.assertIn("scoring_mode", body_idle)
                self.assertFalse(body_idle["fallback_active"])
                self.assertIsNone(body_idle["fallback_reason"])
        finally:
            if added_path and backend_dir in sys.path:
                sys.path.remove(backend_dir)


class EvalDatasetModeTests(unittest.TestCase):
    def test_default_kinematic_live_fails_when_detector_falls_back(self):
        captured = {}

        class _FallbackDetector:
            def __init__(self, **kwargs):
                captured.update(kwargs)
                self.benchmark_mode = kwargs.get("benchmark_mode", True)
                self.requested_scoring_mode = kwargs.get("scoring_mode", "kinematic")
                self.scoring_mode = "heuristic"
                self.fallback_active = True
                self.fallback_reason = "Kinematic weights missing: kinematic_sequence_nn.pt"
                self.runtime_config = {
                    "requested_scoring_mode": self.requested_scoring_mode,
                    "scoring_mode": self.scoring_mode,
                    "fallback_active": self.fallback_active,
                    "fallback_reason": self.fallback_reason,
                }

        clean_env = {k: v for k, v in os.environ.items() if k != "EVAL_MODE"}
        with mock.patch.dict(os.environ, clean_env, clear=True), \
             mock.patch.object(eval_dataset.glob, "glob", return_value=[]), \
             mock.patch.object(eval_dataset, "Detector", _FallbackDetector):
            with self.assertRaises(RuntimeError) as ctx:
                eval_dataset.run_evaluation()

        self.assertEqual(captured["scoring_mode"], "kinematic")
        self.assertTrue(captured["benchmark_mode"])
        self.assertIn("EVAL_MODE=kinematic_live", str(ctx.exception))

    def test_default_kinematic_live_runs_detector_and_writes_summary_json(self):
        class _HealthyKinematicDetector:
            def __init__(self, **kwargs):
                self.benchmark_mode = kwargs.get("benchmark_mode", True)
                self.requested_scoring_mode = kwargs.get("scoring_mode", "kinematic")
                self.scoring_mode = "kinematic"
                self.fallback_active = False
                self.fallback_reason = None
                self.alert_manager = kwargs.get("alert_manager")
                self.runtime_config = {
                    "requested_scoring_mode": self.requested_scoring_mode,
                    "scoring_mode": self.scoring_mode,
                    "fallback_active": False,
                    "fallback_reason": None,
                }

            def reset_for_new_source(self, alert_manager=None, camera_id=None):
                if alert_manager is not None:
                    self.alert_manager = alert_manager

            def process_source(self, source):
                if "shoplifting" in source:
                    self.alert_manager.try_add_alert(
                        person_id=1,
                        confidence=0.90,
                        camera_id="EVAL",
                        description="test kinematic alert",
                    )
                yield np.zeros((16, 16, 3), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "metrics.json"
            clean_env = {k: v for k, v in os.environ.items() if k != "EVAL_MODE"}
            clean_env["EVAL_OUTPUT_JSON"] = str(out_json)

            def _fake_glob(pattern):
                if "shoplifting" in pattern:
                    return ["dataset/shoplifting/pos_1.mp4"]
                return ["dataset/normal/neg_1.mp4"]

            with mock.patch.dict(os.environ, clean_env, clear=True), \
                 mock.patch.object(eval_dataset.glob, "glob", side_effect=_fake_glob), \
                 mock.patch.object(eval_dataset, "Detector", _HealthyKinematicDetector):
                eval_dataset.run_evaluation()

            data = json.loads(out_json.read_text())
            self.assertEqual(data["eval_mode"], "kinematic_live")
            self.assertEqual(data["scoring_mode"], "kinematic")
            self.assertEqual(data["requested_scoring_mode"], "kinematic")
            self.assertFalse(data["fallback_active"])
            self.assertEqual(data["tp"], 1)
            self.assertEqual(data["tn"], 1)
            self.assertEqual(data["fp"], 0)
            self.assertEqual(data["fn"], 0)

    def test_kinematic_offline_and_heuristic_modes_remain_selectable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            offline_json = Path(tmpdir) / "offline.json"
            heuristic_json = Path(tmpdir) / "heuristic.json"

            fake_module = types.ModuleType("backend.kinematic_classifier")

            class _FakeOfflineClassifier:
                def __init__(self, **kwargs):
                    self.kwargs = kwargs

                def predict_video(self, vid, threshold=0.50):
                    return {"is_shoplifting": "shoplifting" in vid}

            fake_module.KinematicShopliftingClassifier = _FakeOfflineClassifier

            def _fake_glob(pattern):
                if "shoplifting" in pattern:
                    return ["dataset/shoplifting/pos_1.mp4"]
                return ["dataset/normal/neg_1.mp4"]

            with mock.patch.dict(
                os.environ,
                {"EVAL_MODE": "kinematic_offline", "EVAL_OUTPUT_JSON": str(offline_json)},
                clear=False,
            ), mock.patch.dict(
                sys.modules, {"backend.kinematic_classifier": fake_module}
            ), mock.patch.object(
                eval_dataset.glob, "glob", side_effect=_fake_glob
            ):
                eval_dataset.run_evaluation()

            offline_data = json.loads(offline_json.read_text())
            self.assertEqual(offline_data["eval_mode"], "kinematic_offline")
            self.assertFalse(offline_data["fallback_active"])
            self.assertEqual(offline_data["tp"], 1)
            self.assertEqual(offline_data["tn"], 1)

            captured_heuristic = {}

            class _FakeHeuristicDetector:
                def __init__(self, **kwargs):
                    captured_heuristic.update(kwargs)
                    self.benchmark_mode = kwargs.get("benchmark_mode", True)
                    self.requested_scoring_mode = "heuristic"
                    self.scoring_mode = "heuristic"
                    self.fallback_active = False
                    self.fallback_reason = None
                    self.runtime_config = {
                        "requested_scoring_mode": "heuristic",
                        "scoring_mode": "heuristic",
                        "fallback_active": False,
                        "fallback_reason": None,
                    }

                def reset_for_new_source(self, alert_manager=None, camera_id=None):
                    pass

                def process_source(self, source):
                    yield np.zeros((16, 16, 3), dtype=np.uint8)

            with mock.patch.dict(
                os.environ,
                {"EVAL_MODE": "heuristic", "EVAL_OUTPUT_JSON": str(heuristic_json)},
                clear=False,
            ), mock.patch.object(
                eval_dataset.glob, "glob", side_effect=_fake_glob
            ), mock.patch.object(
                eval_dataset, "Detector", _FakeHeuristicDetector
            ):
                eval_dataset.run_evaluation()

            self.assertEqual(captured_heuristic["scoring_mode"], "heuristic")
            heuristic_data = json.loads(heuristic_json.read_text())
            self.assertEqual(heuristic_data["eval_mode"], "heuristic")
            self.assertEqual(heuristic_data["scoring_mode"], "heuristic")
            self.assertFalse(heuristic_data["fallback_active"])


if __name__ == "__main__":
    unittest.main()
