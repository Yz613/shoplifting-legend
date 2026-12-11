import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent


def _import_detector_module():
    """Import backend.detector, stubbing heavy optional deps only if absent."""
    stubs = {}

    def _ensure(name: str, factory):
        try:
            importlib.import_module(name)
        except ImportError:
            mod = factory()
            stubs[name] = mod
            sys.modules[name] = mod

    def _make_cv2():
        m = types.ModuleType("cv2")
        m.VideoWriter = object
        return m

    def _make_numpy():
        m = types.ModuleType("numpy")
        m.ndarray = object
        return m

    def _make_torch():
        m = types.ModuleType("torch")
        backends = types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: False)
        )
        m.backends = backends
        m.cuda = types.SimpleNamespace(is_available=lambda: False)
        return m

    def _make_dotenv():
        m = types.ModuleType("dotenv")
        m.load_dotenv = lambda *args, **kwargs: None
        return m

    _ensure("cv2", _make_cv2)
    _ensure("numpy", _make_numpy)
    _ensure("torch", _make_torch)
    _ensure("dotenv", _make_dotenv)

    return importlib.import_module("backend.detector")


detector_module = _import_detector_module()
Detector = detector_module.Detector


class _FakeYOLO:
    def __init__(self, weights):
        self.weights = weights

    def to(self, device):
        return self

    def fuse(self):
        return self


class DetectorFallbackTests(unittest.TestCase):
    def _build_detector(self, *, use_demo_mode: bool = False, scoring_mode: str = "kinematic"):
        with (
            patch.object(detector_module, "YOLO_AVAILABLE", True),
            patch.object(detector_module, "YOLO", _FakeYOLO, create=True),
        ):
            return Detector(
                alert_manager=MagicMock(),
                use_demo_mode=use_demo_mode,
                scoring_mode=scoring_mode,
            )

    def test_missing_weights_syncs_runtime_config_to_heuristic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_detector_file = Path(tmpdir) / "backend" / "detector.py"
            fake_detector_file.parent.mkdir(parents=True, exist_ok=True)
            with patch.object(detector_module, "__file__", str(fake_detector_file)):
                detector = self._build_detector(use_demo_mode=False, scoring_mode="kinematic")

        self.assertEqual(detector.scoring_mode, "heuristic")
        self.assertEqual(detector.runtime_config["scoring_mode"], "heuristic")
        reason = detector.runtime_config["kinematic_fallback_reason"]
        self.assertIsInstance(reason, str)
        self.assertIn("missing weights", reason)
        self.assertIn("kinematic_sequence_nn.pt", reason)
        self.assertIn("kinematic_multiwindow_trees.joblib", reason)

    def test_single_missing_weight_syncs_runtime_config_to_heuristic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            (tmp_root / "backend").mkdir(parents=True, exist_ok=True)
            (tmp_root / "models").mkdir(parents=True, exist_ok=True)
            (tmp_root / "models" / "kinematic_sequence_nn.pt").write_bytes(b"stub")
            fake_detector_file = tmp_root / "backend" / "detector.py"

            with patch.object(detector_module, "__file__", str(fake_detector_file)):
                detector = self._build_detector(use_demo_mode=False, scoring_mode="kinematic")

        self.assertEqual(detector.scoring_mode, "heuristic")
        self.assertEqual(detector.runtime_config["scoring_mode"], "heuristic")
        reason = detector.runtime_config["kinematic_fallback_reason"]
        self.assertIn("kinematic_multiwindow_trees.joblib", reason)
        self.assertNotIn("kinematic_sequence_nn.pt", reason)

    def test_load_exception_syncs_runtime_config_to_heuristic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            (tmp_root / "backend").mkdir(parents=True, exist_ok=True)
            (tmp_root / "models").mkdir(parents=True, exist_ok=True)
            (tmp_root / "models" / "kinematic_sequence_nn.pt").write_bytes(b"corrupt")
            (tmp_root / "models" / "kinematic_multiwindow_trees.joblib").write_bytes(b"corrupt")
            fake_detector_file = tmp_root / "backend" / "detector.py"

            fake_cls_mod = types.ModuleType("backend.kinematic_classifier")

            class _BrokenClassifier:
                def __init__(self, **kwargs):
                    raise RuntimeError("corrupt checkpoint")

            fake_cls_mod.KinematicShopliftingClassifier = _BrokenClassifier

            with (
                patch.object(detector_module, "__file__", str(fake_detector_file)),
                patch.dict(sys.modules, {"backend.kinematic_classifier": fake_cls_mod}),
            ):
                detector = self._build_detector(use_demo_mode=False, scoring_mode="kinematic")

        self.assertIsNone(detector._kinematic_classifier)
        self.assertEqual(detector.scoring_mode, "heuristic")
        self.assertEqual(detector.runtime_config["scoring_mode"], "heuristic")
        reason = detector.runtime_config["kinematic_fallback_reason"]
        self.assertIsInstance(reason, str)
        self.assertIn("RuntimeError", reason)
        self.assertIn("corrupt checkpoint", reason)

    def test_successful_kinematic_load_keeps_kinematic_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            (tmp_root / "backend").mkdir(parents=True, exist_ok=True)
            (tmp_root / "models").mkdir(parents=True, exist_ok=True)
            (tmp_root / "models" / "kinematic_sequence_nn.pt").write_bytes(b"ok")
            (tmp_root / "models" / "kinematic_multiwindow_trees.joblib").write_bytes(b"ok")
            fake_detector_file = tmp_root / "backend" / "detector.py"

            sentinel = object()
            fake_cls_mod = types.ModuleType("backend.kinematic_classifier")
            fake_cls_mod.KinematicShopliftingClassifier = MagicMock(return_value=sentinel)

            with (
                patch.object(detector_module, "__file__", str(fake_detector_file)),
                patch.dict(sys.modules, {"backend.kinematic_classifier": fake_cls_mod}),
            ):
                detector = self._build_detector(use_demo_mode=False, scoring_mode="kinematic")

        self.assertIs(detector._kinematic_classifier, sentinel)
        self.assertEqual(detector.scoring_mode, "kinematic")
        self.assertEqual(detector.runtime_config["scoring_mode"], "kinematic")
        self.assertIsNone(detector.runtime_config["kinematic_fallback_reason"])

    def test_explicit_heuristic_and_demo_mode_leave_fallback_reason_none(self):
        heuristic_detector = self._build_detector(use_demo_mode=False, scoring_mode="heuristic")
        self.assertEqual(heuristic_detector.scoring_mode, "heuristic")
        self.assertEqual(heuristic_detector.runtime_config["scoring_mode"], "heuristic")
        self.assertIsNone(heuristic_detector.runtime_config["kinematic_fallback_reason"])

        demo_detector = self._build_detector(use_demo_mode=True, scoring_mode="kinematic")
        self.assertEqual(demo_detector.scoring_mode, "kinematic")
        self.assertEqual(demo_detector.runtime_config["scoring_mode"], "kinematic")
        self.assertIsNone(demo_detector.runtime_config["kinematic_fallback_reason"])


class DockerfileModelsTests(unittest.TestCase):
    def test_dockerfile_copies_models_directory_before_backend_workdir(self):
        dockerfile_path = REPO_ROOT / "Dockerfile"
        lines = [line.strip() for line in dockerfile_path.read_text(encoding="utf-8").splitlines()]

        copy_models_idx = None
        backend_workdir_idx = None
        for idx, line in enumerate(lines):
            if line.startswith("COPY ") and "models/" in line and "./models/" in line:
                copy_models_idx = idx
            if line == "WORKDIR /app/backend":
                backend_workdir_idx = idx

        self.assertIsNotNone(copy_models_idx, "Dockerfile must copy models/ into ./models/")
        self.assertIsNotNone(backend_workdir_idx, "Dockerfile must set WORKDIR /app/backend")
        self.assertLess(
            copy_models_idx,
            backend_workdir_idx,
            "COPY models/ ./models/ must run while WORKDIR is /app (before WORKDIR /app/backend)",
        )
        self.assertTrue((REPO_ROOT / "models" / "kinematic_sequence_nn.pt").exists())
        self.assertTrue((REPO_ROOT / "models" / "kinematic_multiwindow_trees.joblib").exists())


if __name__ == "__main__":
    unittest.main()
