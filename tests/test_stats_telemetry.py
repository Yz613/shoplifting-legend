import importlib
import importlib.util
import os
import re
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
FRONTEND_INDEX = REPO_ROOT / "frontend" / "index.html"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _ensure_optional_test_stubs() -> None:
    """Install lightweight stubs only for optional heavy deps missing in minimal environments."""
    if importlib.util.find_spec("cv2") is None and "cv2" not in sys.modules:
        cv2_stub = types.ModuleType("cv2")
        cv2_stub.VideoWriter = object
        cv2_stub.VideoCapture = object
        cv2_stub.CAP_PROP_FPS = 5
        cv2_stub.CAP_PROP_FRAME_COUNT = 7
        sys.modules["cv2"] = cv2_stub

    if importlib.util.find_spec("numpy") is None and "numpy" not in sys.modules:
        np_stub = types.ModuleType("numpy")
        np_stub.ndarray = object
        sys.modules["numpy"] = np_stub

    if importlib.util.find_spec("torch") is None and "torch" not in sys.modules:
        torch_stub = types.ModuleType("torch")
        torch_stub.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
        torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
        sys.modules["torch"] = torch_stub

    if importlib.util.find_spec("dotenv") is None and "dotenv" not in sys.modules:
        dotenv_stub = types.ModuleType("dotenv")
        dotenv_stub.load_dotenv = lambda *args, **kwargs: None
        sys.modules["dotenv"] = dotenv_stub

    if importlib.util.find_spec("authlib") is None and "authlib" not in sys.modules:
        authlib_stub = types.ModuleType("authlib")
        integrations_stub = types.ModuleType("authlib.integrations")
        starlette_client_stub = types.ModuleType("authlib.integrations.starlette_client")

        class _DummyOAuth:
            def register(self, *args, **kwargs):
                return None

        starlette_client_stub.OAuth = _DummyOAuth
        sys.modules["authlib"] = authlib_stub
        sys.modules["authlib.integrations"] = integrations_stub
        sys.modules["authlib.integrations.starlette_client"] = starlette_client_stub

    if importlib.util.find_spec("itsdangerous") is None and "itsdangerous" not in sys.modules:
        itsdangerous_stub = types.ModuleType("itsdangerous")
        itsdangerous_exc_stub = types.ModuleType("itsdangerous.exc")
        itsdangerous_exc_stub.BadSignature = Exception
        itsdangerous_stub.BadSignature = Exception
        itsdangerous_stub.TimestampSigner = object
        itsdangerous_stub.exc = itsdangerous_exc_stub
        sys.modules["itsdangerous"] = itsdangerous_stub
        sys.modules["itsdangerous.exc"] = itsdangerous_exc_stub


_ensure_optional_test_stubs()

import app as backend_app  # noqa: E402
from detector import Detector  # noqa: E402


def _make_stub_detector(
    *,
    scoring_mode: str = "kinematic",
    kinematic_threshold: float = 0.50,
    kinematic_last_probability=None,
    fps_display: float = 24.8,
    active_persons: int = 3,
    frame_count: int = 1842,
    running: bool = True,
) -> Detector:
    det = Detector.__new__(Detector)
    det.scoring_mode = scoring_mode
    det.kinematic_threshold = kinematic_threshold
    det._kinematic_last_probability = kinematic_last_probability
    det._kinematic_lock = threading.Lock()
    det.fps_display = fps_display
    det.active_persons = active_persons
    det.frame_count = frame_count
    det._running = running
    return det


class StatsTelemetryTests(unittest.TestCase):
    def setUp(self):
        self._orig_detector = backend_app.detector
        self._orig_source = backend_app.current_source_label

    def tearDown(self):
        backend_app.detector = self._orig_detector
        backend_app.current_source_label = self._orig_source

    def test_detector_get_risk_telemetry_reads_under_lock(self):
        det = _make_stub_detector(
            scoring_mode="kinematic",
            kinematic_threshold=0.55,
            kinematic_last_probability=None,
        )
        lock_events = []

        class TrackingLock:
            def __enter__(self):
                lock_events.append("enter")

            def __exit__(self, exc_type, exc, tb):
                lock_events.append("exit")

        det._kinematic_lock = TrackingLock()
        before = det.get_risk_telemetry()
        self.assertEqual(lock_events, ["enter", "exit"])
        self.assertEqual(
            before,
            {
                "scoring_mode": "kinematic",
                "kinematic_threshold": 0.55,
                "kinematic_last_probability": None,
            },
        )

        det._kinematic_last_probability = 0.62
        after = det.get_risk_telemetry()
        self.assertEqual(lock_events, ["enter", "exit", "enter", "exit"])
        self.assertEqual(after["kinematic_last_probability"], 0.62)

    def test_build_stats_payload_when_detector_is_none(self):
        backend_app.detector = None
        backend_app.current_source_label = "WAITING"
        with mock.patch.dict(
            os.environ,
            {"DETECTOR_SCORING_MODE": "kinematic", "KINEMATIC_THRESHOLD": "0.65"},
            clear=False,
        ):
            payload = backend_app._build_stats_payload()

        self.assertEqual(payload["fps"], 0)
        self.assertEqual(payload["active_persons"], 0)
        self.assertEqual(payload["frame_count"], 0)
        self.assertEqual(payload["source"], "WAITING")
        self.assertFalse(payload["running"])
        self.assertEqual(payload["scoring_mode"], "kinematic")
        self.assertAlmostEqual(payload["kinematic_threshold"], 0.65)
        self.assertIsNone(payload["kinematic_last_probability"])

    def test_build_stats_payload_kinematic_before_and_after_scoring(self):
        det = _make_stub_detector(
            scoring_mode="kinematic",
            kinematic_threshold=0.50,
            kinematic_last_probability=None,
        )
        backend_app.detector = det
        backend_app.current_source_label = "DEMO"

        payload_before = backend_app._build_stats_payload()
        self.assertEqual(payload_before["fps"], 24.8)
        self.assertEqual(payload_before["active_persons"], 3)
        self.assertEqual(payload_before["frame_count"], 1842)
        self.assertEqual(payload_before["source"], "DEMO")
        self.assertTrue(payload_before["running"])
        self.assertEqual(payload_before["scoring_mode"], "kinematic")
        self.assertAlmostEqual(payload_before["kinematic_threshold"], 0.50)
        self.assertIsNone(payload_before["kinematic_last_probability"])

        with det._kinematic_lock:
            det._kinematic_last_probability = 0.74

        payload_after = backend_app._build_stats_payload()
        self.assertAlmostEqual(payload_after["kinematic_last_probability"], 0.74)

    def test_build_stats_payload_heuristic_mode(self):
        det = _make_stub_detector(
            scoring_mode="heuristic",
            kinematic_threshold=0.50,
            kinematic_last_probability=None,
            fps_display=19.5,
            active_persons=1,
            frame_count=250,
        )
        backend_app.detector = det
        backend_app.current_source_label = "WEBCAM"

        payload = backend_app._build_stats_payload()
        self.assertEqual(payload["scoring_mode"], "heuristic")
        self.assertAlmostEqual(payload["kinematic_threshold"], 0.50)
        self.assertIsNone(payload["kinematic_last_probability"])
        self.assertEqual(payload["fps"], 19.5)
        self.assertEqual(payload["active_persons"], 1)
        self.assertEqual(payload["frame_count"], 250)

    def test_frontend_binds_stat_alerts_without_analytics_total(self):
        html = FRONTEND_INDEX.read_text(encoding="utf-8")
        self.assertNotIn("analytics-total", html)
        self.assertIn('id="stat-alerts"', html)
        self.assertIn("setText('stat-alerts', data.total_alerts)", html)
        self.assertIn("if (msg.stats) updateStats(msg.stats);", html)
        for element_id in (
            "live-risk-telemetry",
            "risk-scoring-mode",
            "risk-progress-bar",
            "risk-progress-fill",
            "risk-threshold-marker",
            "risk-threshold-label",
            "risk-probability",
        ):
            self.assertRegex(html, rf'id="{re.escape(element_id)}"')


if __name__ == "__main__":
    unittest.main()
