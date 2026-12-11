import asyncio
import importlib
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def _ensure_stub_modules():
    """Provide lightweight stubs when optional heavy runtime deps are absent."""
    stubs = {}

    if "cv2" not in sys.modules:
        try:
            importlib.import_module("cv2")
        except ImportError:
            stubs["cv2"] = types.ModuleType("cv2")

    if "numpy" not in sys.modules:
        try:
            importlib.import_module("numpy")
        except ImportError:
            np_mod = types.ModuleType("numpy")
            np_mod.ndarray = object
            stubs["numpy"] = np_mod

    if "dotenv" not in sys.modules:
        try:
            importlib.import_module("dotenv")
        except ImportError:
            dotenv_mod = types.ModuleType("dotenv")
            dotenv_mod.load_dotenv = lambda *args, **kwargs: None
            stubs["dotenv"] = dotenv_mod

    if "authlib.integrations.starlette_client" not in sys.modules:
        try:
            importlib.import_module("authlib.integrations.starlette_client")
        except ImportError:
            authlib_mod = types.ModuleType("authlib")
            integrations_mod = types.ModuleType("authlib.integrations")
            starlette_client_mod = types.ModuleType("authlib.integrations.starlette_client")

            class _DummyOAuth:
                def register(self, *args, **kwargs):
                    pass

            starlette_client_mod.OAuth = _DummyOAuth
            stubs["authlib"] = authlib_mod
            stubs["authlib.integrations"] = integrations_mod
            stubs["authlib.integrations.starlette_client"] = starlette_client_mod

    if "itsdangerous" not in sys.modules:
        try:
            importlib.import_module("itsdangerous")
        except ImportError:
            its_mod = types.ModuleType("itsdangerous")
            its_mod.BadSignature = Exception
            its_exc_mod = types.ModuleType("itsdangerous.exc")
            its_exc_mod.BadSignature = Exception

            class _DummySigner:
                def __init__(self, *args, **kwargs):
                    pass

            its_mod.TimestampSigner = _DummySigner
            stubs["itsdangerous"] = its_mod
            stubs["itsdangerous.exc"] = its_exc_mod

    if "detector" not in sys.modules:
        try:
            importlib.import_module("backend.detector")
        except ImportError:
            detector_mod = types.ModuleType("detector")

            class _DummyDetector:
                pass

            detector_mod.Detector = _DummyDetector
            stubs["detector"] = detector_mod

    for name, mod in stubs.items():
        sys.modules[name] = mod

    return stubs


class AlertTriageAndStatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._added_stubs = _ensure_stub_modules()
        backend_dir = str(Path(__file__).resolve().parent.parent / "backend")
        if backend_dir not in sys.path:
            sys.path.insert(0, backend_dir)
        cls.alert_manager_mod = importlib.import_module("alert_manager")
        cls.app_mod = importlib.import_module("app")

    @classmethod
    def tearDownClass(cls):
        for name in cls._added_stubs:
            sys.modules.pop(name, None)

    def test_alert_manager_active_count_tracks_non_archived_alerts(self):
        mgr = self.alert_manager_mod.AlertManager(side_effects_enabled=False)
        self.assertEqual(mgr.active_count, 0)
        self.assertEqual(mgr.total_count, 0)

        a1 = mgr.try_add_alert(1, 0.91, "CAM-01", "Concealment detected")
        a2 = mgr.try_add_alert(2, 0.87, "CAM-02", "Loitering near shelf")
        a3 = mgr.try_add_alert(3, 0.94, "CAM-03", "Exit bypass attempt")
        self.assertIsNotNone(a1)
        self.assertIsNotNone(a2)
        self.assertIsNotNone(a3)
        self.assertEqual(mgr.active_count, 3)
        self.assertEqual(mgr.total_count, 3)

        self.assertTrue(mgr.archive_alert(a1.id))
        self.assertEqual(mgr.active_count, 2)
        self.assertEqual(mgr.total_count, 3)

        # Re-archiving the same alert should be a no-op
        self.assertFalse(mgr.archive_alert(a1.id))
        self.assertEqual(mgr.active_count, 2)

        archived_count = mgr.archive_all()
        self.assertEqual(archived_count, 2)
        self.assertEqual(mgr.active_count, 0)
        self.assertEqual(mgr.total_count, 3)

    def test_archive_alert_broadcasts_scoped_event_and_clear_broadcasts_global(self):
        mgr = self.alert_manager_mod.AlertManager(side_effects_enabled=False)
        a1 = mgr.try_add_alert(11, 0.92, "CAM-02", "Concealment near cosmetics aisle")
        a2 = mgr.try_add_alert(12, 0.86, "CAM-01", "Loitering at electronics shelf")

        broadcasts = []
        with patch.object(self.app_mod, "alert_manager", mgr), patch.object(
            self.app_mod, "_schedule_broadcast", side_effect=broadcasts.append
        ):
            res = asyncio.run(self.app_mod.archive_alert(a1.id, user={"email": "ops@test.local"}))
            body = json.loads(res.body.decode("utf-8"))
            self.assertEqual(body, {"archived": True})
            self.assertEqual(broadcasts, [{"type": "alert_archived", "alert_id": a1.id}])
            self.assertEqual(mgr.active_count, 1)

            broadcasts.clear()
            res_clear = asyncio.run(self.app_mod.clear_alerts(user={"email": "ops@test.local"}))
            clear_body = json.loads(res_clear.body.decode("utf-8"))
            self.assertEqual(clear_body, {"archived": 1})
            self.assertEqual(broadcasts, [{"type": "alerts_cleared"}])
            self.assertEqual(mgr.active_count, 0)

    def test_get_stats_exposes_active_alerts_and_frame_count(self):
        mgr = self.alert_manager_mod.AlertManager(side_effects_enabled=False)
        a1 = mgr.try_add_alert(21, 0.90, "CAM-01", "Rapid shelf sweep")
        mgr.try_add_alert(22, 0.88, "CAM-02", "Bag stuffing behavior")
        mgr.archive_alert(a1.id)

        fake_detector = types.SimpleNamespace(
            fps_display=28,
            active_persons=4,
            frame_count=14820,
            _running=True,
        )

        with patch.object(self.app_mod, "alert_manager", mgr), patch.object(
            self.app_mod, "detector", fake_detector
        ), patch.object(self.app_mod, "current_source_label", "DEMO"):
            res = asyncio.run(self.app_mod.get_stats(user={"email": "ops@test.local"}))
            payload = json.loads(res.body.decode("utf-8"))
            self.assertEqual(payload["active_alerts"], 1)
            self.assertEqual(payload["total_alerts"], 2)
            self.assertEqual(payload["frame_count"], 14820)
            self.assertEqual(payload["active_persons"], 4)
            self.assertEqual(payload["fps"], 28)
            self.assertTrue(payload["running"])

    def test_frontend_html_removes_snap_cards_and_broken_analytics_total(self):
        html_path = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
        content = html_path.read_text(encoding="utf-8")

        self.assertNotIn(".snap-container", content)
        self.assertNotIn(".snap-card", content)
        self.assertNotIn("analytics-total", content)
        self.assertIn("alert_archived", content)
        self.assertIn("focusAlert(", content)
        self.assertIn("handleAlertDecision(", content)
        self.assertIn("alert-triage-bar", content)
        self.assertIn("main-alert-snapshot", content)
        self.assertIn("DOMPurify.sanitize", content)


if __name__ == "__main__":
    unittest.main()
