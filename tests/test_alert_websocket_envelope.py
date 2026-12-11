import importlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"


def _ensure_optional_stubs() -> list[str]:
    """Install minimal stubs only for optional heavy deps missing in lightweight test envs."""
    installed: list[str] = []

    def _add_stub(name: str, attrs: dict | None = None):
        if name in sys.modules:
            return
        try:
            if importlib.util.find_spec(name) is not None:
                return
        except (ImportError, ValueError):
            pass
        mod = types.ModuleType(name)
        if attrs:
            for k, v in attrs.items():
                setattr(mod, k, v)
        sys.modules[name] = mod
        installed.append(name)

    _add_stub("cv2")
    _add_stub("numpy", {"ndarray": object, "uint8": int})
    _add_stub("dotenv", {"load_dotenv": lambda *args, **kwargs: False})
    if "itsdangerous" not in sys.modules and importlib.util.find_spec("itsdangerous") is None:
        class _BadSignature(Exception):
            pass

        class _TimestampSigner:
            def __init__(self, *args, **kwargs):
                pass

        _add_stub("itsdangerous", {"TimestampSigner": _TimestampSigner})
        _add_stub("itsdangerous.exc", {"BadSignature": _BadSignature})

    if "authlib" not in sys.modules and importlib.util.find_spec("authlib") is None:
        class _DummyOAuth:
            def register(self, *args, **kwargs):
                return None

        _add_stub("authlib")
        _add_stub("authlib.integrations")
        _add_stub("authlib.integrations.starlette_client", {"OAuth": _DummyOAuth})

    if "detector" not in sys.modules and (
        importlib.util.find_spec("ultralytics") is None
        or importlib.util.find_spec("torch") is None
    ):
        class _DummyDetector:
            pass

        detector_mod = types.ModuleType("detector")
        detector_mod.Detector = _DummyDetector
        sys.modules["detector"] = detector_mod
        installed.append("detector")

    return installed


def _load_backend_app():
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    _ensure_optional_stubs()
    return importlib.import_module("app")


class AlertWebSocketEnvelopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend_app = _load_backend_app()
        cls.AlertManager = importlib.import_module("alert_manager").AlertManager

    def test_try_add_alert_wraps_raw_payload_as_alert_envelope(self):
        manager = self.AlertManager(side_effects_enabled=False)
        manager.register_callback(self.backend_app._handle_alert_callback)

        broadcasted = []
        with patch.object(self.backend_app, "_schedule_broadcast", side_effect=broadcasted.append):
            alert = manager.try_add_alert(
                person_id=7,
                confidence=0.91,
                camera_id="CAM-001",
                description="Concealment detected",
                frame=None,
            )

        self.assertIsNotNone(alert)
        self.assertEqual(len(broadcasted), 1)
        envelope = broadcasted[0]
        self.assertEqual(envelope["type"], "alert")
        self.assertIn("data", envelope)
        self.assertEqual(envelope["data"]["id"], alert.id)
        self.assertEqual(envelope["data"]["person_id"], 7)
        self.assertEqual(envelope["data"]["camera_id"], "CAM-001")
        self.assertEqual(envelope["data"]["description"], "Concealment detected")

    def test_notify_video_ready_preserves_top_level_typed_envelope(self):
        manager = self.AlertManager(side_effects_enabled=False)
        manager.register_callback(self.backend_app._handle_alert_callback)

        broadcasted = []
        with patch.object(self.backend_app, "_schedule_broadcast", side_effect=broadcasted.append):
            alert = manager.try_add_alert(
                person_id=12,
                confidence=0.88,
                camera_id="CAM-002",
                description="Suspicious pocket movement",
                frame=None,
            )
            self.assertIsNotNone(alert)
            manager.notify_video_ready(alert.id, f"{alert.id}.mp4")

        self.assertEqual(len(broadcasted), 2)
        alert_msg, video_msg = broadcasted
        self.assertEqual(alert_msg["type"], "alert")
        self.assertEqual(alert_msg["data"]["id"], alert.id)

        self.assertEqual(video_msg["type"], "alert_video_ready")
        self.assertEqual(video_msg["alert_id"], alert.id)
        self.assertEqual(video_msg["video_url"], f"/alerts/{alert.id}.mp4")
        self.assertNotIn("data", video_msg)

    def test_app_alert_manager_wires_normalized_callback(self):
        app_manager = self.backend_app.alert_manager
        original_side_effects = app_manager.side_effects_enabled
        app_manager.side_effects_enabled = False
        app_manager._last_alert_time.clear()

        broadcasted = []
        try:
            with patch.object(self.backend_app, "_schedule_broadcast", side_effect=broadcasted.append):
                alert = app_manager.try_add_alert(
                    person_id=99,
                    confidence=0.95,
                    camera_id="CAM-099",
                    description="Wired callback test",
                    frame=None,
                )
                self.assertIsNotNone(alert)
                app_manager.notify_video_ready(alert.id, f"{alert.id}.mp4")
        finally:
            app_manager.side_effects_enabled = original_side_effects
            app_manager._alerts = type(app_manager._alerts)(
                (a for a in app_manager._alerts if a.person_id != 99),
                maxlen=app_manager._alerts.maxlen,
            )
            app_manager._last_alert_time.pop(99, None)

        self.assertEqual(len(broadcasted), 2)
        self.assertEqual(broadcasted[0]["type"], "alert")
        self.assertEqual(broadcasted[0]["data"]["id"], alert.id)
        self.assertEqual(
            broadcasted[1],
            {
                "type": "alert_video_ready",
                "alert_id": alert.id,
                "video_url": f"/alerts/{alert.id}.mp4",
            },
        )

    def test_normalize_alert_ws_message_handles_typed_and_untyped_payloads(self):
        normalize = self.backend_app._normalize_alert_ws_message

        already_alert = {"type": "alert", "data": {"id": "a1"}}
        self.assertIs(normalize(already_alert), already_alert)

        cleared = {"type": "alerts_cleared"}
        self.assertIs(normalize(cleared), cleared)

        video_ready = {
            "type": "alert_video_ready",
            "alert_id": "a1",
            "video_url": "/alerts/a1.mp4",
        }
        self.assertIs(normalize(video_ready), video_ready)

        raw_with_custom_type = {"id": "a2", "type": "concealment", "person_id": 3}
        self.assertEqual(
            normalize(raw_with_custom_type),
            {"type": "alert", "data": raw_with_custom_type},
        )


if __name__ == "__main__":
    unittest.main()
