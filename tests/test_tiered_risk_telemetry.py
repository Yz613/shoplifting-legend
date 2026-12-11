import asyncio
import importlib
import sys
import time
import types
import unittest
from unittest.mock import MagicMock, patch

from backend.runtime_config import load_runtime_config


def _ensure_optional_stubs():
    """Provide lightweight stubs only when heavy CV/optional deps are absent locally."""
    if "dotenv" not in sys.modules:
        try:
            importlib.import_module("dotenv")
        except ImportError:
            dotenv_mod = types.ModuleType("dotenv")
            dotenv_mod.load_dotenv = lambda *a, **kw: None
            sys.modules["dotenv"] = dotenv_mod

    if "numpy" not in sys.modules:
        try:
            importlib.import_module("numpy")
        except ImportError:
            np_mod = types.ModuleType("numpy")
            np_mod.ndarray = object
            np_mod.int32 = int
            np_mod.uint8 = int
            np_mod.array = lambda x, dtype=None: x
            np_mod.zeros = lambda shape, dtype=None: MagicMock(shape=shape)
            np_mod.frombuffer = lambda b, dtype=None: b
            np_mod.sin = lambda x: 0.0
            np_mod.cos = lambda x: 1.0
            sys.modules["numpy"] = np_mod

    if "cv2" not in sys.modules:
        try:
            importlib.import_module("cv2")
        except ImportError:
            cv2_mod = types.ModuleType("cv2")
            cv2_mod.IMWRITE_JPEG_QUALITY = 1
            cv2_mod.resize = lambda frame, size: frame
            cv2_mod.imencode = lambda ext, img, params=None: (True, b"fakejpeg")
            cv2_mod.pointPolygonTest = lambda pts, pt, measure: 1.0
            sys.modules["cv2"] = cv2_mod

    if "torch" not in sys.modules:
        try:
            importlib.import_module("torch")
        except ImportError:
            torch_mod = types.ModuleType("torch")
            torch_mod.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
            torch_mod.cuda = types.SimpleNamespace(is_available=lambda: False)
            sys.modules["torch"] = torch_mod


_ensure_optional_stubs()

from backend.alert_manager import Alert, AlertManager
from backend.detector import Detector
from backend.notifier import NotificationService


class FakeFrame:
    def __init__(self, h=240, w=320):
        self.shape = (h, w, 3)

    def copy(self):
        return FakeFrame(self.shape[0], self.shape[1])


class TieredRuntimeConfigTests(unittest.TestCase):
    def test_default_tiered_thresholds(self):
        cfg = load_runtime_config({})
        self.assertEqual(cfg.watch_threshold, 0.25)
        self.assertEqual(cfg.caution_threshold, 0.38)
        self.assertEqual(cfg.critical_threshold, 0.50)
        self.assertEqual(cfg.kinematic_threshold, 0.50)
        d = cfg.as_dict()
        self.assertEqual(d["watch_threshold"], 0.25)
        self.assertEqual(d["caution_threshold"], 0.38)
        self.assertEqual(d["critical_threshold"], 0.50)
        self.assertIn("tiers=0.25/0.38/0.50", cfg.summary_line())

    def test_env_overrides_tiered_thresholds(self):
        cfg = load_runtime_config({
            "WATCH_THRESHOLD": "0.20",
            "CAUTION_THRESHOLD": "0.35",
            "CRITICAL_THRESHOLD": "0.60",
        })
        self.assertEqual(cfg.watch_threshold, 0.20)
        self.assertEqual(cfg.caution_threshold, 0.35)
        self.assertEqual(cfg.critical_threshold, 0.60)

    def test_critical_defaults_to_kinematic_threshold(self):
        cfg = load_runtime_config({"KINEMATIC_THRESHOLD": "0.55"})
        self.assertEqual(cfg.kinematic_threshold, 0.55)
        self.assertEqual(cfg.critical_threshold, 0.55)


class AlertManagerTieredTests(unittest.TestCase):
    def test_separate_cooldowns_per_tier_allow_escalation(self):
        mgr = AlertManager(side_effects_enabled=False)
        watch = mgr.try_add_alert(12, 0.29, "CAM-014", "Watch event", severity="watch", risk_trend="rising")
        caution = mgr.try_add_alert(12, 0.42, "CAM-014", "Caution event", severity="caution", risk_trend="rising")
        critical = mgr.try_add_alert(12, 0.61, "CAM-014", "Critical event", severity="critical", risk_trend="rising")
        self.assertIsNotNone(watch)
        self.assertIsNotNone(caution)
        self.assertIsNotNone(critical)
        self.assertEqual(watch.severity, "watch")
        self.assertEqual(caution.severity, "caution")
        self.assertEqual(critical.severity, "critical")

        # Duplicate same-person + same-tier within cooldown is suppressed
        dup_watch = mgr.try_add_alert(12, 0.31, "CAM-014", "Dup watch", severity="watch")
        self.assertIsNone(dup_watch)

    def test_notification_routing_by_tier(self):
        mgr = AlertManager(side_effects_enabled=True)
        with patch.object(NotificationService, "_send_email_sync") as mock_email, \
             patch.object(NotificationService, "_send_sms_sync") as mock_sms, \
             patch.object(NotificationService, "send_caution_webhook_sync") as mock_webhook:

            watch_alert = Alert("id-w", 1, time.time(), 0.29, "CAM-01", "Watch", severity="watch")
            mgr._send_notification_sync(watch_alert)
            mock_email.assert_not_called()
            mock_sms.assert_not_called()
            mock_webhook.assert_not_called()

            caution_alert = Alert("id-c", 1, time.time(), 0.42, "CAM-01", "Caution", severity="caution")
            mgr._send_notification_sync(caution_alert)
            mock_webhook.assert_called_once()
            mock_email.assert_not_called()
            mock_sms.assert_not_called()

            critical_alert = Alert("id-x", 1, time.time(), 0.64, "CAM-01", "Critical", severity="critical")
            mgr._send_notification_sync(critical_alert)
            mock_email.assert_called_once()
            mock_sms.assert_called_once()

    def test_record_intervention_updates_state_and_dismiss_archives(self):
        mgr = AlertManager(side_effects_enabled=False)
        events = []
        mgr.register_callback(lambda e: events.append(e))

        alert = mgr.try_add_alert(12, 0.42, "CAM-014", "Rising risk", severity="caution", risk_trend="rising")
        self.assertEqual(alert.intervention_status, "none")

        updated = mgr.record_intervention(alert.id, "greet_shopper")
        self.assertEqual(updated["intervention_status"], "greet_shopper")
        self.assertFalse(updated["archived"])
        self.assertEqual(events[-1]["type"], "alert_updated")

        dismissed = mgr.record_intervention(alert.id, "dismiss")
        self.assertEqual(dismissed["intervention_status"], "dismissed")
        self.assertTrue(dismissed["archived"])
        self.assertEqual(len(mgr.get_recent()), 0)
        self.assertEqual(len(mgr.get_history()), 1)
        self.assertEqual(mgr.get_history()[0]["intervention_status"], "dismissed")

    def test_legacy_supabase_rows_get_safe_defaults(self):
        legacy_row = {
            "id": "legacy-1",
            "camera_id": "CAM-001",
            "description": "Legacy theft alert",
            "confidence": 0.82,
            "timestamp": "2026-03-01T12:00:00Z",
            "video_url": "/alerts/legacy.mp4",
            "status": "archived",
        }
        formatted = AlertManager._format_supabase_row(legacy_row, archived=True)
        self.assertEqual(formatted["severity"], "critical")
        self.assertEqual(formatted["risk_trend"], "stable")
        self.assertEqual(formatted["intervention_status"], "none")
        self.assertTrue(formatted["archived"])


class DetectorTieredTelemetryTests(unittest.TestCase):
    def _make_detector(self, scoring_mode="kinematic"):
        mgr = AlertManager(side_effects_enabled=False)
        det = Detector(
            alert_manager=mgr,
            camera_id="CAM-014",
            use_demo_mode=True,
            scoring_mode=scoring_mode,
            watch_threshold=0.25,
            caution_threshold=0.38,
            critical_threshold=0.50,
        )
        return det, mgr

    def test_kinematic_retains_subthreshold_and_emits_tiered_alerts(self):
        det, mgr = self._make_detector("kinematic")
        streamed = []
        det.register_risk_callback(lambda payload: streamed.append(payload))

        probs = [0.12, 0.29, 0.42, 0.62]
        fake_clf = MagicMock()
        fake_clf.predict_frames.side_effect = [
            {"probability": p, "nn_probability": p, "tree_probability": p, "is_shoplifting": p >= 0.50}
            for p in probs
        ]
        det._kinematic_classifier = fake_clf

        snap = FakeFrame()
        for _ in probs:
            det._score_kinematic_once([], snap, person_id=12)

        telemetry = det.get_risk_telemetry()
        self.assertEqual(len(telemetry["history"]), 4)
        self.assertEqual([h["tier"] for h in telemetry["history"]], ["normal", "watch", "caution", "critical"])
        self.assertEqual(telemetry["tier"], "critical")
        self.assertEqual(telemetry["risk_trend"], "rising")
        self.assertEqual(len(streamed), 4)

        alerts = mgr.get_history()
        self.assertEqual(len(alerts), 3)
        self.assertEqual({a["severity"] for a in alerts}, {"watch", "caution", "critical"})
        # Only Critical alert queues a 6-second video clip
        self.assertEqual(len(det._pending_clips), 1)
        critical_alert = next(a for a in alerts if a["severity"] == "critical")
        self.assertEqual(det._pending_clips[0]["alert_id"], critical_alert["id"])

    def test_heuristic_maps_reach_empty_to_watch_and_has_item_to_caution(self):
        det, mgr = self._make_detector("heuristic")
        snap = FakeFrame()
        pbox = (100.0, 100.0, 200.0, 300.0)
        hips = [(130.0, 240.0), (170.0, 240.0)]
        fixture = [(1, 72, (210.0, 110.0, 280.0, 260.0))]

        # 2 frames of empty-hand reach -> REACH_EMPTY -> Watch alert
        for _ in range(det.reach_empty_frames):
            det.frame_count += 1
            det._evaluate_suspicious(
                tid=8,
                pbox=pbox,
                wrists=[(220.0, 150.0)],
                hips=hips,
                bags=[],
                hand_items=[],
                source_fixtures=fixture,
                snap=snap,
            )

        self.assertEqual(det._person_state[8], "REACH_EMPTY")
        alerts = mgr.get_history()
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["severity"], "watch")

        # 2 frames of returning to torso -> HAS_ITEM -> Caution alert
        for _ in range(det.return_confirm_frames):
            det.frame_count += 1
            det._evaluate_suspicious(
                tid=8,
                pbox=pbox,
                wrists=[(150.0, 180.0)],
                hips=hips,
                bags=[],
                hand_items=[],
                source_fixtures=fixture,
                snap=snap,
            )

        self.assertEqual(det._person_state[8], "HAS_ITEM")
        alerts = mgr.get_history()
        self.assertEqual(len(alerts), 2)
        self.assertEqual({a["severity"] for a in alerts}, {"watch", "caution"})

    def test_dismiss_warning_resets_state(self):
        det, _ = self._make_detector("heuristic")
        det._person_state[8] = "HAS_ITEM"
        det._record_risk_sample(0.42, person_id=8, source="heuristic")
        self.assertEqual(det.get_risk_telemetry()["tier"], "caution")

        det.dismiss_warning(person_id=8)
        self.assertEqual(det._person_state[8], "IDLE")
        self.assertEqual(det.get_risk_telemetry()["tier"], "normal")


class NotifierTierRoutingTests(unittest.TestCase):
    def test_async_send_alert_notification_routes_by_tier(self):
        with patch.object(NotificationService, "send_caution_webhook_sync", return_value=True) as mock_caution, \
             patch.object(NotificationService, "_send_sms_sync", return_value=True) as mock_sms, \
             patch.object(NotificationService, "_send_email_sync", return_value=True) as mock_email, \
             patch.dict("os.environ", {"CAUTION_WEBHOOK_URL": "https://example.invalid/caution"}):
            asyncio.run(NotificationService.send_alert_notification({"severity": "watch", "camera_id": "CAM-1"}))
            mock_caution.assert_not_called()
            mock_sms.assert_not_called()
            mock_email.assert_not_called()

            asyncio.run(NotificationService.send_alert_notification({"severity": "caution", "camera_id": "CAM-1"}))
            mock_caution.assert_called_once()
            mock_sms.assert_not_called()
            mock_email.assert_not_called()

    def test_deterrence_hook_routing(self):
        with patch.object(NotificationService, "_send_webhook_sync", return_value=True) as mock_post, \
             patch.dict(
                 "os.environ",
                 {
                     "DETERRENCE_GREET_WEBHOOK_URL": "https://example.invalid/greet",
                     "DETERRENCE_CHIME_WEBHOOK_URL": "https://example.invalid/chime",
                 },
             ):
            ok_greet = NotificationService.dispatch_deterrence_hook_sync("greet_shopper", {"alert_id": "a1"})
            ok_chime = NotificationService.dispatch_deterrence_hook_sync("play_chime", {"alert_id": "a2"})
            self.assertTrue(ok_greet)
            self.assertTrue(ok_chime)
            self.assertEqual(mock_post.call_args_list[0][0][0], "https://example.invalid/greet")
            self.assertEqual(mock_post.call_args_list[1][0][0], "https://example.invalid/chime")


if __name__ == "__main__":
    unittest.main()
