import sys
import time
import types
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from backend.alert_manager import Alert, AlertManager
from backend.notifier import NotificationService


class AlertTriageAndHistoryTests(unittest.TestCase):
    def setUp(self):
        NotificationService.clear_push_tokens()
        self.manager = AlertManager(side_effects_enabled=False)

    def test_alert_defaults_include_triage_fields(self):
        alert = self.manager.try_add_alert(
            person_id=14,
            confidence=0.91,
            camera_id="CAM-004",
            description="Concealment detected near cosmetics aisle",
        )
        self.assertIsNotNone(alert)
        data = alert.to_dict()
        self.assertEqual(data["decision"], "pending")
        self.assertEqual(data["notes"], "")
        self.assertIsNone(data["triaged_by"])
        self.assertIsNone(data["triaged_at"])
        self.assertIn("timestamp_iso", data)

    def test_triage_alert_updates_single_alert_and_keeps_others_active(self):
        a1 = self.manager.try_add_alert(
            person_id=14,
            confidence=0.91,
            camera_id="CAM-004",
            description="Concealment near cosmetics",
        )
        a2 = self.manager.try_add_alert(
            person_id=9,
            confidence=0.84,
            camera_id="CAM-002",
            description="Rapid shelf sweep",
        )
        updated = self.manager.triage_alert(
            alert_id=a1.id,
            decision="confirmed_theft",
            notes="Verified on aisle 4 camera",
            triaged_by="lp.manager@store.com",
        )
        self.assertIsNotNone(updated)
        self.assertEqual(updated["decision"], "confirmed_theft")
        self.assertEqual(updated["notes"], "Verified on aisle 4 camera")
        self.assertEqual(updated["triaged_by"], "lp.manager@store.com")
        self.assertTrue(updated["triaged_at"].endswith("Z"))
        self.assertTrue(updated["archived"])

        # Only a2 remains in active/recent queue
        recent = self.manager.get_recent()
        self.assertEqual([r["id"] for r in recent], [a2.id])

    def test_triage_alert_rejects_invalid_decision(self):
        a1 = self.manager.try_add_alert(
            person_id=1,
            confidence=0.8,
            camera_id="CAM-001",
            description="Test alert",
        )
        with self.assertRaises(ValueError):
            self.manager.triage_alert(a1.id, "invalid_state")

    def test_triage_alert_returns_none_for_missing_id(self):
        self.assertIsNone(self.manager.triage_alert("non-existent-id", "dismissed"))

    def test_get_history_filters_by_camera_decision_date_and_query(self):
        # Seed three alerts across different dates, cameras, and decisions
        ts_day1 = datetime(2026, 12, 10, 10, 0, 0, tzinfo=timezone.utc).timestamp()
        ts_day2 = datetime(2026, 12, 11, 14, 30, 0, tzinfo=timezone.utc).timestamp()

        a1 = Alert(
            id="alert-1",
            person_id=14,
            timestamp=ts_day1,
            confidence=0.91,
            camera_id="CAM-004",
            description="Cosmetics concealment",
            archived=True,
            decision="confirmed_theft",
            notes="Recovered perfume bottle",
            triaged_by="alice@store.com",
            triaged_at="2026-12-10T10:05:00Z",
        )
        a2 = Alert(
            id="alert-2",
            person_id=9,
            timestamp=ts_day2,
            confidence=0.77,
            camera_id="CAM-002",
            description="Electronics shelf sweep",
            archived=True,
            decision="false_positive",
            notes="Store associate restocking",
            triaged_by="bob@store.com",
            triaged_at="2026-12-11T14:35:00Z",
        )
        a3 = Alert(
            id="alert-3",
            person_id=3,
            timestamp=ts_day2,
            confidence=0.65,
            camera_id="CAM-004",
            description="Beverage aisle reach",
            archived=False,
            decision="pending",
            notes="",
        )
        self.manager._alerts.extend([a3, a2, a1])

        by_cam = self.manager.get_history(camera_id="CAM-004")
        self.assertEqual({a["id"] for a in by_cam}, {"alert-1", "alert-3"})

        by_decision = self.manager.get_history(decision="confirmed_theft")
        self.assertEqual([a["id"] for a in by_decision], ["alert-1"])

        by_date = self.manager.get_history(date_from="2026-12-11", date_to="2026-12-11")
        self.assertEqual({a["id"] for a in by_date}, {"alert-2", "alert-3"})

        by_query = self.manager.get_history(q="restocking")
        self.assertEqual([a["id"] for a in by_query], ["alert-2"])

        combined = self.manager.get_history(
            camera_id="CAM-004",
            decision="confirmed_theft",
            date_from="2026-12-10",
            date_to="2026-12-10",
            q="perfume",
        )
        self.assertEqual([a["id"] for a in combined], ["alert-1"])


class ExpoPushDeliveryTests(unittest.TestCase):
    def setUp(self):
        NotificationService.clear_push_tokens()

    def tearDown(self):
        NotificationService.clear_push_tokens()

    def test_try_add_alert_dispatches_expo_push_via_httpx(self):
        token = "ExponentPushToken[xxxxxxxxxxxxxxxxxxxxxx]"
        NotificationService.register_push_token(
            token=token,
            user_email="associate@store.com",
            platform="ios",
            device_name="iPhone 15",
        )

        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None

        with patch("backend.notifier.httpx.post", return_value=mock_resp) as mock_post, \
             patch.object(NotificationService, "_send_email_sync", return_value=False), \
             patch.object(NotificationService, "_send_sms_sync", return_value=False):
            mgr = AlertManager(side_effects_enabled=True)
            alert = mgr.try_add_alert(
                person_id=21,
                confidence=0.92,
                camera_id="CAM-007",
                description="Concealment detected near cosmetics aisle",
            )
            # Wait briefly for background notification thread to complete
            deadline = time.time() + 2.0
            while not mock_post.called and time.time() < deadline:
                time.sleep(0.02)

            self.assertIsNotNone(alert)
            self.assertTrue(mock_post.called, "Expected httpx.post to be called for Expo push")
            args, kwargs = mock_post.call_args
            messages = kwargs["json"]
            self.assertEqual(len(messages), 1)
            self.assertEqual(messages[0]["to"], token)
            self.assertIn("CAM-007", messages[0]["title"])
            self.assertIn("92%", messages[0]["title"])
            self.assertEqual(messages[0]["body"], "Concealment detected near cosmetics aisle")
            self.assertEqual(messages[0]["data"]["alert_id"], alert.id)
            self.assertEqual(messages[0]["data"]["url"], f"#alert={alert.id}")


class FastApiTriageAndPushEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Stub heavy optional ML modules (ultralytics) if not installed in lightweight test env
        cls._orig_detector = sys.modules.get("backend.detector")
        if "ultralytics" not in sys.modules:
            try:
                import ultralytics  # noqa: F401
            except ImportError:
                fake_detector_mod = types.ModuleType("backend.detector")
                fake_detector_mod.Detector = MagicMock
                sys.modules["backend.detector"] = fake_detector_mod

        try:
            from fastapi.testclient import TestClient
            from backend import app as app_module
            cls.TestClient = TestClient
            cls.app_module = app_module
            cls.fastapi_available = True
        except ImportError:
            cls.fastapi_available = False

    @classmethod
    def tearDownClass(cls):
        if cls._orig_detector is not None:
            sys.modules["backend.detector"] = cls._orig_detector

    def setUp(self):
        if not self.fastapi_available:
            self.skipTest("FastAPI / TestClient not installed")
        NotificationService.clear_push_tokens()
        self.app_module.alert_manager = AlertManager(side_effects_enabled=False)
        self.app_module.app.dependency_overrides[self.app_module.require_auth] = lambda: {
            "email": "operator@store.com",
            "name": "LP Operator",
        }
        self.client = self.TestClient(self.app_module.app)

    def tearDown(self):
        if self.fastapi_available:
            self.app_module.app.dependency_overrides.clear()
            NotificationService.clear_push_tokens()

    def test_patch_triage_success_and_broadcast(self):
        a1 = self.app_module.alert_manager.try_add_alert(
            person_id=14,
            confidence=0.91,
            camera_id="CAM-004",
            description="Concealment detected",
        )
        a2 = self.app_module.alert_manager.try_add_alert(
            person_id=9,
            confidence=0.88,
            camera_id="CAM-002",
            description="Rapid shelf sweep",
        )

        with patch.object(self.app_module, "_schedule_broadcast") as mock_broadcast:
            resp = self.client.patch(
                f"/api/alerts/{a1.id}/triage",
                json={"decision": "confirmed_theft", "notes": "Stopped at exit"},
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["decision"], "confirmed_theft")
            self.assertEqual(body["notes"], "Stopped at exit")
            self.assertEqual(body["triaged_by"], "operator@store.com")
            self.assertTrue(body["triaged_at"].endswith("Z"))

            mock_broadcast.assert_called_once()
            ws_payload = mock_broadcast.call_args[0][0]
            self.assertEqual(ws_payload["type"], "alert_triaged")
            self.assertEqual(ws_payload["alert_id"], a1.id)
            self.assertEqual(ws_payload["decision"], "confirmed_theft")

        # Remaining active alerts should still include a2
        recent_resp = self.client.get("/api/alerts")
        self.assertEqual(recent_resp.status_code, 200)
        self.assertEqual([a["id"] for a in recent_resp.json()["alerts"]], [a2.id])

    def test_patch_triage_rejects_invalid_decision_with_422(self):
        a1 = self.app_module.alert_manager.try_add_alert(
            person_id=14,
            confidence=0.91,
            camera_id="CAM-004",
            description="Concealment detected",
        )
        resp = self.client.patch(
            f"/api/alerts/{a1.id}/triage",
            json={"decision": "not_a_real_decision", "notes": ""},
        )
        self.assertEqual(resp.status_code, 422)

    def test_get_history_supports_query_filters(self):
        a1 = self.app_module.alert_manager.try_add_alert(
            person_id=14,
            confidence=0.91,
            camera_id="CAM-004",
            description="Cosmetics aisle concealment",
        )
        a2 = self.app_module.alert_manager.try_add_alert(
            person_id=9,
            confidence=0.80,
            camera_id="CAM-002",
            description="Electronics shelf sweep",
        )
        self.client.patch(
            f"/api/alerts/{a1.id}/triage",
            json={"decision": "confirmed_theft", "notes": "Recovered item"},
        )
        self.client.patch(
            f"/api/alerts/{a2.id}/triage",
            json={"decision": "false_positive", "notes": "Staff restock"},
        )

        resp = self.client.get(
            "/api/alerts/history",
            params={"camera_id": "CAM-004", "decision": "confirmed_theft", "q": "Recovered"},
        )
        self.assertEqual(resp.status_code, 200)
        alerts = resp.json()["alerts"]
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["id"], a1.id)
        self.assertEqual(alerts[0]["notes"], "Recovered item")

    def test_post_push_tokens_registers_valid_and_rejects_invalid(self):
        valid_token = "ExponentPushToken[abc123XYZ]"
        resp = self.client.post(
            "/api/push-tokens",
            json={"token": valid_token, "platform": "android", "device_name": "Pixel 9"},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.json()["registered"])
        self.assertIn(valid_token, NotificationService.get_push_tokens())

        bad_resp = self.client.post(
            "/api/push-tokens",
            json={"token": "not-an-expo-token"},
        )
        self.assertEqual(bad_resp.status_code, 422)


if __name__ == "__main__":
    unittest.main()
