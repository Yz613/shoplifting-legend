import os
import smtplib
import ssl
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from backend import alert_manager as alert_manager_module
from backend import notifier as notifier_module
from backend.alert_manager import AlertManager, resolve_outbound_video_url
from backend.notifier import NotificationService, resolve_smtp_transport


class SmtpTransportTests(unittest.TestCase):
    def _base_smtp_env(self, **overrides):
        env = {
            "SMTP_SERVER": "smtp.example.com",
            "SMTP_PORT": "587",
            "SMTP_SECURITY": "auto",
            "SMTP_USERNAME": "alerts@example.com",
            "SMTP_PASSWORD": "app-password",
            "ALERT_TARGET_EMAIL": "operator@example.com",
        }
        env.update(overrides)
        return env

    def test_auto_mode_port_587_uses_starttls_with_timeout(self):
        env = self._base_smtp_env(SMTP_PORT="587", SMTP_SECURITY="auto")
        with patch.dict(os.environ, env, clear=True), \
             patch("backend.notifier.smtplib.SMTP") as mock_smtp, \
             patch("backend.notifier.smtplib.SMTP_SSL") as mock_smtp_ssl:
            server = mock_smtp.return_value.__enter__.return_value

            ok = NotificationService._send_email_sync("Subject", "Body")

            self.assertTrue(ok)
            mock_smtp.assert_called_once_with("smtp.example.com", 587, timeout=10.0)
            mock_smtp_ssl.assert_not_called()
            self.assertGreaterEqual(server.ehlo.call_count, 2)
            server.starttls.assert_called_once()
            self.assertIsInstance(
                server.starttls.call_args.kwargs.get("context"), ssl.SSLContext
            )
            server.login.assert_called_once_with("alerts@example.com", "app-password")
            server.send_message.assert_called_once()

    def test_auto_mode_port_465_uses_smtp_ssl_with_timeout(self):
        env = self._base_smtp_env(SMTP_PORT="465", SMTP_SECURITY="auto")
        with patch.dict(os.environ, env, clear=True), \
             patch("backend.notifier.smtplib.SMTP") as mock_smtp, \
             patch("backend.notifier.smtplib.SMTP_SSL") as mock_smtp_ssl:
            server = mock_smtp_ssl.return_value.__enter__.return_value

            ok = NotificationService._send_email_sync("Subject", "Body")

            self.assertTrue(ok)
            mock_smtp.assert_not_called()
            mock_smtp_ssl.assert_called_once()
            args, kwargs = mock_smtp_ssl.call_args
            self.assertEqual(args, ("smtp.example.com", 465))
            self.assertEqual(kwargs.get("timeout"), 10.0)
            self.assertIsInstance(kwargs.get("context"), ssl.SSLContext)
            server.login.assert_called_once_with("alerts@example.com", "app-password")
            server.send_message.assert_called_once()

    def test_explicit_security_modes_override_port_inference(self):
        self.assertEqual(resolve_smtp_transport(2525, "starttls"), "starttls")
        self.assertEqual(resolve_smtp_transport(2465, "ssl"), "ssl")

        env = self._base_smtp_env(SMTP_PORT="2525", SMTP_SECURITY="starttls", SMTP_TIMEOUT="7.5")
        with patch.dict(os.environ, env, clear=True), \
             patch("backend.notifier.smtplib.SMTP") as mock_smtp, \
             patch("backend.notifier.smtplib.SMTP_SSL") as mock_smtp_ssl:
            ok = NotificationService._send_email_sync("Subject", "Body")
            self.assertTrue(ok)
            mock_smtp.assert_called_once_with("smtp.example.com", 2525, timeout=7.5)
            mock_smtp_ssl.assert_not_called()

    def test_invalid_security_mode_logs_structured_error(self):
        env = self._base_smtp_env(SMTP_PORT="587", SMTP_SECURITY="plaintext")
        with patch.dict(os.environ, env, clear=True), \
             patch("backend.notifier.smtplib.SMTP") as mock_smtp, \
             self.assertLogs(notifier_module.logger, level="ERROR") as logs:
            ok = NotificationService._send_email_sync("Subject", "Body")

            self.assertFalse(ok)
            mock_smtp.assert_not_called()
            combined = "\n".join(logs.output)
            self.assertIn("smtp.example.com", combined)
            self.assertIn("587", combined)
            self.assertIn("plaintext", combined)

    def test_ambiguous_port_in_auto_mode_logs_structured_error(self):
        env = self._base_smtp_env(SMTP_PORT="2525", SMTP_SECURITY="auto")
        with patch.dict(os.environ, env, clear=True), \
             patch("backend.notifier.smtplib.SMTP") as mock_smtp, \
             patch("backend.notifier.smtplib.SMTP_SSL") as mock_smtp_ssl, \
             self.assertLogs(notifier_module.logger, level="ERROR") as logs:
            ok = NotificationService._send_email_sync("Subject", "Body")

            self.assertFalse(ok)
            mock_smtp.assert_not_called()
            mock_smtp_ssl.assert_not_called()
            combined = "\n".join(logs.output)
            self.assertIn("smtp.example.com", combined)
            self.assertIn("2525", combined)
            self.assertIn("auto", combined)

    def test_non_numeric_port_logs_structured_error(self):
        env = self._base_smtp_env(SMTP_PORT="abc", SMTP_SECURITY="auto")
        with patch.dict(os.environ, env, clear=True), \
             self.assertLogs(notifier_module.logger, level="ERROR") as logs:
            ok = NotificationService._send_email_sync("Subject", "Body")

            self.assertFalse(ok)
            combined = "\n".join(logs.output)
            self.assertIn("smtp.example.com", combined)
            self.assertIn("abc", combined)
            self.assertIn("auto", combined)

    def test_partial_missing_credentials_logs_structured_error(self):
        env = self._base_smtp_env(SMTP_PASSWORD="")
        with patch.dict(os.environ, env, clear=True), \
             self.assertLogs(notifier_module.logger, level="ERROR") as logs:
            ok = NotificationService._send_email_sync("Subject", "Body")

            self.assertFalse(ok)
            combined = "\n".join(logs.output)
            self.assertIn("smtp.example.com", combined)
            self.assertIn("587", combined)
            self.assertIn("auto", combined)
            self.assertIn("SMTP_PASSWORD", combined)

    def test_handshake_and_connection_failure_logs_structured_error(self):
        env = self._base_smtp_env(SMTP_PORT="587", SMTP_SECURITY="auto")
        with patch.dict(os.environ, env, clear=True), \
             patch("backend.notifier.smtplib.SMTP") as mock_smtp, \
             self.assertLogs(notifier_module.logger, level="ERROR") as logs:
            server = mock_smtp.return_value.__enter__.return_value
            server.starttls.side_effect = ssl.SSLError("TLS handshake failed")

            ok = NotificationService._send_email_sync("Subject", "Body")

            self.assertFalse(ok)
            combined = "\n".join(logs.output)
            self.assertIn("smtp.example.com", combined)
            self.assertIn("587", combined)
            self.assertIn("auto", combined)
            self.assertIn("SSLError", combined)

    def test_unconfigured_email_returns_false_without_connecting(self):
        with patch.dict(os.environ, {}, clear=True), \
             patch("backend.notifier.smtplib.SMTP") as mock_smtp, \
             patch("backend.notifier.smtplib.SMTP_SSL") as mock_smtp_ssl:
            ok = NotificationService._send_email_sync("Subject", "Body")
            self.assertFalse(ok)
            mock_smtp.assert_not_called()
            mock_smtp_ssl.assert_not_called()


class OutboundUrlResolutionTests(unittest.TestCase):
    def test_cloud_url_takes_precedence(self):
        url = resolve_outbound_video_url(
            cloud_url="https://abc.supabase.co/storage/v1/object/public/alert-videos/alert_1.mp4",
            video_filename="alert_1.mp4",
            public_base_url="https://sentry.example.com",
        )
        self.assertEqual(
            url,
            "https://abc.supabase.co/storage/v1/object/public/alert-videos/alert_1.mp4",
        )

    def test_public_base_url_joins_cleanly(self):
        self.assertEqual(
            resolve_outbound_video_url(
                cloud_url=None,
                video_filename="alert_123.mp4",
                public_base_url="https://sentry.example.com",
            ),
            "https://sentry.example.com/alerts/alert_123.mp4",
        )
        self.assertEqual(
            resolve_outbound_video_url(
                cloud_url=None,
                video_filename="alert_123.mp4",
                public_base_url="https://sentry.example.com/",
            ),
            "https://sentry.example.com/alerts/alert_123.mp4",
        )
        self.assertEqual(
            resolve_outbound_video_url(
                cloud_url=None,
                video_filename="alert_123.mp4",
                public_base_url="http://localhost:8000/",
            ),
            "http://localhost:8000/alerts/alert_123.mp4",
        )

    def test_unset_or_invalid_public_base_url_returns_none(self):
        for bad in ("", "   ", "/local", "sentry.example.com", "ftp://sentry.example.com", "https://"):
            self.assertIsNone(
                resolve_outbound_video_url(
                    cloud_url=None,
                    video_filename="alert_123.mp4",
                    public_base_url=bad,
                )
            )


class AlertManagerConsolidatedDispatchTests(unittest.TestCase):
    def setUp(self):
        self._orig_supabase = alert_manager_module.supabase
        alert_manager_module.supabase = None
        self._managers = []

    def tearDown(self):
        for manager in self._managers:
            manager.cancel_pending_timers()
        alert_manager_module.supabase = self._orig_supabase

    def _make_manager(self, **kwargs):
        mgr = AlertManager(**kwargs)
        self._managers.append(mgr)
        return mgr

    def test_clip_ready_sends_single_email_and_sms_with_public_base_url(self):
        ws_events = []
        dispatched = threading.Event()
        email_calls = []
        sms_calls = []

        mgr = self._make_manager(
            side_effects_enabled=True,
            notify_fallback_seconds=0.15,
            public_base_url="https://sentry.example.com",
        )
        mgr.register_callback(ws_events.append)

        def fake_email(subject, body):
            email_calls.append((subject, body))
            return True

        def fake_sms(body):
            sms_calls.append(body)
            dispatched.set()
            return True

        with patch.object(NotificationService, "_send_email_sync", side_effect=fake_email), \
             patch.object(NotificationService, "_send_sms_sync", side_effect=fake_sms):
            alert = mgr.try_add_alert(
                person_id=7,
                confidence=0.91,
                camera_id="CAM_01",
                description="Concealed item",
            )
            self.assertIsNotNone(alert)
            # Immediate WebSocket push, zero outbound notifications yet.
            self.assertEqual(len(ws_events), 1)
            self.assertEqual(ws_events[0]["id"], alert.id)
            self.assertEqual(len(email_calls), 0)
            self.assertEqual(len(sms_calls), 0)

            filename = f"alert_{alert.id}.mp4"
            mgr.notify_video_ready(alert.id, filename)
            self.assertTrue(dispatched.wait(timeout=2.0))

            # Wait past fallback timeout to verify timer was cancelled and no second send occurs.
            time.sleep(0.25)

            self.assertEqual(len(email_calls), 1)
            self.assertEqual(len(sms_calls), 1)
            expected_url = f"https://sentry.example.com/alerts/{filename}"
            self.assertIn(expected_url, email_calls[0][1])
            self.assertIn(expected_url, sms_calls[0])

            # In-app WebSocket update still receives the local relative path.
            self.assertEqual(len(ws_events), 2)
            self.assertEqual(ws_events[1]["type"], "alert_video_ready")
            self.assertEqual(ws_events[1]["video_url"], f"/alerts/{filename}")

    def test_local_mode_without_public_base_url_omits_relative_path_and_points_to_dashboard(self):
        ws_events = []
        dispatched = threading.Event()
        email_calls = []
        sms_calls = []

        mgr = self._make_manager(
            side_effects_enabled=True,
            notify_fallback_seconds=1.0,
            public_base_url="",
        )
        mgr.register_callback(ws_events.append)

        def fake_email(subject, body):
            email_calls.append((subject, body))
            return True

        def fake_sms(body):
            sms_calls.append(body)
            dispatched.set()
            return True

        with patch.object(NotificationService, "_send_email_sync", side_effect=fake_email), \
             patch.object(NotificationService, "_send_sms_sync", side_effect=fake_sms):
            alert = mgr.try_add_alert(
                person_id=8,
                confidence=0.88,
                camera_id="CAM_02",
                description="Concealed item",
            )
            filename = f"alert_{alert.id}.mp4"
            mgr.notify_video_ready(alert.id, filename)
            self.assertTrue(dispatched.wait(timeout=2.0))

            self.assertEqual(len(email_calls), 1)
            self.assertEqual(len(sms_calls), 1)
            self.assertNotIn(f"/alerts/{filename}", email_calls[0][1])
            self.assertNotIn(f"/alerts/{filename}", sms_calls[0])
            self.assertIn("live dashboard", email_calls[0][1].lower())
            self.assertIn("live dashboard", sms_calls[0].lower())
            # In-app WebSocket still gets relative path for local playback.
            self.assertEqual(ws_events[1]["video_url"], f"/alerts/{filename}")

    def test_fallback_timer_fires_once_and_late_clip_sends_zero_additional_alerts(self):
        ws_events = []
        dispatched = threading.Event()
        email_calls = []
        sms_calls = []

        mgr = self._make_manager(
            side_effects_enabled=True,
            notify_fallback_seconds=0.05,
            public_base_url="https://sentry.example.com",
        )
        mgr.register_callback(ws_events.append)

        def fake_email(subject, body):
            email_calls.append((subject, body))
            return True

        def fake_sms(body):
            sms_calls.append(body)
            dispatched.set()
            return True

        with patch.object(NotificationService, "_send_email_sync", side_effect=fake_email), \
             patch.object(NotificationService, "_send_sms_sync", side_effect=fake_sms):
            alert = mgr.try_add_alert(
                person_id=9,
                confidence=0.95,
                camera_id="CAM_03",
                description="Concealed item",
            )
            self.assertTrue(dispatched.wait(timeout=2.0))
            self.assertEqual(len(email_calls), 1)
            self.assertEqual(len(sms_calls), 1)
            self.assertNotIn("/alerts/", email_calls[0][1])
            self.assertIn("live dashboard", email_calls[0][1].lower())

            # Late clip finishes after fallback already fired.
            filename = f"alert_{alert.id}.mp4"
            mgr.notify_video_ready(alert.id, filename)
            time.sleep(0.1)

            # Dashboard gets updated, but zero additional outbound messages are sent.
            self.assertEqual(len(ws_events), 2)
            self.assertEqual(ws_events[1]["type"], "alert_video_ready")
            self.assertEqual(ws_events[1]["video_url"], f"/alerts/{filename}")
            self.assertEqual(len(email_calls), 1)
            self.assertEqual(len(sms_calls), 1)

    def test_duplicate_notify_video_ready_only_dispatches_once(self):
        dispatched = threading.Event()
        calls = []

        mgr = self._make_manager(
            side_effects_enabled=True,
            notify_fallback_seconds=1.0,
            public_base_url="https://sentry.example.com",
        )

        def fake_dispatch(alert_dict, video_url=None):
            calls.append((alert_dict["id"], video_url))
            dispatched.set()
            return {"email": True, "sms": True}

        with patch.object(
            NotificationService, "send_alert_notification_sync", side_effect=fake_dispatch
        ):
            alert = mgr.try_add_alert(10, 0.85, "CAM_04", "Concealed item")
            filename = f"alert_{alert.id}.mp4"
            mgr.notify_video_ready(alert.id, filename)
            mgr.notify_video_ready(alert.id, filename)
            self.assertTrue(dispatched.wait(timeout=2.0))
            time.sleep(0.05)

            self.assertEqual(len(calls), 1)

    def test_side_effects_disabled_never_starts_timer_or_sends_notifications(self):
        ws_events = []
        mgr = self._make_manager(
            side_effects_enabled=False,
            notify_fallback_seconds=0.05,
            public_base_url="https://sentry.example.com",
        )
        mgr.register_callback(ws_events.append)

        with patch.object(
            NotificationService, "send_alert_notification_sync"
        ) as mock_dispatch:
            alert = mgr.try_add_alert(11, 0.9, "CAM_05", "Benchmark alert")
            self.assertIsNotNone(alert)
            self.assertEqual(len(mgr._dispatch_states), 0)
            mgr.notify_video_ready(alert.id, f"alert_{alert.id}.mp4")
            time.sleep(0.1)

            mock_dispatch.assert_not_called()
            # WebSocket notifications still work in benchmark/eval mode.
            self.assertEqual(len(ws_events), 2)


if __name__ == "__main__":
    unittest.main()
