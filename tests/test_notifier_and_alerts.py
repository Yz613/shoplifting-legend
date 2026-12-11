import asyncio
import importlib
import os
import threading
import unittest
from unittest.mock import MagicMock, patch

from backend import alert_manager as alert_manager_module
from backend import notifier as notifier_module
from backend.alert_manager import AlertManager
from backend.notifier import (
    BRAND_NAME,
    DEFAULT_SMTP_TIMEOUT,
    NotificationService,
    resolve_external_video_url,
    resolve_smtp_config,
)


class SMTPTransportAndConfigTests(unittest.TestCase):
    def _base_smtp_env(self, **overrides):
        env = {
            "SMTP_SERVER": "smtp.example.com",
            "SMTP_PORT": "587",
            "SMTP_SECURITY": "auto",
            "SMTP_USERNAME": "alerts@example.com",
            "SMTP_PASSWORD": "secret-password",
            "ALERT_TARGET_EMAIL": "security@example.com",
        }
        env.update(overrides)
        return env

    def test_default_port_587_auto_uses_starttls_with_timeout(self):
        env = self._base_smtp_env()
        with patch.dict(os.environ, env, clear=True), \
             patch("backend.notifier.smtplib.SMTP") as mock_smtp, \
             patch("backend.notifier.smtplib.SMTP_SSL") as mock_smtp_ssl:
            server = mock_smtp.return_value.__enter__.return_value

            ok = NotificationService._send_email_sync("Subject", "Body")

            self.assertTrue(ok)
            mock_smtp.assert_called_once_with(
                "smtp.example.com",
                587,
                timeout=DEFAULT_SMTP_TIMEOUT,
            )
            mock_smtp_ssl.assert_not_called()
            self.assertEqual(server.ehlo.call_count, 2)
            server.starttls.assert_called_once()
            server.login.assert_called_once_with("alerts@example.com", "secret-password")
            server.send_message.assert_called_once()

    def test_port_465_auto_uses_smtp_ssl_with_timeout(self):
        env = self._base_smtp_env(SMTP_PORT="465", SMTP_SECURITY="auto", SMTP_TIMEOUT="10")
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
            self.assertEqual(kwargs["timeout"], 10.0)
            self.assertIn("context", kwargs)
            server.login.assert_called_once_with("alerts@example.com", "secret-password")
            server.send_message.assert_called_once()

    def test_explicit_security_overrides_port_heuristic(self):
        cfg_ssl_on_587 = resolve_smtp_config(
            self._base_smtp_env(SMTP_PORT="587", SMTP_SECURITY="ssl")
        )
        self.assertIsNone(cfg_ssl_on_587.error)
        self.assertEqual(cfg_ssl_on_587.transport, "ssl")

        cfg_starttls_on_465 = resolve_smtp_config(
            self._base_smtp_env(SMTP_PORT="465", SMTP_SECURITY="starttls")
        )
        self.assertIsNone(cfg_starttls_on_465.error)
        self.assertEqual(cfg_starttls_on_465.transport, "starttls")

    def test_invalid_port_logs_error_and_skips_email_without_crashing(self):
        for bad_port in ("not-a-port", "0", "70000", "-5"):
            with self.subTest(bad_port=bad_port):
                env = self._base_smtp_env(SMTP_PORT=bad_port)
                with patch.dict(os.environ, env, clear=True), \
                     patch("backend.notifier.smtplib.SMTP") as mock_smtp, \
                     patch("backend.notifier.smtplib.SMTP_SSL") as mock_smtp_ssl, \
                     self.assertLogs("backend.notifier", level="ERROR") as logs:
                    ok = NotificationService._send_email_sync("Subject", "Body")

                self.assertFalse(ok)
                mock_smtp.assert_not_called()
                mock_smtp_ssl.assert_not_called()
                self.assertTrue(any("Invalid SMTP_PORT" in line for line in logs.output))

    def test_invalid_security_logs_error_and_skips_email(self):
        env = self._base_smtp_env(SMTP_SECURITY="invalid-mode")
        with patch.dict(os.environ, env, clear=True), \
             patch("backend.notifier.smtplib.SMTP") as mock_smtp, \
             patch("backend.notifier.smtplib.SMTP_SSL") as mock_smtp_ssl, \
             self.assertLogs("backend.notifier", level="ERROR") as logs:
            ok = NotificationService._send_email_sync("Subject", "Body")

        self.assertFalse(ok)
        mock_smtp.assert_not_called()
        mock_smtp_ssl.assert_not_called()
        self.assertTrue(any("Invalid SMTP_SECURITY" in line for line in logs.output))

    def test_module_import_does_not_crash_with_bad_smtp_env(self):
        env = self._base_smtp_env(SMTP_PORT="abc", SMTP_SECURITY="bogus")
        with patch.dict(os.environ, env, clear=True), \
             self.assertLogs("backend.notifier", level="ERROR") as logs:
            reloaded = importlib.reload(notifier_module)

        self.assertIsNone(reloaded.SMTP_PORT)
        self.assertTrue(any("SMTP configuration error" in line for line in logs.output))

        # Restore clean module state after reload test
        with patch.dict(os.environ, {}, clear=True):
            importlib.reload(notifier_module)


class FormattingAndLinkResolutionTests(unittest.TestCase):
    def setUp(self):
        self.sample_alert = {
            "id": "alert-123",
            "camera_id": "CAM_AISLE_4",
            "confidence": 0.91,
            "description": "Suspected concealment detected.",
        }

    def test_cloud_url_is_preserved_verbatim(self):
        cloud_url = "https://xyz.supabase.co/storage/v1/object/public/alert-videos/alert_123.mp4"
        subject, body = NotificationService.format_alert_message(
            self.sample_alert,
            video_url=cloud_url,
        )
        self.assertIn(BRAND_NAME, subject)
        self.assertIn(BRAND_NAME, body)
        self.assertNotIn("SentryAI", subject)
        self.assertNotIn("SENTRY-AI", body)
        self.assertIn(cloud_url, body)

    def test_relative_url_uses_public_base_url_when_configured(self):
        with patch.dict(os.environ, {"PUBLIC_BASE_URL": "https://guard.example.com/"}, clear=True):
            resolved = resolve_external_video_url("/alerts/alert_123.mp4")
            subject, body = NotificationService.format_alert_message(
                self.sample_alert,
                video_url="/alerts/alert_123.mp4",
            )

        self.assertEqual(resolved, "https://guard.example.com/alerts/alert_123.mp4")
        self.assertIn("https://guard.example.com/alerts/alert_123.mp4", body)
        self.assertIn(BRAND_NAME, subject)

    def test_relative_url_omitted_and_points_to_dashboard_without_public_base_url(self):
        with patch.dict(os.environ, {}, clear=True):
            resolved = resolve_external_video_url("/alerts/alert_123.mp4")
            subject, body = NotificationService.format_alert_message(
                self.sample_alert,
                video_url="/alerts/alert_123.mp4",
            )

        self.assertIsNone(resolved)
        self.assertNotIn("/alerts/alert_123.mp4", body)
        self.assertIn("dashboard", body.lower())
        self.assertIn(BRAND_NAME, subject)
        self.assertIn(BRAND_NAME, body)
        self.assertNotIn("SentryAI", subject)
        self.assertNotIn("SENTRY-AI", body)

    def test_async_send_alert_notification_uses_shared_formatter(self):
        env = {
            "SMTP_SERVER": "smtp.example.com",
            "SMTP_PORT": "587",
            "SMTP_SECURITY": "auto",
            "SMTP_USERNAME": "alerts@example.com",
            "SMTP_PASSWORD": "secret",
            "ALERT_TARGET_EMAIL": "security@example.com",
            "PUBLIC_BASE_URL": "https://guard.example.com",
        }
        with patch.dict(os.environ, env, clear=True), \
             patch.object(NotificationService, "_send_email_sync", return_value=True) as mock_email, \
             patch.object(NotificationService, "_send_sms_sync", return_value=True) as mock_sms:
            asyncio.run(
                NotificationService.send_alert_notification(
                    self.sample_alert,
                    video_url="/alerts/clip.mp4",
                )
            )

        mock_sms.assert_not_called()  # Twilio not configured
        mock_email.assert_called_once()
        subject, body = mock_email.call_args[0]
        self.assertIn(BRAND_NAME, subject)
        self.assertIn("https://guard.example.com/alerts/clip.mp4", body)
        self.assertNotIn("SentryAI", subject)
        self.assertNotIn("SENTRY-AI", body)


class AlertManagerDeduplicationTests(unittest.TestCase):
    def test_normal_flow_sends_one_sms_and_one_email_with_resolved_link(self):
        sms_done = threading.Event()
        email_done = threading.Event()
        sms_calls = []
        email_calls = []
        ws_events = []

        def fake_sms(body):
            sms_calls.append(body)
            sms_done.set()
            return True

        def fake_email(subject, body):
            email_calls.append((subject, body))
            email_done.set()
            return True

        manager = AlertManager(side_effects_enabled=True, email_fallback_delay_seconds=5.0)
        manager.register_callback(ws_events.append)

        with patch.object(alert_manager_module, "supabase", None), \
             patch.dict(os.environ, {"PUBLIC_BASE_URL": "https://guard.example.com"}, clear=True), \
             patch.object(alert_manager_module.NotificationService, "_send_sms_sync", side_effect=fake_sms), \
             patch.object(alert_manager_module.NotificationService, "_send_email_sync", side_effect=fake_email):
            alert = manager.try_add_alert(
                person_id=7,
                confidence=0.88,
                camera_id="CAM_01",
                description="Concealment suspected",
            )
            self.assertIsNotNone(alert)
            self.assertTrue(sms_done.wait(timeout=2.0))
            self.assertEqual(len(sms_calls), 1)
            self.assertEqual(len(email_calls), 0)

            # Video clip finishes encoding
            manager.notify_video_ready(alert.id, f"alert_{alert.id}.mp4")
            self.assertTrue(email_done.wait(timeout=2.0))

            # Repeated notify_video_ready must not dispatch duplicate email or SMS
            manager.notify_video_ready(alert.id, f"alert_{alert.id}.mp4")

        self.assertEqual(len(sms_calls), 1)
        self.assertEqual(len(email_calls), 1)
        self.assertNotIn(alert.id, manager._email_fallback_timers)

        # Same-origin relative path is preserved on the alert and WebSocket payload
        self.assertEqual(alert.video_url, f"/alerts/alert_{alert.id}.mp4")
        video_ready_events = [e for e in ws_events if e.get("type") == "alert_video_ready"]
        self.assertGreaterEqual(len(video_ready_events), 1)
        self.assertEqual(video_ready_events[0]["video_url"], f"/alerts/alert_{alert.id}.mp4")

        # Outbound email uses absolute PUBLIC_BASE_URL and ShopliftGuard AI branding
        email_subject, email_body = email_calls[0]
        self.assertIn(BRAND_NAME, email_subject)
        self.assertIn(f"https://guard.example.com/alerts/alert_{alert.id}.mp4", email_body)
        self.assertNotIn("SentryAI", email_subject)
        self.assertNotIn("SENTRY-AI", email_body)
        self.assertNotIn("SENTRY-AI", sms_calls[0])
        self.assertIn(BRAND_NAME, sms_calls[0])

        # Internal dispatch flags are not leaked in alert.to_dict()
        payload = alert.to_dict()
        self.assertNotIn("email_sent", payload)
        self.assertNotIn("sms_sent", payload)

    def test_fallback_timer_sends_one_email_when_video_never_ready_and_blocks_late_duplicate(self):
        sms_done = threading.Event()
        email_done = threading.Event()
        sms_calls = []
        email_calls = []
        ws_events = []

        def fake_sms(body):
            sms_calls.append(body)
            sms_done.set()
            return True

        def fake_email(subject, body):
            email_calls.append((subject, body))
            email_done.set()
            return True

        manager = AlertManager(side_effects_enabled=True, email_fallback_delay_seconds=0.05)
        manager.register_callback(ws_events.append)

        with patch.object(alert_manager_module, "supabase", None), \
             patch.dict(os.environ, {}, clear=True), \
             patch.object(alert_manager_module.NotificationService, "_send_sms_sync", side_effect=fake_sms), \
             patch.object(alert_manager_module.NotificationService, "_send_email_sync", side_effect=fake_email):
            alert = manager.try_add_alert(
                person_id=12,
                confidence=0.92,
                camera_id="CAM_02",
                description="Item placed into bag",
            )
            self.assertIsNotNone(alert)
            self.assertTrue(sms_done.wait(timeout=2.0))
            self.assertTrue(email_done.wait(timeout=2.0))

            # Late notify_video_ready still updates video_url and WS, but does not resend email/SMS
            manager.notify_video_ready(alert.id, f"alert_{alert.id}.mp4")

        self.assertEqual(len(sms_calls), 1)
        self.assertEqual(len(email_calls), 1)
        email_subject, email_body = email_calls[0]
        self.assertIn(BRAND_NAME, email_subject)
        self.assertIn("dashboard", email_body.lower())
        self.assertNotIn("/alerts/", email_body)
        self.assertEqual(alert.video_url, f"/alerts/alert_{alert.id}.mp4")
        self.assertTrue(any(e.get("type") == "alert_video_ready" for e in ws_events))

    def test_without_public_base_url_or_cloud_storage_relative_link_is_omitted_from_email(self):
        email_done = threading.Event()
        email_calls = []

        def fake_email(subject, body):
            email_calls.append((subject, body))
            email_done.set()
            return True

        manager = AlertManager(side_effects_enabled=True, email_fallback_delay_seconds=5.0)
        with patch.object(alert_manager_module, "supabase", None), \
             patch.dict(os.environ, {}, clear=True), \
             patch.object(alert_manager_module.NotificationService, "_send_sms_sync", return_value=True), \
             patch.object(alert_manager_module.NotificationService, "_send_email_sync", side_effect=fake_email):
            alert = manager.try_add_alert(
                person_id=42,
                confidence=0.80,
                camera_id="CAM_03",
                description="Suspicious exit",
            )
            self.assertIsNotNone(alert)
            manager.notify_video_ready(alert.id, f"alert_{alert.id}.mp4")
            self.assertTrue(email_done.wait(timeout=2.0))

        self.assertEqual(len(email_calls), 1)
        _, email_body = email_calls[0]
        self.assertNotIn(f"/alerts/alert_{alert.id}.mp4", email_body)
        self.assertIn("dashboard", email_body.lower())
        self.assertEqual(alert.video_url, f"/alerts/alert_{alert.id}.mp4")


if __name__ == "__main__":
    unittest.main()
