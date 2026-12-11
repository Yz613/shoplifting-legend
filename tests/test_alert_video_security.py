import asyncio
import importlib
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"


def _ensure_optional_import_stubs():
    """Install minimal stubs only when optional runtime deps are absent locally."""
    if "dotenv" not in sys.modules:
        try:
            importlib.import_module("dotenv")
        except ImportError:
            dotenv_stub = types.ModuleType("dotenv")
            dotenv_stub.load_dotenv = lambda *args, **kwargs: None
            sys.modules["dotenv"] = dotenv_stub

    if "numpy" not in sys.modules:
        try:
            importlib.import_module("numpy")
        except ImportError:
            numpy_stub = types.ModuleType("numpy")
            numpy_stub.ndarray = object
            sys.modules["numpy"] = numpy_stub

    if "cv2" not in sys.modules:
        try:
            importlib.import_module("cv2")
        except ImportError:
            sys.modules["cv2"] = types.ModuleType("cv2")


def _load_backend_app():
    """Import backend/app.py cleanly even when heavy ML/OAuth deps are absent locally."""
    _ensure_optional_import_stubs()
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))

    # Avoid importing heavy torch/ultralytics models when testing HTTP clip headers.
    if "detector" not in sys.modules:
        try:
            importlib.import_module("detector")
        except ImportError:
            detector_stub = types.ModuleType("detector")

            class _DummyDetector:
                pass

            detector_stub.Detector = _DummyDetector
            sys.modules["detector"] = detector_stub

    if "uvicorn.middleware.proxy_headers" not in sys.modules:
        try:
            importlib.import_module("uvicorn.middleware.proxy_headers")
        except ImportError:
            from starlette.middleware.base import BaseHTTPMiddleware

            class _DummyProxyHeadersMiddleware(BaseHTTPMiddleware):
                def __init__(self, app, trusted_hosts="*"):
                    super().__init__(app)

                async def dispatch(self, request, call_next):
                    return await call_next(request)

            uvicorn_pkg = sys.modules.setdefault("uvicorn", types.ModuleType("uvicorn"))
            mw_pkg = sys.modules.setdefault("uvicorn.middleware", types.ModuleType("uvicorn.middleware"))
            ph_mod = types.ModuleType("uvicorn.middleware.proxy_headers")
            ph_mod.ProxyHeadersMiddleware = _DummyProxyHeadersMiddleware
            uvicorn_pkg.middleware = mw_pkg
            mw_pkg.proxy_headers = ph_mod
            sys.modules["uvicorn.middleware.proxy_headers"] = ph_mod

    if "authlib.integrations.starlette_client" not in sys.modules:
        try:
            importlib.import_module("authlib.integrations.starlette_client")
        except ImportError:
            class _DummyOAuth:
                def register(self, *args, **kwargs):
                    return None

            authlib_pkg = sys.modules.setdefault("authlib", types.ModuleType("authlib"))
            int_pkg = sys.modules.setdefault("authlib.integrations", types.ModuleType("authlib.integrations"))
            sc_mod = types.ModuleType("authlib.integrations.starlette_client")
            sc_mod.OAuth = _DummyOAuth
            authlib_pkg.integrations = int_pkg
            int_pkg.starlette_client = sc_mod
            sys.modules["authlib.integrations.starlette_client"] = sc_mod

    if "starlette.middleware.sessions" in sys.modules:
        pass
    else:
        try:
            import itsdangerous  # noqa: F401
        except ImportError:
            itsdangerous_stub = types.ModuleType("itsdangerous")
            itsdangerous_exc = types.ModuleType("itsdangerous.exc")
            itsdangerous_exc.BadSignature = Exception
            itsdangerous_stub.BadSignature = Exception
            itsdangerous_stub.exc = itsdangerous_exc

            class _DummyTimestampSigner:
                def __init__(self, *args, **kwargs):
                    pass

                def sign(self, value):
                    return value if isinstance(value, bytes) else str(value).encode()

                def unsign(self, value, max_age=None):
                    return value if isinstance(value, bytes) else str(value).encode()

            itsdangerous_stub.TimestampSigner = _DummyTimestampSigner
            sys.modules["itsdangerous"] = itsdangerous_stub
            sys.modules["itsdangerous.exc"] = itsdangerous_exc

    return importlib.import_module("app")


_ensure_optional_import_stubs()
from backend import alert_manager as alert_manager_mod  # noqa: E402
from backend.alert_manager import Alert, AlertManager, resolve_alert_video_url  # noqa: E402
from backend.notifier import NotificationService  # noqa: E402


class _FakeStorageBucket:
    def __init__(self, signed_url_fn=None, raise_on_sign=False):
        self.uploads = []
        self.signed_calls = []
        self.public_url_calls = []
        self._signed_url_fn = signed_url_fn or (
            lambda filename, ttl: {
                "signedURL": f"https://example.supabase.co/storage/v1/object/sign/alert-videos/{filename}?token=sig-{ttl}"
            }
        )
        self._raise_on_sign = raise_on_sign

    def upload(self, filename, data, file_options=None):
        self.uploads.append((filename, data, file_options))
        return {"Key": f"alert-videos/{filename}"}

    def create_signed_url(self, filename, expires_in):
        self.signed_calls.append((filename, expires_in))
        if self._raise_on_sign:
            raise RuntimeError("sign failed")
        return self._signed_url_fn(filename, expires_in)

    def get_public_url(self, filename):
        self.public_url_calls.append(filename)
        raise AssertionError("get_public_url must not be called for private alert videos")


class _FakeQuery:
    def __init__(self, table_rows=None):
        self.table_rows = table_rows or []
        self.updates = []
        self._pending_update = None

    def select(self, *args, **kwargs):
        return self

    def eq(self, col, val):
        if self._pending_update is not None:
            self.updates.append((col, val, self._pending_update))
            self._pending_update = None
        return self

    def order(self, *args, **kwargs):
        return self

    def limit(self, *args, **kwargs):
        return self

    def update(self, payload):
        self._pending_update = payload
        return self

    def execute(self):
        return types.SimpleNamespace(data=self.table_rows)


class _FakeSupabase:
    def __init__(self, bucket: _FakeStorageBucket, rows=None):
        self._bucket = bucket
        self.query = _FakeQuery(rows)
        self.storage = types.SimpleNamespace(from_=self._from_bucket)

    def _from_bucket(self, name):
        assert name == "alert-videos"
        return self._bucket

    def table(self, name):
        assert name == "alerts"
        return self.query


class _ImmediateThread:
    def __init__(self, target=None, args=(), kwargs=None, daemon=None):
        self._target = target
        self._args = args
        self._kwargs = kwargs or {}

    def start(self):
        if self._target:
            self._target(*self._args, **self._kwargs)


class AlertVideoSecurityTests(unittest.TestCase):
    def test_notify_video_ready_stores_filename_broadcasts_signed_url_and_redacts_notifications(self):
        bucket = _FakeStorageBucket()
        fake_sb = _FakeSupabase(bucket)

        with tempfile.TemporaryDirectory() as tmpdir:
            alerts_dir = Path(tmpdir)
            clip_name = "alert_clip_123.mp4"
            (alerts_dir / clip_name).write_bytes(b"fake-mp4-bytes")

            manager = AlertManager(side_effects_enabled=True)
            alert = Alert(
                id="alert-123",
                person_id=7,
                timestamp=1700000000.0,
                confidence=0.92,
                camera_id="CAM-01",
                description="Concealment detected",
            )
            manager._alerts.appendleft(alert)

            broadcasts = []
            manager.register_callback(broadcasts.append)

            sent_emails = []
            sent_sms = []

            with (
                patch.object(alert_manager_mod, "supabase", fake_sb),
                patch.object(alert_manager_mod, "ALERTS_DIR", alerts_dir),
                patch.object(alert_manager_mod.NotificationService, "_send_email_sync", side_effect=lambda s, b: sent_emails.append((s, b))),
                patch.object(alert_manager_mod.NotificationService, "_send_sms_sync", side_effect=lambda b: sent_sms.append(b)),
                patch.object(threading, "Thread", _ImmediateThread),
                patch.dict(os.environ, {"ALERT_VIDEO_URL_TTL_SECONDS": "180", "APP_BASE_URL": "https://guard.example.com/"}, clear=False),
            ):
                manager.notify_video_ready("alert-123", clip_name)

            # Uploaded to private bucket without ever calling get_public_url
            self.assertEqual(len(bucket.uploads), 1)
            self.assertEqual(bucket.uploads[0][0], clip_name)
            self.assertEqual(bucket.public_url_calls, [])

            # Signed URL requested with configured TTL
            self.assertEqual(bucket.signed_calls, [(clip_name, 180)])

            # Database row stores the object filename, not a public or signed URL
            self.assertEqual(fake_sb.query.updates, [("id", "alert-123", {"video_url": clip_name})])

            # Authenticated WebSocket receives playable signed URL
            expected_signed = f"https://example.supabase.co/storage/v1/object/sign/alert-videos/{clip_name}?token=sig-180"
            self.assertEqual(len(broadcasts), 1)
            self.assertEqual(broadcasts[0]["type"], "alert_video_ready")
            self.assertEqual(broadcasts[0]["video_url"], expected_signed)
            self.assertEqual(alert.video_url, expected_signed)

            # Outbound email and SMS omit all direct video links and point to dashboard
            self.assertEqual(len(sent_emails), 1)
            self.assertEqual(len(sent_sms), 1)
            email_body = sent_emails[0][1]
            sms_body = sent_sms[0]
            for body in (email_body, sms_body):
                self.assertNotIn(expected_signed, body)
                self.assertNotIn(clip_name, body)
                self.assertNotIn("/alerts/", body)
                self.assertIn("https://guard.example.com", body)
                self.assertIn("Sign in to the dashboard", body)

    def test_get_recent_and_get_history_sign_filenames_and_legacy_public_urls(self):
        bucket = _FakeStorageBucket()
        rows = [
            {
                "id": "a1",
                "timestamp": "2026-01-01T12:00:00Z",
                "confidence": 0.88,
                "camera_id": "CAM-01",
                "description": "New stored filename",
                "video_url": "clip_new.mp4",
                "status": "active",
            },
            {
                "id": "a2",
                "timestamp": "2026-01-01T11:55:00Z",
                "confidence": 0.91,
                "camera_id": "CAM-02",
                "description": "Legacy public URL",
                "video_url": "https://proj.supabase.co/storage/v1/object/public/alert-videos/legacy_clip.mp4?download=",
                "status": "archived",
            },
        ]
        fake_sb = _FakeSupabase(bucket, rows=rows)
        manager = AlertManager(side_effects_enabled=False)

        with (
            patch.object(alert_manager_mod, "supabase", fake_sb),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("ALERT_VIDEO_URL_TTL_SECONDS", None)
            recent = manager.get_recent(limit=10)
            history = manager.get_history(limit=10)

        self.assertEqual(
            recent[0]["video_url"],
            "https://example.supabase.co/storage/v1/object/sign/alert-videos/clip_new.mp4?token=sig-300",
        )
        self.assertEqual(
            recent[1]["video_url"],
            "https://example.supabase.co/storage/v1/object/sign/alert-videos/legacy_clip.mp4?token=sig-300",
        )
        self.assertEqual(
            history[0]["video_url"],
            "https://example.supabase.co/storage/v1/object/sign/alert-videos/clip_new.mp4?token=sig-300",
        )
        self.assertEqual(
            history[1]["video_url"],
            "https://example.supabase.co/storage/v1/object/sign/alert-videos/legacy_clip.mp4?token=sig-300",
        )

    def test_resolve_video_url_falls_back_to_local_clip_when_signing_fails_or_unconfigured(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            alerts_dir = Path(tmpdir)
            (alerts_dir / "local_clip.mp4").write_bytes(b"mp4")

            failing_bucket = _FakeStorageBucket(raise_on_sign=True)
            fake_sb = _FakeSupabase(failing_bucket)

            with (
                patch.object(alert_manager_mod, "ALERTS_DIR", alerts_dir),
                patch.object(alert_manager_mod, "supabase", fake_sb),
            ):
                self.assertEqual(resolve_alert_video_url("local_clip.mp4"), "/alerts/local_clip.mp4")
                self.assertEqual(
                    resolve_alert_video_url("https://proj.supabase.co/storage/v1/object/public/alert-videos/local_clip.mp4"),
                    "/alerts/local_clip.mp4",
                )
                self.assertIsNone(resolve_alert_video_url("missing_clip.mp4"))

            with (
                patch.object(alert_manager_mod, "ALERTS_DIR", alerts_dir),
                patch.object(alert_manager_mod, "supabase", None),
            ):
                self.assertEqual(resolve_alert_video_url("local_clip.mp4"), "/alerts/local_clip.mp4")
                self.assertIsNone(resolve_alert_video_url("missing_clip.mp4"))

    def test_outbound_notifications_omit_video_url_in_alert_manager_and_notifier(self):
        manager = AlertManager(side_effects_enabled=True)
        secret_url = "https://example.supabase.co/storage/v1/object/sign/alert-videos/secret.mp4?token=abc"
        alert = Alert(
            id="alert-999",
            person_id=4,
            timestamp=1700000000.0,
            confidence=0.85,
            camera_id="CAM-09",
            description="Shelf sweep",
            video_url=secret_url,
        )

        sent_emails = []
        sent_sms = []

        with (
            patch.object(alert_manager_mod.NotificationService, "_send_email_sync", side_effect=lambda s, b: sent_emails.append((s, b))),
            patch.object(alert_manager_mod.NotificationService, "_send_sms_sync", side_effect=lambda b: sent_sms.append(b)),
            patch.dict(os.environ, {"APP_BASE_URL": ""}, clear=False),
        ):
            manager._send_notification_sync(alert)

        self.assertEqual(len(sent_emails), 1)
        self.assertEqual(len(sent_sms), 1)
        for body in (sent_emails[0][1], sent_sms[0]):
            self.assertNotIn(secret_url, body)
            self.assertNotIn("secret.mp4", body)
            self.assertIn("Sign in to the dashboard to review this alert.", body)

        # Also test NotificationService.send_alert_notification directly
        notifier_emails = []
        notifier_sms = []
        with (
            patch("backend.notifier.twilio_client", MagicMock()),
            patch("backend.notifier.ALERT_TARGET_PHONE", "+15551234567"),
            patch("backend.notifier.SMTP_USERNAME", "sender@example.com"),
            patch("backend.notifier.ALERT_TARGET_EMAIL", "ops@example.com"),
            patch.object(NotificationService, "_send_email_sync", side_effect=lambda s, b: notifier_emails.append((s, b))),
            patch.object(NotificationService, "_send_sms_sync", side_effect=lambda b: notifier_sms.append(b)),
            patch.dict(os.environ, {"APP_BASE_URL": "https://dashboard.example.com"}, clear=False),
        ):
            asyncio.run(
                NotificationService.send_alert_notification(
                    {"camera_id": "CAM-09", "confidence": 0.9, "description": "Concealed item"},
                    video_url=secret_url,
                )
            )

        self.assertEqual(len(notifier_emails), 1)
        self.assertEqual(len(notifier_sms), 1)
        for body in (notifier_emails[0][1], notifier_sms[0]):
            self.assertNotIn(secret_url, body)
            self.assertNotIn("secret.mp4", body)
            self.assertIn("https://dashboard.example.com", body)

    def test_serve_alert_clip_sets_private_no_store_cache_header_and_requires_auth(self):
        app_mod = _load_backend_app()

        with tempfile.TemporaryDirectory() as tmpdir:
            alerts_dir = Path(tmpdir)
            clip_path = alerts_dir / "clip.mp4"
            clip_path.write_bytes(b"mp4-content")

            with patch.object(app_mod, "ALERTS_DIR", alerts_dir):
                response = asyncio.run(
                    app_mod.serve_alert_clip("clip.mp4", user={"email": "staff@example.com"})
                )

            self.assertEqual(response.headers.get("cache-control"), "private, no-store")
            self.assertEqual(response.headers.get("accept-ranges"), "bytes")

            # Verify require_auth dependency rejects unauthenticated requests
            fake_request = types.SimpleNamespace(session={})
            with self.assertRaises(app_mod.HTTPException) as ctx:
                app_mod.require_auth(fake_request)
            self.assertEqual(ctx.exception.status_code, 401)


if __name__ == "__main__":
    unittest.main()
