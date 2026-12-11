import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import backend.app as app_module
from backend.alert_manager import AlertManager
from backend.notifier import NotificationService


class _FakeStorageBucket:
    def __init__(self, bucket_name: str):
        self.bucket_name = bucket_name
        self.uploaded = []
        self.signed_requests = []
        self.public_url_called = False
        self.existing_objects = set()

    def upload(self, path, data, file_options=None):
        self.uploaded.append((path, len(data), file_options))
        self.existing_objects.add(path)
        return {"path": path}

    def get_public_url(self, path):
        self.public_url_called = True
        raise AssertionError("get_public_url must NEVER be called for private alert clips")

    def create_signed_url(self, path, expires_in):
        self.signed_requests.append((path, expires_in))
        if path not in self.existing_objects:
            raise RuntimeError("Object not found")
        return {
            "signedURL": f"https://example.supabase.co/storage/v1/object/sign/{self.bucket_name}/{path}?token=sig_{expires_in}"
        }


class _FakeTableQuery:
    def __init__(self, rows: dict):
        self._rows = rows
        self._op = None
        self._payload = None
        self._eq_field = None
        self._eq_val = None

    def insert(self, payload):
        self._op = "insert"
        self._payload = dict(payload)
        return self

    def update(self, payload):
        self._op = "update"
        self._payload = dict(payload)
        return self

    def select(self, _cols):
        self._op = "select"
        return self

    def eq(self, field, val):
        self._eq_field = field
        self._eq_val = val
        return self

    def order(self, *_args, **_kwargs):
        return self

    def limit(self, _n):
        return self

    def execute(self):
        if self._op == "insert":
            self._rows[self._payload["id"]] = dict(self._payload)
            return SimpleNamespace(data=[self._payload])
        if self._op == "update":
            updated = []
            for row in self._rows.values():
                if self._eq_field is None or row.get(self._eq_field) == self._eq_val:
                    row.update(self._payload)
                    updated.append(dict(row))
            return SimpleNamespace(data=updated)
        if self._op == "select":
            matched = [
                dict(r)
                for r in self._rows.values()
                if self._eq_field is None or r.get(self._eq_field) == self._eq_val
            ]
            return SimpleNamespace(data=matched)
        return SimpleNamespace(data=[])


class _FakeSupabaseClient:
    def __init__(self):
        self.bucket = _FakeStorageBucket("alert-videos")
        self.rows = {}
        self.storage = SimpleNamespace(from_=lambda name: self.bucket)

    def table(self, _name):
        return _FakeTableQuery(self.rows)


class PrivacyAndAlertsTests(unittest.TestCase):
    def test_private_upload_stores_object_key_and_mints_short_lived_signed_urls(self):
        fake_sb = _FakeSupabaseClient()
        with tempfile.TemporaryDirectory() as tmpdir:
            alerts_dir = Path(tmpdir)
            am = AlertManager(
                side_effects_enabled=True,
                supabase_client=fake_sb,
                alerts_dir=alerts_dir,
                signed_url_ttl_seconds=900,
                dashboard_base_url="https://store.example.com",
            )
            emails = []
            sms_msgs = []
            with patch.object(NotificationService, "_send_email_sync", side_effect=lambda s, b: emails.append((s, b)) or True), \
                 patch.object(NotificationService, "_send_sms_sync", side_effect=lambda b: sms_msgs.append(b) or True):
                alert = am.try_add_alert(7, 0.88, "CAM-01", "Suspicious concealment")
                self.assertIsNotNone(alert)

                clip_name = f"alert_{alert.id}.mp4"
                (alerts_dir / clip_name).write_bytes(b"fake-mp4-bytes")
                am.notify_video_ready(alert.id, clip_name)

                # Wait briefly for daemon notification threads
                import time
                time.sleep(0.15)

            # 1. Uploaded to private bucket without calling get_public_url
            self.assertFalse(fake_sb.bucket.public_url_called)
            self.assertEqual(len(fake_sb.bucket.uploaded), 1)
            self.assertEqual(fake_sb.bucket.uploaded[0][0], clip_name)

            # 2. DB stores ONLY the private object path, never a public URL
            stored_row = fake_sb.rows[alert.id]
            self.assertEqual(stored_row["video_url"], clip_name)
            self.assertFalse(stored_row["video_url"].startswith("http"))

            # 3. Authenticated reads mint short-lived signed URLs (900s <= 3600s)
            recent = am.get_recent()
            self.assertEqual(len(recent), 1)
            self.assertIn("/storage/v1/object/sign/alert-videos/", recent[0]["video_url"])
            self.assertIn("token=sig_900", recent[0]["video_url"])

            clip_info = am.get_clip_url(alert.id, expires_in=99999)
            self.assertTrue(clip_info["has_video"])
            self.assertFalse(clip_info["expired"])
            # TTL must be clamped to 3600s max
            self.assertEqual(clip_info["expires_in"], 3600)
            self.assertIn("token=sig_3600", clip_info["video_url"])

            # 4. Outbound email and SMS contain dashboard link and NO direct .mp4 or storage URLs
            self.assertGreaterEqual(len(emails), 1)
            self.assertGreaterEqual(len(sms_msgs), 1)
            for _subj, body in emails:
                self.assertIn(f"https://store.example.com/?alert={alert.id}", body)
                self.assertNotIn(".mp4", body)
                self.assertNotIn("supabase.co", body)
            for body in sms_msgs:
                self.assertIn(f"https://store.example.com/?alert={alert.id}", body)
                self.assertNotIn(".mp4", body)
                self.assertNotIn("supabase.co", body)

    def test_notifier_async_omits_direct_video_url(self):
        captured = []
        with patch.object(NotificationService, "_send_email_sync", side_effect=lambda s, b: captured.append(b) or True), \
             patch.object(NotificationService, "_send_sms_sync", side_effect=lambda b: captured.append(b) or True), \
             patch("backend.notifier.SMTP_USERNAME", "sender@example.com"), \
             patch("backend.notifier.ALERT_TARGET_EMAIL", "mgr@example.com"):
            asyncio.run(
                NotificationService.send_alert_notification(
                    {"id": "abc-123", "camera_id": "CAM-2", "confidence": 0.92, "description": "Test"},
                    video_url="https://public.example.com/alert_abc-123.mp4",
                    dashboard_url="https://dash.example.com/?alert=abc-123",
                )
            )
        self.assertEqual(len(captured), 1)
        self.assertIn("https://dash.example.com/?alert=abc-123", captured[0])
        self.assertNotIn(".mp4", captured[0])
        self.assertNotIn("public.example.com", captured[0])

    def test_media_routes_require_auth_set_private_no_store_and_block_traversal(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            alerts_dir = tmp / "alerts"
            recs_dir = tmp / "recordings"
            alerts_dir.mkdir()
            recs_dir.mkdir()
            (alerts_dir / "clip1.mp4").write_bytes(b"alert-video-data")
            (recs_dir / "rec1.mp4").write_bytes(b"rec-video-data")

            local_am = AlertManager(side_effects_enabled=False, supabase_client=None, alerts_dir=alerts_dir)
            a1 = local_am.try_add_alert(1, 0.85, "CAM-1", "Active clip")
            local_am.notify_video_ready(a1.id, "clip1.mp4")

            a2 = local_am.try_add_alert(2, 0.80, "CAM-1", "Expired clip")
            local_am.notify_video_ready(a2.id, "missing_expired.mp4")

            with patch.object(app_module, "ALERTS_DIR", alerts_dir), \
                 patch.object(app_module, "RECORDINGS_DIR", recs_dir), \
                 patch.object(app_module, "alert_manager", local_am):
                client = TestClient(app_module.app)

                # Unauthenticated requests must be rejected with 401
                self.assertEqual(client.get("/alerts/clip1.mp4").status_code, 401)
                self.assertEqual(client.get("/recordings/rec1.mp4").status_code, 401)
                self.assertEqual(client.get(f"/api/alerts/{a1.id}/clip-url").status_code, 401)

                # Authenticate via dependency override
                app_module.app.dependency_overrides[app_module.require_auth] = lambda: {"email": "staff@store.com"}
                try:
                    r_alert = client.get("/alerts/clip1.mp4")
                    self.assertEqual(r_alert.status_code, 200)
                    self.assertEqual(r_alert.headers.get("cache-control"), "private, no-store")

                    r_rec = client.get("/recordings/rec1.mp4")
                    self.assertEqual(r_rec.status_code, 200)
                    self.assertEqual(r_rec.headers.get("cache-control"), "private, no-store")

                    # Path traversal must be rejected (400 or 404 from router normalization)
                    for bad in ("..%2Fapp.py", "..%5Capp.py", "sub%2Fclip1.mp4", ".."):
                        resp_a = client.get(f"/alerts/{bad}")
                        self.assertIn(resp_a.status_code, (400, 404))
                        resp_r = client.get(f"/recordings/{bad}")
                        self.assertIn(resp_r.status_code, (400, 404))

                    # Dedicated clip-URL endpoint returns active clip URL with private, no-store
                    r_clip = client.get(f"/api/alerts/{a1.id}/clip-url")
                    self.assertEqual(r_clip.status_code, 200)
                    self.assertEqual(r_clip.headers.get("cache-control"), "private, no-store")
                    self.assertEqual(r_clip.json()["video_url"], "/alerts/clip1.mp4")
                    self.assertFalse(r_clip.json()["expired"])

                    # Expired clip returns 410 Gone with expired=True
                    r_exp = client.get(f"/api/alerts/{a2.id}/clip-url")
                    self.assertEqual(r_exp.status_code, 410)
                    self.assertTrue(r_exp.json()["expired"])
                    self.assertIsNone(r_exp.json()["video_url"])
                finally:
                    app_module.app.dependency_overrides.pop(app_module.require_auth, None)


if __name__ == "__main__":
    unittest.main()
