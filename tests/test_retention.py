import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from backend.retention import RetentionManager, resolve_safe_child
from backend.runtime_config import RetentionConfig, format_expiry_label, load_retention_config

# Allow backend.detector / backend.app tests to run even in lightweight environments
# where PyTorch is not installed (CI installs full backend/requirements.txt).
if "torch" not in sys.modules:
    try:
        import torch  # noqa: F401
    except ImportError:
        fake_torch = types.ModuleType("torch")
        fake_torch.backends = types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: False)
        )
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        sys.modules["torch"] = fake_torch

from backend import alert_manager as alert_manager_mod
from backend.alert_manager import Alert, AlertManager
from backend.detector import Detector


class FakeSupabaseQuery:
    def __init__(self, rows, deleted_ids, fail_delete=False):
        self._rows = rows
        self._deleted_ids = deleted_ids
        self._fail_delete = fail_delete
        self._mode = None
        self._filter_col = None
        self._filter_op = None
        self._filter_val = None

    def select(self, *_args, **_kwargs):
        self._mode = "select"
        return self

    def delete(self):
        self._mode = "delete"
        return self

    def update(self, _payload):
        self._mode = "update"
        return self

    def eq(self, col, val):
        self._filter_col = col
        self._filter_op = "eq"
        self._filter_val = val
        return self

    def lt(self, col, val):
        self._filter_col = col
        self._filter_op = "lt"
        self._filter_val = val
        return self

    def execute(self):
        if self._mode == "select":
            if self._filter_op == "eq":
                matched = [r for r in self._rows if r.get(self._filter_col) == self._filter_val]
            elif self._filter_op == "lt":
                matched = [r for r in self._rows if str(r.get(self._filter_col, "")) < str(self._filter_val)]
            else:
                matched = list(self._rows)
            return types.SimpleNamespace(data=matched)
        if self._mode == "delete":
            if self._fail_delete:
                raise RuntimeError("simulated DB delete failure")
            remaining = []
            for r in self._rows:
                if r.get(self._filter_col) == self._filter_val:
                    self._deleted_ids.append(r["id"])
                else:
                    remaining.append(r)
            self._rows[:] = remaining
            return types.SimpleNamespace(data=[])
        return types.SimpleNamespace(data=[])


class FakeSupabaseBucket:
    def __init__(self, uploaded, removed, fail_upload=False, fail_remove=False):
        self.uploaded = uploaded
        self.removed = removed
        self.fail_upload = fail_upload
        self.fail_remove = fail_remove

    def upload(self, name, data, file_options=None):
        if self.fail_upload:
            raise RuntimeError("simulated storage upload failure")
        self.uploaded[name] = data

    def get_public_url(self, name):
        return f"https://example.supabase.co/storage/v1/object/public/alert-videos/{name}"

    def remove(self, names):
        if self.fail_remove:
            raise RuntimeError("simulated storage remove failure")
        self.removed.extend(names)


class FakeSupabaseClient:
    def __init__(self, rows=None, fail_upload=False, fail_remove=False, fail_delete=False):
        self.rows = list(rows or [])
        self.deleted_ids = []
        self.uploaded = {}
        self.removed = []
        self._fail_delete = fail_delete
        self._bucket = FakeSupabaseBucket(
            self.uploaded,
            self.removed,
            fail_upload=fail_upload,
            fail_remove=fail_remove,
        )
        self.storage = types.SimpleNamespace(from_=lambda _bucket: self._bucket)

    def table(self, _name):
        return FakeSupabaseQuery(self.rows, self.deleted_ids, fail_delete=self._fail_delete)


class RetentionConfigTests(unittest.TestCase):
    def test_defaults_disable_full_session_recording(self):
        cfg = load_retention_config({})
        self.assertFalse(cfg.record_full_session)
        self.assertEqual(cfg.recordings_ttl_hours, 24.0)
        self.assertEqual(cfg.uploads_ttl_hours, 1.0)
        self.assertEqual(cfg.local_alerts_ttl_hours, 24.0)
        self.assertEqual(cfg.alerts_ttl_days, 30.0)
        self.assertEqual(cfg.local_storage_cap_mb, 2048)
        self.assertEqual(cfg.sweep_interval_seconds, 300)

    def test_env_overrides_parsed(self):
        cfg = load_retention_config({
            "RECORD_FULL_SESSION": "true",
            "RECORDINGS_TTL_HOURS": "12",
            "UPLOADS_TTL_HOURS": "0.5",
            "LOCAL_ALERTS_TTL_HOURS": "6",
            "ALERTS_TTL_DAYS": "14",
            "LOCAL_STORAGE_CAP_MB": "512",
            "RETENTION_SWEEP_INTERVAL_SECONDS": "60",
        })
        self.assertTrue(cfg.record_full_session)
        self.assertEqual(cfg.recordings_ttl_hours, 12.0)
        self.assertEqual(cfg.uploads_ttl_hours, 0.5)
        self.assertEqual(cfg.local_alerts_ttl_hours, 6.0)
        self.assertEqual(cfg.alerts_ttl_days, 14.0)
        self.assertEqual(cfg.local_storage_cap_mb, 512)
        self.assertEqual(cfg.sweep_interval_seconds, 60)

    def test_format_expiry_label(self):
        self.assertEqual(format_expiry_label(-10), "Expired")
        self.assertEqual(format_expiry_label(0), "Expired")
        self.assertEqual(format_expiry_label(30), "<1m")
        self.assertEqual(format_expiry_label(1800), "30m")
        self.assertEqual(format_expiry_label(14 * 3600), "14h")
        self.assertEqual(format_expiry_label(29 * 86400), "29d")


class SafePathTests(unittest.TestCase):
    def test_blocks_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertEqual(resolve_safe_child(base, "clip.mp4"), (base / "clip.mp4").resolve())
            self.assertIsNone(resolve_safe_child(base, "../secret.txt"))
            self.assertIsNone(resolve_safe_child(base, "sub/clip.mp4"))
            self.assertIsNone(resolve_safe_child(base, "..\\secret.txt"))
            self.assertIsNone(resolve_safe_child(base, ".."))
            self.assertIsNone(resolve_safe_child(base, "."))
            self.assertIsNone(resolve_safe_child(base, "clip\x00.mp4"))
            self.assertIsNone(resolve_safe_child(base, ""))


class RetentionManagerTests(unittest.TestCase):
    def _touch(self, path: Path, size: int, mtime: float):
        path.write_bytes(b"x" * size)
        os.utime(path, (mtime, mtime))

    def test_sweep_purges_expired_local_files_and_skips_active(self):
        now = 2_000_000_000.0
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec_dir = root / "recordings"
            up_dir = root / "uploads"
            alert_dir = root / "alerts"
            for d in (rec_dir, up_dir, alert_dir):
                d.mkdir()

            old_rec = rec_dir / "old.mp4"
            active_rec = rec_dir / "active.mp4"
            fresh_rec = rec_dir / "fresh.mp4"
            old_up = up_dir / "old_upload.mp4"
            active_up = up_dir / "open_upload.mp4"
            old_alert = alert_dir / "alert_old.mp4"

            self._touch(old_rec, 1024, now - 25 * 3600)
            self._touch(active_rec, 1024, now - 48 * 3600)
            self._touch(fresh_rec, 1024, now - 3600)
            self._touch(old_up, 1024, now - 2 * 3600)
            self._touch(active_up, 1024, now - 2 * 3600)
            self._touch(old_alert, 1024, now - 25 * 3600)

            cfg = RetentionConfig(
                recordings_ttl_hours=24.0,
                uploads_ttl_hours=1.0,
                local_alerts_ttl_hours=24.0,
                local_storage_cap_mb=100,
            )
            rm = RetentionManager(
                recordings_dir=rec_dir,
                uploads_dir=up_dir,
                alerts_dir=alert_dir,
                config_provider=lambda: cfg,
                active_files_provider=lambda: {active_rec, active_up},
            )

            summary = rm.sweep(now=now)
            self.assertEqual(summary["deleted_recordings"], 1)
            self.assertEqual(summary["deleted_uploads"], 1)
            self.assertEqual(summary["deleted_local_alerts"], 1)
            self.assertFalse(old_rec.exists())
            self.assertTrue(active_rec.exists())
            self.assertTrue(fresh_rec.exists())
            self.assertFalse(old_up.exists())
            self.assertTrue(active_up.exists())
            self.assertFalse(old_alert.exists())

    def test_storage_cap_evicts_oldest_non_active_files(self):
        now = 2_000_000_000.0
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec_dir = root / "recordings"
            up_dir = root / "uploads"
            alert_dir = root / "alerts"
            for d in (rec_dir, up_dir, alert_dir):
                d.mkdir()

            # 3 files of 600KB each (~1.8MB total) with 1MB cap; oldest non-active evicted first
            oldest = rec_dir / "oldest.mp4"
            middle = alert_dir / "middle.mp4"
            newest = rec_dir / "newest.mp4"
            active_oldest = rec_dir / "active_oldest.mp4"

            self._touch(active_oldest, 300_000, now - 500)
            self._touch(oldest, 600_000, now - 400)
            self._touch(middle, 600_000, now - 200)
            self._touch(newest, 400_000, now - 100)

            cfg = RetentionConfig(
                recordings_ttl_hours=24.0,
                uploads_ttl_hours=24.0,
                local_alerts_ttl_hours=24.0,
                local_storage_cap_mb=1,
            )
            rm = RetentionManager(
                recordings_dir=rec_dir,
                uploads_dir=up_dir,
                alerts_dir=alert_dir,
                config_provider=lambda: cfg,
                active_files_provider=lambda: {active_oldest},
            )
            summary = rm.sweep(now=now)
            self.assertGreaterEqual(summary["evicted_for_cap"], 2)
            self.assertTrue(active_oldest.exists())
            self.assertFalse(oldest.exists())
            self.assertFalse(middle.exists())
            self.assertTrue(newest.exists())
            self.assertLessEqual(summary["status"]["storage"]["total_bytes"], 1024 * 1024)


class AlertManagerRetentionTests(unittest.TestCase):
    def test_notify_video_ready_deletes_local_clip_when_supabase_upload_succeeds(self):
        am = AlertManager(side_effects_enabled=True)
        alert = Alert(
            id="alert-123",
            person_id=1,
            timestamp=time.time(),
            confidence=0.9,
            camera_id="CAM-01",
            description="Suspicious concealment",
        )
        am._alerts.appendleft(alert)

        alerts_dir = Path(alert_manager_mod.__file__).parent / "alerts"
        alerts_dir.mkdir(exist_ok=True)
        filename = "alert_alert-123.mp4"
        clip_path = alerts_dir / filename
        clip_path.write_bytes(b"fake-mp4-data")

        fake_sb = FakeSupabaseClient()
        try:
            with patch.object(alert_manager_mod, "supabase", fake_sb), patch.object(
                alert_manager_mod.NotificationService, "_send_email_sync"
            ), patch.object(alert_manager_mod.NotificationService, "_send_sms_sync"):
                am.notify_video_ready("alert-123", filename)

            self.assertIn(filename, fake_sb.uploaded)
            self.assertFalse(clip_path.exists())
            self.assertIn("/alert-videos/", alert.video_url)
        finally:
            clip_path.unlink(missing_ok=True)

    def test_notify_video_ready_keeps_local_clip_without_supabase(self):
        am = AlertManager(side_effects_enabled=True)
        alert = Alert(
            id="alert-local",
            person_id=1,
            timestamp=time.time(),
            confidence=0.9,
            camera_id="CAM-01",
            description="Local clip test",
        )
        am._alerts.appendleft(alert)

        alerts_dir = Path(alert_manager_mod.__file__).parent / "alerts"
        alerts_dir.mkdir(exist_ok=True)
        filename = "alert_alert-local.mp4"
        clip_path = alerts_dir / filename
        clip_path.write_bytes(b"fake-mp4-data")

        try:
            with patch.object(alert_manager_mod, "supabase", None), patch.object(
                alert_manager_mod.NotificationService, "_send_email_sync"
            ), patch.object(alert_manager_mod.NotificationService, "_send_sms_sync"):
                am.notify_video_ready("alert-local", filename)

            self.assertTrue(clip_path.exists())
            self.assertEqual(alert.video_url, f"/alerts/{filename}")
        finally:
            clip_path.unlink(missing_ok=True)

    def test_purge_expired_alerts_deletes_supabase_rows_and_videos_and_handles_errors(self):
        now = 2_000_000_000.0
        old_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - 40 * 86400))
        fresh_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - 2 * 86400))

        rows = [
            {
                "id": "old-1",
                "timestamp": old_iso,
                "video_url": "https://example.supabase.co/storage/v1/object/public/alert-videos/alert_old-1.mp4",
            },
            {
                "id": "fresh-1",
                "timestamp": fresh_iso,
                "video_url": "https://example.supabase.co/storage/v1/object/public/alert-videos/alert_fresh-1.mp4",
            },
        ]
        fake_sb = FakeSupabaseClient(rows=rows)
        am = AlertManager(side_effects_enabled=False)

        with patch.object(alert_manager_mod, "supabase", fake_sb):
            res = am.purge_expired_alerts(ttl_days=30.0, now=now)

        self.assertEqual(res["deleted_cloud_alerts"], 1)
        self.assertEqual(res["deleted_cloud_videos"], 1)
        self.assertEqual(fake_sb.deleted_ids, ["old-1"])
        self.assertEqual(fake_sb.removed, ["alert_old-1.mp4"])
        self.assertEqual(len(fake_sb.rows), 1)

        # Error resilience: storage failure logs and keeps DB row for next retry
        failing_sb = FakeSupabaseClient(rows=[rows[0]], fail_remove=True)
        with patch.object(alert_manager_mod, "supabase", failing_sb):
            res_err = am.purge_expired_alerts(ttl_days=30.0, now=now)
        self.assertEqual(res_err["deleted_cloud_alerts"], 0)
        self.assertEqual(len(failing_sb.rows), 1)
        self.assertTrue(len(res_err["errors"]) >= 1)


class DetectorUploadCleanupTests(unittest.TestCase):
    def test_process_source_deletes_upload_file_on_finish(self):
        uploads_dir = Path(alert_manager_mod.__file__).parent / "uploads"
        uploads_dir.mkdir(exist_ok=True)
        upload_file = uploads_dir / "test_cleanup_video.mp4"
        upload_file.write_bytes(b"not-a-real-video")

        det = Detector(alert_manager=AlertManager(side_effects_enabled=False), use_demo_mode=True)
        det.use_demo_mode = False  # Exercise real process_source path with mocked VideoCapture

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.read.return_value = (False, None)

        with patch("backend.detector.cv2.VideoCapture", return_value=fake_cap):
            list(det.process_source(str(upload_file)))

        self.assertFalse(upload_file.exists())
        self.assertEqual(det.get_active_files(), set())

    def test_process_source_does_not_delete_file_outside_uploads(self):
        with tempfile.TemporaryDirectory() as tmp:
            external = Path(tmp) / "dataset_video.mp4"
            external.write_bytes(b"keep-me")

            det = Detector(alert_manager=AlertManager(side_effects_enabled=False), use_demo_mode=True)
            det.use_demo_mode = False

            fake_cap = MagicMock()
            fake_cap.isOpened.return_value = True
            fake_cap.read.return_value = (False, None)

            with patch("backend.detector.cv2.VideoCapture", return_value=fake_cap):
                list(det.process_source(str(external)))

            self.assertTrue(external.exists())


class FastAPIRetentionEndpointsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend_dir = str(Path(__file__).resolve().parent.parent / "backend")
        if backend_dir not in sys.path:
            sys.path.insert(0, backend_dir)
        import app as backend_app
        from fastapi.testclient import TestClient

        cls.backend_app = backend_app
        cls.TestClient = TestClient

    def test_start_detector_respects_record_full_session_flag(self):
        captured = {}

        def fake_build(*, use_demo, recording_path, camera_id):
            captured["recording_path"] = recording_path
            d = MagicMock()
            d._running = False
            d.process_source.return_value = iter([])
            return d

        with patch.object(self.backend_app, "_build_detector", side_effect=fake_build), patch.dict(
            os.environ, {}, clear=False
        ):
            os.environ.pop("RECORD_FULL_SESSION", None)
            self.backend_app.start_detector(source=0, use_demo=False, filename="webcam")
            self.assertIsNone(captured["recording_path"])

        with patch.object(self.backend_app, "_build_detector", side_effect=fake_build), patch.dict(
            os.environ, {"RECORD_FULL_SESSION": "true"}
        ):
            self.backend_app.start_detector(source=0, use_demo=False, filename="webcam")
            self.assertIsNotNone(captured["recording_path"])
            self.assertIn("recordings", captured["recording_path"])

    def test_endpoints_require_auth_and_enforce_headers_and_deletes(self):
        app = self.backend_app.app
        client = self.TestClient(app)

        # Unauthenticated requests must be rejected with 401
        self.assertEqual(client.get("/api/retention/status").status_code, 401)
        self.assertEqual(client.post("/api/retention/purge").status_code, 401)
        self.assertEqual(client.delete("/api/recordings/test.mp4").status_code, 401)
        self.assertEqual(client.delete("/api/alerts/abc").status_code, 401)

        # Authenticated tests
        app.dependency_overrides[self.backend_app.require_auth] = lambda: {"email": "sec@store.test"}
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                rec_dir = root / "recordings"
                up_dir = root / "uploads"
                alert_dir = root / "alerts"
                for d in (rec_dir, up_dir, alert_dir):
                    d.mkdir()

                rec_file = rec_dir / "session_01.mp4"
                rec_file.write_bytes(b"0" * 2048)
                expired_rec = rec_dir / "expired_01.mp4"
                expired_rec.write_bytes(b"1" * 2048)
                old_ts = time.time() - 48 * 3600
                os.utime(expired_rec, (old_ts, old_ts))

                alert_clip = alert_dir / "alert_del-1.mp4"
                alert_clip.write_bytes(b"2" * 1024)

                am = AlertManager(side_effects_enabled=False)
                am._alerts.appendleft(
                    Alert(
                        id="del-1",
                        person_id=3,
                        timestamp=time.time(),
                        confidence=0.88,
                        camera_id="CAM-104",
                        description="Item concealed",
                        video_url="/alerts/alert_del-1.mp4",
                    )
                )

                rm = RetentionManager(
                    recordings_dir=rec_dir,
                    uploads_dir=up_dir,
                    alerts_dir=alert_dir,
                    alert_manager=am,
                    config_provider=load_retention_config,
                    active_files_provider=lambda: set(),
                )

                with patch.object(self.backend_app, "RECORDINGS_DIR", rec_dir), \
                     patch.object(self.backend_app, "UPLOADS_DIR", up_dir), \
                     patch.object(self.backend_app, "ALERTS_DIR", alert_dir), \
                     patch.object(self.backend_app, "alert_manager", am), \
                     patch.object(self.backend_app, "retention_manager", rm):

                    # Alert clip cache header must be private, no-store
                    r_clip = client.get("/alerts/alert_del-1.mp4")
                    self.assertEqual(r_clip.status_code, 200)
                    self.assertEqual(r_clip.headers.get("cache-control"), "private, no-store")

                    # Path traversal blocked
                    r_trav = client.delete("/api/recordings/..%2Fsecret.mp4")
                    self.assertIn(r_trav.status_code, (400, 404))

                    # Retention status returns storage and policy
                    r_status = client.get("/api/retention/status")
                    self.assertEqual(r_status.status_code, 200)
                    status_body = r_status.json()
                    self.assertEqual(status_body["storage"]["recordings_count"], 2)
                    self.assertFalse(status_body["policy"]["record_full_session"])

                    # Purge expired removes expired_01.mp4 but keeps session_01.mp4
                    r_purge = client.post("/api/retention/purge")
                    self.assertEqual(r_purge.status_code, 200)
                    self.assertEqual(r_purge.json()["deleted_recordings"], 1)
                    self.assertFalse(expired_rec.exists())
                    self.assertTrue(rec_file.exists())

                    # Delete individual recording
                    r_del_rec = client.delete("/api/recordings/session_01.mp4")
                    self.assertEqual(r_del_rec.status_code, 200)
                    self.assertFalse(rec_file.exists())

                    # Delete individual alert removes clip and memory entry
                    r_del_alert = client.delete("/api/alerts/del-1")
                    self.assertEqual(r_del_alert.status_code, 200)
                    self.assertFalse(alert_clip.exists())
                    self.assertEqual(len(am._alerts), 0)
        finally:
            app.dependency_overrides.clear()


if __name__ == "__main__":
    unittest.main()
