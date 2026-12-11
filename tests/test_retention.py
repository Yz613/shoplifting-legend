import os
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from backend.alert_manager import AlertManager
from backend.retention import RetentionSweeper
from backend.runtime_config import RetentionConfig


class _FakeRetentionStorage:
    def __init__(self, objects):
        self.objects = list(objects)
        self.removed = []

    def list(self):
        return list(self.objects)

    def remove(self, names):
        self.removed.extend(names)
        self.objects = [o for o in self.objects if o["name"] not in names]
        return {"removed": names}


class _FakeRetentionTable:
    def __init__(self, rows):
        self.rows = rows
        self._payload = None
        self._eq_field = None
        self._eq_val = None

    def update(self, payload):
        self._payload = dict(payload)
        return self

    def eq(self, field, val):
        self._eq_field = field
        self._eq_val = val
        return self

    def execute(self):
        for r in self.rows:
            if r.get(self._eq_field) == self._eq_val:
                r.update(self._payload)
        return SimpleNamespace(data=self.rows)


class _FakeRetentionSupabase:
    def __init__(self, objects, rows):
        self.bucket = _FakeRetentionStorage(objects)
        self.rows = rows
        self.storage = SimpleNamespace(from_=lambda _name: self.bucket)

    def table(self, _name):
        return _FakeRetentionTable(self.rows)


class RetentionSweeperTests(unittest.TestCase):
    def test_short_ttl_deletes_expired_local_and_cloud_files_and_preserves_alert_rows(self):
        now = time.time()
        old_ts = now - 120  # 2 minutes old (> 60s TTL)
        fresh_ts = now - 10  # 10s old (< 60s TTL)
        old_iso = datetime.fromtimestamp(old_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        fresh_iso = datetime.fromtimestamp(fresh_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            alerts_dir = tmp / "alerts"
            recs_dir = tmp / "recordings"
            uploads_dir = tmp / "uploads"
            for d in (alerts_dir, recs_dir, uploads_dir):
                d.mkdir()

            # Create expired and fresh files in all 3 local dirs
            old_alert_file = alerts_dir / "alert_old.mp4"
            fresh_alert_file = alerts_dir / "alert_fresh.mp4"
            old_rec_file = recs_dir / "rec_old.mp4"
            fresh_rec_file = recs_dir / "rec_fresh.mp4"
            old_up_file = uploads_dir / "up_old.mp4"
            fresh_up_file = uploads_dir / "up_fresh.mp4"

            for f, ts in (
                (old_alert_file, old_ts),
                (fresh_alert_file, fresh_ts),
                (old_rec_file, old_ts),
                (fresh_rec_file, fresh_ts),
                (old_up_file, old_ts),
                (fresh_up_file, fresh_ts),
            ):
                f.write_bytes(b"x" * 100)
                os.utime(f, (ts, ts))

            am = AlertManager(side_effects_enabled=False, alerts_dir=alerts_dir)
            a_old = am.try_add_alert(1, 0.9, "CAM-1", "Old alert")
            am.notify_video_ready(a_old.id, "alert_old.mp4")
            a_fresh = am.try_add_alert(2, 0.9, "CAM-1", "Fresh alert")
            am.notify_video_ready(a_fresh.id, "alert_fresh.mp4")

            cloud_rows = [
                {"id": "cloud-old", "video_url": "cloud_old.mp4", "status": "active"},
                {"id": "cloud-fresh", "video_url": "cloud_fresh.mp4", "status": "active"},
            ]
            fake_sb = _FakeRetentionSupabase(
                objects=[
                    {"id": "1", "name": "cloud_old.mp4", "created_at": old_iso},
                    {"id": "2", "name": "cloud_fresh.mp4", "created_at": fresh_iso},
                ],
                rows=cloud_rows,
            )

            cfg = RetentionConfig(
                alerts_ttl_seconds=60,
                recordings_ttl_seconds=60,
                uploads_ttl_seconds=60,
                max_local_storage_bytes=10 * 1024 * 1024,
                sweep_interval_seconds=1,
            )
            sweeper = RetentionSweeper(
                alerts_dir=alerts_dir,
                recordings_dir=recs_dir,
                uploads_dir=uploads_dir,
                config=cfg,
                alert_manager=am,
                supabase_client=fake_sb,
            )

            summary = sweeper.run_once(now=now)

            self.assertEqual(summary["deleted_alerts"], ["alert_old.mp4"])
            self.assertEqual(summary["deleted_recordings"], ["rec_old.mp4"])
            self.assertEqual(summary["deleted_uploads"], ["up_old.mp4"])
            self.assertEqual(summary["deleted_cloud"], ["cloud_old.mp4"])

            # Expired files deleted; fresh files preserved
            self.assertFalse(old_alert_file.exists())
            self.assertTrue(fresh_alert_file.exists())
            self.assertFalse(old_rec_file.exists())
            self.assertTrue(fresh_rec_file.exists())
            self.assertFalse(old_up_file.exists())
            self.assertTrue(fresh_up_file.exists())

            # Alert metadata rows preserved while stale video_url is cleared
            self.assertEqual(am.total_count, 2)
            history = am.get_history()
            self.assertEqual(len(history), 2)
            by_id = {h["id"]: h for h in history}
            self.assertIsNone(by_id[a_old.id]["video_url"])
            self.assertTrue(by_id[a_old.id]["video_expired"])
            self.assertEqual(by_id[a_fresh.id]["video_url"], "/alerts/alert_fresh.mp4")

            # Cloud DB row preserved with video_url cleared to None
            self.assertEqual(len(cloud_rows), 2)
            self.assertIsNone(cloud_rows[0]["video_url"])
            self.assertEqual(cloud_rows[1]["video_url"], "cloud_fresh.mp4")

    def test_fifo_disk_quota_eviction_and_active_recording_protection(self):
        now = time.time()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            alerts_dir = tmp / "alerts"
            recs_dir = tmp / "recordings"
            uploads_dir = tmp / "uploads"
            for d in (alerts_dir, recs_dir, uploads_dir):
                d.mkdir()

            # 4 files x 1000 bytes = 4000 bytes; cap = 2100 bytes -> oldest 2 evicted
            f1 = alerts_dir / "oldest_alert.mp4"
            f2 = uploads_dir / "second_oldest.mp4"
            f3 = recs_dir / "active_recording.mp4"
            f4 = recs_dir / "newest_rec.mp4"

            for idx, f in enumerate((f1, f2, f3, f4)):
                f.write_bytes(b"a" * 1000)
                t = now - (40 - idx * 5)
                os.utime(f, (t, t))

            cfg = RetentionConfig(
                alerts_ttl_seconds=3600,
                recordings_ttl_seconds=3600,
                uploads_ttl_seconds=3600,
                max_local_storage_bytes=2100,
                sweep_interval_seconds=1,
            )
            sweeper = RetentionSweeper(
                alerts_dir=alerts_dir,
                recordings_dir=recs_dir,
                uploads_dir=uploads_dir,
                config=cfg,
                active_paths_fn=lambda: {f3},
            )
            summary = sweeper.run_once(now=now)

            self.assertEqual(summary["evicted_quota"], ["oldest_alert.mp4", "second_oldest.mp4"])
            self.assertLessEqual(summary["remaining_bytes"], 2100)
            self.assertFalse(f1.exists())
            self.assertFalse(f2.exists())
            self.assertTrue(f3.exists())
            self.assertTrue(f4.exists())

    def test_background_sweeper_thread_runs_and_stops_cleanly(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            alerts_dir = tmp / "alerts"
            recs_dir = tmp / "recordings"
            uploads_dir = tmp / "uploads"
            for d in (alerts_dir, recs_dir, uploads_dir):
                d.mkdir()

            expired_file = alerts_dir / "expired.mp4"
            expired_file.write_bytes(b"old")
            old_ts = time.time() - 120
            os.utime(expired_file, (old_ts, old_ts))

            cfg = RetentionConfig(
                alerts_ttl_seconds=60,
                recordings_ttl_seconds=60,
                uploads_ttl_seconds=60,
                max_local_storage_bytes=10 * 1024 * 1024,
                sweep_interval_seconds=1,
            )
            sweeper = RetentionSweeper(
                alerts_dir=alerts_dir,
                recordings_dir=recs_dir,
                uploads_dir=uploads_dir,
                config=cfg,
            )
            sweeper.start()
            try:
                deadline = time.time() + 3.0
                while expired_file.exists() and time.time() < deadline:
                    time.sleep(0.05)
                self.assertFalse(expired_file.exists())
            finally:
                sweeper.stop()


if __name__ == "__main__":
    unittest.main()
