import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

import alert_manager as alert_manager_mod
from alert_manager import AlertManager


class _FakeTableQuery:
    def __init__(self, client, table_name: str):
        self.client = client
        self.table_name = table_name
        self.op = None
        self.payload = None
        self.filters = {}

    def insert(self, payload):
        self.op = "insert"
        self.payload = payload
        return self

    def update(self, payload):
        self.op = "update"
        self.payload = payload
        return self

    def eq(self, col, val):
        self.filters[col] = val
        return self

    def execute(self):
        return self.client._execute(self.op, self.payload, self.filters)


class _RecordingSupabaseClient:
    def __init__(self, insert_delay_s: float = 0.0, insert_error: Exception | None = None):
        self.insert_delay_s = insert_delay_s
        self.insert_error = insert_error
        self.events: list[tuple] = []
        self._lock = threading.Lock()
        self.insert_started = threading.Event()
        self.insert_finished = threading.Event()

    def table(self, name: str):
        return _FakeTableQuery(self, name)

    def _execute(self, op, payload, filters):
        if op == "insert":
            alert_id = payload["id"]
            with self._lock:
                self.events.append(("insert_start", alert_id))
            self.insert_started.set()
            if self.insert_delay_s > 0:
                time.sleep(self.insert_delay_s)
            if self.insert_error is not None:
                with self._lock:
                    self.events.append(("insert_error", alert_id))
                self.insert_finished.set()
                raise self.insert_error
            with self._lock:
                self.events.append(("insert_done", alert_id))
            self.insert_finished.set()
        elif op == "update":
            with self._lock:
                self.events.append(("update", dict(payload), dict(filters)))

        class _Res:
            data = []

        return _Res()


class AlertManagerAsyncTests(unittest.TestCase):
    def test_try_add_alert_dispatches_callbacks_before_slow_supabase_insert_finishes(self):
        fake_sb = _RecordingSupabaseClient(insert_delay_s=0.35)
        mgr = AlertManager(side_effects_enabled=True)
        mgr.cooldown_seconds = 0
        callback_events = []

        def on_alert(payload):
            callback_events.append(("ws_callback", payload["id"], fake_sb.insert_finished.is_set()))

        mgr.register_callback(on_alert)

        with patch.object(alert_manager_mod, "supabase", fake_sb), \
             patch.object(alert_manager_mod.NotificationService, "_send_email_sync"), \
             patch.object(alert_manager_mod.NotificationService, "_send_sms_sync"):
            t0 = time.perf_counter()
            alert = mgr.try_add_alert(
                person_id=1,
                confidence=0.92,
                camera_id="CAM-01",
                description="Concealment detected",
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            self.assertIsNotNone(alert)
            self.assertLess(elapsed_ms, 150.0, f"try_add_alert blocked for {elapsed_ms:.1f}ms")
            self.assertEqual(len(callback_events), 1)
            self.assertEqual(callback_events[0][0], "ws_callback")
            self.assertEqual(callback_events[0][1], alert.id)
            self.assertFalse(
                callback_events[0][2],
                "WebSocket callback should fire before slow Supabase insert finishes",
            )

            # Wait for background insert to complete cleanly
            self.assertTrue(fake_sb.insert_finished.wait(timeout=2.0))
            self.assertIn(("insert_done", alert.id), fake_sb.events)

    def test_notify_video_ready_and_archive_alert_wait_for_queued_insert(self):
        fake_sb = _RecordingSupabaseClient(insert_delay_s=0.25)
        mgr = AlertManager(side_effects_enabled=True)
        mgr.cooldown_seconds = 0

        with patch.object(alert_manager_mod, "supabase", fake_sb), \
             patch.object(alert_manager_mod.NotificationService, "_send_email_sync"), \
             patch.object(alert_manager_mod.NotificationService, "_send_sms_sync"):
            alert = mgr.try_add_alert(
                person_id=7,
                confidence=0.88,
                camera_id="CAM-02",
                description="Test incident",
            )
            self.assertIsNotNone(alert)

            # Immediately call notify_video_ready and archive_alert while insert is still in flight
            mgr.notify_video_ready(alert.id, f"alert_{alert.id}.mp4")
            archived = mgr.archive_alert(alert.id)
            self.assertTrue(archived)

            insert_done_idx = fake_sb.events.index(("insert_done", alert.id))
            video_update_idx = next(
                i
                for i, ev in enumerate(fake_sb.events)
                if ev[0] == "update" and "video_url" in ev[1] and ev[2].get("id") == alert.id
            )
            archive_update_idx = next(
                i
                for i, ev in enumerate(fake_sb.events)
                if ev[0] == "update" and ev[1].get("status") == "archived" and ev[2].get("id") == alert.id
            )

            self.assertLess(insert_done_idx, video_update_idx)
            self.assertLess(insert_done_idx, archive_update_idx)

    def test_archive_all_waits_for_all_queued_inserts(self):
        fake_sb = _RecordingSupabaseClient(insert_delay_s=0.15)
        mgr = AlertManager(side_effects_enabled=True)
        mgr.cooldown_seconds = 0

        with patch.object(alert_manager_mod, "supabase", fake_sb), \
             patch.object(alert_manager_mod.NotificationService, "_send_email_sync"), \
             patch.object(alert_manager_mod.NotificationService, "_send_sms_sync"):
            a1 = mgr.try_add_alert(person_id=1, confidence=0.8, camera_id="CAM-1", description="A1")
            a2 = mgr.try_add_alert(person_id=2, confidence=0.9, camera_id="CAM-1", description="A2")
            self.assertIsNotNone(a1)
            self.assertIsNotNone(a2)

            count = mgr.archive_all()
            self.assertEqual(count, 2)

            idx1 = fake_sb.events.index(("insert_done", a1.id))
            idx2 = fake_sb.events.index(("insert_done", a2.id))
            archive_all_idx = next(
                i
                for i, ev in enumerate(fake_sb.events)
                if ev[0] == "update" and ev[1].get("status") == "archived" and ev[2].get("status") == "active"
            )
            self.assertLess(idx1, archive_all_idx)
            self.assertLess(idx2, archive_all_idx)

    def test_failed_insert_does_not_deadlock_waiters(self):
        fake_sb = _RecordingSupabaseClient(insert_delay_s=0.05, insert_error=RuntimeError("db down"))
        mgr = AlertManager(side_effects_enabled=True)
        mgr.cooldown_seconds = 0

        with patch.object(alert_manager_mod, "supabase", fake_sb), \
             patch.object(alert_manager_mod.NotificationService, "_send_email_sync"), \
             patch.object(alert_manager_mod.NotificationService, "_send_sms_sync"):
            alert = mgr.try_add_alert(person_id=3, confidence=0.75, camera_id="CAM-3", description="Fail test")
            self.assertIsNotNone(alert)
            archived = mgr.archive_alert(alert.id)
            self.assertTrue(archived)
            self.assertIn(("insert_error", alert.id), fake_sb.events)

    def test_side_effects_disabled_has_no_supabase_calls_or_worker(self):
        fake_sb = _RecordingSupabaseClient()
        mgr = AlertManager(side_effects_enabled=False)
        mgr.cooldown_seconds = 0

        with patch.object(alert_manager_mod, "supabase", fake_sb):
            alert = mgr.try_add_alert(person_id=10, confidence=0.9, camera_id="CAM-0", description="Offline")
            self.assertIsNotNone(alert)
            mgr.notify_video_ready(alert.id, "clip.mp4")
            self.assertTrue(mgr.archive_alert(alert.id))
            self.assertEqual(mgr.archive_all(), 0)
            self.assertIsNone(mgr._db_worker)
            self.assertEqual(fake_sb.events, [])

    def test_concurrent_in_memory_reads_and_writes_are_thread_safe(self):
        mgr = AlertManager(max_alerts=500, side_effects_enabled=False)
        mgr.cooldown_seconds = 0
        errors = []

        def writer(start_id: int):
            try:
                for pid in range(start_id, start_id + 40):
                    mgr.try_add_alert(person_id=pid, confidence=0.85, camera_id="CAM-T", description=f"P{pid}")
            except Exception as e:
                errors.append(e)

        def reader():
            try:
                for _ in range(40):
                    _ = mgr.get_recent(20)
                    _ = mgr.get_history(50)
                    _ = mgr.total_count
            except Exception as e:
                errors.append(e)

        with patch.object(alert_manager_mod, "supabase", None):
            threads = [
                threading.Thread(target=writer, args=(0,)),
                threading.Thread(target=writer, args=(100,)),
                threading.Thread(target=reader),
                threading.Thread(target=reader),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)

        self.assertEqual(errors, [])
        self.assertEqual(mgr.total_count, 80)


if __name__ == "__main__":
    unittest.main()
