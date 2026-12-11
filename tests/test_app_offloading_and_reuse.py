import asyncio
import io
import os
import socket
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

import httpx
import uvicorn

import alert_manager as alert_manager_mod
import app as app_mod
import detector as detector_mod


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _SlowSupabaseQuery:
    def __init__(self, delay_s: float = 0.5):
        self.delay_s = delay_s

    def select(self, *args, **kwargs):
        return self

    def insert(self, *args, **kwargs):
        return self

    def update(self, *args, **kwargs):
        return self

    def eq(self, *args, **kwargs):
        return self

    def order(self, *args, **kwargs):
        return self

    def limit(self, *args, **kwargs):
        return self

    def execute(self):
        time.sleep(self.delay_s)

        class _Res:
            data = []

        return _Res()


class _SlowSupabaseClient:
    def __init__(self, delay_s: float = 0.5):
        self.delay_s = delay_s

    def table(self, name: str):
        return _SlowSupabaseQuery(self.delay_s)


class _FakeYoloModel:
    def __init__(self, weights):
        self.weights = weights
        self.predictor = None

    def to(self, device):
        return self

    def fuse(self):
        return self


class _FakeDetector:
    def __init__(self, *, use_demo: bool, recording_path, camera_id: str, runtime, startup_delay_s: float = 0.0):
        if startup_delay_s > 0:
            time.sleep(startup_delay_s)
        self.use_demo_mode = use_demo
        self.recording_path = recording_path
        self.camera_id = camera_id
        self.runtime_config = runtime.as_dict()
        self.custom_zone = None
        self.fps_display = 25.0
        self.active_persons = 1
        self.frame_count = 1
        self._running = False
        self.reset_calls = 0

    def stop(self):
        self._running = False

    def set_custom_zone(self, zone):
        self.custom_zone = zone

    def reset_for_new_source(self, alert_manager=None, camera_id=None):
        self.reset_calls += 1
        if camera_id is not None:
            self.camera_id = camera_id
        self._running = False

    def process_source(self, source):
        self._running = True
        while self._running:
            time.sleep(0.02)
            yield None


class AppOffloadingAndReuseTests(unittest.TestCase):
    def setUp(self):
        self._orig_detector = app_mod.detector
        self._orig_thread = app_mod.detector_thread
        self._orig_label = app_mod.current_source_label
        self._orig_zone = app_mod.current_custom_zone
        self._orig_overrides = dict(app_mod.app.dependency_overrides)
        app_mod.detector = None
        app_mod.detector_thread = None
        app_mod.current_custom_zone = None
        app_mod.app.dependency_overrides[app_mod.require_auth] = lambda: {"email": "test@example.com"}

    def tearDown(self):
        if app_mod.detector:
            app_mod.detector.stop()
        if app_mod.detector_thread and app_mod.detector_thread.is_alive():
            app_mod.detector_thread.join(timeout=2)
        app_mod.detector = self._orig_detector
        app_mod.detector_thread = self._orig_thread
        app_mod.current_source_label = self._orig_label
        app_mod.current_custom_zone = self._orig_zone
        app_mod.app.dependency_overrides = self._orig_overrides

    def test_switching_non_demo_sources_reuses_detector_and_skips_model_reload(self):
        yolo_calls = []
        kinematic_calls = []

        def fake_yolo(weights):
            yolo_calls.append(weights)
            return _FakeYoloModel(weights)

        class FakeKinematic:
            def __init__(self, **kwargs):
                kinematic_calls.append(kwargs)

        def fake_process_source(det_self, source):
            det_self._running = True
            while det_self._running:
                time.sleep(0.02)
                yield None

        fake_kc_module = MagicMock()
        fake_kc_module.KinematicShopliftingClassifier = FakeKinematic

        with patch.object(detector_mod, "YOLO_AVAILABLE", True), \
             patch.object(detector_mod, "YOLO", side_effect=fake_yolo, create=True), \
             patch.object(detector_mod.Detector, "process_source", fake_process_source), \
             patch.object(Path, "exists", return_value=True), \
             patch.dict(sys.modules, {"kinematic_classifier": fake_kc_module}):
            app_mod.current_custom_zone = [{"x": 0.1, "y": 0.1}, {"x": 0.5, "y": 0.1}, {"x": 0.5, "y": 0.5}]
            app_mod.start_detector(source="clip_one.mp4", use_demo=False, filename="clip_one.mp4")
            first_detector = app_mod.detector
            first_rec_path = first_detector.recording_path

            self.assertEqual(len(yolo_calls), 2)  # detector + pose loaded once
            self.assertEqual(len(kinematic_calls), 1)  # kinematic ensemble loaded once

            # Update custom zone before switching to second non-demo video
            new_zone = [{"x": 0.2, "y": 0.2}, {"x": 0.8, "y": 0.2}, {"x": 0.8, "y": 0.8}]
            app_mod.current_custom_zone = new_zone

            with patch.object(
                first_detector,
                "reset_for_new_source",
                wraps=first_detector.reset_for_new_source,
            ) as mock_reset:
                app_mod.start_detector(source="clip_two.mp4", use_demo=False, filename="clip_two.mp4")
                second_detector = app_mod.detector

                self.assertIs(second_detector, first_detector)
                mock_reset.assert_called_once()
                self.assertEqual(len(yolo_calls), 2, "YOLO should not reload when reusing Detector")
                self.assertEqual(len(kinematic_calls), 1, "Kinematic classifier should not reload when reusing Detector")
                self.assertNotEqual(second_detector.recording_path, first_rec_path)
                self.assertIn("clip_two_", second_detector.recording_path)
                self.assertEqual(second_detector.custom_zone, new_zone)

    def test_switching_demo_mode_or_runtime_config_rebuilds_detector(self):
        built = []

        def fake_build(*, use_demo: bool, recording_path, camera_id: str):
            det = _FakeDetector(
                use_demo=use_demo,
                recording_path=recording_path,
                camera_id=camera_id,
                runtime=app_mod.load_runtime_config(),
            )
            built.append(det)
            return det

        with patch.object(app_mod, "_build_detector", side_effect=fake_build):
            app_mod.start_detector(source="a.mp4", use_demo=False, filename="a.mp4")
            self.assertEqual(len(built), 1)

            # Switching to demo mode must build a new detector
            app_mod.start_detector(use_demo=True)
            self.assertEqual(len(built), 2)
            self.assertIs(app_mod.detector, built[1])

            # Switching back to non-demo builds a new detector
            app_mod.start_detector(source="b.mp4", use_demo=False, filename="b.mp4")
            self.assertEqual(len(built), 3)

            # Changing runtime config forces a rebuild
            with patch.dict(os.environ, {"DETECTOR_CONFIDENCE": "0.77"}):
                app_mod.start_detector(source="c.mp4", use_demo=False, filename="c.mp4")
                self.assertEqual(len(built), 4)

    def test_overlapping_source_switches_are_serialized_in_order(self):
        events = []

        def slow_start_detector(source=None, use_demo: bool = False, filename: str = ""):
            label = "DEMO" if use_demo else filename
            events.append(("start", label))
            time.sleep(0.12)
            events.append(("end", label))

        async def _run():
            with patch.object(app_mod, "start_detector", side_effect=slow_start_detector):
                transport = httpx.ASGITransport(app=app_mod.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    r1, r2 = await asyncio.gather(
                        client.post("/api/source/demo"),
                        client.post("/api/source/webcam"),
                    )
                    self.assertEqual(r1.status_code, 200)
                    self.assertEqual(r2.status_code, 200)

        asyncio.run(_run())
        self.assertEqual(len(events), 4)
        # First switch must finish before second switch starts
        self.assertEqual(events[0][0], "start")
        self.assertEqual(events[1][0], "end")
        self.assertEqual(events[0][1], events[1][1])
        self.assertEqual(events[2][0], "start")
        self.assertEqual(events[3][0], "end")
        self.assertEqual(events[2][1], events[3][1])

    def test_blocking_alert_and_source_calls_run_off_event_loop_thread(self):
        recorded_threads: dict[str, int] = {}

        def fake_get_recent(limit=50):
            recorded_threads["get_recent"] = threading.get_ident()
            return []

        def fake_get_history(limit=500):
            recorded_threads["get_history"] = threading.get_ident()
            return []

        def fake_archive_all():
            recorded_threads["archive_all"] = threading.get_ident()
            return 0

        def fake_archive_alert(alert_id):
            recorded_threads["archive_alert"] = threading.get_ident()
            return True

        def fake_start_detector(source=None, use_demo: bool = False, filename: str = ""):
            key = "start_demo" if use_demo else f"start_{filename}"
            recorded_threads[key] = threading.get_ident()

        orig_save_upload = app_mod._save_upload_file

        def wrapped_save_upload(src_file, save_path):
            recorded_threads["upload_write"] = threading.get_ident()
            return orig_save_upload(src_file, save_path)

        async def _run():
            loop_thread_id = threading.get_ident()
            with patch.object(app_mod.alert_manager, "get_recent", side_effect=fake_get_recent), \
                 patch.object(app_mod.alert_manager, "get_history", side_effect=fake_get_history), \
                 patch.object(app_mod.alert_manager, "archive_all", side_effect=fake_archive_all), \
                 patch.object(app_mod.alert_manager, "archive_alert", side_effect=fake_archive_alert), \
                 patch.object(app_mod, "start_detector", side_effect=fake_start_detector), \
                 patch.object(app_mod, "_save_upload_file", side_effect=wrapped_save_upload):
                transport = httpx.ASGITransport(app=app_mod.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    self.assertEqual((await client.get("/api/alerts")).status_code, 200)
                    self.assertEqual((await client.get("/api/alerts/history")).status_code, 200)
                    self.assertEqual((await client.post("/api/alerts/clear")).status_code, 200)
                    self.assertEqual((await client.post("/api/alerts/abc-123/archive")).status_code, 200)
                    self.assertEqual((await client.post("/api/source/webcam")).status_code, 200)
                    self.assertEqual((await client.post("/api/source/demo")).status_code, 200)
                    resp = await client.post(
                        "/api/upload",
                        files={"file": ("thread_check.mp4", io.BytesIO(b"123456"), "video/mp4")},
                    )
                    self.assertEqual(resp.status_code, 200)
                    self.assertEqual(resp.json(), {"status": "ok", "filename": "thread_check.mp4"})
            return loop_thread_id

        try:
            loop_tid = asyncio.run(_run())
        finally:
            uploaded = app_mod.UPLOADS_DIR / "thread_check.mp4"
            if uploaded.exists():
                uploaded.unlink()

        expected_keys = {
            "get_recent",
            "get_history",
            "archive_all",
            "archive_alert",
            "start_webcam",
            "start_demo",
            "upload_write",
            "start_thread_check.mp4",
        }
        self.assertEqual(set(recorded_threads.keys()), expected_keys)
        for name, tid in recorded_threads.items():
            self.assertNotEqual(
                tid,
                loop_tid,
                f"{name} ran directly on the FastAPI event-loop thread ({tid})",
            )

    def test_concurrency_benchmark_health_p95_under_50ms(self):
        def fake_build(*, use_demo: bool, recording_path, camera_id: str):
            return _FakeDetector(
                use_demo=use_demo,
                recording_path=recording_path,
                camera_id=camera_id,
                runtime=app_mod.load_runtime_config(),
                startup_delay_s=2.0,
            )

        port = _find_free_port()
        config = uvicorn.Config(app_mod.app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(config)

        health_latencies_ms: list[float] = []
        stats_latencies_ms: list[float] = []

        async def _run():
            stop_polling = asyncio.Event()
            base_url = f"http://127.0.0.1:{port}"
            async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
                for _ in range(50):
                    try:
                        r = await client.get("/health")
                        if r.status_code == 200:
                            break
                    except Exception:
                        await asyncio.sleep(0.05)

                async def poll_health():
                    while not stop_polling.is_set():
                        t0 = time.perf_counter()
                        r = await client.get("/health")
                        health_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                        self.assertEqual(r.status_code, 200)
                        await asyncio.sleep(0.05)

                async def poll_stats():
                    while not stop_polling.is_set():
                        t0 = time.perf_counter()
                        r = await client.get("/api/stats")
                        stats_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                        self.assertEqual(r.status_code, 200)
                        await asyncio.sleep(0.05)

                p1 = asyncio.create_task(poll_health())
                p2 = asyncio.create_task(poll_stats())
                await asyncio.sleep(0.1)

                upload_payload = ("bench_test.mp4", io.BytesIO(b"\x00" * (512 * 1024)), "video/mp4")
                results = await asyncio.gather(
                    client.get("/api/alerts"),
                    client.get("/api/alerts/history"),
                    client.post("/api/upload", files={"file": upload_payload}),
                    client.post("/api/source/demo"),
                )
                for r in results:
                    self.assertEqual(r.status_code, 200)

                stop_polling.set()
                await asyncio.gather(p1, p2)

        with patch.object(alert_manager_mod, "supabase", _SlowSupabaseClient(delay_s=0.5)), \
             patch.object(app_mod, "_build_detector", side_effect=fake_build):
            server_thread = threading.Thread(target=server.run, daemon=True)
            server_thread.start()
            try:
                asyncio.run(_run())
            finally:
                server.should_exit = True
                server_thread.join(timeout=5)
                uploaded = app_mod.UPLOADS_DIR / "bench_test.mp4"
                if uploaded.exists():
                    uploaded.unlink()

        health_p95 = _percentile(health_latencies_ms, 95)
        self.assertGreater(len(health_latencies_ms), 20)
        self.assertLess(
            health_p95,
            50.0,
            f"/health p95 latency was {health_p95:.1f}ms (expected < 50ms)",
        )


if __name__ == "__main__":
    unittest.main()
