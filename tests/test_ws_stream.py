import base64
import json
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi import status
from fastapi.testclient import TestClient
from itsdangerous import TimestampSigner
from starlette.websockets import WebSocketDisconnect

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app as backend_app  # noqa: E402


def _make_session_cookie(email: str = "tester@example.com") -> str:
    secret = os.environ.get("SECRET_KEY", "fallback_secret_12345")
    signer = TimestampSigner(secret)
    payload = base64.b64encode(json.dumps({"user": {"email": email}}).encode("utf-8"))
    return signer.sign(payload).decode("utf-8")


def _encode_jpeg(width: int, height: int, *, noisy: bool = False, quality: int = 80) -> bytes:
    if noisy:
        img = np.random.default_rng(42).integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    else:
        img = np.full((height, width, 3), 64, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes()


class _FakeDetector:
    def __init__(self, delay_sec: float = 0.0, started_event: threading.Event | None = None):
        self.delay_sec = delay_sec
        self.started_event = started_event
        self._running = False
        self.processed_shapes: list[tuple[int, int]] = []
        self.flushed = False
        self.fps_display = 25.0
        self.active_persons = 1
        self.frame_count = 0

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        self.frame_count += 1
        self.processed_shapes.append(frame.shape[:2])
        if self.started_event is not None:
            self.started_event.set()
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        return frame

    def flush_pending_clips(self):
        self.flushed = True

    def stop(self):
        self._running = False


class WsStreamHardeningTests(unittest.TestCase):
    def setUp(self):
        self.cookie = _make_session_cookie()
        self.cookies = {"session": self.cookie}
        self._stop_global_detector()
        backend_app.current_source_label = "WAITING"
        backend_app._ws_stream_active_connections = 0

    def tearDown(self):
        self._stop_global_detector()
        backend_app.current_source_label = "WAITING"
        backend_app._ws_stream_active_connections = 0

    @staticmethod
    def _stop_global_detector():
        if backend_app.detector is not None:
            backend_app.detector.stop()
        if backend_app.detector_thread is not None and backend_app.detector_thread.is_alive():
            backend_app.detector_thread.join(timeout=3)
        backend_app.detector = None
        backend_app.detector_thread = None

    def test_normal_frame_roundtrip_and_cleanup(self):
        fake = _FakeDetector()
        with patch.object(backend_app, "_build_detector", return_value=fake):
            with TestClient(backend_app.app, cookies=self.cookies) as client:
                with client.websocket_connect("/ws/stream") as ws:
                    ws.send_bytes(_encode_jpeg(320, 240))
                    out = ws.receive_bytes()
                    decoded = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR)
                    self.assertIsNotNone(decoded)
                    self.assertEqual(decoded.shape[:2], (240, 320))

        self.assertEqual(fake.processed_shapes, [(240, 320)])
        self.assertTrue(fake.flushed)
        self.assertFalse(fake._running)
        self.assertEqual(backend_app._ws_stream_active_connections, 0)

    def test_rejects_oversized_byte_payload(self):
        fake = _FakeDetector()
        big_jpeg = _encode_jpeg(3840, 2160, noisy=True, quality=95)
        self.assertGreater(len(big_jpeg), backend_app.MAX_WS_FRAME_BYTES)

        with patch.object(backend_app, "_build_detector", return_value=fake):
            with TestClient(backend_app.app, cookies=self.cookies) as client:
                with client.websocket_connect("/ws/stream") as ws:
                    ws.send_bytes(big_jpeg)
                    with self.assertRaises(WebSocketDisconnect) as ctx:
                        ws.receive_bytes()
                    self.assertEqual(ctx.exception.code, status.WS_1009_MESSAGE_TOO_BIG)

        self.assertEqual(fake.processed_shapes, [])

    def test_rejects_oversized_image_dimensions_under_byte_limit(self):
        fake = _FakeDetector()
        # Solid-color 4K JPEG compresses well below MAX_WS_FRAME_BYTES but exceeds pixel caps
        wide_jpeg = _encode_jpeg(3840, 2160, noisy=False, quality=80)
        self.assertLess(len(wide_jpeg), backend_app.MAX_WS_FRAME_BYTES)

        with patch.object(backend_app, "_build_detector", return_value=fake):
            with TestClient(backend_app.app, cookies=self.cookies) as client:
                with client.websocket_connect("/ws/stream") as ws:
                    ws.send_bytes(wide_jpeg)
                    with self.assertRaises(WebSocketDisconnect) as ctx:
                        ws.receive_bytes()
                    self.assertEqual(ctx.exception.code, status.WS_1009_MESSAGE_TOO_BIG)

        self.assertEqual(fake.processed_shapes, [])

    def test_ignores_malformed_and_empty_payloads(self):
        fake = _FakeDetector()
        with patch.object(backend_app, "_build_detector", return_value=fake):
            with TestClient(backend_app.app, cookies=self.cookies) as client:
                with client.websocket_connect("/ws/stream") as ws:
                    ws.send_bytes(b"")
                    ws.send_bytes(b"not-a-valid-jpeg")
                    time.sleep(backend_app.MIN_WS_FRAME_INTERVAL_SEC + 0.02)
                    ws.send_bytes(_encode_jpeg(320, 240))
                    out = ws.receive_bytes()
                    decoded = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR)
                    self.assertIsNotNone(decoded)
                    self.assertEqual(decoded.shape[:2], (240, 320))

        self.assertEqual(fake.processed_shapes, [(240, 320)])

    def test_drops_frames_while_in_flight(self):
        fake = _FakeDetector(delay_sec=0.15)
        frame_bytes = _encode_jpeg(320, 240)
        with patch.object(backend_app, "_build_detector", return_value=fake):
            with TestClient(backend_app.app, cookies=self.cookies) as client:
                with client.websocket_connect("/ws/stream") as ws:
                    for _ in range(5):
                        ws.send_bytes(frame_bytes)
                    out = ws.receive_bytes()
                    self.assertGreater(len(out), 0)

        self.assertEqual(len(fake.processed_shapes), 1)

    def test_enforces_per_connection_rate_limit(self):
        fake = _FakeDetector(delay_sec=0.0)
        frame_bytes = _encode_jpeg(320, 240)
        with (
            patch.object(backend_app, "_build_detector", return_value=fake),
            patch.object(backend_app, "MIN_WS_FRAME_INTERVAL_SEC", 0.25),
        ):
            with TestClient(backend_app.app, cookies=self.cookies) as client:
                with client.websocket_connect("/ws/stream") as ws:
                    ws.send_bytes(frame_bytes)
                    out1 = ws.receive_bytes()
                    self.assertGreater(len(out1), 0)

                    # Immediately send a second frame within the rate-limit window -> dropped
                    ws.send_bytes(frame_bytes)
                    time.sleep(0.05)
                    self.assertEqual(len(fake.processed_shapes), 1)

                    # Wait past the interval -> accepted
                    time.sleep(0.25)
                    ws.send_bytes(frame_bytes)
                    out2 = ws.receive_bytes()
                    self.assertGreater(len(out2), 0)

        self.assertEqual(len(fake.processed_shapes), 2)

    def test_concurrent_health_stays_responsive_during_slow_inference(self):
        started = threading.Event()
        fake = _FakeDetector(delay_sec=0.35, started_event=started)
        health_latencies: list[float] = []
        health_statuses: list[int] = []

        with patch.object(backend_app, "_build_detector", return_value=fake):
            with TestClient(backend_app.app, cookies=self.cookies) as client:
                def probe_health():
                    self.assertTrue(started.wait(timeout=2.0))
                    t0 = time.perf_counter()
                    resp = client.get("/health")
                    health_latencies.append(time.perf_counter() - t0)
                    health_statuses.append(resp.status_code)

                probe_thread = threading.Thread(target=probe_health)
                probe_thread.start()

                with client.websocket_connect("/ws/stream") as ws:
                    ws.send_bytes(_encode_jpeg(320, 240))
                    out = ws.receive_bytes()
                    self.assertGreater(len(out), 0)

                probe_thread.join(timeout=3.0)

        self.assertEqual(health_statuses, [200])
        self.assertLess(health_latencies[0], 0.2)

    def test_disconnect_does_not_stop_active_demo_detector(self):
        with TestClient(backend_app.app, cookies=self.cookies) as client:
            resp = client.post("/api/source/demo")
            self.assertEqual(resp.status_code, 200)

            # Wait briefly for demo thread to set _running = True
            deadline = time.time() + 3.0
            stats = {}
            while time.time() < deadline:
                stats = client.get("/api/stats").json()
                if stats.get("running"):
                    break
                time.sleep(0.05)

            self.assertTrue(stats.get("running"))
            self.assertEqual(stats.get("source"), "DEMO")
            demo_detector = backend_app.detector
            self.assertIsNotNone(demo_detector)

            fake_stream_detector = _FakeDetector()
            with patch.object(backend_app, "_build_detector", return_value=fake_stream_detector):
                with client.websocket_connect("/ws/stream") as ws:
                    ws.send_bytes(_encode_jpeg(320, 240))
                    out = ws.receive_bytes()
                    self.assertGreater(len(out), 0)

            # After /ws/stream disconnects, global DEMO detector must remain untouched and running
            after_stats = client.get("/api/stats").json()
            self.assertTrue(after_stats.get("running"))
            self.assertEqual(after_stats.get("source"), "DEMO")
            self.assertIs(backend_app.detector, demo_detector)
            self.assertTrue(fake_stream_detector.flushed)
            self.assertFalse(fake_stream_detector._running)

    def test_bounds_total_concurrent_ws_stream_connections(self):
        with (
            patch.object(backend_app, "MAX_WS_STREAM_CONNECTIONS", 2),
            patch.object(backend_app, "_build_detector", side_effect=lambda **_: _FakeDetector()),
        ):
            with TestClient(backend_app.app, cookies=self.cookies) as client:
                with client.websocket_connect("/ws/stream") as ws1:
                    with client.websocket_connect("/ws/stream") as ws2:
                        with self.assertRaises(WebSocketDisconnect) as ctx:
                            with client.websocket_connect("/ws/stream"):
                                pass
                        self.assertEqual(ctx.exception.code, status.WS_1013_TRY_AGAIN_LATER)
                        ws2.send_bytes(_encode_jpeg(320, 240))
                        self.assertGreater(len(ws2.receive_bytes()), 0)
                    ws1.send_bytes(_encode_jpeg(320, 240))
                    self.assertGreater(len(ws1.receive_bytes()), 0)

                # Once previous connections close, a new one succeeds
                with client.websocket_connect("/ws/stream") as ws3:
                    ws3.send_bytes(_encode_jpeg(320, 240))
                    self.assertGreater(len(ws3.receive_bytes()), 0)


if __name__ == "__main__":
    unittest.main()
