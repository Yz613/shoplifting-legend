import asyncio
import base64
import json
import os
import socket
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import httpx
import numpy as np
import uvicorn
import websockets
from itsdangerous import TimestampSigner

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Allow importing backend/app.py in lightweight environments without torch installed.
try:
    import torch  # noqa: F401
except ImportError:
    _torch_stub = types.ModuleType("torch")
    _torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
    _torch_stub.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=lambda: False)
    )
    sys.modules["torch"] = _torch_stub

import app as backend_app  # noqa: E402


def _make_session_cookie(email: str = "operator@example.com") -> str:
    secret_key = os.environ.get("SECRET_KEY", "fallback_secret_12345")
    payload = base64.b64encode(
        json.dumps({"user": {"email": email}}).encode("utf-8")
    )
    signed = TimestampSigner(secret_key).sign(payload).decode("utf-8")
    return f"session={signed}"


def _make_jpeg(bgr_color: tuple[int, int, int], width: int = 320, height: int = 240) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = bgr_color
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    return buf.tobytes()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeDetector:
    def __init__(
        self,
        frame_delay_s: float = 0.0,
        on_frame_start=None,
        on_frame_hook=None,
    ):
        self.frame_delay_s = frame_delay_s
        self.on_frame_start = on_frame_start
        self.on_frame_hook = on_frame_hook
        self._running = False
        self.fps_display = 15.0
        self.active_persons = 1
        self.frame_count = 0
        self.flush_calls = 0
        self.flush_thread_names: list[str] = []
        self.process_thread_names: list[str] = []
        self._active_calls = 0
        self.max_concurrent_calls = 0
        self._stats_lock = threading.Lock()

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        with self._stats_lock:
            self._active_calls += 1
            if self._active_calls > self.max_concurrent_calls:
                self.max_concurrent_calls = self._active_calls
            self.frame_count += 1
            self.process_thread_names.append(threading.current_thread().name)

        try:
            if self.on_frame_start is not None:
                self.on_frame_start()
            if self.on_frame_hook is not None:
                self.on_frame_hook(self, frame)
            if self.frame_delay_s > 0:
                time.sleep(self.frame_delay_s)
            return frame.copy()
        finally:
            with self._stats_lock:
                self._active_calls -= 1

    def flush_pending_clips(self):
        self.flush_calls += 1
        self.flush_thread_names.append(threading.current_thread().name)


class WsStreamExecutorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        backend_app.detector = None
        backend_app.current_source_label = "WAITING"
        backend_app._ws_stream_active_connections = 0
        backend_app.ws_clients.clear()

        self.port = _find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.ws_base_url = f"ws://127.0.0.1:{self.port}"
        self.cookie_header = _make_session_cookie()

        config = uvicorn.Config(
            backend_app.app,
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            lifespan="on",
        )
        self.server = uvicorn.Server(config)
        self.server_task = asyncio.create_task(self.server.serve())

        async with httpx.AsyncClient() as client:
            for _ in range(100):
                try:
                    resp = await client.get(f"{self.base_url}/health")
                    if resp.status_code == 200:
                        return
                except Exception:
                    await asyncio.sleep(0.02)
        self.fail("Test uvicorn server failed to start")

    async def asyncTearDown(self):
        self.server.should_exit = True
        await self.server_task
        backend_app.detector = None
        backend_app._ws_stream_active_connections = 0
        backend_app.ws_clients.clear()

    async def test_health_non_blocking_during_slow_frame_processing(self):
        frame_started = threading.Event()
        fake = FakeDetector(
            frame_delay_s=0.2,
            on_frame_start=frame_started.set,
        )

        with mock.patch.object(backend_app, "_build_detector", return_value=fake):
            async with websockets.connect(
                f"{self.ws_base_url}/ws/stream",
                additional_headers={"Cookie": self.cookie_header},
            ) as ws:
                send_recv = asyncio.create_task(
                    self._send_and_recv(ws, _make_jpeg((10, 200, 10)))
                )

                # Wait until _process_frame is actively sleeping on the worker thread
                while not frame_started.is_set():
                    await asyncio.sleep(0.005)

                async with httpx.AsyncClient() as client:
                    t0 = time.perf_counter()
                    resp = await client.get(f"{self.base_url}/health")
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0

                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.json(), {"status": "ok"})
                self.assertLess(
                    elapsed_ms,
                    50.0,
                    f"/health took {elapsed_ms:.2f}ms while /ws/stream was processing a 200ms frame",
                )

                annotated_bytes = await send_recv
                self.assertGreater(len(annotated_bytes), 0)
                self.assertTrue(
                    all(
                        name.startswith("ws-stream-detector")
                        for name in fake.process_thread_names
                    )
                )

    async def test_frame_ordering_and_source_label(self):
        fake = FakeDetector()
        colors = [
            (240, 10, 10),   # strong blue
            (10, 240, 10),   # strong green
            (10, 10, 240),   # strong red
            (240, 240, 10),  # cyan
        ]

        with mock.patch.object(backend_app, "_build_detector", return_value=fake):
            async with websockets.connect(
                f"{self.ws_base_url}/ws/stream",
                additional_headers={"Cookie": self.cookie_header},
            ) as ws:
                for expected_bgr in colors:
                    raw = _make_jpeg(expected_bgr)
                    await ws.send(raw)
                    resp = await ws.recv()
                    arr = np.frombuffer(resp, np.uint8)
                    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    self.assertIsNotNone(decoded)
                    mean_bgr = decoded.mean(axis=(0, 1))
                    for ch in range(3):
                        self.assertAlmostEqual(mean_bgr[ch], expected_bgr[ch], delta=20)

                self.assertEqual(backend_app.current_source_label, "BROWSER_CAM")
                self.assertEqual(fake.frame_count, len(colors))

    async def test_invalid_jpeg_bytes_skipped_without_crashing(self):
        fake = FakeDetector()

        with mock.patch.object(backend_app, "_build_detector", return_value=fake):
            async with websockets.connect(
                f"{self.ws_base_url}/ws/stream",
                additional_headers={"Cookie": self.cookie_header},
            ) as ws:
                # Send corrupt bytes; server should skip without closing
                await ws.send(b"not-a-valid-jpeg-payload")
                # Follow with a valid JPEG frame
                await ws.send(_make_jpeg((20, 180, 20)))
                resp = await asyncio.wait_for(ws.recv(), timeout=2.0)

                decoded = cv2.imdecode(np.frombuffer(resp, np.uint8), cv2.IMREAD_COLOR)
                self.assertIsNotNone(decoded)
                self.assertEqual(fake.frame_count, 1)

    async def test_unauthenticated_ws_stream_closes_with_policy_violation(self):
        build_mock = mock.MagicMock()
        with mock.patch.object(backend_app, "_build_detector", build_mock):
            with self.assertRaises(websockets.exceptions.InvalidStatus) as ctx:
                async with websockets.connect(f"{self.ws_base_url}/ws/stream"):
                    pass
            # Starlette closes before accept, or if accepted closes with 1008;
            # handle both InvalidStatus (HTTP 403 on pre-accept close) and ConnectionClosed(1008).
            self.assertEqual(ctx.exception.response.status_code, 403)
            build_mock.assert_not_called()
            self.assertEqual(backend_app._ws_stream_active_connections, 0)

    async def test_concurrent_startup_initializes_detector_once(self):
        init_started = threading.Event()
        init_calls = 0
        init_lock = threading.Lock()
        shared_detector = FakeDetector()

        def slow_build_detector(**kwargs):
            nonlocal init_calls
            init_started.set()
            with init_lock:
                init_calls += 1
            time.sleep(0.15)
            return shared_detector

        with mock.patch.object(backend_app, "_build_detector", side_effect=slow_build_detector):
            async def client_session():
                async with websockets.connect(
                    f"{self.ws_base_url}/ws/stream",
                    additional_headers={"Cookie": self.cookie_header},
                ) as ws:
                    await ws.send(_make_jpeg((50, 50, 200)))
                    resp = await ws.recv()
                    return resp

            t1 = asyncio.create_task(client_session())
            t2 = asyncio.create_task(client_session())

            # Wait until detector init has started, then verify /health stays responsive
            while not init_started.is_set():
                await asyncio.sleep(0.005)

            async with httpx.AsyncClient() as client:
                t0 = time.perf_counter()
                health = await client.get(f"{self.base_url}/health")
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

            self.assertEqual(health.status_code, 200)
            self.assertLess(elapsed_ms, 50.0)

            r1, r2 = await asyncio.gather(t1, t2)
            self.assertGreater(len(r1), 0)
            self.assertGreater(len(r2), 0)
            self.assertEqual(init_calls, 1)
            self.assertEqual(shared_detector.frame_count, 2)

    async def test_concurrent_connections_serialize_process_frame(self):
        fake = FakeDetector(frame_delay_s=0.05)

        with mock.patch.object(backend_app, "_build_detector", return_value=fake):
            async with websockets.connect(
                f"{self.ws_base_url}/ws/stream",
                additional_headers={"Cookie": self.cookie_header},
            ) as ws1, websockets.connect(
                f"{self.ws_base_url}/ws/stream",
                additional_headers={"Cookie": self.cookie_header},
            ) as ws2:
                jpeg = _make_jpeg((100, 100, 220))

                async def stream_two(ws):
                    for _ in range(2):
                        resp = await self._send_and_recv(ws, jpeg)
                        self.assertGreater(len(resp), 0)

                await asyncio.gather(stream_two(ws1), stream_two(ws2))

        self.assertEqual(fake.frame_count, 4)
        self.assertEqual(fake.max_concurrent_calls, 1)

    async def test_flush_pending_clips_runs_only_on_last_disconnect(self):
        fake = FakeDetector()

        with mock.patch.object(backend_app, "_build_detector", return_value=fake):
            ws1 = await websockets.connect(
                f"{self.ws_base_url}/ws/stream",
                additional_headers={"Cookie": self.cookie_header},
            )
            ws2 = await websockets.connect(
                f"{self.ws_base_url}/ws/stream",
                additional_headers={"Cookie": self.cookie_header},
            )

            # Ensure both connections are initialized
            await self._send_and_recv(ws1, _make_jpeg((10, 10, 200)))
            await self._send_and_recv(ws2, _make_jpeg((10, 200, 10)))

            # Close first client: should NOT flush or stop detector
            await ws1.close()
            await asyncio.sleep(0.05)
            self.assertEqual(fake.flush_calls, 0)
            self.assertTrue(fake._running)
            self.assertEqual(backend_app._ws_stream_active_connections, 1)

            # Close second (last) client: should flush on executor and stop detector
            await ws2.close()
            for _ in range(50):
                if fake.flush_calls == 1 and not fake._running:
                    break
                await asyncio.sleep(0.02)

            self.assertEqual(fake.flush_calls, 1)
            self.assertFalse(fake._running)
            self.assertEqual(backend_app._ws_stream_active_connections, 0)
            self.assertTrue(
                all(
                    name.startswith("ws-stream-detector")
                    for name in fake.flush_thread_names
                )
            )

    async def test_alert_broadcast_delivers_during_slow_frame_processing(self):
        alert_triggered_at: list[float] = []

        def trigger_alert_then_sleep(det, frame):
            alert_triggered_at.append(time.perf_counter())
            backend_app._schedule_broadcast(
                {"type": "alert", "data": {"id": "alert-test-1", "person_id": 7}}
            )

        fake = FakeDetector(
            frame_delay_s=0.25,
            on_frame_hook=trigger_alert_then_sleep,
        )

        with mock.patch.object(backend_app, "_build_detector", return_value=fake):
            async with websockets.connect(
                f"{self.ws_base_url}/ws",
                additional_headers={"Cookie": self.cookie_header},
            ) as alert_ws, websockets.connect(
                f"{self.ws_base_url}/ws/stream",
                additional_headers={"Cookie": self.cookie_header},
            ) as stream_ws:
                # Consume initial "connected" message on /ws
                connected_msg = json.loads(await alert_ws.recv())
                self.assertEqual(connected_msg["type"], "connected")

                frame_task = asyncio.create_task(
                    self._send_and_recv(stream_ws, _make_jpeg((200, 50, 50)))
                )

                # Wait for the alert broadcast on /ws while _process_frame is still sleeping 250ms
                alert_msg = None
                while True:
                    msg = json.loads(await asyncio.wait_for(alert_ws.recv(), timeout=2.0))
                    if msg.get("type") == "alert":
                        alert_msg = msg
                        received_at = time.perf_counter()
                        break

                self.assertIsNotNone(alert_msg)
                self.assertEqual(alert_msg["data"]["id"], "alert-test-1")
                self.assertTrue(alert_triggered_at)
                delivery_ms = (received_at - alert_triggered_at[0]) * 1000.0
                self.assertLess(
                    delivery_ms,
                    150.0,
                    f"Alert delivery took {delivery_ms:.2f}ms; expected delivery before 250ms inference completes",
                )
                # Frame processing should still finish cleanly afterward
                await frame_task

    async def test_shutdown_closes_executor_cleanly(self):
        executor = backend_app._get_ws_stream_executor()
        self.assertIsNotNone(executor)
        await backend_app.shutdown()
        self.assertIsNone(backend_app._ws_stream_executor)
        with self.assertRaises(RuntimeError):
            executor.submit(lambda: None)

    @staticmethod
    async def _send_and_recv(ws, payload: bytes) -> bytes:
        await ws.send(payload)
        return await ws.recv()


if __name__ == "__main__":
    unittest.main()
