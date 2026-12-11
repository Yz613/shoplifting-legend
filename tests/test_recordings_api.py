import asyncio
import json
import os
import sys
import tempfile
import time
import types
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import httpx
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Allow importing backend/app.py in minimal environments without PyTorch/Ultralytics.
try:
    import detector as _detector_mod  # noqa: F401
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "ultralytics"}:
        raise
    _detector_stub = types.ModuleType("detector")

    class _StubDetector:
        pass

    _detector_stub.Detector = _StubDetector
    sys.modules["detector"] = _detector_stub

import app as backend_app  # noqa: E402


def _write_mp4(path: Path, *, num_frames: int = 50, fps: float = 25.0, width: int = 64, height: int = 64) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for _ in range(num_frames):
        writer.write(frame)
    writer.release()


def _legacy_list_recordings_sync(recordings_dir: Path) -> list[dict]:
    """Reference implementation of the previous blocking list_recordings loop for benchmarking."""
    recs = []
    for f in sorted(recordings_dir.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
        st = f.stat()
        duration = 0
        try:
            cap = cv2.VideoCapture(str(f))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            duration = int(frames / fps)
            cap.release()
        except Exception:
            pass
        recs.append({
            "filename": f.name,
            "size_mb": round(st.st_size / 1_048_576, 1),
            "created": datetime.fromtimestamp(st.st_mtime).strftime("%b %d, %H:%M"),
            "duration_s": duration,
        })
    return recs


async def benchmark_recordings_endpoint(num_files: int = 50) -> dict:
    """Measure before vs after latency, VideoCapture call count, and event-loop lag across N MP4 files."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for i in range(num_files):
            _write_mp4(tmp_path / f"rec_{i:03d}.mp4", num_frames=50, fps=25.0)

        call_count = 0
        orig_vc = cv2.VideoCapture

        def counting_vc(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return orig_vc(*args, **kwargs)

        async def measure(coro_factory):
            nonlocal call_count
            call_count = 0
            max_lag_s = 0.0
            stop = asyncio.Event()

            async def ticker():
                nonlocal max_lag_s
                interval = 0.005
                while not stop.is_set():
                    t0 = time.perf_counter()
                    await asyncio.sleep(interval)
                    lag = time.perf_counter() - t0 - interval
                    if lag > max_lag_s:
                        max_lag_s = lag

            task = asyncio.create_task(ticker())
            await asyncio.sleep(0.01)
            t_start = time.perf_counter()
            await coro_factory()
            latency_ms = (time.perf_counter() - t_start) * 1000.0
            stop.set()
            await task
            return {
                "latency_ms": round(latency_ms, 2),
                "video_capture_calls": call_count,
                "max_event_loop_lag_ms": round(max_lag_s * 1000.0, 2),
            }

        async def legacy_call():
            _legacy_list_recordings_sync(tmp_path)

        async def optimized_call():
            await backend_app.list_recordings(user={"email": "bench@example.com"})

        with patch.object(backend_app, "RECORDINGS_DIR", tmp_path), \
             patch.object(backend_app.cv2, "VideoCapture", side_effect=counting_vc), \
             patch.object(cv2, "VideoCapture", side_effect=counting_vc):
            before_cold = await measure(legacy_call)
            before_warm = await measure(legacy_call)

            with backend_app._recordings_duration_cache_lock:
                backend_app._recordings_duration_cache.clear()

            after_cold = await measure(optimized_call)
            after_warm = await measure(optimized_call)

        return {
            "num_files": num_files,
            "before": {"cold": before_cold, "warm": before_warm},
            "after": {"cold": after_cold, "warm": after_warm},
        }


class RecordingsApiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        with backend_app._recordings_duration_cache_lock:
            backend_app._recordings_duration_cache.clear()
        self._orig_recordings_dir = backend_app.RECORDINGS_DIR
        backend_app.RECORDINGS_DIR = self.tmp_dir
        self._orig_overrides = dict(backend_app.app.dependency_overrides)

    def tearDown(self):
        backend_app.RECORDINGS_DIR = self._orig_recordings_dir
        backend_app.app.dependency_overrides = self._orig_overrides
        with backend_app._recordings_duration_cache_lock:
            backend_app._recordings_duration_cache.clear()
        self._tmp.cleanup()

    async def _get_recordings(self, authenticated: bool = True) -> httpx.Response:
        if authenticated:
            backend_app.app.dependency_overrides[backend_app.require_auth] = lambda: {"email": "tester@example.com"}
        else:
            backend_app.app.dependency_overrides.pop(backend_app.require_auth, None)
        transport = httpx.ASGITransport(app=backend_app.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/api/recordings")

    async def test_requires_authentication(self):
        resp = await self._get_recordings(authenticated=False)
        self.assertEqual(resp.status_code, 401)

    async def test_exact_response_fields_and_newest_first_order(self):
        older = self.tmp_dir / "older.mp4"
        newer = self.tmp_dir / "newer.mp4"
        ignored = self.tmp_dir / "notes.txt"
        subdir = self.tmp_dir / "folder.mp4"

        _write_mp4(older, num_frames=50, fps=25.0)   # 2s
        _write_mp4(newer, num_frames=100, fps=25.0)  # 4s
        ignored.write_text("not a video")
        subdir.mkdir()

        older_mtime = 1_700_000_000
        newer_mtime = 1_700_003_600
        os.utime(older, (older_mtime, older_mtime))
        os.utime(newer, (newer_mtime, newer_mtime))

        resp = await self._get_recordings()
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        self.assertEqual(list(payload.keys()), ["recordings"])
        recs = payload["recordings"]
        self.assertEqual([r["filename"] for r in recs], ["newer.mp4", "older.mp4"])

        for rec, path in zip(recs, [newer, older]):
            st = path.stat()
            self.assertEqual(set(rec.keys()), {"filename", "size_mb", "created", "duration_s"})
            self.assertEqual(rec["filename"], path.name)
            self.assertEqual(rec["size_mb"], round(st.st_size / 1_048_576, 1))
            self.assertEqual(rec["created"], datetime.fromtimestamp(st.st_mtime).strftime("%b %d, %H:%M"))

        self.assertEqual(recs[0]["duration_s"], 4)
        self.assertEqual(recs[1]["duration_s"], 2)

    async def test_single_stat_call_per_mp4_entry(self):
        _write_mp4(self.tmp_dir / "a.mp4", num_frames=25, fps=25.0)
        _write_mp4(self.tmp_dir / "b.mp4", num_frames=25, fps=25.0)

        stat_counts: dict[str, int] = {}
        orig_scandir = os.scandir

        class _CountingEntry:
            def __init__(self, inner):
                self._inner = inner
                self.name = inner.name
                self.path = inner.path

            def stat(self, *args, **kwargs):
                stat_counts[self.name] = stat_counts.get(self.name, 0) + 1
                return self._inner.stat(*args, **kwargs)

        class _CountingScandir:
            def __init__(self, path):
                self._cm = orig_scandir(path)

            def __enter__(self):
                self._it = self._cm.__enter__()
                return (_CountingEntry(e) for e in self._it)

            def __exit__(self, *args):
                return self._cm.__exit__(*args)

        with patch.object(backend_app.os, "scandir", side_effect=_CountingScandir):
            resp = await self._get_recordings()

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(stat_counts, {"a.mp4": 1, "b.mp4": 1})

    async def test_cache_hit_and_invalidation_on_update_and_delete(self):
        clip = self.tmp_dir / "clip.mp4"
        _write_mp4(clip, num_frames=50, fps=25.0)  # 2s

        orig_vc = cv2.VideoCapture
        with patch.object(backend_app.cv2, "VideoCapture", side_effect=orig_vc) as mock_vc:
            # Cold request probes once.
            resp1 = await self._get_recordings()
            self.assertEqual(resp1.status_code, 200)
            self.assertEqual(resp1.json()["recordings"][0]["duration_s"], 2)
            self.assertEqual(mock_vc.call_count, 1)

            # Warm request hits cache without calling VideoCapture.
            resp2 = await self._get_recordings()
            self.assertEqual(resp2.status_code, 200)
            self.assertEqual(resp2.json()["recordings"][0]["duration_s"], 2)
            self.assertEqual(mock_vc.call_count, 1)

            # Updating the file (new size + mtime) invalidates cache and re-probes.
            _write_mp4(clip, num_frames=125, fps=25.0)  # 5s
            new_mtime = time.time() + 10
            os.utime(clip, (new_mtime, new_mtime))

            resp3 = await self._get_recordings()
            self.assertEqual(resp3.status_code, 200)
            self.assertEqual(resp3.json()["recordings"][0]["duration_s"], 5)
            self.assertEqual(mock_vc.call_count, 2)

            # Deleting the file removes its cache key.
            clip.unlink()
            resp4 = await self._get_recordings()
            self.assertEqual(resp4.status_code, 200)
            self.assertEqual(resp4.json()["recordings"], [])
            with backend_app._recordings_duration_cache_lock:
                self.assertEqual(len(backend_app._recordings_duration_cache), 0)

    async def test_missing_file_during_scan_is_skipped(self):
        present = self.tmp_dir / "present.mp4"
        _write_mp4(present, num_frames=50, fps=25.0)

        orig_scandir = os.scandir

        class _VanishingEntry:
            name = "vanished.mp4"
            path = str(self.tmp_dir / "vanished.mp4")

            def stat(self, *args, **kwargs):
                raise FileNotFoundError("file vanished")

        class _InjectingScandir:
            def __init__(self, path):
                self._cm = orig_scandir(path)

            def __enter__(self):
                entries = list(self._cm.__enter__())
                entries.append(_VanishingEntry())
                return iter(entries)

            def __exit__(self, *args):
                return self._cm.__exit__(*args)

        with patch.object(backend_app.os, "scandir", side_effect=_InjectingScandir):
            resp = await self._get_recordings()

        self.assertEqual(resp.status_code, 200)
        self.assertEqual([r["filename"] for r in resp.json()["recordings"]], ["present.mp4"])

    async def test_missing_recordings_dir_returns_empty_and_clears_cache(self):
        with backend_app._recordings_duration_cache_lock:
            backend_app._recordings_duration_cache["/stale.mp4"] = (1, 2, 3)
        backend_app.RECORDINGS_DIR = self.tmp_dir / "does_not_exist"

        resp = await self._get_recordings()
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"recordings": []})
        with backend_app._recordings_duration_cache_lock:
            self.assertEqual(backend_app._recordings_duration_cache, {})

    async def test_corrupt_or_invalid_video_fallback_and_release_in_finally(self):
        corrupt = self.tmp_dir / "corrupt.mp4"
        corrupt.write_bytes(b"not a valid mp4")

        # 1. Unreadable file -> duration_s == 0
        resp = await self._get_recordings()
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["recordings"][0]["duration_s"], 0)

        # 2. Non-positive fps/frames and exception during cap.get -> still releases cap
        with backend_app._recordings_duration_cache_lock:
            backend_app._recordings_duration_cache.clear()

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.get.side_effect = RuntimeError("probe boom")

        with patch.object(backend_app.cv2, "VideoCapture", return_value=fake_cap):
            resp_err = await self._get_recordings()

        self.assertEqual(resp_err.status_code, 200)
        self.assertEqual(resp_err.json()["recordings"][0]["duration_s"], 0)
        fake_cap.release.assert_called_once()

        # 3. Non-positive fps -> fallback 0 and release called
        with backend_app._recordings_duration_cache_lock:
            backend_app._recordings_duration_cache.clear()

        zero_fps_cap = MagicMock()
        zero_fps_cap.isOpened.return_value = True
        zero_fps_cap.get.side_effect = lambda prop: 0.0 if prop == cv2.CAP_PROP_FPS else 100.0

        with patch.object(backend_app.cv2, "VideoCapture", return_value=zero_fps_cap):
            resp_zero = await self._get_recordings()

        self.assertEqual(resp_zero.status_code, 200)
        self.assertEqual(resp_zero.json()["recordings"][0]["duration_s"], 0)
        zero_fps_cap.release.assert_called_once()

    async def test_event_loop_stays_responsive_during_slow_probe(self):
        for i in range(4):
            (self.tmp_dir / f"slow_{i}.mp4").write_bytes(b"placeholder")

        def slow_vc(_path):
            time.sleep(0.05)  # 4 * 50ms = 200ms blocking work in worker thread
            cap = MagicMock()
            cap.isOpened.return_value = True
            cap.get.side_effect = lambda prop: 25.0 if prop == cv2.CAP_PROP_FPS else 75.0
            return cap

        ticks = 0
        max_lag_s = 0.0
        stop = asyncio.Event()

        async def ticker():
            nonlocal ticks, max_lag_s
            interval = 0.01
            while not stop.is_set():
                t0 = time.perf_counter()
                await asyncio.sleep(interval)
                ticks += 1
                lag = time.perf_counter() - t0 - interval
                if lag > max_lag_s:
                    max_lag_s = lag

        with patch.object(backend_app.cv2, "VideoCapture", side_effect=slow_vc):
            task = asyncio.create_task(ticker())
            await asyncio.sleep(0.01)
            resp = await self._get_recordings()
            stop.set()
            await task

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(resp.json()["recordings"]), 4)
        self.assertTrue(all(r["duration_s"] == 3 for r in resp.json()["recordings"]))
        # Event loop should keep ticking smoothly while 200ms of probing runs off-thread.
        self.assertGreaterEqual(ticks, 10)
        self.assertLess(max_lag_s, 0.05)


if __name__ == "__main__":
    if "--benchmark" in sys.argv:
        sys.argv.remove("--benchmark")
        results = asyncio.run(benchmark_recordings_endpoint(50))
        print(json.dumps(results, indent=2))
    else:
        unittest.main()
