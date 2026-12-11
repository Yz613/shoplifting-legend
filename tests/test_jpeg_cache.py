import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = str(REPO_ROOT / "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import app as app_mod  # noqa: E402
from alert_manager import AlertManager  # noqa: E402
from detector import Detector  # noqa: E402


def _make_detector(custom_zone=None) -> Detector:
    return Detector(
        alert_manager=AlertManager(),
        camera_id="TEST-CAM",
        use_demo_mode=True,
        scoring_mode="heuristic",
        custom_zone=custom_zone,
    )


def _publish_frame(det: Detector, frame: np.ndarray) -> None:
    with det._lock:
        det._annotated_frame = frame
        det._frame_version += 1
        det._cached_jpeg = None
        det._cached_jpeg_version = None


def _decode_bgr(jpeg_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert img is not None
    return img


def _has_magenta_pixels(img_bgr: np.ndarray) -> bool:
    """Detect pixels close to BGR (217, 70, 239) accounting for JPEG compression."""
    b = img_bgr[:, :, 0].astype(np.int16)
    g = img_bgr[:, :, 1].astype(np.int16)
    r = img_bgr[:, :, 2].astype(np.int16)
    dist = np.abs(b - 217) + np.abs(g - 70) + np.abs(r - 239)
    return bool(np.any(dist < 60))


class JpegCacheTests(unittest.TestCase):
    def setUp(self):
        app_mod._waiting_jpeg.cache_clear()

    def test_unchanged_frame_encodes_only_once(self):
        det = _make_detector()
        frame = np.full((240, 320, 3), 40, dtype=np.uint8)
        _publish_frame(det, frame)

        real_imencode = cv2.imencode
        with mock.patch.object(cv2, "imencode", wraps=real_imencode) as spy:
            first = det.get_annotated_frame_jpeg()
            second = det.get_annotated_frame_jpeg()
            third = det.get_annotated_frame_jpeg()

        self.assertIsNotNone(first)
        self.assertIs(first, second)
        self.assertIs(second, third)
        self.assertEqual(spy.call_count, 1)
        # Verify JPEG quality 82 is preserved
        self.assertEqual(spy.call_args[0][2], [cv2.IMWRITE_JPEG_QUALITY, 82])

    def test_new_frame_publication_invalidates_cache(self):
        det = _make_detector()
        frame1 = np.full((240, 320, 3), 20, dtype=np.uint8)
        frame2 = np.full((240, 320, 3), 200, dtype=np.uint8)
        _publish_frame(det, frame1)

        real_imencode = cv2.imencode
        with mock.patch.object(cv2, "imencode", wraps=real_imencode) as spy:
            jpeg1 = det.get_annotated_frame_jpeg()
            _publish_frame(det, frame2)
            jpeg2 = det.get_annotated_frame_jpeg()

        self.assertEqual(spy.call_count, 2)
        self.assertNotEqual(jpeg1, jpeg2)

    def test_set_custom_zone_invalidates_cache_renders_magenta_without_mutating_frame(self):
        det = _make_detector()
        raw_frame = np.zeros((240, 320, 3), dtype=np.uint8)
        original_copy = raw_frame.copy()
        _publish_frame(det, raw_frame)

        # Prime cache without zone
        jpeg_no_zone = det.get_annotated_frame_jpeg()
        self.assertFalse(_has_magenta_pixels(_decode_bgr(jpeg_no_zone)))

        zone = [
            {"x": 0.2, "y": 0.2},
            {"x": 0.8, "y": 0.2},
            {"x": 0.8, "y": 0.8},
            {"x": 0.2, "y": 0.8},
        ]
        real_imencode = cv2.imencode
        with mock.patch.object(cv2, "imencode", wraps=real_imencode) as spy:
            det.set_custom_zone(zone)
            jpeg_with_zone = det.get_annotated_frame_jpeg()
            # Subsequent read hits cache
            jpeg_with_zone_cached = det.get_annotated_frame_jpeg()

        self.assertEqual(spy.call_count, 1)
        self.assertIs(jpeg_with_zone, jpeg_with_zone_cached)
        self.assertTrue(_has_magenta_pixels(_decode_bgr(jpeg_with_zone)))
        # Ensure self._annotated_frame was never mutated in place
        np.testing.assert_array_equal(det._annotated_frame, original_copy)

    def test_clear_custom_zone_invalidates_cache_and_removes_polyline(self):
        zone = [
            {"x": 0.2, "y": 0.2},
            {"x": 0.8, "y": 0.2},
            {"x": 0.8, "y": 0.8},
            {"x": 0.2, "y": 0.8},
        ]
        det = _make_detector(custom_zone=zone)
        raw_frame = np.zeros((240, 320, 3), dtype=np.uint8)
        _publish_frame(det, raw_frame)

        jpeg_with_zone = det.get_annotated_frame_jpeg()
        self.assertTrue(_has_magenta_pixels(_decode_bgr(jpeg_with_zone)))

        det.set_custom_zone(None)
        jpeg_cleared = det.get_annotated_frame_jpeg()
        self.assertFalse(_has_magenta_pixels(_decode_bgr(jpeg_cleared)))

    def test_reset_for_new_source_clears_frame_and_cache(self):
        det = _make_detector()
        _publish_frame(det, np.full((120, 160, 3), 50, dtype=np.uint8))
        self.assertIsNotNone(det.get_annotated_frame_jpeg())
        self.assertIsNotNone(det._cached_jpeg)

        prev_version = det._frame_version
        det.reset_for_new_source()

        self.assertIsNone(det._annotated_frame)
        self.assertIsNone(det._cached_jpeg)
        self.assertIsNone(det._cached_jpeg_version)
        self.assertGreater(det._frame_version, prev_version)
        self.assertIsNone(det.get_annotated_frame_jpeg())

    def test_stale_off_lock_encode_does_not_overwrite_newer_frame_version(self):
        det = _make_detector()
        frame1 = np.full((120, 160, 3), 10, dtype=np.uint8)
        frame2 = np.full((120, 160, 3), 240, dtype=np.uint8)
        _publish_frame(det, frame1)

        real_imencode = cv2.imencode
        injected = {"done": False}
        newer_sentinel = b"newer-cached-jpeg"

        def imencode_with_concurrent_publish(ext, img, params=None):
            # Confirm _lock is NOT held during cv2.imencode
            acquired = det._lock.acquire(blocking=False)
            self.assertTrue(acquired, "Detector._lock must not be held during cv2.imencode")
            det._lock.release()

            if not injected["done"]:
                injected["done"] = True
                # Simulate a newer frame being published and already cached while this encode runs
                with det._lock:
                    det._annotated_frame = frame2
                    det._frame_version += 1
                    det._cached_jpeg = newer_sentinel
                    det._cached_jpeg_version = (det._frame_version, det._zone_version)
            return real_imencode(ext, img, params)

        with mock.patch.object(cv2, "imencode", side_effect=imencode_with_concurrent_publish):
            stale_result = det.get_annotated_frame_jpeg()

        self.assertIsNotNone(stale_result)
        self.assertNotEqual(stale_result, newer_sentinel)
        # Newer cache entry must remain intact
        self.assertEqual(det._cached_jpeg, newer_sentinel)
        self.assertEqual(det.get_annotated_frame_jpeg(), newer_sentinel)

    def test_stale_off_lock_encode_does_not_overwrite_newer_zone_version(self):
        det = _make_detector()
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        _publish_frame(det, frame)

        real_imencode = cv2.imencode
        injected = {"done": False}

        def imencode_with_zone_update(ext, img, params=None):
            if not injected["done"]:
                injected["done"] = True
                det.set_custom_zone([
                    {"x": 0.1, "y": 0.1},
                    {"x": 0.9, "y": 0.1},
                    {"x": 0.9, "y": 0.9},
                ])
            return real_imencode(ext, img, params)

        with mock.patch.object(cv2, "imencode", side_effect=imencode_with_zone_update):
            det.get_annotated_frame_jpeg()

        # Stale encode must not have populated the cache for the new zone version
        self.assertIsNone(det._cached_jpeg)
        # Next call encodes with the new magenta zone
        fresh = det.get_annotated_frame_jpeg()
        self.assertTrue(_has_magenta_pixels(_decode_bgr(fresh)))

    def test_concurrent_cache_miss_serializes_encode_to_single_imencode(self):
        det = _make_detector()
        _publish_frame(det, np.full((240, 320, 3), 100, dtype=np.uint8))

        real_imencode = cv2.imencode
        num_threads = 8
        barrier = threading.Barrier(num_threads)
        results = [None] * num_threads

        def slow_imencode(ext, img, params=None):
            threading.Event().wait(0.02)
            return real_imencode(ext, img, params)

        def worker(idx):
            barrier.wait()
            results[idx] = det.get_annotated_frame_jpeg()

        with mock.patch.object(cv2, "imencode", side_effect=slow_imencode) as spy:
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5)

        self.assertEqual(spy.call_count, 1)
        for res in results:
            self.assertIs(res, results[0])

    def test_demo_loop_increments_frame_version_and_invalidates_cache(self):
        det = _make_detector()
        gen = det._demo_loop()
        try:
            next(gen)
            v1 = det._frame_version
            j1 = det.get_annotated_frame_jpeg()
            self.assertIsNotNone(j1)
            self.assertIsNotNone(det._cached_jpeg)

            next(gen)
            v2 = det._frame_version
            self.assertEqual(v2, v1 + 1)
            self.assertIsNone(det._cached_jpeg)
        finally:
            det.stop()
            gen.close()

    def test_waiting_jpeg_caches_by_message_pair(self):
        app_mod._waiting_jpeg.cache_clear()
        real_imencode = cv2.imencode
        with mock.patch.object(cv2, "imencode", wraps=real_imencode) as spy:
            a1 = app_mod._waiting_jpeg("Upload a video to begin", "Use '📂 Upload Video' above")
            a2 = app_mod._waiting_jpeg("Upload a video to begin", "Use '📂 Upload Video' above")
            b1 = app_mod._waiting_jpeg("Initializing…")
            b2 = app_mod._waiting_jpeg("Initializing…")

        self.assertIs(a1, a2)
        self.assertIs(b1, b2)
        self.assertNotEqual(a1, b1)
        self.assertEqual(spy.call_count, 2)
        self.assertEqual(app_mod._waiting_jpeg.cache_info().maxsize, 8)
        self.assertEqual(app_mod._waiting_jpeg.cache_info().hits, 2)
        self.assertEqual(app_mod._waiting_jpeg.cache_info().misses, 2)


if __name__ == "__main__":
    unittest.main()
