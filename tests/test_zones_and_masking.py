import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend import app as app_module
from backend.alert_manager import AlertManager
from backend.detector import Detector
from backend.zone_store import ZoneStore


SQUARE_TL = [
    {"x": 0.1, "y": 0.1},
    {"x": 0.4, "y": 0.1},
    {"x": 0.4, "y": 0.4},
    {"x": 0.1, "y": 0.4},
]

SQUARE_BR = [
    {"x": 0.6, "y": 0.6},
    {"x": 0.9, "y": 0.6},
    {"x": 0.9, "y": 0.9},
    {"x": 0.6, "y": 0.9},
]

SHELF_CENTER = [
    {"x": 0.42, "y": 0.2},
    {"x": 0.58, "y": 0.2},
    {"x": 0.58, "y": 0.5},
    {"x": 0.42, "y": 0.5},
]


class ZoneStoreTests(unittest.TestCase):
    def test_atomic_persistence_and_reload(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "zones.json"
            store = ZoneStore(path)
            self.assertEqual(store.list_zones(), [])

            z1 = store.add_zone(
                {"name": "Checkout PIN Pad", "type": "exclusion", "enabled": True, "points": SQUARE_TL}
            )
            z2 = store.add_zone({"zone": SHELF_CENTER})  # legacy payload -> merchandise

            self.assertEqual(z1["type"], "exclusion")
            self.assertEqual(z2["type"], "merchandise")
            self.assertTrue(path.exists())

            # Reload in a fresh store instance (simulates server restart)
            reloaded = ZoneStore(path)
            zones = reloaded.list_zones()
            self.assertEqual(len(zones), 2)
            self.assertEqual({z["id"] for z in zones}, {z1["id"], z2["id"]})

            # Delete only one zone
            self.assertTrue(reloaded.delete_zone(z1["id"]))
            self.assertFalse(reloaded.delete_zone("nonexistent-id"))
            after_delete = ZoneStore(path).list_zones()
            self.assertEqual(len(after_delete), 1)
            self.assertEqual(after_delete[0]["id"], z2["id"])

            # Clear all
            self.assertEqual(reloaded.clear_zones(), 1)
            self.assertEqual(ZoneStore(path).list_zones(), [])

    def test_validation_rejects_invalid_zones(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ZoneStore(Path(tmpdir) / "zones.json")
            with self.assertRaises(ValueError):
                store.add_zone({"type": "exclusion", "points": [{"x": 0.1, "y": 0.1}, {"x": 0.2, "y": 0.2}]})
            with self.assertRaises(ValueError):
                store.add_zone({"type": "invalid_type", "points": SQUARE_TL})
            with self.assertRaises(ValueError):
                store.add_zone({"type": "exclusion", "points": [{"x": "bad", "y": 0.1}, {"x": 0.2, "y": 0.2}, {"x": 0.3, "y": 0.3}]})


class DetectorMaskingTests(unittest.TestCase):
    def _make_detector(self, zones, scoring_mode="kinematic"):
        am = AlertManager(side_effects_enabled=False)
        det = Detector(
            alert_manager=am,
            use_demo_mode=True,
            zones=zones,
            scoring_mode=scoring_mode,
        )
        return det

    def test_pre_inference_masking_for_yolo_and_kinematic_frames(self):
        zones = [
            {"id": "ex-1", "name": "PIN Pad", "type": "exclusion", "enabled": True, "points": SQUARE_TL},
            {"id": "ex-2", "name": "Restroom", "type": "exclusion", "enabled": True, "points": SQUARE_BR},
            {"id": "ex-off", "name": "Disabled Mask", "type": "exclusion", "enabled": False, "points": SHELF_CENTER},
        ]
        det = self._make_detector(zones, scoring_mode="kinematic")
        # Force non-demo branch with stubbed YOLO and kinematic classifier
        det.use_demo_mode = False
        det.model = True
        det._kinematic_classifier = MagicMock()

        captured_yolo_frames = []
        det._run_yolo_detections = lambda frame, annotated: captured_yolo_frames.append(frame.copy())

        # Bright non-zero frame (200, 180, 160) everywhere
        H, W = 300, 400
        raw = np.full((H, W, 3), (200, 180, 160), dtype=np.uint8)

        # Process 3 frames so frame_count % 3 == 0 triggers _kinematic_frames.append
        for _ in range(3):
            annotated = det._process_frame(raw)

        # Verify caller's raw frame was not mutated
        self.assertTrue(np.all(raw == np.array([200, 180, 160], dtype=np.uint8)))

        # Verify YOLO received masked frames with 100% zeroed pixels inside both enabled exclusion zones
        self.assertEqual(len(captured_yolo_frames), 3)
        yolo_frame = captured_yolo_frames[-1]
        # Inside SQUARE_TL: x in [40..160], y in [30..120] -> sample strict interior [50:150, 40:110]
        self.assertTrue(np.all(yolo_frame[40:110, 50:150] == 0))
        # Inside SQUARE_BR: x in [240..360], y in [180..270] -> sample strict interior [250:350, 190:260]
        self.assertTrue(np.all(yolo_frame[190:260, 250:350] == 0))
        # Disabled exclusion zone (SHELF_CENTER) must NOT be masked
        self.assertTrue(np.all(yolo_frame[70:140, 175:225] == np.array([200, 180, 160], dtype=np.uint8)))
        # Outside all zones must remain untouched
        self.assertTrue(np.all(yolo_frame[5:20, 5:20] == np.array([200, 180, 160], dtype=np.uint8)))

        # Verify _kinematic_frames received masked frames with zeroed pixels inside both exclusion zones
        self.assertEqual(len(det._kinematic_frames), 1)
        kin_frame = det._kinematic_frames[-1]
        self.assertTrue(np.all(kin_frame[40:110, 50:150] == 0))
        self.assertTrue(np.all(kin_frame[190:260, 250:350] == 0))

        # Verify _frame_buffer and MJPEG output have redacted pixels in the interior of exclusion zones
        # (away from the top HUD bar/scoring text at y<=58 and the centered mask label)
        buf_frame = det._frame_buffer[-1]
        self.assertTrue(np.all(buf_frame[95:115, 130:155] == 0))
        self.assertTrue(np.all(buf_frame[185:205, 245:275] == 0))
        self.assertTrue(np.all(annotated[95:115, 130:155] == 0))
        self.assertTrue(np.all(annotated[185:205, 245:275] == 0))

        det._annotated_frame = annotated
        jpeg_bytes = det.get_annotated_frame_jpeg()
        self.assertIsNotNone(jpeg_bytes)
        decoded = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
        # Sample away from high-contrast 8x8 JPEG block edges
        self.assertLessEqual(int(decoded[95:110, 125:145].max()), 3)
        self.assertLessEqual(int(decoded[192:208, 256:280].max()), 3)

    def test_masking_works_in_heuristic_mode_and_supports_multiple_merchandise_zones(self):
        zones = [
            {"id": "ex-1", "name": "Cash Register", "type": "exclusion", "enabled": True, "points": SQUARE_TL},
            {"id": "sh-1", "name": "Shelf A", "type": "merchandise", "enabled": True, "points": SHELF_CENTER},
            {"id": "sh-2", "name": "Shelf B", "type": "merchandise", "enabled": True, "points": SQUARE_BR},
        ]
        det = self._make_detector(zones, scoring_mode="heuristic")
        det.use_demo_mode = False
        det.model = True

        captured = []
        det._run_yolo_detections = lambda frame, annotated: captured.append(frame.copy())
        frame = np.full((300, 400, 3), 220, dtype=np.uint8)
        det._process_frame(frame)
        self.assertTrue(np.all(captured[0][40:110, 50:150] == 0))

        # Verify heuristic _evaluate_suspicious detects wrist touch in second merchandise zone (Shelf B)
        # SQUARE_BR in 400x300 is x=[240..360], y=[180..270]
        snap = np.zeros((300, 400, 3), dtype=np.uint8)
        det._evaluate_suspicious(
            tid=7,
            pbox=(200, 100, 320, 290),
            wrists=[[300.0, 220.0]],
            hips=[[260.0, 240.0]],
            bags=[],
            hand_items=[],
            source_fixtures=[],
            snap=snap,
        )
        # Explicit source touch resets _recent_explicit_source_age[7] to 0
        self.assertEqual(det._recent_explicit_source_age[7], 0)

        # Wrist inside exclusion zone ONLY (not in any merchandise zone) must NOT count as explicit source touch
        det._evaluate_suspicious(
            tid=8,
            pbox=(40, 20, 160, 200),
            wrists=[[100.0, 75.0]],
            hips=[[100.0, 150.0]],
            bags=[],
            hand_items=[],
            source_fixtures=[],
            snap=snap,
        )
        self.assertGreater(det._recent_explicit_source_age[8], 0)

    def test_mask_cache_reuse_rebuild_and_cpu_latency(self):
        zones = [
            {"id": "ex-1", "name": "PIN Pad", "type": "exclusion", "enabled": True, "points": SQUARE_TL},
            {"id": "ex-2", "name": "Doorway", "type": "exclusion", "enabled": True, "points": SQUARE_BR},
        ]
        det = self._make_detector(zones)

        frame_540 = np.full((540, 960, 3), 180, dtype=np.uint8)
        det._apply_exclusion_mask(frame_540)
        first_mask_obj = det._inv_exclusion_mask
        self.assertIsNotNone(first_mask_obj)

        # Second call with same resolution reuses exact cached mask object
        det._apply_exclusion_mask(frame_540)
        self.assertIs(det._inv_exclusion_mask, first_mask_obj)

        # Resolution change rebuilds cache
        frame_720 = np.full((720, 1280, 3), 180, dtype=np.uint8)
        det._apply_exclusion_mask(frame_720)
        second_mask_obj = det._inv_exclusion_mask
        self.assertIsNot(second_mask_obj, first_mask_obj)
        self.assertEqual(second_mask_obj.shape, (720, 1280))

        # Zone change invalidates and rebuilds cache
        det.set_zones([zones[0]])
        det._apply_exclusion_mask(frame_720)
        self.assertIsNot(det._inv_exclusion_mask, second_mask_obj)

        # Benchmark cached mask application on 960x540 (must be < 1 ms/frame on CPU)
        det._apply_exclusion_mask(frame_540)  # warm cache
        iters = 100
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = det._apply_exclusion_mask(frame_540)
        avg_ms = ((time.perf_counter() - t0) / iters) * 1000.0
        self.assertLess(avg_ms, 1.0, f"Expected < 1.0 ms/frame on CPU, got {avg_ms:.3f} ms")


class ZonesAPITests(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._zones_file = Path(self._tmpdir.name) / "zones.json"
        self._orig_store = app_module.zone_store
        self._orig_detector = app_module.detector
        app_module.zone_store = ZoneStore(self._zones_file)
        app_module.detector = None

        # Register a test-only helper route? Better: inject session via dependency override for auth tests,
        # and also verify unauthenticated calls fail with 401 before overriding.
        self.client = TestClient(app_module.app)

    def tearDown(self):
        app_module.app.dependency_overrides.clear()
        if app_module.detector:
            app_module.detector.stop()
        app_module.detector = self._orig_detector
        app_module.zone_store = self._orig_store
        self._tmpdir.cleanup()

    def _enable_test_auth(self):
        app_module.app.dependency_overrides[app_module.require_auth] = lambda: {
            "email": "operator@example.com",
            "name": "Test Operator",
        }

    def test_zones_endpoints_require_auth(self):
        app_module.app.dependency_overrides.clear()
        self.assertEqual(self.client.get("/api/zones").status_code, 401)
        self.assertEqual(
            self.client.post("/api/zones", json={"type": "exclusion", "points": SQUARE_TL}).status_code,
            401,
        )
        self.assertEqual(self.client.delete("/api/zones/some-id").status_code, 401)
        self.assertEqual(self.client.delete("/api/zones").status_code, 401)

    def test_multi_zone_crud_legacy_compat_and_restart_persistence(self):
        self._enable_test_auth()

        # Initially empty
        res = self.client.get("/api/zones")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["zones"], [])

        # Create 2 exclusion zones + 1 legacy shelf zone
        r1 = self.client.post(
            "/api/zones",
            json={"name": "Checkout PIN Pad", "type": "exclusion", "enabled": True, "points": SQUARE_TL},
        )
        self.assertEqual(r1.status_code, 200)
        z1 = r1.json()["zone"]
        self.assertEqual(z1["type"], "exclusion")
        self.assertEqual(z1["name"], "Checkout PIN Pad")

        r2 = self.client.post(
            "/api/zones",
            json={"name": "Restroom Doorway", "type": "exclusion", "enabled": True, "points": SQUARE_BR},
        )
        self.assertEqual(r2.status_code, 200)
        z2 = r2.json()["zone"]

        # Legacy payload { "zone": [...] } must still create a merchandise zone
        r3 = self.client.post("/api/zones", json={"zone": SHELF_CENTER})
        self.assertEqual(r3.status_code, 200)
        z3 = r3.json()["zone"]
        self.assertEqual(z3["type"], "merchandise")

        # GET /api/zones returns all 3
        all_zones = self.client.get("/api/zones").json()["zones"]
        self.assertEqual(len(all_zones), 3)

        # DELETE /api/zones/{id} removes only the target zone
        del_res = self.client.delete(f"/api/zones/{z2['id']}")
        self.assertEqual(del_res.status_code, 200)
        remaining = self.client.get("/api/zones").json()["zones"]
        self.assertEqual([z["id"] for z in remaining], [z1["id"], z3["id"]])

        # Deleting missing ID returns 404
        self.assertEqual(self.client.delete("/api/zones/does-not-exist").status_code, 404)

        # Simulate server restart: reload ZoneStore from disk and build a fresh Detector
        app_module.zone_store = ZoneStore(self._zones_file)
        restarted_zones = self.client.get("/api/zones").json()["zones"]
        self.assertEqual(len(restarted_zones), 2)

        det = app_module._build_detector(use_demo=True, recording_path=None, camera_id="CAM-TEST")
        self.assertEqual(len(det.get_zones()), 2)

        # Verify new detector masks exclusion zone on its very first frame
        raw = np.full((300, 400, 3), 240, dtype=np.uint8)
        masked = det._apply_exclusion_mask(raw)
        self.assertTrue(np.all(masked[40:110, 50:150] == 0))

        # DELETE /api/zones clears all
        clear_res = self.client.delete("/api/zones")
        self.assertEqual(clear_res.status_code, 200)
        self.assertEqual(self.client.get("/api/zones").json()["zones"], [])


if __name__ == "__main__":
    unittest.main()
