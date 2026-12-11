import sys
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.alert_manager import AlertManager
from backend.detector import Detector, normalize_zones


class _StubKinematicClassifier:
    def __init__(self, probability: float, nn_prob: float = 0.60, tree_prob: float = 0.60):
        self.probability = probability
        self.nn_prob = nn_prob
        self.tree_prob = tree_prob

    def predict_frames(self, frames, threshold: float = 0.50):
        return {
            "probability": self.probability,
            "nn_probability": self.nn_prob,
            "tree_probability": self.tree_prob,
            "is_shoplifting": self.probability >= threshold,
        }


def _make_square_zone(x1: float, y1: float, x2: float, y2: float) -> list[dict]:
    return [
        {"x": x1, "y": y1},
        {"x": x2, "y": y1},
        {"x": x2, "y": y2},
        {"x": x1, "y": y2},
    ]


def _make_detector(
    *,
    probability: float = 0.60,
    zones: list | None = None,
    kinematic_threshold: float = 0.50,
    context_gating_enabled: bool = True,
    context_no_object_threshold_offset: float = 0.15,
    context_checkout_min_ratio: float = 0.50,
    context_require_merchandise_contact: bool = True,
) -> tuple[Detector, AlertManager]:
    manager = AlertManager(side_effects_enabled=False)
    det = Detector(
        alert_manager=manager,
        camera_id="TEST-CAM",
        use_demo_mode=True,
        benchmark_mode=True,
        scoring_mode="kinematic",
        kinematic_threshold=kinematic_threshold,
        zones=zones,
        context_gating_enabled=context_gating_enabled,
        context_no_object_threshold_offset=context_no_object_threshold_offset,
        context_checkout_min_ratio=context_checkout_min_ratio,
        context_require_merchandise_contact=context_require_merchandise_contact,
    )
    det._kinematic_classifier = _StubKinematicClassifier(
        probability=probability,
        nn_prob=probability,
        tree_prob=probability,
    )
    return det, manager


class KinematicContextGatingTests(unittest.TestCase):
    def setUp(self):
        self.snap = np.zeros((240, 320, 3), dtype=np.uint8)
        self.frames = [self.snap] * 32

    def test_checkout_zone_suppresses_when_centroid_inside(self):
        checkout_zone = {
            "id": "z-chk",
            "type": "checkout",
            "name": "Register 1",
            "points": _make_square_zone(0.55, 0.20, 0.95, 0.90),
        }
        det, mgr = _make_detector(probability=0.88, zones=[checkout_zone])
        contexts = [
            {
                "person_count": 1,
                "wrists_norm": [(0.70, 0.50)],
                "centroids_norm": {7: (0.75, 0.55)},
                "untracked_centroids_norm": [],
                "carried_bag_proximity": True,
                "handheld_item_present": True,
                "source_fixture_present": False,
            }
            for _ in range(32)
        ]

        det._score_kinematic_once(self.frames, self.snap, person_id=7, contexts=contexts)

        self.assertEqual(mgr.total_count, 0)
        self.assertIsNotNone(det._kinematic_last_gate)
        self.assertFalse(det._kinematic_last_gate["allow_alert"])
        self.assertEqual(det._kinematic_last_gate["reason"], "suppressed_checkout_zone")

    def test_checkout_zone_allows_when_centroid_outside(self):
        checkout_zone = {
            "id": "z-chk",
            "type": "checkout",
            "name": "Register 1",
            "points": _make_square_zone(0.65, 0.20, 0.95, 0.90),
        }
        det, mgr = _make_detector(probability=0.72, zones=[checkout_zone])
        contexts = [
            {
                "person_count": 1,
                "wrists_norm": [(0.20, 0.45)],
                "centroids_norm": {7: (0.25, 0.55)},
                "untracked_centroids_norm": [],
                "carried_bag_proximity": True,
                "handheld_item_present": False,
                "source_fixture_present": False,
            }
            for _ in range(32)
        ]

        det._score_kinematic_once(self.frames, self.snap, person_id=7, contexts=contexts)

        self.assertEqual(mgr.total_count, 1)
        self.assertEqual(det._kinematic_last_gate["reason"], "pass")
        self.assertIn("gate=pass", mgr.get_recent(1)[0]["description"])
        self.assertIn("bag", mgr.get_recent(1)[0]["description"])

    def test_merchandise_zone_requires_wrist_contact_hit_vs_miss(self):
        merch_zone = {
            "id": "z-merch",
            "type": "merchandise",
            "name": "Aisle 1",
            "points": _make_square_zone(0.10, 0.10, 0.40, 0.60),
        }

        # Miss: wrists stay outside merchandise polygon
        det_miss, mgr_miss = _make_detector(probability=0.82, zones=[merch_zone])
        miss_contexts = [
            {
                "person_count": 1,
                "wrists_norm": [(0.75, 0.75)],
                "centroids_norm": {3: (0.75, 0.70)},
                "untracked_centroids_norm": [],
                "carried_bag_proximity": True,
                "handheld_item_present": True,
                "source_fixture_present": False,
            }
            for _ in range(32)
        ]
        det_miss._score_kinematic_once(self.frames, self.snap, person_id=3, contexts=miss_contexts)
        self.assertEqual(mgr_miss.total_count, 0)
        self.assertEqual(det_miss._kinematic_last_gate["reason"], "suppressed_no_merchandise_contact")

        # Hit: wrist enters merchandise polygon on at least one frame
        det_hit, mgr_hit = _make_detector(probability=0.82, zones=[merch_zone])
        hit_contexts = list(miss_contexts)
        hit_contexts[5] = {
            "person_count": 1,
            "wrists_norm": [(0.25, 0.30)],
            "centroids_norm": {3: (0.45, 0.50)},
            "untracked_centroids_norm": [],
            "carried_bag_proximity": True,
            "handheld_item_present": False,
            "source_fixture_present": False,
        }
        det_hit._score_kinematic_once(self.frames, self.snap, person_id=3, contexts=hit_contexts)
        self.assertEqual(mgr_hit.total_count, 1)
        self.assertEqual(det_hit._kinematic_last_gate["reason"], "pass")
        self.assertIn("merch_zone", mgr_hit.get_recent(1)[0]["description"])

    def test_no_zone_fallback_applies_offset_without_object_context(self):
        # Borderline score (0.58) with no bag/item/fixture should be suppressed (eff_thr = 0.65)
        det_no_obj, mgr_no_obj = _make_detector(
            probability=0.58,
            zones=None,
            kinematic_threshold=0.50,
            context_no_object_threshold_offset=0.15,
        )
        empty_contexts = [
            {
                "person_count": 1,
                "wrists_norm": [(0.50, 0.50)],
                "centroids_norm": {1: (0.50, 0.55)},
                "untracked_centroids_norm": [],
                "carried_bag_proximity": False,
                "handheld_item_present": False,
                "source_fixture_present": False,
            }
            for _ in range(32)
        ]
        det_no_obj._score_kinematic_once(self.frames, self.snap, person_id=1, contexts=empty_contexts)
        self.assertEqual(mgr_no_obj.total_count, 0)
        self.assertEqual(det_no_obj._kinematic_last_gate["reason"], "suppressed_no_object_context")
        self.assertAlmostEqual(det_no_obj._kinematic_last_gate["effective_threshold"], 0.65)

        # High confidence (0.70) without object context still alerts (>= 0.65)
        det_high, mgr_high = _make_detector(
            probability=0.70,
            zones=None,
            kinematic_threshold=0.50,
            context_no_object_threshold_offset=0.15,
        )
        det_high._score_kinematic_once(self.frames, self.snap, person_id=1, contexts=empty_contexts)
        self.assertEqual(mgr_high.total_count, 1)
        self.assertEqual(det_high._kinematic_last_gate["reason"], "pass")

        # Borderline score (0.58) WITH handheld item context clears base threshold (0.50)
        det_item, mgr_item = _make_detector(
            probability=0.58,
            zones=None,
            kinematic_threshold=0.50,
            context_no_object_threshold_offset=0.15,
        )
        item_contexts = list(empty_contexts)
        item_contexts[10] = {
            "person_count": 1,
            "wrists_norm": [(0.50, 0.50)],
            "centroids_norm": {1: (0.50, 0.55)},
            "untracked_centroids_norm": [],
            "carried_bag_proximity": False,
            "handheld_item_present": True,
            "source_fixture_present": False,
        }
        det_item._score_kinematic_once(self.frames, self.snap, person_id=1, contexts=item_contexts)
        self.assertEqual(mgr_item.total_count, 1)
        self.assertAlmostEqual(det_item._kinematic_last_gate["effective_threshold"], 0.50)
        self.assertIn("item", mgr_item.get_recent(1)[0]["description"])

    def test_disabling_gate_reproduces_baseline_kinematic_behavior(self):
        checkout_zone = {
            "id": "z-chk",
            "type": "checkout",
            "name": "Register",
            "points": _make_square_zone(0.0, 0.0, 1.0, 1.0),
        }
        det, mgr = _make_detector(
            probability=0.55,
            zones=[checkout_zone],
            kinematic_threshold=0.50,
            context_gating_enabled=False,
        )
        contexts = [
            {
                "person_count": 1,
                "wrists_norm": [(0.50, 0.50)],
                "centroids_norm": {2: (0.50, 0.50)},
                "untracked_centroids_norm": [],
                "carried_bag_proximity": False,
                "handheld_item_present": False,
                "source_fixture_present": False,
            }
            for _ in range(32)
        ]
        det._score_kinematic_once(self.frames, self.snap, person_id=2, contexts=contexts)
        self.assertEqual(mgr.total_count, 1)
        self.assertEqual(det._kinematic_last_gate["reason"], "gate_disabled_pass")

    def test_build_frame_context_and_zone_rendering(self):
        persons = [
            (4, [100.0, 40.0, 200.0, 220.0], 0.9, [[150.0, 120.0]], [], [], None),
        ]
        bags = [(10, [140.0, 110.0, 190.0, 180.0])]
        hand_items = [(20, 39, [145.0, 115.0, 165.0, 135.0])]
        source_fixtures = [(30, 72, [80.0, 50.0, 145.0, 200.0])]

        ctx = Detector._build_frame_context((240, 320), persons, bags, hand_items, source_fixtures)
        self.assertEqual(ctx["person_count"], 1)
        self.assertTrue(ctx["carried_bag_proximity"])
        self.assertTrue(ctx["handheld_item_present"])
        self.assertTrue(ctx["source_fixture_present"])
        self.assertIn(4, ctx["centroids_norm"])

        det, _ = _make_detector(
            zones=[
                {"type": "merchandise", "points": _make_square_zone(0.1, 0.1, 0.4, 0.5)},
                {"type": "checkout", "points": _make_square_zone(0.6, 0.2, 0.9, 0.8)},
            ]
        )
        det._annotated_frame = self.snap.copy()
        det._draw_hud(det._annotated_frame)
        jpeg = det.get_annotated_frame_jpeg()
        self.assertIsNotNone(jpeg)
        self.assertGreater(len(jpeg), 100)

    def test_legacy_single_polygon_normalization(self):
        legacy = _make_square_zone(0.1, 0.2, 0.5, 0.6)
        normalized = normalize_zones(legacy)
        self.assertEqual(len(normalized), 1)
        self.assertEqual(normalized[0]["type"], "merchandise")
        self.assertEqual(len(normalized[0]["points"]), 4)


class ZonesAndConfigApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend_dir = str(Path(__file__).resolve().parent.parent / "backend")
        if backend_dir not in sys.path:
            sys.path.insert(0, backend_dir)
        import app as app_module  # noqa: E402

        cls.app_module = app_module
        cls.app_module.app.dependency_overrides[cls.app_module.require_auth] = lambda: {
            "email": "operator@example.com"
        }
        cls.client = TestClient(cls.app_module.app)

    @classmethod
    def tearDownClass(cls):
        cls.app_module.app.dependency_overrides.clear()

    def setUp(self):
        self.client.delete("/api/zones")

    def test_legacy_single_polygon_post_becomes_merchandise_zone(self):
        poly = _make_square_zone(0.1, 0.1, 0.4, 0.5)
        resp = self.client.post("/api/zones", json={"zone": poly})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(len(body["zones"]), 1)
        self.assertEqual(body["zones"][0]["type"], "merchandise")
        self.assertEqual(len(body["zone"]), 4)

    def test_multi_zone_typed_crud_and_validation(self):
        zones = [
            {"type": "merchandise", "name": "Shelf A", "points": _make_square_zone(0.1, 0.1, 0.4, 0.5)},
            {"type": "checkout", "name": "Register 1", "points": _make_square_zone(0.6, 0.2, 0.9, 0.8)},
        ]
        resp = self.client.post("/api/zones", json={"zones": zones})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(len(body["zones"]), 2)
        self.assertEqual(body["zones"][0]["type"], "merchandise")
        self.assertEqual(body["zones"][1]["type"], "checkout")

        get_resp = self.client.get("/api/zones")
        self.assertEqual(get_resp.status_code, 200)
        self.assertEqual(len(get_resp.json()["zones"]), 2)

        bad_resp = self.client.post("/api/zones", json={"zone": _make_square_zone(0.1, 0.1, 0.3, 0.3), "type": "unknown"})
        self.assertEqual(bad_resp.status_code, 400)

        del_resp = self.client.delete("/api/zones")
        self.assertEqual(del_resp.status_code, 200)
        self.assertEqual(del_resp.json()["zones"], [])

    def test_detector_config_reports_context_gating_settings(self):
        resp = self.client.get("/api/detector/config")
        self.assertEqual(resp.status_code, 200)
        cfg = resp.json()
        self.assertIn("context_gating_enabled", cfg)
        self.assertIn("context_no_object_threshold_offset", cfg)
        self.assertIn("context_checkout_min_ratio", cfg)
        self.assertIn("context_require_merchandise_contact", cfg)


if __name__ == "__main__":
    unittest.main()
