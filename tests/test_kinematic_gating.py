import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from backend.alert_manager import AlertManager
from backend.detector import BAG_CLASSES, Detector, HAND_ITEM_CLASSES, SOURCE_FIXTURE_CLASSES


class _FakeTensor:
    def __init__(self, data):
        self._data = data

    def tolist(self):
        return list(self._data)

    def __int__(self):
        return int(self._data)

    def __float__(self):
        return float(self._data)


class _FakeBoxes:
    def __init__(self, entries):
        """entries: list of (xyxy, cls_id, track_id, conf)"""
        self.xyxy = [_FakeTensor(e[0]) for e in entries]
        self.cls = [_FakeTensor(e[1]) for e in entries]
        self.id = [_FakeTensor(e[2]) for e in entries] if all(e[2] is not None for e in entries) else None
        self.conf = [_FakeTensor(e[3]) for e in entries]

    def __len__(self):
        return len(self.xyxy)


class _FakeKeypoints:
    def __init__(self, kpts_per_person):
        self.xy = [[_FakeTensor(pt) for pt in kpts] for kpts in kpts_per_person]


class _FakeResult:
    def __init__(self, boxes=None, keypoints=None):
        self.boxes = boxes
        self.keypoints = keypoints


def _make_pose_result(person_box, left_wrist=(0.0, 0.0), right_wrist=(0.0, 0.0), track_id=1):
    kpts = [[0.0, 0.0] for _ in range(17)]
    kpts[9] = list(left_wrist)
    kpts[10] = list(right_wrist)
    boxes = _FakeBoxes([(person_box, 0, track_id, 0.92)])
    return [_FakeResult(boxes=boxes, keypoints=_FakeKeypoints([kpts]))]


def _make_object_result(detections):
    """detections: list of (xyxy, cls_id, track_id, conf)"""
    if not detections:
        return [_FakeResult(boxes=None)]
    return [_FakeResult(boxes=_FakeBoxes(detections))]


def _make_detector(
    *,
    scoring_mode="kinematic",
    custom_zone=None,
    kinematic_zone_min_frames=1,
    kinematic_object_mode="off",
    kinematic_score_every_frames=3,
    classifier_result=None,
):
    am = AlertManager(side_effects_enabled=False)
    am.cooldown_seconds = 0
    with patch("backend.detector.YOLO_AVAILABLE", False):
        det = Detector(
            alert_manager=am,
            camera_id="TEST-CAM",
            use_demo_mode=False,
            custom_zone=custom_zone,
            benchmark_mode=True,
            scoring_mode=scoring_mode,
            kinematic_threshold=0.50,
            kinematic_score_every_frames=kinematic_score_every_frames,
            kinematic_zone_min_frames=kinematic_zone_min_frames,
            kinematic_object_mode=kinematic_object_mode,
        )
    det.use_demo_mode = False
    det.model = True
    det.device = "cpu"
    det.use_half = False
    det.model_pose = MagicMock()
    det.model_bag = MagicMock()
    det.model_bag.track.return_value = _make_object_result([])
    det.model_bag.predict.return_value = _make_object_result([])

    if scoring_mode == "kinematic":
        clf = MagicMock()
        clf.predict_frames.return_value = classifier_result or {
            "probability": 0.88,
            "nn_probability": 0.90,
            "tree_probability": 0.86,
            "is_shoplifting": True,
        }
        det._kinematic_classifier = clf
    return det


# Normalized polygon covering the right half of the frame: x in [0.6, 0.95], y in [0.1, 0.9]
RIGHT_ZONE = [
    {"x": 0.60, "y": 0.10},
    {"x": 0.95, "y": 0.10},
    {"x": 0.95, "y": 0.90},
    {"x": 0.60, "y": 0.90},
]


class KinematicZoneGatingTests(unittest.TestCase):
    def _run_frames(self, det, count, frame_shape=(200, 400, 3)):
        frame = np.zeros(frame_shape, dtype=np.uint8)
        for _ in range(count):
            annotated = det._process_frame(frame)
            det._annotated_frame = annotated

    def test_zone_gating_suppresses_out_of_zone_alerts_and_fires_in_zone_wrist(self):
        det = _make_detector(
            custom_zone=RIGHT_ZONE,
            kinematic_score_every_frames=96,
        )
        # Person stays completely on the left side (x in [20, 100]), outside RIGHT_ZONE ([240, 380])
        det.model_pose.track.return_value = _make_pose_result(
            person_box=[20, 40, 100, 180],
            left_wrist=(40, 90),
            right_wrist=(90, 90),
            track_id=7,
        )

        # Run synchronously by patching Thread so any triggered score executes immediately
        with patch("backend.detector.threading.Thread") as mock_thread:
            mock_thread.side_effect = lambda target, args=(), daemon=True: MagicMock(
                start=lambda: target(*args)
            )
            self._run_frames(det, 96)

        self.assertEqual(len(det._kinematic_frames), 32)
        self.assertEqual(len(det._kinematic_zone_contacts), 32)
        self.assertEqual(sum(det._kinematic_zone_contacts), 0)
        self.assertEqual(det.alert_manager.total_count, 0)
        det._kinematic_classifier.predict_frames.assert_not_called()

        # Final kinematic score should also be suppressed when out of zone
        det._final_kinematic_score()
        self.assertEqual(det.alert_manager.total_count, 0)
        det._kinematic_classifier.predict_frames.assert_not_called()

        # Now person reaches right wrist into RIGHT_ZONE (x=280, y=100) while body stays left
        det.model_pose.track.return_value = _make_pose_result(
            person_box=[120, 40, 200, 180],
            left_wrist=(150, 90),
            right_wrist=(280, 100),
            track_id=7,
        )
        det.kinematic_score_every_frames = 3
        with patch("backend.detector.threading.Thread") as mock_thread:
            mock_thread.side_effect = lambda target, args=(), daemon=True: MagicMock(
                start=lambda: target(*args)
            )
            self._run_frames(det, 3)

        self.assertEqual(det.alert_manager.total_count, 1)
        alert = det.alert_manager.get_recent(1)[0]
        self.assertIn("zone-gated", alert["description"])

    def test_zone_gating_detects_person_box_overlap_and_min_frames(self):
        det = _make_detector(
            custom_zone=RIGHT_ZONE,
            kinematic_zone_min_frames=2,
            kinematic_score_every_frames=3,
        )
        # Fill 31 sampled frames outside zone
        det.model_pose.track.return_value = _make_pose_result(
            person_box=[20, 40, 100, 180],
            left_wrist=(40, 90),
            right_wrist=(90, 90),
        )
        with patch("backend.detector.threading.Thread") as mock_thread:
            mock_thread.side_effect = lambda target, args=(), daemon=True: MagicMock(
                start=lambda: target(*args)
            )
            self._run_frames(det, 93)

        # 1 sampled frame with person bbox overlapping zone (no wrists valid) -> still < 2
        det.model_pose.track.return_value = _make_pose_result(
            person_box=[230, 40, 300, 180],
            left_wrist=(0, 0),
            right_wrist=(0, 0),
        )
        with patch("backend.detector.threading.Thread") as mock_thread:
            mock_thread.side_effect = lambda target, args=(), daemon=True: MagicMock(
                start=lambda: target(*args)
            )
            self._run_frames(det, 3)
        self.assertEqual(sum(det._kinematic_zone_contacts), 1)
        self.assertEqual(det.alert_manager.total_count, 0)

        # 2nd sampled frame with bbox overlap -> reaches kinematic_zone_min_frames=2 -> alerts
        with patch("backend.detector.threading.Thread") as mock_thread:
            mock_thread.side_effect = lambda target, args=(), daemon=True: MagicMock(
                start=lambda: target(*args)
            )
            self._run_frames(det, 3)
        self.assertEqual(sum(det._kinematic_zone_contacts), 2)
        self.assertEqual(det.alert_manager.total_count, 1)

    def test_no_custom_zone_fires_kinematic_alerts_normally(self):
        det = _make_detector(
            custom_zone=None,
            kinematic_score_every_frames=96,
        )
        det.model_pose.track.return_value = _make_pose_result(
            person_box=[20, 40, 100, 180],
            left_wrist=(40, 90),
            right_wrist=(90, 90),
        )
        with patch("backend.detector.threading.Thread") as mock_thread:
            mock_thread.side_effect = lambda target, args=(), daemon=True: MagicMock(
                start=lambda: target(*args)
            )
            self._run_frames(det, 96)

        self.assertEqual(det.alert_manager.total_count, 1)
        alert = det.alert_manager.get_recent(1)[0]
        self.assertNotIn("zone-gated", alert["description"])

    def test_model_bag_track_skipped_in_kinematic_off_and_on_trigger_but_kept_in_always_and_heuristic(self):
        frame = np.zeros((200, 400, 3), dtype=np.uint8)
        annotated = frame.copy()

        for obj_mode, expect_track in [("off", False), ("on_trigger", False), ("always", True)]:
            det = _make_detector(scoring_mode="kinematic", kinematic_object_mode=obj_mode)
            det.model_pose.track.return_value = _make_pose_result([50, 50, 120, 180])
            det._run_yolo_detections(frame, annotated.copy())
            if expect_track:
                det.model_bag.track.assert_called_once()
            else:
                det.model_bag.track.assert_not_called()

        # Heuristic mode must always preserve per-frame model_bag.track()
        det_heur = _make_detector(scoring_mode="heuristic", kinematic_object_mode="off")
        det_heur.model_pose.track.return_value = _make_pose_result([50, 50, 120, 180])
        det_heur._run_yolo_detections(frame, annotated.copy())
        det_heur.model_bag.track.assert_called_once()

    def test_on_trigger_object_verification_runs_only_on_triggered_windows(self):
        frames = [np.zeros((200, 400, 3), dtype=np.uint8) for _ in range(32)]
        snap = frames[-1].copy()
        person_boxes = [[[50, 40, 130, 190]] for _ in range(32)]

        # 1) Below threshold -> model_bag.predict must NOT be called
        det_low = _make_detector(
            kinematic_object_mode="on_trigger",
            classifier_result={
                "probability": 0.20,
                "nn_probability": 0.20,
                "tree_probability": 0.20,
                "is_shoplifting": False,
            },
        )
        det_low._score_kinematic_once(frames, snap, person_id=1, person_boxes=person_boxes)
        det_low.model_bag.predict.assert_not_called()
        self.assertEqual(det_low.alert_manager.total_count, 0)

        # 2) Above threshold, but no objects detected -> suppressed
        det_no_obj = _make_detector(kinematic_object_mode="on_trigger")
        det_no_obj.model_bag.predict.return_value = _make_object_result([])
        det_no_obj._score_kinematic_once(frames, snap, person_id=1, person_boxes=person_boxes)
        self.assertGreaterEqual(det_no_obj.model_bag.predict.call_count, 1)
        self.assertLessEqual(det_no_obj.model_bag.predict.call_count, 4)
        self.assertEqual(det_no_obj.alert_manager.total_count, 0)

        # 3) Above threshold, object detected far from person -> suppressed
        bag_cls = next(iter(BAG_CLASSES))
        det_far = _make_detector(kinematic_object_mode="on_trigger")
        det_far.model_bag.predict.return_value = _make_object_result([([330, 10, 390, 60], bag_cls, None, 0.7)])
        det_far._score_kinematic_once(frames, snap, person_id=1, person_boxes=person_boxes)
        self.assertEqual(det_far.alert_manager.total_count, 0)

        # 4) Above threshold, bag detected near person -> alert fires with obj-verified tag
        det_near = _make_detector(kinematic_object_mode="on_trigger")
        det_near.model_bag.predict.return_value = _make_object_result([([90, 90, 145, 160], bag_cls, None, 0.75)])
        det_near._score_kinematic_once(frames, snap, person_id=1, person_boxes=person_boxes)
        self.assertEqual(det_near.alert_manager.total_count, 1)
        alert = det_near.alert_manager.get_recent(1)[0]
        self.assertIn("obj-verified:bag", alert["description"])

    def test_reset_for_new_source_clears_zone_contact_buffers(self):
        det = _make_detector(custom_zone=RIGHT_ZONE)
        det.model_pose.track.return_value = _make_pose_result(
            person_box=[260, 40, 340, 180],
            left_wrist=(280, 90),
            right_wrist=(300, 90),
        )
        self._run_frames(det, 9)
        self.assertEqual(len(det._kinematic_frames), 3)
        self.assertEqual(len(det._kinematic_zone_contacts), 3)
        self.assertEqual(len(det._kinematic_person_boxes), 3)
        self.assertEqual(sum(det._kinematic_zone_contacts), 3)

        det.reset_for_new_source()
        self.assertEqual(len(det._kinematic_frames), 0)
        self.assertEqual(len(det._kinematic_zone_contacts), 0)
        self.assertEqual(len(det._kinematic_person_boxes), 0)
        self.assertFalse(det._kinematic_stride_zone_contact)
        self.assertEqual(det._last_frame_persons, [])

    def test_hud_indicates_zone_gating_and_object_verification(self):
        det = _make_detector(custom_zone=None, kinematic_object_mode="off")
        self.assertEqual(det._hud_scoring_text(), "Scoring: kinematic  Last p: --")

        det.set_custom_zone(RIGHT_ZONE)
        det.kinematic_object_mode = "on_trigger"
        hud_text = det._hud_scoring_text()
        self.assertIn("Zone: ON", hud_text)
        self.assertIn("Obj: on_trigger", hud_text)

        frame = np.zeros((200, 400, 3), dtype=np.uint8)
        det._draw_hud(frame)  # Should render cleanly without error


class AppZonesAndConfigApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend_dir = str(Path(__file__).resolve().parent.parent / "backend")
        if backend_dir not in sys.path:
            sys.path.insert(0, backend_dir)
        import app as backend_app
        from fastapi.testclient import TestClient

        cls.backend_app = backend_app
        cls.backend_app.app.dependency_overrides[cls.backend_app.require_auth] = lambda: {"email": "test@example.com"}
        cls.client = TestClient(cls.backend_app.app)

    @classmethod
    def tearDownClass(cls):
        cls.backend_app.app.dependency_overrides.clear()
        cls.backend_app.detector = None
        cls.backend_app.current_custom_zone = None

    def test_api_detector_config_exposes_zone_and_object_settings(self):
        self.backend_app.detector = None
        resp = self.client.get("/api/detector/config")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("kinematic_zone_min_frames", data)
        self.assertIn("kinematic_object_mode", data)

        det = _make_detector(kinematic_zone_min_frames=3, kinematic_object_mode="on_trigger")
        self.backend_app.detector = det
        resp_active = self.client.get("/api/detector/config")
        self.assertEqual(resp_active.status_code, 200)
        data_active = resp_active.json()
        self.assertEqual(data_active["kinematic_zone_min_frames"], 3)
        self.assertEqual(data_active["kinematic_object_mode"], "on_trigger")

    def test_delete_api_zones_immediately_disables_zone_gating(self):
        det = _make_detector(
            custom_zone=RIGHT_ZONE,
            kinematic_score_every_frames=96,
        )
        self.backend_app.detector = det
        self.backend_app.current_custom_zone = RIGHT_ZONE

        # Fill 32 sampled frames with person outside RIGHT_ZONE
        det.model_pose.track.return_value = _make_pose_result(
            person_box=[20, 40, 100, 180],
            left_wrist=(40, 90),
            right_wrist=(90, 90),
        )
        frame = np.zeros((200, 400, 3), dtype=np.uint8)
        with patch("backend.detector.threading.Thread") as mock_thread:
            mock_thread.side_effect = lambda target, args=(), daemon=True: MagicMock(
                start=lambda: target(*args)
            )
            for _ in range(96):
                det._annotated_frame = det._process_frame(frame)

        # Suppressed while zone is active
        self.assertEqual(det.alert_manager.total_count, 0)

        # DELETE /api/zones must immediately disable zone gating on the active detector
        resp = self.client.delete("/api/zones")
        self.assertEqual(resp.status_code, 200)
        self.assertIsNone(det.custom_zone)
        self.assertFalse(det._is_custom_zone_active())

        # Now _final_kinematic_score immediately alerts on the buffered window without zone suppression
        det._final_kinematic_score()
        self.assertEqual(det.alert_manager.total_count, 1)


if __name__ == "__main__":
    unittest.main()
