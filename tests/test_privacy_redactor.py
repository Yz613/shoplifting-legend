import base64
import sys
import types
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from backend.privacy_redactor import PrivacyRedactor


def _make_textured_frame(height: int = 480, width: int = 640) -> np.ndarray:
    """Create a deterministic high-frequency checkerboard/gradient BGR frame."""
    y, x = np.indices((height, width))
    b = ((x * 17 + y * 31) % 256).astype(np.uint8)
    g = (((x ^ y) * 29) % 256).astype(np.uint8)
    r = (((x % 2) ^ (y % 2)) * 220 + 20).astype(np.uint8)
    return np.stack([b, g, r], axis=-1)


def _make_coco_keypoints(
    head_cx: float,
    head_cy: float,
    shoulder_y: float | None = None,
    shoulder_half_w: float = 30.0,
    include_head: bool = True,
) -> np.ndarray:
    """Build a (17, 2) COCO keypoint array."""
    kpts = np.zeros((17, 2), dtype=np.float32)
    if include_head:
        kpts[0] = [head_cx, head_cy]  # nose
        kpts[1] = [head_cx - 8, head_cy - 6]  # left eye
        kpts[2] = [head_cx + 8, head_cy - 6]  # right eye
        kpts[3] = [head_cx - 16, head_cy - 2]  # left ear
        kpts[4] = [head_cx + 16, head_cy - 2]  # right ear
    if shoulder_y is not None:
        kpts[5] = [head_cx - shoulder_half_w, shoulder_y]  # left shoulder
        kpts[6] = [head_cx + shoulder_half_w, shoulder_y]  # right shoulder
    # Add wrists and hips lower down
    kpts[9] = [head_cx - 25, head_cy + 140]  # left wrist
    kpts[10] = [head_cx + 25, head_cy + 140]  # right wrist
    kpts[11] = [head_cx - 18, head_cy + 150]  # left hip
    kpts[12] = [head_cx + 18, head_cy + 150]  # right hip
    return kpts


class _FakeBoxes:
    def __init__(self, xyxy, ids=None, confs=None, cls_ids=None):
        self.xyxy = np.asarray(xyxy, dtype=np.float32)
        self.id = np.asarray(ids, dtype=np.float32) if ids is not None else None
        self.conf = np.asarray(confs if confs is not None else [0.9] * len(xyxy), dtype=np.float32)
        self.cls = np.asarray(cls_ids if cls_ids is not None else [0] * len(xyxy), dtype=np.float32)

    def __len__(self):
        return len(self.xyxy)


class _FakeKeypoints:
    def __init__(self, xy, conf=None):
        self.xy = np.asarray(xy, dtype=np.float32)
        self.conf = np.asarray(conf, dtype=np.float32) if conf is not None else None


class _FakeResult:
    def __init__(self, boxes=None, keypoints=None):
        self.boxes = boxes
        self.keypoints = keypoints


class _StubModel:
    def __init__(self, results_sequence):
        self._results_sequence = list(results_sequence)
        self._idx = 0

    def track(self, frame, **kwargs):
        if not self._results_sequence:
            return [_FakeResult(boxes=None, keypoints=None)]
        res = self._results_sequence[min(self._idx, len(self._results_sequence) - 1)]
        self._idx += 1
        return res


def _import_detector_module():
    """Import backend.detector even in lightweight environments without torch."""
    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            fake_torch = types.ModuleType("torch")
            fake_torch.backends = types.SimpleNamespace(
                mps=types.SimpleNamespace(is_available=lambda: False)
            )
            fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
            sys.modules["torch"] = fake_torch
    from backend import detector as detector_module
    return detector_module


class PrivacyRedactorUnitTests(unittest.TestCase):
    def test_keypoint_masking_pixelate_and_blur(self):
        for mode in ("pixelate", "blur"):
            with self.subTest(mode=mode):
                raw = _make_textured_frame()
                frame = raw.copy()
                redactor = PrivacyRedactor(enabled=True, mode=mode, holdover_frames=2)
                kpts = _make_coco_keypoints(head_cx=200, head_cy=120, shoulder_y=165)
                box = [150, 90, 250, 390]

                regions = redactor.redact_frame(
                    frame,
                    [{"tid": 1, "box": box, "keypoints_xy": kpts.tolist(), "keypoints_conf": [0.9] * 17}],
                )
                self.assertEqual(len(regions), 1)
                x1, y1, x2, y2 = regions[0]
                # Head keypoints (nose/eyes/ears) must be inside the redacted region.
                self.assertLessEqual(x1, 184)
                self.assertGreaterEqual(x2, 216)
                self.assertLessEqual(y1, 114)
                self.assertGreaterEqual(y2, 120)

                # Head pixels must be modified and lose high-frequency detail.
                raw_head = raw[y1:y2, x1:x2]
                masked_head = frame[y1:y2, x1:x2]
                self.assertFalse(np.array_equal(raw_head, masked_head))
                self.assertLess(float(np.std(masked_head[:, :, 2])), float(np.std(raw_head[:, :, 2])) * 0.5)

                # Lower torso/hand region must remain completely untouched.
                self.assertTrue(np.array_equal(raw[240:380, 150:250], frame[240:380, 150:250]))

    def test_fallback_upper_25_percent_when_head_keypoints_missing_or_low_conf(self):
        raw = _make_textured_frame()
        box = [100, 80, 200, 360]  # height = 280 -> upper 25% is y in [80, 150]

        # Case 1: keypoints_xy is None
        frame1 = raw.copy()
        redactor = PrivacyRedactor(enabled=True, mode="pixelate")
        regions1 = redactor.redact_frame(frame1, [{"tid": 1, "box": box, "keypoints_xy": None, "keypoints_conf": None}])
        self.assertEqual(regions1, [(100, 80, 200, 150)])
        self.assertFalse(np.array_equal(raw[80:150, 100:200], frame1[80:150, 100:200]))
        self.assertTrue(np.array_equal(raw[150:360, 100:200], frame1[150:360, 100:200]))

        # Case 2: head keypoints exist but have confidence below threshold
        frame2 = raw.copy()
        kpts = _make_coco_keypoints(head_cx=150, head_cy=115, shoulder_y=160)
        low_conf = [0.05] * 5 + [0.9] * 12
        redactor2 = PrivacyRedactor(enabled=True, mode="blur", keypoint_conf_threshold=0.25)
        regions2 = redactor2.redact_frame(
            frame2,
            [{"tid": 2, "box": box, "keypoints_xy": kpts.tolist(), "keypoints_conf": low_conf}],
        )
        self.assertEqual(regions2, [(100, 80, 200, 150)])
        self.assertFalse(np.array_equal(raw[80:150, 100:200], frame2[80:150, 100:200]))

    def test_boundary_clamping_edge_and_out_of_bounds_boxes(self):
        raw = _make_textured_frame(height=240, width=320)
        frame = raw.copy()
        redactor = PrivacyRedactor(enabled=True, mode="pixelate")

        edge_targets = [
            # Top-left corner protruding outside frame
            {"tid": 1, "box": [-30, -20, 40, 120], "keypoints_xy": [[5, 4]], "keypoints_conf": [0.9]},
            # Bottom-right corner protruding outside frame
            {"tid": 2, "box": [290, 200, 360, 300], "keypoints_xy": None, "keypoints_conf": None},
            # Completely outside frame -> safely skipped
            {"tid": 3, "box": [400, 400, 500, 600], "keypoints_xy": None, "keypoints_conf": None},
            # Degenerate / NaN box -> safely skipped
            {"tid": 4, "box": [float("nan"), 10, 50, 100], "keypoints_xy": None, "keypoints_conf": None},
        ]

        regions = redactor.redact_frame(frame, edge_targets)
        self.assertEqual(len(regions), 2)
        for x1, y1, x2, y2 in regions:
            self.assertGreaterEqual(x1, 0)
            self.assertGreaterEqual(y1, 0)
            self.assertLessEqual(x2, 320)
            self.assertLessEqual(y2, 240)
            self.assertLess(x1, x2)
            self.assertLess(y1, y2)

    def test_track_holdover_and_expiry_and_reset(self):
        raw = _make_textured_frame()
        redactor = PrivacyRedactor(enabled=True, mode="pixelate", holdover_frames=2)
        kpts = _make_coco_keypoints(head_cx=300, head_cy=120, shoulder_y=165)
        person = {"tid": 7, "box": [250, 90, 350, 380], "keypoints_xy": kpts.tolist(), "keypoints_conf": [0.9] * 17}

        # Frame 1: person detected
        f1 = raw.copy()
        r1 = redactor.redact_frame(f1, [person])
        self.assertEqual(len(r1), 1)
        expected_region = r1[0]

        # Frame 2: person missed (missed_frames=1 <= 2) -> still masked!
        redactor.cleanup_tracks(set())
        f2 = raw.copy()
        r2 = redactor.redact_frame(f2, [])
        self.assertEqual(r2, [expected_region])
        x1, y1, x2, y2 = expected_region
        self.assertFalse(np.array_equal(raw[y1:y2, x1:x2], f2[y1:y2, x1:x2]))

        # Frame 3: person missed again (missed_frames=2 <= 2) -> still masked!
        redactor.cleanup_tracks(set())
        f3 = raw.copy()
        r3 = redactor.redact_frame(f3, [])
        self.assertEqual(r3, [expected_region])

        # Frame 4: person missed a 3rd time -> evicted by cleanup_tracks / expiry
        redactor.cleanup_tracks(set())
        f4 = raw.copy()
        r4 = redactor.redact_frame(f4, [])
        self.assertEqual(r4, [])
        self.assertTrue(np.array_equal(raw, f4))

        # Verify reset() clears active cache immediately
        f5 = raw.copy()
        redactor.redact_frame(f5, [person])
        redactor.reset()
        f6 = raw.copy()
        r6 = redactor.redact_frame(f6, [])
        self.assertEqual(r6, [])
        self.assertTrue(np.array_equal(raw, f6))

    def test_disabled_redactor_is_noop(self):
        raw = _make_textured_frame()
        frame = raw.copy()
        redactor = PrivacyRedactor(enabled=False, mode="pixelate")
        regions = redactor.redact_frame(frame, [{"tid": 1, "box": [100, 80, 200, 360], "keypoints_xy": None}])
        self.assertEqual(regions, [])
        self.assertTrue(np.array_equal(raw, frame))


class DetectorPrivacyPipelineTests(unittest.TestCase):
    def test_detector_process_frame_redacts_before_snapshots_and_overlays_and_keeps_raw_untouched(self):
        detector_mod = _import_detector_module()
        from backend.alert_manager import AlertManager

        raw_frame = _make_textured_frame(height=480, width=640)
        raw_snapshot_before = raw_frame.copy()

        # Two persons: Person 1 has full COCO keypoints; Person 2 has missing head keypoints (fallback).
        p1_box = [80, 100, 180, 380]
        p1_kpts = _make_coco_keypoints(head_cx=130, head_cy=130, shoulder_y=175, include_head=True)
        p2_box = [400, 120, 500, 400]  # fallback upper 25%: y in [120, 190]
        p2_kpts = _make_coco_keypoints(head_cx=450, head_cy=150, shoulder_y=195, include_head=False)

        pose_frame1 = [
            _FakeResult(
                boxes=_FakeBoxes([p1_box, p2_box], ids=[1, 2], confs=[0.95, 0.90]),
                keypoints=_FakeKeypoints([p1_kpts, p2_kpts], conf=[[0.9] * 17, [0.0] * 5 + [0.9] * 12]),
            )
        ]
        # Frame 2: Person 1 is missed for one frame (holdover should still mask Person 1).
        pose_frame2 = [_FakeResult(boxes=None, keypoints=None)]
        bag_empty = [_FakeResult(boxes=None, keypoints=None)]

        alert_manager = AlertManager(side_effects_enabled=False)
        det = detector_mod.Detector(
            alert_manager=alert_manager,
            use_demo_mode=True,  # avoid loading real YOLO weights
            scoring_mode="heuristic",
            privacy_redaction_enabled=True,
            privacy_redaction_mode="pixelate",
            privacy_holdover_frames=2,
        )
        # Switch to stubbed YOLO pipeline for testing _run_yolo_detections end-to-end.
        det.use_demo_mode = False
        det.model = True
        det.device = "cpu"
        det.use_half = False
        det.model_pose = _StubModel([pose_frame1, pose_frame2])
        det.model_bag = _StubModel([bag_empty, bag_empty])

        captured_snaps = []
        original_eval = det._evaluate_suspicious

        def spy_eval(**kwargs):
            captured_snaps.append((kwargs["tid"], kwargs["snap"].copy()))
            # Trigger an alert for person 1 using the passed snap to verify Alert.frame_b64
            if kwargs["tid"] == 1:
                alert_manager.try_add_alert(
                    person_id=1,
                    confidence=0.88,
                    camera_id=det.camera_id,
                    description="test alert",
                    frame=kwargs["snap"],
                )
            return original_eval(**kwargs)

        with patch.object(det, "_evaluate_suspicious", side_effect=spy_eval):
            annotated_1 = det._process_frame(raw_frame)

        # 1. Raw input frame must be completely untouched.
        self.assertTrue(np.array_equal(raw_frame, raw_snapshot_before))

        # 2. Both persons must be redacted BEFORE _evaluate_suspicious is called for Person 1!
        self.assertEqual(len(captured_snaps), 2)
        first_tid, first_snap = captured_snaps[0]
        self.assertEqual(first_tid, 1)
        # Person 1 head (around 110..150, 110..150) is redacted in first_snap
        self.assertFalse(np.array_equal(raw_frame[115:145, 115:145], first_snap[115:145, 115:145]))
        # Person 2 fallback head (y=120..190, x=400..500) is ALSO already redacted in first_snap!
        self.assertFalse(np.array_equal(raw_frame[125:185, 405:495], first_snap[125:185, 405:495]))

        # 3. Alert thumbnail (frame_b64) was created from redacted snap.
        alerts = alert_manager.get_recent(limit=5)
        self.assertEqual(len(alerts), 1)
        self.assertIsNotNone(alerts[0]["frame_b64"])
        thumb_bytes = base64.b64decode(alerts[0]["frame_b64"])
        thumb_img = cv2.imdecode(np.frombuffer(thumb_bytes, np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(thumb_img)

        # 4. Downstream buffers (_frame_buffer, get_annotated_frame_jpeg) receive redacted frame with crisp overlays.
        self.assertEqual(len(det._frame_buffer), 1)
        self.assertTrue(np.array_equal(det._frame_buffer[-1], annotated_1))
        det._annotated_frame = annotated_1
        jpeg_bytes = det.get_annotated_frame_jpeg()
        self.assertIsNotNone(jpeg_bytes)
        decoded = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape, annotated_1.shape)

        # 5. Frame 2: model_pose misses both persons, holdover still masks their last known head regions!
        annotated_2 = det._process_frame(raw_frame)
        self.assertFalse(np.array_equal(raw_frame[115:145, 115:145], annotated_2[115:145, 115:145]))
        self.assertFalse(np.array_equal(raw_frame[125:185, 405:495], annotated_2[125:185, 405:495]))

        # 6. reset_for_new_source clears holdover cache so next frame has no stale masks.
        det.reset_for_new_source()
        self.assertEqual(det.privacy_redactor._track_cache, {})
        annotated_3 = det._process_frame(raw_frame)
        # Region outside HUD (y >= 60) should match raw_frame because no persons are detected and cache was reset.
        self.assertTrue(np.array_equal(raw_frame[115:145, 115:145], annotated_3[115:145, 115:145]))

    def test_detector_runtime_config_exposes_privacy_fields(self):
        detector_mod = _import_detector_module()
        from backend.alert_manager import AlertManager

        det = detector_mod.Detector(
            alert_manager=AlertManager(side_effects_enabled=False),
            use_demo_mode=True,
            privacy_redaction_enabled=True,
            privacy_redaction_mode="blur",
        )
        self.assertTrue(det.runtime_config["privacy_redaction_enabled"])
        self.assertEqual(det.runtime_config["privacy_redaction_mode"], "blur")


if __name__ == "__main__":
    unittest.main()
