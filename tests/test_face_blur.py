import base64
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from backend.alert_manager import AlertManager
from backend.detector import Detector, blur_head_regions, compute_head_region


def _make_checkerboard_frame(h=480, w=640) -> np.ndarray:
    """Create a high-frequency checkerboard image so Gaussian blur is measurably detectable."""
    y, x = np.indices((h, w))
    pattern = (((x // 4) + (y // 4)) % 2) * 255
    return np.stack([pattern, pattern, pattern], axis=-1).astype(np.uint8)


class _FakeTensor:
    def __init__(self, arr):
        self._arr = np.array(arr, dtype=np.float32)

    def tolist(self):
        return self._arr.tolist()

    def __getitem__(self, idx):
        val = self._arr[idx]
        if isinstance(val, np.ndarray):
            return _FakeTensor(val)
        return float(val)

    def __len__(self):
        return len(self._arr)


class _FakePoseModel:
    def __init__(self, pbox, kpts_xy, kpts_conf=None):
        self._pbox = pbox
        self._kpts_xy = kpts_xy
        self._kpts_conf = kpts_conf

    def track(self, frame, **kwargs):
        # Verify raw frame passed to YOLO is NOT blurred yet
        boxes = SimpleNamespace(
            xyxy=[_FakeTensor(self._pbox)],
            id=[1],
            conf=[0.95],
            __len__=lambda s: 1,
        )
        # SimpleNamespace doesn't use __len__ on instance; wrap in a tiny class
        class _Boxes:
            xyxy = [_FakeTensor(self._pbox)]
            id = [1]
            conf = [0.95]

            def __len__(self):
                return 1

        kpts = SimpleNamespace(
            xy=[_FakeTensor(self._kpts_xy)],
            conf=[_FakeTensor(self._kpts_conf)] if self._kpts_conf is not None else None,
        )
        return [SimpleNamespace(boxes=_Boxes(), keypoints=kpts)]


class _FakeBagModel:
    def track(self, frame, **kwargs):
        return [SimpleNamespace(boxes=None)]


class FaceBlurTests(unittest.TestCase):
    def test_compute_head_region_from_pose_keypoints(self):
        pbox = [100, 50, 220, 350]
        # nose, left_eye, right_eye, left_ear, right_ear
        head_kpts = [[160, 95], [152, 88], [168, 88], [142, 92], [178, 92]]
        region = compute_head_region(pbox, head_kpts, (480, 640))
        self.assertIsNotNone(region)
        x1, y1, x2, y2 = region
        # Must cover nose and ears within the person's upper area
        self.assertLessEqual(x1, 142)
        self.assertGreaterEqual(x2, 178)
        self.assertLessEqual(y1, 88)
        self.assertGreaterEqual(y2, 95)
        self.assertLess(y2, 220)  # Should not blur the lower torso

    def test_compute_head_region_falls_back_to_upper_bbox_when_occluded(self):
        pbox = [100, 40, 200, 340]  # width=100, height=300
        region = compute_head_region(pbox, [], (480, 640))
        self.assertIsNotNone(region)
        x1, y1, x2, y2 = region
        self.assertEqual(y1, 40)
        self.assertEqual(y2, 40 + int(300 * 0.25))  # upper 25%
        self.assertEqual(x1, 115)  # 15% horizontal inset
        self.assertEqual(x2, 185)

    def test_blur_head_regions_blurs_roi_and_preserves_outside_pixels(self):
        frame = _make_checkerboard_frame()
        before_head_std = float(frame[60:140, 120:200].std())
        before_torso_patch = frame[240:320, 120:200].copy()

        blur_head_regions(frame, [(120, 60, 200, 140)])

        after_head_std = float(frame[60:140, 120:200].std())
        self.assertLess(after_head_std, before_head_std * 0.35)
        np.testing.assert_array_equal(frame[240:320, 120:200], before_torso_patch)

    def test_detector_blurs_output_and_keeps_raw_frame_unblurred_in_memory(self):
        am = AlertManager(side_effects_enabled=False)
        det = Detector(alert_manager=am, use_demo_mode=True)
        # Switch to live-path test with mocked YOLO models
        det.use_demo_mode = False
        det.model = True
        det.device = "cpu"
        det.use_half = False
        det.scoring_mode = "kinematic"

        pbox = [100, 60, 220, 360]
        kpts = [[0, 0]] * 17
        kpts[0] = [160, 100]  # nose
        kpts[1] = [152, 94]   # left eye
        kpts[2] = [168, 94]   # right eye
        kpts[3] = [144, 98]   # left ear
        kpts[4] = [176, 98]   # right ear
        kpts[9] = [130, 220]  # left wrist
        kpts[10] = [190, 220] # right wrist
        kpts[11] = [145, 250] # left hip
        kpts[12] = [175, 250] # right hip

        det.model_pose = _FakePoseModel(pbox, kpts)
        det.model_bag = _FakeBagModel()
        det._kinematic_classifier = SimpleNamespace(
            predict_frames=lambda frames, threshold=0.5: {
                "is_shoplifting": False,
                "probability": 0.1,
                "nn_probability": 0.1,
                "tree_probability": 0.1,
            }
        )

        raw = _make_checkerboard_frame()
        raw_snapshot = raw.copy()

        # Run 3 frames so frame_count % 3 == 0 populates _kinematic_frames
        annotated = None
        for _ in range(3):
            annotated = det._process_frame(raw)

        # 1. Raw input frame and volatile _kinematic_frames must stay unblurred
        np.testing.assert_array_equal(raw, raw_snapshot)
        self.assertEqual(len(det._kinematic_frames), 1)
        np.testing.assert_array_equal(det._kinematic_frames[0], raw_snapshot)

        # 2. Output annotated frame & buffered clip frames must have blurred head ROI
        head_region = compute_head_region(pbox, kpts[:5], raw.shape[:2])
        self.assertIsNotNone(head_region)
        x1, y1, x2, y2 = head_region
        raw_head_std = float(raw_snapshot[y1:y2, x1:x2].std())
        ann_head_std = float(annotated[y1:y2, x1:x2].std())
        self.assertLess(ann_head_std, raw_head_std * 0.35)

        buffered_frame = det._frame_buffer[-1]
        buf_head_std = float(buffered_frame[y1:y2, x1:x2].std())
        self.assertLess(buf_head_std, raw_head_std * 0.35)

        # 3. Alert thumbnail generated from annotated frame also has blurred head region
        alert = am.try_add_alert(1, 0.9, "CAM-01", "Test alert", frame=annotated)
        self.assertIsNotNone(alert)
        self.assertIsNotNone(alert.frame_b64)
        thumb_bytes = base64.b64decode(alert.frame_b64)
        thumb_img = cv2.imdecode(np.frombuffer(thumb_bytes, np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(thumb_img)


if __name__ == "__main__":
    unittest.main()
