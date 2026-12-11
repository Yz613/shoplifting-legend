import statistics
import sys
import time
import unittest

import cv2
import numpy as np

from backend.alert_manager import AlertManager
from backend.detector import BAG_CLASSES, Detector, PERSON_CLASS


class _FakeTensor:
    def __init__(self, data):
        self._data = data

    def tolist(self):
        return list(self._data)

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        val = self._data[idx]
        return _FakeTensor(val) if isinstance(val, (list, tuple)) else val


class _FakeBoxes:
    def __init__(self, xyxy, ids, confs, clss):
        self.xyxy = [_FakeTensor(b) for b in xyxy]
        self.id = ids
        self.conf = confs
        self.cls = clss

    def __len__(self):
        return len(self.xyxy)


class _FakeKeypoints:
    def __init__(self, kpts):
        self.xy = [_FakeTensor(k) for k in kpts]


class _FakeResult:
    def __init__(self, boxes, keypoints=None):
        self.boxes = boxes
        self.keypoints = keypoints


class _FakeModel:
    def __init__(self, result):
        self._result = result

    def track(self, frame, **kwargs):
        return [self._result]


class _CountingArray(np.ndarray):
    """ndarray subclass that counts every .copy() invocation."""

    copy_count = 0

    def copy(self, order="C"):
        _CountingArray.copy_count += 1
        return super().copy(order=order).view(_CountingArray)


class _CapturingAlertManager(AlertManager):
    """AlertManager that records raw frame objects passed to try_add_alert."""

    def __init__(self):
        super().__init__(side_effects_enabled=False)
        self.captured_frames: list[np.ndarray] = []

    def try_add_alert(self, person_id, confidence, camera_id, description, frame=None):
        if frame is not None:
            self.captured_frames.append(frame)
        return super().try_add_alert(
            person_id=person_id,
            confidence=confidence,
            camera_id=camera_id,
            description=description,
            frame=frame,
        )


def _build_mock_detector(
    num_persons: int = 5,
    scoring_mode: str = "kinematic",
    alert_manager: AlertManager | None = None,
    bags: list[tuple[int, list[float]]] | None = None,
    custom_wrists: dict[int, list[list[float]]] | None = None,
) -> Detector:
    am = alert_manager or AlertManager(side_effects_enabled=False)
    det = Detector(alert_manager=am, use_demo_mode=True, scoring_mode=scoring_mode)
    det.use_demo_mode = False
    det.model = True
    det.device = "cpu"
    det.use_half = False

    xyxy, ids, confs, clss, kpts = [], [], [], [], []
    for i in range(num_persons):
        tid = i + 1
        x1 = 100 + i * 320
        y1 = 200
        x2 = x1 + 160
        y2 = 760
        xyxy.append([x1, y1, x2, y2])
        ids.append(tid)
        confs.append(0.92)
        clss.append(PERSON_CLASS)
        kp = [[0.0, 0.0]] * 17
        kp[0] = [x1 + 80, y1 + 40]
        kp[5] = [x1 + 50, y1 + 120]
        kp[6] = [x1 + 110, y1 + 120]
        kp[7] = [x1 + 40, y1 + 220]
        kp[8] = [x1 + 120, y1 + 220]
        if custom_wrists and tid in custom_wrists:
            wrists = custom_wrists[tid]
            kp[9] = wrists[0]
            kp[10] = wrists[1] if len(wrists) > 1 else wrists[0]
        else:
            kp[9] = [x1 + 45, y1 + 310]
            kp[10] = [x1 + 115, y1 + 310]
        kp[11] = [x1 + 55, y1 + 360]
        kp[12] = [x1 + 105, y1 + 360]
        kpts.append(kp)

    det.model_pose = _FakeModel(
        _FakeResult(_FakeBoxes(xyxy, ids, confs, clss), _FakeKeypoints(kpts))
    )

    bag_cls = next(iter(BAG_CLASSES))
    if bags:
        bag_xyxy = [b[1] for b in bags]
        bag_ids = [b[0] for b in bags]
        bag_confs = [0.9] * len(bags)
        bag_clss = [bag_cls] * len(bags)
    else:
        bag_xyxy, bag_ids, bag_confs, bag_clss = [], [], [], []

    det.model_bag = _FakeModel(_FakeResult(_FakeBoxes(bag_xyxy, bag_ids, bag_confs, bag_clss)))
    return det


def _reference_draw_hud(det: Detector, frame: np.ndarray) -> None:
    """Reference implementation matching the original full-frame _draw_hud."""
    H, W = frame.shape[:2]
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (W, 36), (16, 18, 24), -1)
    cv2.addWeighted(ov, 0.72, frame, 0.28, 0, frame)
    mode = "DEMO" if det.use_demo_mode else "LIVE"
    cv2.putText(
        frame,
        f"ShopliftGuard  [{mode}]  FPS:{det.fps_display}  "
        f"Persons:{det.active_persons}  Alerts:{det.alert_manager.total_count}",
        (8, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 218, 115),
        1,
    )
    cv2.putText(
        frame,
        det.camera_id,
        (W - 88, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (175, 175, 175),
        1,
    )
    if getattr(det, "scoring_mode", None) == "kinematic":
        prob = getattr(det, "_kinematic_last_probability", None)
        prob_txt = f"{prob:.2f}" if prob is not None else "--"
        scoring_txt = f"Scoring: kinematic  Last p: {prob_txt}"
    else:
        scoring_txt = f"Scoring: {getattr(det, 'scoring_mode', 'heuristic')}"
    cv2.putText(
        frame,
        scoring_txt,
        (8, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 218, 115),
        1,
    )


def benchmark_process_frame(num_frames: int = 200, num_persons: int = 5) -> dict:
    """Benchmark Detector._process_frame over synthetic 1080p frames."""
    # 1. Count np.ndarray.copy calls on one frame
    det_count = _build_mock_detector(num_persons=num_persons, scoring_mode="kinematic")
    _CountingArray.copy_count = 0
    counting_frame = np.zeros((1080, 1920, 3), dtype=np.uint8).view(_CountingArray)
    det_count._process_frame(counting_frame)
    copies_per_frame = _CountingArray.copy_count

    # 2. Time plain ndarray processing over num_frames 1080p frames
    det = _build_mock_detector(num_persons=num_persons, scoring_mode="kinematic")
    rng = np.random.default_rng(12345)
    frame = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
    for _ in range(10):
        det._process_frame(frame)

    times_ms = []
    for _ in range(num_frames):
        t0 = time.perf_counter()
        det._process_frame(frame)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "num_frames": num_frames,
        "num_persons": num_persons,
        "copies_per_frame": copies_per_frame,
        "median_ms": statistics.median(times_ms),
        "mean_ms": statistics.mean(times_ms),
    }


class DetectorFrameCopiesTests(unittest.TestCase):
    def test_draw_hud_bit_exact_standard_and_short_frames(self):
        det = Detector(
            alert_manager=AlertManager(side_effects_enabled=False),
            use_demo_mode=True,
            scoring_mode="kinematic",
        )
        det.fps_display = 29.8
        det.active_persons = 5

        for H, W in [(1, 120), (20, 160), (36, 256), (37, 256), (38, 256), (480, 640), (1080, 1920)]:
            rng = np.random.default_rng(H * 31 + W)
            base = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
            expected = base.copy()
            _reference_draw_hud(det, expected)

            actual = base.copy().view(_CountingArray)
            _CountingArray.copy_count = 0
            det._draw_hud(actual)

            self.assertEqual(
                _CountingArray.copy_count,
                0,
                f"_draw_hud should not call frame.copy() for shape {(H, W, 3)}",
            )
            self.assertTrue(
                np.array_equal(np.asarray(actual), expected),
                f"_draw_hud output differed from reference for shape {(H, W, 3)}",
            )

    def test_kinematic_mode_zero_per_person_copies_and_single_frame_copy(self):
        det = _build_mock_detector(num_persons=5, scoring_mode="kinematic")
        _CountingArray.copy_count = 0
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8).view(_CountingArray)

        det._process_frame(frame)
        self.assertEqual(
            _CountingArray.copy_count,
            1,
            "Expected exactly 1 full-frame copy (initial annotated = frame.copy()) with 5 persons",
        )

        # Even with a pending clip collecting frames, no additional copy should occur
        det._pending_clips.append(
            {
                "alert_id": "test-clip",
                "frames_collected": [],
                "frames_needed": 5,
                "fps": 25.0,
                "w": 1920,
                "h": 1080,
            }
        )
        _CountingArray.copy_count = 0
        det._process_frame(frame)
        self.assertEqual(
            _CountingArray.copy_count,
            1,
            "Expected exactly 1 full-frame copy even when appending to _frame_buffer and _pending_clips",
        )

    def test_demo_mode_zero_per_person_copies_in_kinematic_mode(self):
        det = Detector(
            alert_manager=AlertManager(side_effects_enabled=False),
            use_demo_mode=True,
            scoring_mode="kinematic",
        )
        _CountingArray.copy_count = 0
        frame = np.zeros((540, 960, 3), dtype=np.uint8).view(_CountingArray)
        det._process_frame(frame)
        self.assertEqual(_CountingArray.copy_count, 1)

    def test_heuristic_alert_snapshot_isolation(self):
        am = _CapturingAlertManager()
        # Person 1 box is [100, 200, 260, 760]; place an overlapping bag and wrist inside it
        bag_box = [130.0, 420.0, 220.0, 560.0]
        wrist_in_bag = [175.0, 490.0]
        det = _build_mock_detector(
            num_persons=1,
            scoring_mode="heuristic",
            alert_manager=am,
            bags=[(10, bag_box)],
            custom_wrists={1: [wrist_in_bag, wrist_in_bag]},
        )

        # Prime person 1 in HAS_ITEM state one hit shy of triggering bag concealment alert
        tid = 1
        det._person_state[tid] = "HAS_ITEM"
        det._recent_source_age[tid] = 0
        det._recent_explicit_source_age[tid] = 0
        det._recent_hold_age[tid] = 0
        det._hold_ema[tid] = 0.0  # item_disappeared == True
        det._bag_conceal_hits[tid] = det.conceal_confirm_frames - 1
        det._conceal_hits[tid] = det.conceal_confirm_frames - 1

        raw_frame = np.full((1080, 1920, 3), 42, dtype=np.uint8).view(_CountingArray)
        _CountingArray.copy_count = 0
        annotated = det._process_frame(raw_frame)

        # Alert should have fired and captured a lazily-copied snapshot
        self.assertEqual(len(am.captured_frames), 1)
        captured = am.captured_frames[0]

        # Total copies on an alert frame: 1 (initial annotated) + 1 (lazy alert snapshot)
        self.assertEqual(_CountingArray.copy_count, 2)

        # Snapshot must be isolated from `annotated` (which gets boxes + HUD drawn afterwards)
        self.assertIsNot(captured, annotated)
        self.assertFalse(np.shares_memory(captured, annotated))
        self.assertTrue(
            np.all(np.asarray(captured) == 42),
            "Alert snapshot should not be mutated by subsequent annotations or HUD",
        )
        self.assertFalse(
            np.array_equal(np.asarray(captured), np.asarray(annotated)),
            "Annotated frame should contain drawn boxes/HUD absent from the pre-draw snapshot",
        )

    def test_frame_buffer_stores_distinct_frames(self):
        det = _build_mock_detector(num_persons=2, scoring_mode="kinematic")
        # Reuse the same input buffer across calls, simulating VideoCapture reuse
        reusable_input = np.empty((240, 320, 3), dtype=np.uint8)
        fills = [10, 50, 100, 150, 200]
        for val in fills:
            reusable_input.fill(val)
            det._process_frame(reusable_input)

        self.assertEqual(len(det._frame_buffer), len(fills))
        buf_frames = list(det._frame_buffer)
        self.assertEqual(len({id(f) for f in buf_frames}), len(fills))

        # Check a pixel outside the HUD bar and outside drawn person boxes (bottom-right corner)
        for idx, (buf_f, expected_val) in enumerate(zip(buf_frames, fills)):
            self.assertEqual(
                int(buf_f[-1, -1, 0]),
                expected_val,
                f"Buffered frame {idx} was overwritten or aliased",
            )


if __name__ == "__main__":
    if "--benchmark" in sys.argv:
        result = benchmark_process_frame(num_frames=200, num_persons=5)
        print(
            f"AFTER copies per frame ({result['num_persons']} persons, kinematic): "
            f"{result['copies_per_frame']}"
        )
        print(
            f"AFTER median frame time ({result['num_frames']}x 1080p, {result['num_persons']} persons): "
            f"{result['median_ms']:.3f} ms (mean={result['mean_ms']:.3f} ms)"
        )
    else:
        unittest.main()
