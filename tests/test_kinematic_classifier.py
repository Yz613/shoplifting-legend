from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from backend.kinematic_classifier import (
    BASE_DIM,
    L_ELBOW,
    L_HIP,
    L_SHOULDER,
    L_WRIST,
    NOSE,
    R_ELBOW,
    R_HIP,
    R_SHOULDER,
    R_WRIST,
    SEQ_DIM,
    _MOTION_SPEED_CHANNELS,
    _NEUTRAL_ABSENT_BASE,
    _sequence_from_frames,
    sequence_to_multiwindow_features,
)
from scripts.train_kinematic_ensemble import _augment_batch, _edge_pad_shift


class _DummyTensor:
    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr, dtype=np.float32)

    def cpu(self) -> "_DummyTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def __len__(self) -> int:
        return len(self._arr)


class _DummyBoxes:
    def __init__(self, boxes: np.ndarray):
        self.xyxy = _DummyTensor(boxes)

    def __len__(self) -> int:
        return len(self.xyxy)


class _DummyKeypoints:
    def __init__(self, xy: np.ndarray, conf: np.ndarray):
        self.xy = _DummyTensor(xy)
        self.conf = _DummyTensor(conf)

    def __len__(self) -> int:
        return len(self.xy)


class _StubPoseModel:
    """Deterministic stub for ultralytics.YOLO pose inference."""

    def __init__(self, per_frame_detections: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None]):
        self._dets = per_frame_detections
        self._cursor = 0

    def predict(self, batch: list[np.ndarray], imgsz: int = 384, conf: float = 0.20, verbose: bool = False):
        out = []
        for _ in batch:
            det = self._dets[self._cursor] if self._cursor < len(self._dets) else None
            self._cursor += 1
            if det is None:
                boxes = np.zeros((0, 4), dtype=np.float32)
                kxy = np.zeros((0, 17, 2), dtype=np.float32)
                kcf = np.zeros((0, 17), dtype=np.float32)
            else:
                box, xy, cf = det
                boxes = np.asarray(box, dtype=np.float32).reshape(1, 4)
                kxy = np.asarray(xy, dtype=np.float32).reshape(1, 17, 2)
                kcf = np.asarray(cf, dtype=np.float32).reshape(1, 17)
            out.append(
                SimpleNamespace(
                    boxes=_DummyBoxes(boxes),
                    keypoints=_DummyKeypoints(kxy, kcf),
                )
            )
        return out


def _make_person_detection(dx: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a realistic standing person box + COCO-17 keypoints shifted by dx."""
    box = np.array([100.0 + dx, 40.0, 220.0 + dx, 300.0], dtype=np.float32)
    kxy = np.zeros((17, 2), dtype=np.float32)
    kcf = np.full(17, 0.9, dtype=np.float32)
    kxy[NOSE] = [160.0 + dx, 70.0]
    kxy[L_SHOULDER] = [140.0 + dx, 100.0]
    kxy[R_SHOULDER] = [180.0 + dx, 100.0]
    kxy[L_ELBOW] = [125.0 + dx, 145.0]
    kxy[R_ELBOW] = [195.0 + dx, 145.0]
    kxy[L_WRIST] = [110.0 + dx, 185.0]
    kxy[R_WRIST] = [210.0 + dx, 185.0]
    kxy[L_HIP] = [145.0 + dx, 180.0]
    kxy[R_HIP] = [175.0 + dx, 180.0]
    return box, kxy, kcf


def _make_frames(n: int, h: int = 360, w: int = 480) -> list[np.ndarray]:
    """Create distinct BGR frames so inter-frame motion energy is non-zero."""
    return [np.full((h, w, 3), (t * 25) % 256, dtype=np.uint8) for t in range(n)]


class KinematicSequenceExtractionTests(unittest.TestCase):
    def test_leading_absent_frames_use_neutral_defaults(self):
        n_frames = 8
        frames = _make_frames(n_frames)
        dets = [None, None, None, None] + [_make_person_detection(dx=float(t)) for t in range(4)]
        seq = _sequence_from_frames(frames, _StubPoseModel(dets), n_frames=n_frames)

        self.assertEqual(seq.shape, (n_frames, SEQ_DIM))
        base = seq[:, :BASE_DIM]
        deltas = seq[:, BASE_DIM:]

        for t in range(4):
            np.testing.assert_allclose(base[t], _NEUTRAL_ABSENT_BASE, atol=1e-6)
            self.assertEqual(base[t, 35], 0.0)
            np.testing.assert_allclose(deltas[t], 0.0, atol=1e-6)

        for t in range(4, 8):
            self.assertEqual(base[t, 35], 1.0)

    def test_mid_clip_occluded_frames_hold_pose_without_decay_and_zero_motion(self):
        n_frames = 8
        frames = _make_frames(n_frames)
        dets = [
            _make_person_detection(dx=0.0),
            _make_person_detection(dx=4.0),
            _make_person_detection(dx=8.0),
            _make_person_detection(dx=12.0),
            None,
            None,
            _make_person_detection(dx=14.0),
            _make_person_detection(dx=16.0),
        ]
        seq = _sequence_from_frames(frames, _StubPoseModel(dets), n_frames=n_frames)
        base = seq[:, :BASE_DIM]
        deltas = seq[:, BASE_DIM:]

        # Frame 3 had motion/speed > 0 before occlusion
        self.assertGreater(base[3, 30], 0.0)
        self.assertGreater(base[3, 32], 0.0)
        self.assertEqual(base[3, 35], 1.0)

        keep_mask = np.ones(BASE_DIM, dtype=bool)
        keep_mask[list(_MOTION_SPEED_CHANNELS)] = False
        keep_mask[35] = False

        for occ_t in (4, 5):
            # Pose and static channels are held verbatim (no 0.92 decay)
            np.testing.assert_allclose(base[occ_t, keep_mask], base[3, keep_mask], atol=1e-6)
            # Motion, speed, and person_present are explicitly zeroed
            for ch in _MOTION_SPEED_CHANNELS:
                self.assertEqual(base[occ_t, ch], 0.0)
            self.assertEqual(base[occ_t, 35], 0.0)

        # Consecutive occluded frames yield zero deltas
        np.testing.assert_allclose(deltas[5], 0.0, atol=1e-6)

    def test_short_clip_trailing_padding_repeats_last_valid_with_zero_deltas(self):
        n_frames = 12
        frames = _make_frames(6)
        dets = [_make_person_detection(dx=float(t * 2)) for t in range(6)]
        seq = _sequence_from_frames(frames, _StubPoseModel(dets), n_frames=n_frames)

        self.assertEqual(seq.shape, (n_frames, SEQ_DIM))
        base = seq[:, :BASE_DIM]
        deltas = seq[:, BASE_DIM:]

        for t in range(6, n_frames):
            np.testing.assert_allclose(base[t], base[5], atol=1e-6)
            np.testing.assert_allclose(deltas[t], 0.0, atol=1e-6)

    def test_empty_frames_returns_neutral_absent_sequence(self):
        seq = _sequence_from_frames([], _StubPoseModel([]), n_frames=16)
        self.assertEqual(seq.shape, (16, SEQ_DIM))
        for t in range(16):
            np.testing.assert_allclose(seq[t, :BASE_DIM], _NEUTRAL_ABSENT_BASE, atol=1e-6)
            np.testing.assert_allclose(seq[t, BASE_DIM:], 0.0, atol=1e-6)


class MultiwindowMaskingTests(unittest.TestCase):
    def test_absent_frames_are_masked_from_behavioral_scores_and_peaks(self):
        T = 32
        base = np.tile(_NEUTRAL_ABSENT_BASE, (T, 1))

        # Put extreme concealment-like values on absent frames (person_present == 0.0)
        absent_idxs = list(range(0, 8)) + list(range(16, T))
        for t in absent_idxs:
            base[t, 0:4] = 0.0     # min_w_torso, min_w_hip == 0.0
            base[t, 10:12] = 3.0   # max_arm_ext == 3.0
            base[t, 16:18] = 0.0   # min_w_conf == 0.0
            base[t, 20:22] = 1.0   # any_in_torso == 1.0
            base[t, 22:24] = 1.0   # max_w_mot == 1.0
            base[t, 24] = 0.0      # inter_wrist == 0.0
            base[t, 30] = 1.0      # torso_mot == 1.0
            base[t, 32] = 0.0      # center_speed == 0.0
            base[t, 35] = 0.0      # person_present == 0.0

        # Valid frames (8..15) have non-concealment pose with known peaks at t=10 and t=12
        for t in range(8, 16):
            base[t, 0:4] = 1.2
            base[t, 10:12] = 0.6
            base[t, 16:18] = 0.9
            base[t, 20:22] = 0.0
            base[t, 24] = 1.0
            base[t, 30] = 0.05
            base[t, 32] = 0.50     # moving, not dwelling
            base[t, 35] = 1.0

        # Valid peaks strictly inside [8..15] (below concealment thresholds)
        base[10, 10] = 0.80  # peak max_arm_ext at t=10
        base[12, 0] = 0.90   # min min_w_torso at t=12
        base[12, 2] = 0.95   # min min_w_hip at t=12
        base[12, 30] = 0.20  # peak torso_mot at t=12

        deltas = np.zeros_like(base)
        deltas[1:] = base[1:] - base[:-1]
        seq = np.concatenate([base, deltas], axis=1).astype(np.float32)

        feats = sequence_to_multiwindow_features(seq)
        self.assertEqual(feats.shape, (396,))
        self.assertTrue(np.all(np.isfinite(feats)))

        extra = feats[-24:]
        seq_scores = extra[:14]
        dwell_hand_frac, in_torso_frac, ext_frac = extra[14:17]
        t_peak_reach, t_peak_retract, d_ret, d_hip, d_tmot = extra[19:24]

        np.testing.assert_allclose(seq_scores, 0.0, atol=1e-6)
        self.assertEqual(dwell_hand_frac, 0.0)
        self.assertEqual(in_torso_frac, 0.0)
        self.assertEqual(ext_frac, 0.0)

        denom = T - 1
        self.assertAlmostEqual(t_peak_reach, 10.0 / denom, places=6)
        self.assertAlmostEqual(t_peak_retract, 12.0 / denom, places=6)
        self.assertAlmostEqual(d_ret, 2.0 / denom, places=6)
        self.assertAlmostEqual(d_hip, 2.0 / denom, places=6)
        self.assertAlmostEqual(d_tmot, 2.0 / denom, places=6)

    def test_all_absent_clip_returns_finite_zero_scores_and_peaks(self):
        T = 32
        for base in (np.tile(_NEUTRAL_ABSENT_BASE, (T, 1)), np.zeros((T, BASE_DIM), dtype=np.float32)):
            seq = np.concatenate([base, np.zeros_like(base)], axis=1).astype(np.float32)
            feats = sequence_to_multiwindow_features(seq)
            self.assertEqual(feats.shape, (396,))
            self.assertTrue(np.all(np.isfinite(feats)))
            extra = feats[-24:]
            np.testing.assert_allclose(extra[:17], 0.0, atol=1e-6)
            np.testing.assert_allclose(extra[19:24], 0.0, atol=1e-6)


class TemporalAugmentationTests(unittest.TestCase):
    def test_edge_pad_shift_repeats_boundary_frames_without_wrapping(self):
        T = 10
        seq = np.arange(T * SEQ_DIM, dtype=np.float32).reshape(T, SEQ_DIM)

        pos = _edge_pad_shift(seq, 2)
        np.testing.assert_allclose(pos[0], seq[0])
        np.testing.assert_allclose(pos[1], seq[0])
        np.testing.assert_allclose(pos[2:], seq[:-2])

        neg = _edge_pad_shift(seq, -3)
        np.testing.assert_allclose(neg[:-3], seq[3:])
        np.testing.assert_allclose(neg[-3], seq[-1])
        np.testing.assert_allclose(neg[-2], seq[-1])
        np.testing.assert_allclose(neg[-1], seq[-1])

        zero = _edge_pad_shift(seq, 0)
        np.testing.assert_allclose(zero, seq)

    def test_augment_batch_edge_shifts_and_recomputes_deltas(self):
        T = 32
        base = np.linspace(0.0, 3.1, T, dtype=np.float32)[:, None] * np.ones((1, BASE_DIM), dtype=np.float32)
        # Deliberately poison deltas to verify they are recomputed from base
        stale_deltas = np.full((T, BASE_DIM), 999.0, dtype=np.float32)
        batch = np.concatenate([base, stale_deltas], axis=1)[None, :, :]

        class _DeterministicRng:
            """Triggers shift (+2) and crop ([2:30]) with zero noise and no channel dropout."""

            def __init__(self, random_vals: list[float], int_vals: list[int]):
                self._r = iter(random_vals)
                self._i = iter(int_vals)

            def random(self, size=None):
                if size is not None:
                    return np.ones(size, dtype=np.float32)
                return next(self._r)

            def integers(self, low: int, high: int) -> int:
                return next(self._i)

            def normal(self, loc: float, scale: float, size) -> np.ndarray:
                return np.zeros(size, dtype=np.float32)

        # Case 1: shift-only (+2), no mirror, no crop, no dropout
        rng_shift = _DeterministicRng(random_vals=[0.9, 0.1, 0.9, 0.9], int_vals=[2])
        out_shift = _augment_batch(batch, rng_shift)
        # Leading frames repeat frame 0 (0.0), never wrapped from frame T-1 (3.1)
        np.testing.assert_allclose(out_shift[0, 0, :BASE_DIM], base[0], atol=1e-6)
        np.testing.assert_allclose(out_shift[0, 1, :BASE_DIM], base[0], atol=1e-6)
        np.testing.assert_allclose(out_shift[0, 2, :BASE_DIM], base[0], atol=1e-6)
        np.testing.assert_allclose(out_shift[0, 3:, :BASE_DIM], base[1:-2], atol=1e-6)
        np.testing.assert_allclose(out_shift[0, 0, BASE_DIM:], 0.0, atol=1e-6)
        np.testing.assert_allclose(
            out_shift[0, 1:, BASE_DIM:],
            out_shift[0, 1:, :BASE_DIM] - out_shift[0, :-1, :BASE_DIM],
            atol=1e-5,
        )

        # Case 2: shift (-3) + temporal crop ([2:30]), no mirror, no dropout
        rng_both = _DeterministicRng(random_vals=[0.9, 0.1, 0.1, 0.9], int_vals=[-3, 2, 30])
        out_both = _augment_batch(batch, rng_both)
        np.testing.assert_allclose(out_both[0, 0, BASE_DIM:], 0.0, atol=1e-6)
        np.testing.assert_allclose(
            out_both[0, 1:, BASE_DIM:],
            out_both[0, 1:, :BASE_DIM] - out_both[0, :-1, :BASE_DIM],
            atol=1e-5,
        )


if __name__ == "__main__":
    unittest.main()
