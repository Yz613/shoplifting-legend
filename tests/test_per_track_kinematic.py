import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from backend.alert_manager import AlertManager
from backend.detector import Detector, _track_intersects_zone, _zone_polygon_pts
from backend.kinematic_classifier import (
    KinematicShopliftingClassifier,
    ProbabilityCalibrator,
    TemporalConfirmationTracker,
    compute_frame_kinematic_vector,
    sequence_from_track_observations,
)
import eval_dataset


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_keypoints(cx: float, cy: float, wrist_offset_x: float = 0.0, wrist_offset_y: float = 0.0):
    """Build a valid (17, 2) COCO keypoint array centered around (cx, cy)."""
    kxy = np.zeros((17, 2), dtype=np.float32)
    kxy[0] = [cx, cy - 60]  # nose
    kxy[5] = [cx - 20, cy - 35]  # l_shoulder
    kxy[6] = [cx + 20, cy - 35]  # r_shoulder
    kxy[7] = [cx - 28, cy - 5]  # l_elbow
    kxy[8] = [cx + 28, cy - 5]  # r_elbow
    kxy[9] = [cx - 25 + wrist_offset_x, cy + 20 + wrist_offset_y]  # l_wrist
    kxy[10] = [cx + 25 + wrist_offset_x, cy + 20 + wrist_offset_y]  # r_wrist
    kxy[11] = [cx - 15, cy + 30]  # l_hip
    kxy[12] = [cx + 15, cy + 30]  # r_hip
    kcf = np.full((17,), 0.9, dtype=np.float32)
    return kxy, kcf


class _FakeBoxes:
    def __init__(self, xyxy_list, ids_list, confs_list, cls_list=None):
        self.xyxy = np.asarray(xyxy_list, dtype=np.float32)
        self.id = np.asarray(ids_list, dtype=np.float32) if ids_list is not None else None
        self.conf = np.asarray(confs_list, dtype=np.float32)
        self.cls = np.asarray(cls_list if cls_list is not None else [0] * len(xyxy_list), dtype=np.float32)

    def __len__(self):
        return len(self.xyxy)


class _FakeKeypoints:
    def __init__(self, xy_list, conf_list):
        self.xy = np.asarray(xy_list, dtype=np.float32)
        self.conf = np.asarray(conf_list, dtype=np.float32)


class _FakePoseModel:
    """Deterministic fake YOLO-pose tracker returning scripted multi-person frames."""

    def __init__(self, frame_fn):
        self.frame_fn = frame_fn
        self.calls = 0

    def track(self, frame, **kwargs):
        self.calls += 1
        persons = self.frame_fn(self.calls)
        if not persons:
            return [SimpleNamespace(boxes=None, keypoints=None)]
        xyxy = [p["box"] for p in persons]
        ids = [p["tid"] for p in persons]
        confs = [0.95 for _ in persons]
        kxy = [p["kxy"] for p in persons]
        kcf = [p["kcf"] for p in persons]
        return [
            SimpleNamespace(
                boxes=_FakeBoxes(xyxy, ids, confs),
                keypoints=_FakeKeypoints(kxy, kcf),
            )
        ]


class _FakeBagModel:
    def track(self, frame, **kwargs):
        return [SimpleNamespace(boxes=None)]


class _FakeKinematicClassifier:
    """Fake sequence-only kinematic classifier with pose_model=None."""

    def __init__(self, score_fn, n_frames: int = 32):
        self.pose_model = None
        self.n_frames = n_frames
        self.score_fn = score_fn
        self.sequence_calls = 0

    def predict_frames(self, *args, **kwargs):
        raise AssertionError("predict_frames (duplicate pose pass) must not be called in live Detector")

    def predict_sequence(self, seq: np.ndarray, threshold: float = 0.50):
        self.sequence_calls += 1
        prob = float(self.score_fn(seq, self.sequence_calls))
        return {
            "probability": prob,
            "raw_probability": prob,
            "calibrated_probability": prob,
            "nn_probability": prob,
            "tree_probability": prob,
            "is_shoplifting": prob >= threshold,
            "threshold": threshold,
        }


def _make_live_detector(
    pose_frame_fn,
    score_fn,
    *,
    custom_zone=None,
    threshold=0.55,
    score_every=9,
    min_frames=3,
    confirm_windows=2,
    confirm_history=3,
):
    manager = AlertManager(side_effects_enabled=False)
    det = Detector(
        alert_manager=manager,
        camera_id="TEST-CAM",
        use_demo_mode=True,
        custom_zone=custom_zone,
        benchmark_mode=True,
        scoring_mode="kinematic",
        kinematic_threshold=threshold,
        kinematic_score_every_frames=score_every,
        kinematic_min_frames=min_frames,
        kinematic_confirm_windows=confirm_windows,
        kinematic_confirm_history=confirm_history,
    )
    # Switch out of demo mode and inject fake live models + sequence-only classifier
    det.use_demo_mode = False
    det.device = "cpu"
    det.use_half = False
    det.model = True
    det.model_pose = _FakePoseModel(pose_frame_fn)
    det.model_bag = _FakeBagModel()
    det._kinematic_classifier = _FakeKinematicClassifier(score_fn)
    return det, manager


class CalibrationAndConfirmationTests(unittest.TestCase):
    def test_probability_calibrator_identity_and_bias_shift(self):
        ident = ProbabilityCalibrator(scale=1.0, bias=0.0)
        self.assertAlmostEqual(ident.calibrate(0.5), 0.5, places=6)
        self.assertAlmostEqual(ident.calibrate(0.73), 0.73, places=6)

        strict = ProbabilityCalibrator(scale=1.2, bias=-0.8)
        self.assertLess(strict.calibrate(0.55), 0.55)
        self.assertGreater(strict.calibrate(0.95), 0.80)

        restored = ProbabilityCalibrator.from_dict(strict.to_dict())
        self.assertAlmostEqual(restored.calibrate(0.6), strict.calibrate(0.6), places=6)

    def test_probability_calibrator_fit_separates_scores(self):
        raw_probs = [0.1, 0.15, 0.2, 0.25, 0.75, 0.8, 0.85, 0.9]
        labels = [0, 0, 0, 0, 1, 1, 1, 1]
        cal = ProbabilityCalibrator.fit(raw_probs, labels)
        self.assertGreater(cal.scale, 0.0)
        self.assertLess(cal.calibrate(0.15), 0.35)
        self.assertGreater(cal.calibrate(0.85), 0.65)

    def test_temporal_confirmation_rejects_single_spike_and_confirms_m_of_n(self):
        tracker = TemporalConfirmationTracker(confirm_windows=2, confirm_history=3)
        # Single spike does not confirm
        confirmed, hits, req = tracker.update(10, 0.85, 0.50)
        self.assertFalse(confirmed)
        self.assertEqual((hits, req), (1, 2))
        # Dip does not confirm
        confirmed, hits, _ = tracker.update(10, 0.20, 0.50)
        self.assertFalse(confirmed)
        self.assertEqual(hits, 1)
        # Second positive within history=3 confirms (2 of 3)
        confirmed, hits, _ = tracker.update(10, 0.80, 0.50)
        self.assertTrue(confirmed)
        self.assertEqual(hits, 2)
        # Independent track is unaffected
        confirmed_other, hits_other, _ = tracker.update(20, 0.90, 0.50)
        self.assertFalse(confirmed_other)
        self.assertEqual(hits_other, 1)


class RealEnsembleSequenceTests(unittest.TestCase):
    def test_classifier_loads_without_pose_model_and_scores_calibrated_sequence(self):
        import joblib
        import torch
        from sklearn.ensemble import ExtraTreesClassifier
        from backend.kinematic_classifier import KinematicSequenceNet, SEQ_DIM, sequence_to_multiwindow_features

        # Build a valid (32, 72) sequence from compute_frame_kinematic_vector
        gray_prev = np.zeros((240, 320), dtype=np.uint8)
        gray_curr = np.full((240, 320), 20, dtype=np.uint8)
        kxy, kcf = _make_keypoints(160.0, 120.0)
        box = np.array([120.0, 40.0, 200.0, 200.0], dtype=np.float32)
        obs = []
        for step in range(1, 17):
            vec = compute_frame_kinematic_vector(
                box=box,
                kxy=kxy,
                kcf=kcf,
                gray_curr=gray_curr,
                gray_prev=gray_prev,
                n_people=2.0,
                prev_box=box,
            )
            obs.append((step, vec))
        seq = sequence_from_track_observations(obs, n_frames=32)
        self.assertEqual(seq.shape, (32, 72))

        with tempfile.TemporaryDirectory() as tmp:
            nn_ckpt = Path(tmp) / "nn.pt"
            tree_ckpt = Path(tmp) / "trees.joblib"

            # Save a minimal 1-fold KinematicSequenceNet checkpoint
            net = KinematicSequenceNet(in_dim=SEQ_DIM, hidden_dim=32, dropout=0.1)
            torch.save(
                {
                    "in_dim": SEQ_DIM,
                    "hidden_dim": 32,
                    "dropout": 0.1,
                    "folds": [
                        {
                            "state_dict": net.state_dict(),
                            "mean": np.zeros((1, SEQ_DIM), dtype=np.float32),
                            "std": np.ones((1, SEQ_DIM), dtype=np.float32),
                        }
                    ],
                },
                nn_ckpt,
            )

            # Save a minimal 1-fold tree bundle compatible with current sklearn
            feat = sequence_to_multiwindow_features(seq)
            X_dummy = np.stack([feat, feat + 0.5, feat - 0.5, feat * 0.5], axis=0)
            y_dummy = np.array([0, 1, 0, 1])
            et = ExtraTreesClassifier(n_estimators=5, random_state=42).fit(X_dummy, y_dummy)
            joblib.dump({"folds": [{"et": et}]}, tree_ckpt)

            clf = KinematicShopliftingClassifier(
                nn_checkpoint_path=str(nn_ckpt),
                tree_checkpoint_path=str(tree_ckpt),
                pose_weights=None,
                load_pose_model=False,
                calibration_scale=1.1,
                calibration_bias=-0.25,
            )
            self.assertIsNone(clf.pose_model)

            res = clf.predict_sequence(seq, threshold=0.50)
            self.assertIn("probability", res)
            self.assertIn("raw_probability", res)
            self.assertIn("calibrated_probability", res)
            self.assertGreaterEqual(res["probability"], 0.0)
            self.assertLessEqual(res["probability"], 1.0)
            self.assertAlmostEqual(
                res["calibrated_probability"],
                clf.calibrator.calibrate(res["raw_probability"]),
                places=6,
            )
            # Calling predict_frames without a pose_model raises a clear error
            with self.assertRaises(RuntimeError):
                clf.predict_frames([np.zeros((64, 64, 3), dtype=np.uint8)])


class ZoneGeometryTests(unittest.TestCase):
    def test_wrist_and_bbox_polygon_intersection(self):
        zone = [
            {"x": 0.1, "y": 0.1},
            {"x": 0.4, "y": 0.1},
            {"x": 0.4, "y": 0.6},
            {"x": 0.1, "y": 0.6},
        ]
        pts = _zone_polygon_pts(zone, height=200, width=400)  # x in [40, 160], y in [20, 120]
        # Completely outside
        self.assertFalse(_track_intersects_zone((250, 50, 320, 180), [(280, 100)], pts))
        # Bbox outside, wrist reaches inside
        self.assertTrue(_track_intersects_zone((170, 50, 240, 180), [(150, 80)], pts))
        # Wrists outside, bbox overlaps polygon
        self.assertTrue(_track_intersects_zone((120, 50, 220, 180), [(200, 100)], pts))
        # Empty / None zone -> always included
        self.assertTrue(_track_intersects_zone((250, 50, 320, 180), [(280, 100)], None))


class MultiShopperAndZoneDetectorTests(unittest.TestCase):
    def _two_shopper_frame_fn(self, step: int):
        # Shopper 10 on right side with LARGE benign arm/body motion (appears LAST in list!)
        dx10 = 25.0 * np.sin(step * 0.6)
        kxy10, kcf10 = _make_keypoints(320.0 + dx10, 120.0, wrist_offset_x=35.0 * np.cos(step * 0.8))
        p10 = {"tid": 10, "box": [280.0 + dx10, 40.0, 360.0 + dx10, 200.0], "kxy": kxy10, "kcf": kcf10}

        # Shopper 20 on left side performing calm concealment sequence (smaller bbox/motion)
        kxy20, kcf20 = _make_keypoints(100.0, 120.0, wrist_offset_x=-10.0, wrist_offset_y=5.0)
        p20 = {"tid": 20, "box": [70.0, 50.0, 130.0, 190.0], "kxy": kxy20, "kcf": kcf20}

        # Note: p10 is intentionally placed LAST to prove _last_active_person_id bug is gone
        return [p20, p10]

    def _score_by_center_speed(self, seq: np.ndarray, _call_idx: int) -> float:
        # In the 36-dim base vector, channel 32 is center_speed.
        # Shopper 10 moves rapidly (high center_speed -> benign); shopper 20 stands still (stealing).
        mean_speed = float(np.mean(seq[:, 32]))
        return 0.88 if mean_speed < 0.05 else 0.12

    def test_multi_shopper_independent_scoring_and_exact_tid_attribution(self):
        det, manager = _make_live_detector(
            self._two_shopper_frame_fn,
            self._score_by_center_speed,
            custom_zone=None,
            threshold=0.55,
            score_every=9,
            min_frames=3,
            confirm_windows=2,
            confirm_history=3,
        )
        frame = np.zeros((240, 400, 3), dtype=np.uint8)
        for _ in range(21):
            det._process_frame(frame)
            if det._kinematic_thread is not None and det._kinematic_thread.is_alive():
                det._kinematic_thread.join(timeout=2.0)

        # Both tracks have independent buffers and were scored
        self.assertIn(10, det._track_kinematic_obs)
        self.assertIn(20, det._track_kinematic_obs)
        self.assertIn(10, det._track_kinematic_scores)
        self.assertIn(20, det._track_kinematic_scores)
        # Alert attributed strictly to stealing track 20, NOT track 10 (even though 10 had larger motion and was last)
        self.assertEqual(manager.total_count, 1)
        alerts = manager.get_recent()
        self.assertEqual(alerts[0]["person_id"], 20)
        self.assertIn("Person #20", alerts[0]["description"])
        # Duplicate pose model was bypassed
        self.assertIsNone(det._kinematic_classifier.pose_model)

    def test_custom_zone_excludes_shopper_zero_alerts(self):
        # Zone only covers right side (x in [0.60, 0.98]), excluding stealing shopper 20 on left (x in [70, 130]/400 = [0.175, 0.325])
        right_zone = [
            {"x": 0.60, "y": 0.05},
            {"x": 0.98, "y": 0.05},
            {"x": 0.98, "y": 0.95},
            {"x": 0.60, "y": 0.95},
        ]
        det, manager = _make_live_detector(
            self._two_shopper_frame_fn,
            self._score_by_center_speed,
            custom_zone=right_zone,
            threshold=0.55,
            score_every=9,
            min_frames=3,
            confirm_windows=2,
            confirm_history=3,
        )
        frame = np.zeros((240, 400, 3), dtype=np.uint8)
        for _ in range(21):
            det._process_frame(frame)
            if det._kinematic_thread is not None and det._kinematic_thread.is_alive():
                det._kinematic_thread.join(timeout=2.0)

        self.assertEqual(manager.total_count, 0)
        self.assertNotIn(20, det._track_kinematic_scores)

        # Clearing custom_zone (DELETE /api/zones) restores full-frame scoring
        det.set_custom_zone(None)
        for _ in range(18):
            det._process_frame(frame)
            if det._kinematic_thread is not None and det._kinematic_thread.is_alive():
                det._kinematic_thread.join(timeout=2.0)
        self.assertEqual(manager.total_count, 1)
        self.assertEqual(manager.get_recent()[0]["person_id"], 20)

    def test_custom_zone_covering_wrist_triggers_exact_tid(self):
        # Shopper 20 bbox is x in [70, 130], left wrist reaches to x=55 (0.1375), y=145 (0.604)
        def _wrist_reach_frame_fn(_step: int):
            kxy20, kcf20 = _make_keypoints(100.0, 120.0, wrist_offset_x=-20.0, wrist_offset_y=5.0)
            # l_wrist is at x = 100 - 25 - 20 = 55, y = 120 + 20 + 5 = 145
            return [{"tid": 20, "box": [70.0, 50.0, 130.0, 190.0], "kxy": kxy20, "kcf": kcf20}]

        # Zone only covers x in [0.05, 0.16] -> [20, 64] px (covers wrist at x=55, NOT bbox [70, 130])
        wrist_zone = [
            {"x": 0.05, "y": 0.40},
            {"x": 0.16, "y": 0.40},
            {"x": 0.16, "y": 0.80},
            {"x": 0.05, "y": 0.80},
        ]
        det, manager = _make_live_detector(
            _wrist_reach_frame_fn,
            lambda _seq, _c: 0.90,
            custom_zone=wrist_zone,
            threshold=0.55,
            score_every=9,
            min_frames=3,
            confirm_windows=2,
            confirm_history=3,
        )
        frame = np.zeros((240, 400, 3), dtype=np.uint8)
        for _ in range(21):
            det._process_frame(frame)
            if det._kinematic_thread is not None and det._kinematic_thread.is_alive():
                det._kinematic_thread.join(timeout=2.0)

        self.assertEqual(manager.total_count, 1)
        self.assertEqual(manager.get_recent()[0]["person_id"], 20)

    def test_single_window_spike_suppressed_by_confirmation(self):
        # Return high score ONLY on call 1, then low scores thereafter
        det, manager = _make_live_detector(
            lambda _step: [
                {
                    "tid": 7,
                    "box": [100.0, 40.0, 180.0, 200.0],
                    "kxy": _make_keypoints(140.0, 120.0)[0],
                    "kcf": _make_keypoints(140.0, 120.0)[1],
                }
            ],
            lambda _seq, call_idx: 0.92 if call_idx == 1 else 0.15,
            custom_zone=None,
            threshold=0.55,
            score_every=9,
            min_frames=3,
            confirm_windows=2,
            confirm_history=3,
        )
        frame = np.zeros((240, 400, 3), dtype=np.uint8)
        for _ in range(30):
            det._process_frame(frame)
            if det._kinematic_thread is not None and det._kinematic_thread.is_alive():
                det._kinematic_thread.join(timeout=2.0)

        self.assertEqual(manager.total_count, 0)

    def test_per_person_cooldown_integrity(self):
        # Both tid=10 and tid=20 trigger high scores -> each gets 1 alert (2 total),
        # and subsequent windows within 60s are deduplicated per person_id.
        det, manager = _make_live_detector(
            self._two_shopper_frame_fn,
            lambda _seq, _c: 0.91,
            custom_zone=None,
            threshold=0.55,
            score_every=9,
            min_frames=3,
            confirm_windows=2,
            confirm_history=3,
        )
        frame = np.zeros((240, 400, 3), dtype=np.uint8)
        for _ in range(40):
            det._process_frame(frame)
            if det._kinematic_thread is not None and det._kinematic_thread.is_alive():
                det._kinematic_thread.join(timeout=2.0)

        self.assertEqual(manager.total_count, 2)
        alert_pids = {a["person_id"] for a in manager.get_recent()}
        self.assertEqual(alert_pids, {10, 20})


class EvalDatasetHarnessTests(unittest.TestCase):
    def test_eval_dataset_reports_calibrated_metrics_and_multishopper_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in (
                "shoplifting",
                "normal",
                "multi_shopper/shoplifting",
                "multi_shopper/normal",
            ):
                (root / sub).mkdir(parents=True, exist_ok=True)

            # Create dummy mp4 paths
            for i in range(4):
                (root / "shoplifting" / f"pos_{i}.mp4").write_bytes(b"")
            for i in range(4):
                (root / "normal" / f"neg_{i}.mp4").write_bytes(b"")
            for i in range(2):
                (root / "multi_shopper" / "shoplifting" / f"ms_pos_{i}.mp4").write_bytes(b"")
            for i in range(4):
                (root / "multi_shopper" / "normal" / f"ms_neg_{i}.mp4").write_bytes(b"")

            out_json = root / "summary.json"
            details_json = root / "details.json"

            def _fake_predict(vid: str):
                # 100% recall on pos, 1 FP on primary neg_0, 0 FP on multi_shopper normal
                is_pos = "pos_" in Path(vid).name or Path(vid).name == "neg_0.mp4"
                return {
                    "is_shoplifting": is_pos,
                    "probability": 0.82 if is_pos else 0.18,
                    "raw_probability": 0.85 if is_pos else 0.22,
                    "confirmed_track_ids": [1] if is_pos else [],
                }

            payload = eval_dataset.run_evaluation(
                env={
                    "EVAL_MODE": "kinematic",
                    "EVAL_DATASET_DIR": str(root),
                    "KINEMATIC_THRESHOLD": "0.60",
                    "KINEMATIC_CONFIRM_WINDOWS": "2",
                    "KINEMATIC_CONFIRM_HISTORY": "3",
                    "KINEMATIC_CALIBRATION_SCALE": "1.15",
                    "KINEMATIC_CALIBRATION_BIAS": "-0.20",
                    "EVAL_OUTPUT_JSON": str(out_json),
                    "EVAL_OUTPUT_DETAILS_JSON": str(details_json),
                },
                predict_fn=_fake_predict,
            )

            self.assertAlmostEqual(payload["recall"], 1.0)
            self.assertAlmostEqual(payload["precision"], 0.8)
            self.assertAlmostEqual(payload["fpr"], 0.25)
            self.assertAlmostEqual(payload["kinematic_threshold"], 0.60)
            self.assertEqual(payload["kinematic_confirm_windows"], 2)
            self.assertEqual(payload["kinematic_confirm_history"], 3)
            self.assertIn("multi_shopper", payload)
            self.assertAlmostEqual(payload["multi_shopper"]["recall"], 1.0)
            self.assertAlmostEqual(payload["multi_shopper"]["fpr"], 0.0)
            self.assertTrue(out_json.exists())
            saved = json.loads(out_json.read_text())
            self.assertEqual(saved["multi_shopper"]["tn"], 4)


if __name__ == "__main__":
    unittest.main()
