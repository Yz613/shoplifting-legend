import unittest

from backend.runtime_config import derive_pose_weights, load_runtime_config, normalize_tracker_reference


class RuntimeConfigTests(unittest.TestCase):
    def test_seg_detector_defaults_pose_to_base_family(self):
        self.assertEqual(derive_pose_weights("yolo26m-seg.pt"), "yolo26m-pose.pt")

    def test_tracker_aliases_expand_to_yaml(self):
        self.assertEqual(normalize_tracker_reference("bytetrack"), "bytetrack.yaml")
        self.assertEqual(normalize_tracker_reference("botsort"), "botsort.yaml")

    def test_env_parsing_supports_separate_weights_and_img_sizes(self):
        config = load_runtime_config(
            {
                "DETECTOR_MODEL": "yolo26m",
                "DETECTOR_WEIGHTS": "weights/custom_detector.engine",
                "DETECTOR_POSE_WEIGHTS": "weights/custom_pose.engine",
                "DETECTOR_TRACKER": "bytetrack",
                "DETECTOR_DET_IMGSZ": "960",
                "DETECTOR_POSE_IMGSZ": "640",
                "DETECTOR_CONFIDENCE": "0.4",
                "BENCHMARK_MODE": "true",
            }
        )
        self.assertEqual(config.detector_weights, "weights/custom_detector.engine")
        self.assertEqual(config.pose_weights, "weights/custom_pose.engine")
        self.assertEqual(config.tracker_config, "bytetrack.yaml")
        self.assertEqual(config.detector_imgsz, 960)
        self.assertEqual(config.pose_imgsz, 640)
        self.assertEqual(config.confidence, 0.4)
        self.assertTrue(config.benchmark_mode)

    def test_default_pose_tracks_requested_model(self):
        config = load_runtime_config({"DETECTOR_MODEL": "yolo26s"})
        self.assertEqual(config.detector_weights, "yolo26s.pt")
        self.assertEqual(config.pose_weights, "yolo26s-pose.pt")

    def test_kinematic_calibration_and_confirmation_defaults(self):
        config = load_runtime_config({})
        self.assertEqual(config.kinematic_min_frames, 16)
        self.assertEqual(config.kinematic_confirm_windows, 2)
        self.assertEqual(config.kinematic_confirm_history, 3)
        self.assertEqual(config.kinematic_calibration_scale, 1.0)
        self.assertEqual(config.kinematic_calibration_bias, 0.0)
        d = config.as_dict()
        self.assertEqual(d["kinematic_confirm_windows"], 2)
        self.assertEqual(d["kinematic_confirm_history"], 3)
        self.assertIn("kin_confirm=2/3", config.summary_line())

    def test_kinematic_env_overrides_and_clamping(self):
        config = load_runtime_config(
            {
                "KINEMATIC_THRESHOLD": "0.62",
                "KINEMATIC_MIN_FRAMES": "12",
                "KINEMATIC_CONFIRM_WINDOWS": "3",
                "KINEMATIC_CONFIRM_HISTORY": "2",  # clamped up to confirm_windows
                "KINEMATIC_CALIBRATION_SCALE": "1.25",
                "KINEMATIC_CALIBRATION_BIAS": "-0.35",
            }
        )
        self.assertAlmostEqual(config.kinematic_threshold, 0.62)
        self.assertEqual(config.kinematic_min_frames, 12)
        self.assertEqual(config.kinematic_confirm_windows, 3)
        self.assertEqual(config.kinematic_confirm_history, 3)
        self.assertAlmostEqual(config.kinematic_calibration_scale, 1.25)
        self.assertAlmostEqual(config.kinematic_calibration_bias, -0.35)


if __name__ == "__main__":
    unittest.main()
