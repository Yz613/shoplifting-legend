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

    def test_privacy_redaction_defaults_fail_closed(self):
        config = load_runtime_config({})
        self.assertTrue(config.privacy_redaction_enabled)
        self.assertEqual(config.privacy_redaction_mode, "pixelate")
        as_dict = config.as_dict()
        self.assertTrue(as_dict["privacy_redaction_enabled"])
        self.assertEqual(as_dict["privacy_redaction_mode"], "pixelate")
        self.assertIn("privacy=pixelate", config.summary_line())

        # Empty env var should still fall back to default=True (fail closed).
        empty_env_config = load_runtime_config({"PRIVACY_REDACTION_ENABLED": "", "PRIVACY_REDACTION_MODE": ""})
        self.assertTrue(empty_env_config.privacy_redaction_enabled)
        self.assertEqual(empty_env_config.privacy_redaction_mode, "pixelate")

    def test_privacy_redaction_env_overrides(self):
        blur_cfg = load_runtime_config(
            {
                "PRIVACY_REDACTION_ENABLED": "true",
                "PRIVACY_REDACTION_MODE": " BLUR ",
            }
        )
        self.assertTrue(blur_cfg.privacy_redaction_enabled)
        self.assertEqual(blur_cfg.privacy_redaction_mode, "blur")
        self.assertIn("privacy=blur", blur_cfg.summary_line())

        off_cfg = load_runtime_config(
            {
                "PRIVACY_REDACTION_ENABLED": "false",
                "PRIVACY_REDACTION_MODE": "invalid_mode",
            }
        )
        self.assertFalse(off_cfg.privacy_redaction_enabled)
        self.assertEqual(off_cfg.privacy_redaction_mode, "pixelate")
        self.assertIn("privacy=off", off_cfg.summary_line())


if __name__ == "__main__":
    unittest.main()
