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

    def test_kinematic_zone_and_object_mode_defaults(self):
        config = load_runtime_config({})
        self.assertEqual(config.kinematic_zone_min_frames, 1)
        self.assertEqual(config.kinematic_object_mode, "off")
        as_dict = config.as_dict()
        self.assertEqual(as_dict["kinematic_zone_min_frames"], 1)
        self.assertEqual(as_dict["kinematic_object_mode"], "off")

    def test_kinematic_zone_and_object_mode_overrides_and_validation(self):
        config = load_runtime_config(
            {
                "DETECTOR_KINEMATIC_ZONE_MIN_FRAMES": "4",
                "DETECTOR_KINEMATIC_OBJECT_MODE": "ON_TRIGGER",
            }
        )
        self.assertEqual(config.kinematic_zone_min_frames, 4)
        self.assertEqual(config.kinematic_object_mode, "on_trigger")
        self.assertIn("kin_zone_min=4", config.summary_line())
        self.assertIn("kin_obj=on_trigger", config.summary_line())

        always_cfg = load_runtime_config({"DETECTOR_KINEMATIC_OBJECT_MODE": "always"})
        self.assertEqual(always_cfg.kinematic_object_mode, "always")

        invalid_cfg = load_runtime_config(
            {
                "DETECTOR_KINEMATIC_ZONE_MIN_FRAMES": "0",
                "DETECTOR_KINEMATIC_OBJECT_MODE": "bogus",
            }
        )
        self.assertEqual(invalid_cfg.kinematic_zone_min_frames, 1)
        self.assertEqual(invalid_cfg.kinematic_object_mode, "off")

        non_int_cfg = load_runtime_config(
            {
                "DETECTOR_KINEMATIC_ZONE_MIN_FRAMES": "not-an-int",
                "DETECTOR_KINEMATIC_OBJECT_MODE": "",
            }
        )
        self.assertEqual(non_int_cfg.kinematic_zone_min_frames, 1)
        self.assertEqual(non_int_cfg.kinematic_object_mode, "off")


if __name__ == "__main__":
    unittest.main()
