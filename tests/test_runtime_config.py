import unittest

from backend.runtime_config import (
    DEFAULT_SIGNED_URL_TTL_SECONDS,
    MAX_SIGNED_URL_TTL_SECONDS,
    clamp_signed_url_ttl,
    derive_pose_weights,
    load_retention_config,
    load_runtime_config,
    normalize_tracker_reference,
)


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

    def test_retention_config_defaults_and_signed_url_cap(self):
        cfg = load_retention_config({})
        self.assertEqual(cfg.signed_url_ttl_seconds, DEFAULT_SIGNED_URL_TTL_SECONDS)
        self.assertEqual(cfg.alerts_ttl_seconds, 7 * 86400)
        self.assertEqual(cfg.recordings_ttl_seconds, 7 * 86400)
        self.assertEqual(cfg.uploads_ttl_seconds, 1 * 86400)
        self.assertEqual(cfg.supabase_alert_bucket, "alert-videos")

        # Hard cap: signed URL TTL must never exceed 1 hour (3600s)
        capped = load_retention_config({"SIGNED_URL_TTL_SECONDS": "86400"})
        self.assertEqual(capped.signed_url_ttl_seconds, MAX_SIGNED_URL_TTL_SECONDS)
        self.assertEqual(clamp_signed_url_ttl(99999), MAX_SIGNED_URL_TTL_SECONDS)

        # Short per-second TTL overrides for testing
        short_cfg = load_retention_config(
            {
                "ALERTS_RETENTION_SECONDS": "60",
                "RECORDINGS_RETENTION_SECONDS": "90",
                "UPLOADS_RETENTION_SECONDS": "30",
                "MAX_LOCAL_STORAGE_BYTES": "1048576",
                "RETENTION_SWEEP_INTERVAL_SECONDS": "5",
            }
        )
        self.assertEqual(short_cfg.alerts_ttl_seconds, 60)
        self.assertEqual(short_cfg.recordings_ttl_seconds, 90)
        self.assertEqual(short_cfg.uploads_ttl_seconds, 30)
        self.assertEqual(short_cfg.max_local_storage_bytes, 1048576)
        self.assertEqual(short_cfg.sweep_interval_seconds, 5)


if __name__ == "__main__":
    unittest.main()
