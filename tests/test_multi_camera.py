"""Unit and API integration tests for multi-camera RTSP manager, alert scoping, and shared models."""

import base64
import json
import os
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
from fastapi.testclient import TestClient
from itsdangerous import TimestampSigner

from backend.alert_manager import AlertManager
from backend.camera_manager import (
    CameraLimitError,
    CameraManager,
    RTSPFrameReader,
    mask_rtsp_url,
    sanitize_text_urls,
    test_rtsp_connection,
)
from backend.detector import Detector, SharedModelBundle, SharedModelPool


class _FakeCapture:
    """In-memory VideoCapture stand-in that can simulate live frames and mid-stream drops."""

    def __init__(self, *, fail_open: bool = False, drop_after: int = 0, frame_delay: float = 0.005):
        self.fail_open = fail_open
        self.drop_after = drop_after
        self.frame_delay = frame_delay
        self.opened = not fail_open
        self.reads = 0
        self.released = False

    def isOpened(self):
        return self.opened and not self.released

    def set(self, *_args, **_kwargs):
        return True

    def read(self):
        if not self.isOpened():
            return False, None
        time.sleep(self.frame_delay)
        self.reads += 1
        if self.drop_after and self.reads > self.drop_after:
            return False, None
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        frame[:, :, 1] = min(255, (self.reads * 17) % 255)
        return True, frame

    def release(self):
        self.released = True


class _DummyYOLO:
    """Minimal stand-in for Ultralytics YOLO verifying shared weights + isolated predictors."""

    def __init__(self, name: str):
        self.name = name
        self.predictor = None
        self.seen_predictors = []

    def track(self, frame, **kwargs):
        # Simulate Ultralytics lazily creating a predictor when None
        if self.predictor is None:
            self.predictor = MagicMock(name=f"{self.name}-predictor-{id(self)}-{len(self.seen_predictors)}")
            self.predictor.trackers = [MagicMock()]
        self.seen_predictors.append(self.predictor)
        res = MagicMock()
        res.boxes = None
        res.keypoints = None
        return [res]


class AlertCooldownScopingTests(unittest.TestCase):
    def test_same_person_id_on_two_cameras_triggers_two_distinct_alerts(self):
        mgr = AlertManager(side_effects_enabled=False)
        mgr.cooldown_seconds = 60

        a1 = mgr.try_add_alert(person_id=1, confidence=0.88, camera_id="CAM-01", description="Aisle 1 concealment")
        a2 = mgr.try_add_alert(person_id=1, confidence=0.91, camera_id="CAM-02", description="Aisle 2 concealment")
        # Repeat on CAM-01 within 60s MUST be suppressed
        a3 = mgr.try_add_alert(person_id=1, confidence=0.92, camera_id="CAM-01", description="Repeat Aisle 1")

        self.assertIsNotNone(a1)
        self.assertIsNotNone(a2)
        self.assertIsNone(a3)
        self.assertEqual(a1.camera_id, "CAM-01")
        self.assertEqual(a2.camera_id, "CAM-02")
        self.assertNotEqual(a1.id, a2.id)
        self.assertEqual(mgr.total_count, 2)


class UrlMaskingTests(unittest.TestCase):
    def test_masks_rtsp_credentials_and_preserves_host_path(self):
        self.assertEqual(
            mask_rtsp_url("rtsp://admin:SuperSecret123@192.168.1.101:554/stream1?hd=1"),
            "rtsp://***:***@192.168.1.101:554/stream1?hd=1",
        )
        self.assertEqual(
            mask_rtsp_url("rtsp://192.168.1.102:554/stream1"),
            "rtsp://192.168.1.102:554/stream1",
        )
        self.assertNotIn("SuperSecret123", sanitize_text_urls("Error opening rtsp://admin:SuperSecret123@10.0.0.5/ch1"))
        self.assertNotIn("admin:", sanitize_text_urls("Error opening rtsp://admin:SuperSecret123@10.0.0.5/ch1"))


class SharedModelPoolTests(unittest.TestCase):
    def test_detectors_share_weights_with_isolated_trackers(self):
        alert_mgr = AlertManager(side_effects_enabled=False)
        shared_bag = _DummyYOLO("bag")
        shared_pose = _DummyYOLO("pose")
        bundle = SharedModelBundle(
            detector_weights="yolo11s.pt",
            pose_weights="yolo11s-pose.pt",
            scoring_mode="heuristic",
            model_bag=shared_bag,
            model_pose=shared_pose,
            kinematic_classifier=None,
            device="cpu",
            use_half=False,
        )

        d1 = Detector(alert_manager=alert_mgr, camera_id="CAM-01", scoring_mode="heuristic", shared_models=bundle)
        d2 = Detector(alert_manager=alert_mgr, camera_id="CAM-02", scoring_mode="heuristic", shared_models=bundle)

        self.assertIs(d1.model_bag, d2.model_bag)
        self.assertIs(d1.model_pose, d2.model_pose)

        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        d1.process_single_frame(frame)
        d2.process_single_frame(frame)

        # Each detector must have its own distinct predictor instance so trackers never collide
        self.assertIsNotNone(d1._pose_predictor)
        self.assertIsNotNone(d2._pose_predictor)
        self.assertIsNot(d1._pose_predictor, d2._pose_predictor)
        self.assertIsNot(d1._bag_predictor, d2._bag_predictor)

        # Calling d1 again reuses d1's predictor, not d2's
        p1_before = d1._pose_predictor
        d1.process_single_frame(frame)
        self.assertIs(d1._pose_predictor, p1_before)


class RTSPReaderTests(unittest.TestCase):
    def test_reader_reconnects_on_stream_drop_and_masks_errors(self):
        attempts = {"count": 0}
        statuses = []

        def factory(url):
            attempts["count"] += 1
            if attempts["count"] == 1:
                return _FakeCapture(drop_after=2, frame_delay=0.005)
            return _FakeCapture(drop_after=0, frame_delay=0.005)

        reader = RTSPFrameReader(
            url="rtsp://operator:TopSecret@192.168.1.55:554/stream1",
            camera_id="CAM-01",
            capture_factory=factory,
            initial_backoff=0.05,
            max_backoff=0.1,
            on_status_change=lambda st, err: statuses.append((st, err)),
        )
        reader.start()
        try:
            deadline = time.time() + 3.0
            while time.time() < deadline:
                if attempts["count"] >= 2 and reader.status == "online":
                    break
                time.sleep(0.02)
            self.assertGreaterEqual(attempts["count"], 2)
            self.assertEqual(reader.status, "online")
            self.assertTrue(any(st == "reconnecting" for st, _ in statuses))
            for _, err in statuses:
                if err:
                    self.assertNotIn("TopSecret", err)
        finally:
            reader.stop()

    def test_connection_probe_returns_dimensions_and_masked_url(self):
        res = test_rtsp_connection(
            "rtsp://user:pw123@10.0.0.10:554/ch1",
            timeout_s=2.0,
            capture_factory=lambda _url: _FakeCapture(frame_delay=0.005),
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["width"], 320)
        self.assertEqual(res["height"], 180)
        self.assertEqual(res["masked_url"], "rtsp://***:***@10.0.0.10:554/ch1")


class CameraManagerTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.config_path = Path(self.tmpdir.name) / "cameras.json"
        self.rec_dir = Path(self.tmpdir.name) / "recordings"
        self.alert_mgr = AlertManager(side_effects_enabled=False)

    def tearDown(self):
        self.tmpdir.cleanup()

    def _make_manager(self, *, max_active=4, capture_factory=None):
        def stub_detector_factory(**kwargs):
            return Detector(
                alert_manager=kwargs["alert_manager"],
                camera_id=kwargs["camera_id"],
                use_demo_mode=True,
                custom_zone=kwargs["custom_zone"],
                benchmark_mode=True,
                scoring_mode="heuristic",
            )

        return CameraManager(
            alert_manager=self.alert_mgr,
            config_path=self.config_path,
            recordings_dir=self.rec_dir,
            max_active_cameras=max_active,
            capture_factory=capture_factory or (lambda _url: _FakeCapture(frame_delay=0.01)),
            detector_factory=stub_detector_factory,
            rtsp_initial_backoff=0.05,
            rtsp_max_backoff=0.1,
        )

    def test_four_concurrent_rtsp_streams_zone_isolation_and_restart_persistence(self):
        mgr = self._make_manager(max_active=5)
        try:
            for i in range(1, 5):
                cam = mgr.create_camera(
                    name=f"Aisle {i}",
                    source_type="rtsp",
                    url=f"rtsp://admin:pass{i}@192.168.1.{100+i}:554/stream1",
                    auto_start=True,
                )
                self.assertEqual(cam["camera_id"], f"CAM-0{i}")
                self.assertNotIn(f"pass{i}", cam["masked_url"])
                self.assertIn("***:***", cam["masked_url"])

            # Wait briefly for all 4 streams to come online
            deadline = time.time() + 3.0
            while time.time() < deadline:
                stats = mgr.get_stats()
                if stats["cameras_online"] == 4:
                    break
                time.sleep(0.03)
            self.assertEqual(mgr.get_stats()["cameras_online"], 4)

            # Save custom shelf zone on CAM-03 only
            zone_pts = [{"x": 0.1, "y": 0.2}, {"x": 0.4, "y": 0.2}, {"x": 0.4, "y": 0.6}, {"x": 0.1, "y": 0.6}]
            mgr.set_camera_zone("CAM-03", zone_pts)
            self.assertEqual(len(mgr.get_camera("CAM-03")["custom_zone"]), 4)
            self.assertIsNone(mgr.get_camera("CAM-01")["custom_zone"])

            # Demo slot can start without stopping the 4 RTSP cameras
            demo = mgr.start_demo_camera()
            self.assertEqual(demo["camera_id"], "CAM-DEMO")
            self.assertEqual(mgr.get_stats()["cameras_online"], 5)
        finally:
            mgr.stop_all()

        # Simulate server restart: reload from cameras.json
        mgr2 = self._make_manager(max_active=5)
        try:
            cams = mgr2.list_cameras()
            # Ephemeral CAM-DEMO is not persisted; all 4 RTSP cameras + CAM-03 zone are persisted
            self.assertEqual(len(cams), 4)
            self.assertEqual(len(mgr2.get_camera("CAM-03")["custom_zone"]), 4)
            self.assertIsNone(mgr2.get_camera("CAM-01")["custom_zone"])
        finally:
            mgr2.stop_all()

    def test_enforces_max_active_cameras_limit(self):
        mgr = self._make_manager(max_active=2)
        try:
            mgr.create_camera(name="Cam 1", source_type="rtsp", url="rtsp://10.0.0.1/s1", auto_start=True)
            mgr.create_camera(name="Cam 2", source_type="rtsp", url="rtsp://10.0.0.2/s1", auto_start=True)
            with self.assertRaises(CameraLimitError):
                mgr.create_camera(name="Cam 3", source_type="rtsp", url="rtsp://10.0.0.3/s1", auto_start=True)
        finally:
            mgr.stop_all()

    def test_one_dropped_rtsp_camera_reconnects_while_others_stay_online(self):
        def factory(url):
            if "192.168.1.102" in url:
                return _FakeCapture(fail_open=True)
            return _FakeCapture(frame_delay=0.01)

        mgr = self._make_manager(max_active=4, capture_factory=factory)
        try:
            mgr.create_camera(name="Aisle 1", source_type="rtsp", url="rtsp://192.168.1.101/s1", auto_start=True)
            mgr.create_camera(name="Aisle 2", source_type="rtsp", url="rtsp://192.168.1.102/s1", auto_start=True)
            mgr.create_camera(name="Aisle 3", source_type="rtsp", url="rtsp://192.168.1.103/s1", auto_start=True)

            deadline = time.time() + 3.0
            while time.time() < deadline:
                c1 = mgr.get_camera("CAM-01")
                c2 = mgr.get_camera("CAM-02")
                c3 = mgr.get_camera("CAM-03")
                if c1["status"] == "online" and c3["status"] == "online" and c2["status"] == "reconnecting":
                    break
                time.sleep(0.03)

            self.assertEqual(mgr.get_camera("CAM-01")["status"], "online")
            self.assertEqual(mgr.get_camera("CAM-02")["status"], "reconnecting")
            self.assertEqual(mgr.get_camera("CAM-03")["status"], "online")
        finally:
            mgr.stop_all()


class FastAPIEndpointTests(unittest.TestCase):
    def setUp(self):
        os.environ["AUTO_START_CAMERAS"] = "false"
        from backend import app as app_module

        self.app_module = app_module
        self.tmpdir = tempfile.TemporaryDirectory()
        self.orig_cm = app_module.camera_manager
        self.orig_am = app_module.alert_manager

        test_am = AlertManager(side_effects_enabled=False)

        def stub_detector_factory(**kwargs):
            return Detector(
                alert_manager=kwargs["alert_manager"],
                camera_id=kwargs["camera_id"],
                use_demo_mode=True,
                custom_zone=kwargs["custom_zone"],
                benchmark_mode=True,
                scoring_mode="heuristic",
            )

        test_cm = CameraManager(
            alert_manager=test_am,
            config_path=Path(self.tmpdir.name) / "cameras.json",
            recordings_dir=Path(self.tmpdir.name) / "recordings",
            max_active_cameras=4,
            capture_factory=lambda _url: _FakeCapture(frame_delay=0.01),
            detector_factory=stub_detector_factory,
        )
        app_module.alert_manager = test_am
        app_module.camera_manager = test_cm
        app_module.app.dependency_overrides[app_module.require_auth] = lambda: {"email": "tester@store.local"}

        self.client = TestClient(app_module.app)
        # Create a valid signed Starlette session cookie for WebSocket auth
        signer = TimestampSigner(os.environ.get("SECRET_KEY", "fallback_secret_12345"))
        session_payload = base64.b64encode(json.dumps({"user": {"email": "tester@store.local"}}).encode()).decode()
        self.session_cookie = signer.sign(session_payload).decode()

    def tearDown(self):
        self.app_module.camera_manager.stop_all()
        self.app_module.app.dependency_overrides.clear()
        self.app_module.camera_manager = self.orig_cm
        self.app_module.alert_manager = self.orig_am
        self.tmpdir.cleanup()

    def test_camera_crud_zone_stats_and_multiplexed_ws_frames(self):
        # 1. Test connection endpoint
        r = self.client.post("/api/cameras/test", json={"url": "rtsp://admin:secret@10.0.0.1:554/s1"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertTrue(body["ok"])
        self.assertNotIn("secret", body["masked_url"])

        # 2. Create camera
        r = self.client.post("/api/cameras", json={
            "name": "Aisle 1 - Cosmetics",
            "source_type": "rtsp",
            "url": "rtsp://admin:secret@10.0.0.1:554/s1",
            "auto_start": True,
        })
        self.assertEqual(r.status_code, 201)
        cam = r.json()["camera"]
        cid = cam["camera_id"]
        self.assertEqual(cid, "CAM-01")
        self.assertNotIn("secret", json.dumps(r.json()))

        # 3. Save per-camera zone
        pts = [{"x": 0.1, "y": 0.1}, {"x": 0.5, "y": 0.1}, {"x": 0.5, "y": 0.5}]
        r = self.client.post(f"/api/cameras/{cid}/zone", json={"zone": pts})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.json()["zone"]), 3)

        # 4. Stats include per-camera data and totals
        time.sleep(0.15)
        r = self.client.get("/api/stats")
        self.assertEqual(r.status_code, 200)
        stats = r.json()
        self.assertIn("cameras", stats)
        self.assertEqual(stats["cameras_total"], 1)
        self.assertEqual(stats["cameras"][0]["camera_id"], cid)

        # 5. Multiplexed /ws/frames streams binary packet with header + JPEG
        with self.client.websocket_connect("/ws/frames", cookies={"session": self.session_cookie}) as ws:
            packet = ws.receive_bytes()
            header_len = struct.unpack("!H", packet[:2])[0]
            meta = json.loads(packet[2 : 2 + header_len].decode("utf-8"))
            jpeg = packet[2 + header_len :]
            self.assertEqual(meta["camera_id"], cid)
            self.assertTrue(jpeg.startswith(b"\xff\xd8"))  # JPEG SOI marker

        # 6. Stop and delete camera
        r = self.client.post(f"/api/cameras/{cid}/stop")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["camera"]["status"], "stopped")

        r = self.client.delete(f"/api/cameras/{cid}")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.client.get("/api/cameras").json()["cameras"], [])


if __name__ == "__main__":
    unittest.main()
