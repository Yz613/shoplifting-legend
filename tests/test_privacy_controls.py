import csv
import importlib
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from backend.audit_logger import MediaAuditLogger
from backend.egress_policy import build_csp_header, load_egress_policy

REPO_ROOT = Path(__file__).resolve().parent.parent


class EgressPolicyTests(unittest.TestCase):
    def test_default_policy_blocks_unapproved_hosts_and_loca_lt(self):
        policy = load_egress_policy({})
        res = policy.validate_url("https://evil-collector.example.com")
        self.assertFalse(res["allowed"])
        self.assertIn("not in the server-approved", res["error"])
        self.assertIn("ALLOWED_REMOTE_API_HOSTS", res["approval_instructions"])

        loca_res = policy.validate_url("https://demo-tunnel.loca.lt")
        self.assertFalse(loca_res["allowed"])

    def test_approved_https_host_is_allowed_but_http_remote_is_blocked(self):
        policy = load_egress_policy({"ALLOWED_REMOTE_API_HOSTS": "gpu.retailops.internal"})
        ok = policy.validate_url("https://gpu.retailops.internal/")
        self.assertTrue(ok["allowed"])
        self.assertEqual(ok["normalized_url"], "https://gpu.retailops.internal")

        bad_http = policy.validate_url("http://gpu.retailops.internal")
        self.assertFalse(bad_http["allowed"])
        self.assertIn("https://", bad_http["error"])

    def test_default_csp_excludes_wildcard_loca_lt_unless_dev_flag_enabled(self):
        default_csp = build_csp_header(load_egress_policy({}))
        self.assertNotIn("loca.lt", default_csp)

        dev_csp = build_csp_header(load_egress_policy({"ALLOW_DEV_TUNNEL_HOSTS": "true"}))
        self.assertIn("https://*.loca.lt", dev_csp)
        self.assertIn("wss://*.loca.lt", dev_csp)

        static_html = (REPO_ROOT / "frontend" / "index.html").read_text()
        self.assertNotIn("https://*.loca.lt", static_html)
        self.assertNotIn("wss://*.loca.lt", static_html)

    def test_privacy_governance_policy_document_exists(self):
        policy_doc = REPO_ROOT / "docs" / "PRIVACY_GOVERNANCE.md"
        self.assertTrue(policy_doc.exists(), "docs/PRIVACY_GOVERNANCE.md must exist")
        text = policy_doc.read_text()
        for keyword in ("GDPR", "CCPA", "BIPA", "Retention", "Signage"):
            self.assertIn(keyword, text)


class AuditLoggerTests(unittest.TestCase):
    def test_log_query_filter_and_csv_export(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "audit.db"
            logger = MediaAuditLogger(db_path=db_path)

            logger.log_event(
                operator_email="alice@retailops.com",
                action="live_stream_view",
                resource_path="/video_feed",
                client_ip="10.0.0.12",
            )
            logger.log_event(
                operator_email="bob@retailops.com",
                action="alert_clip_download",
                resource_path="/alerts/clip01.mp4",
                client_ip="10.0.0.15",
                reason="Law Enforcement Request",
                case_reference="CASE-2026-0419",
                policy_confirmed=True,
            )

            all_logs = logger.query_logs()
            self.assertEqual(len(all_logs), 2)
            self.assertEqual(all_logs[0]["operator_email"], "bob@retailops.com")
            self.assertEqual(all_logs[0]["case_reference"], "CASE-2026-0419")
            self.assertTrue(all_logs[0]["policy_confirmed"])

            filtered = logger.query_logs(operator="alice", action="live_stream_view")
            self.assertEqual(len(filtered), 1)
            self.assertEqual(filtered[0]["resource_path"], "/video_feed")

            csv_text = logger.export_csv(action="alert_clip_download")
            rows = list(csv.DictReader(csv_text.splitlines()))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["operator_email"], "bob@retailops.com")
            self.assertEqual(rows[0]["reason"], "Law Enforcement Request")
            self.assertEqual(rows[0]["policy_confirmed"], "true")


class OfflineRedactionTests(unittest.TestCase):
    def _create_synthetic_video(self, path: Path, frame_count: int = 10) -> None:
        import cv2
        import numpy as np

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(path), fourcc, 10.0, (320, 240))
        self.assertTrue(writer.isOpened())
        for i in range(frame_count):
            frame = np.full((240, 320, 3), 40, dtype=np.uint8)
            cv2.rectangle(frame, (80, 40), (240, 200), (220, 180, 150), -1)
            cv2.putText(frame, f"F{i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            writer.write(frame)
        writer.release()

    def test_redact_faces_blurs_specified_face_region_without_mutating_input(self):
        import numpy as np
        from scripts.face_redaction import redact_faces

        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        # Create a sharp checkerboard pattern inside the face box.
        frame[50:110:2, 50:110:2] = 255
        original_copy = frame.copy()

        redacted, count = redact_faces(frame, extra_boxes=[(50, 50, 60, 60)])
        self.assertGreaterEqual(count, 1)
        self.assertTrue(np.array_equal(frame, original_copy))
        # Blurring significantly reduces variance inside the face region.
        self.assertLess(float(redacted[50:110, 50:110].std()), float(frame[50:110, 50:110].std()))

    def test_extract_labeling_frames_and_export_hard_cases_redact_by_default(self):
        from scripts import export_hard_cases, extract_labeling_frames

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            vid_dir = root / "shoplifting"
            vid_dir.mkdir(parents=True)
            video_path = vid_dir / "sample_clip.mp4"
            self._create_synthetic_video(video_path)

            # 1) Test extract_labeling_frames.py default redaction
            label_out = root / "label_out"
            with mock.patch.object(
                sys,
                "argv",
                [
                    "extract_labeling_frames.py",
                    "--input-glob",
                    str(vid_dir / "*.mp4"),
                    "--output-dir",
                    str(label_out),
                    "--every-seconds",
                    "0.2",
                    "--max-frames-per-video",
                    "3",
                ],
            ):
                extract_labeling_frames.main()

            label_manifest = label_out / "frame_manifest.csv"
            self.assertTrue(label_manifest.exists())
            with label_manifest.open() as fh:
                label_rows = list(csv.DictReader(fh))
            self.assertGreater(len(label_rows), 0)
            for row in label_rows:
                self.assertEqual(row["redacted"], "true")
                self.assertTrue(Path(row["frame_path"]).exists())

            # 2) Test export_hard_cases.py default redaction
            details_json = root / "details.json"
            details_json.write_text(
                json.dumps(
                    {
                        "videos": [
                            {
                                "video_path": str(video_path),
                                "actual_label": "shoplifting",
                                "outcome": "FN",
                            }
                        ]
                    }
                )
            )
            hard_out = root / "hard_out"
            with mock.patch.object(
                sys,
                "argv",
                [
                    "export_hard_cases.py",
                    "--details-json",
                    str(details_json),
                    "--output-dir",
                    str(hard_out),
                    "--every-seconds",
                    "0.2",
                    "--max-frames-per-video",
                    "3",
                ],
            ):
                export_hard_cases.main()

            hard_manifest = hard_out / "hard_case_frames.csv"
            self.assertTrue(hard_manifest.exists())
            with hard_manifest.open() as fh:
                hard_rows = list(csv.DictReader(fh))
            self.assertGreater(len(hard_rows), 0)
            for row in hard_rows:
                self.assertEqual(row["redacted"], "true")
                self.assertTrue(Path(row["frame_path"]).exists())


class FastApiPrivacyIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Allow importing backend.app cleanly even in lightweight test environments without torch.
        cls._injected_stub = False
        if "backend.detector" not in sys.modules:
            try:
                importlib.import_module("torch")
            except ImportError:
                stub = types.ModuleType("backend.detector")

                class _DummyDetector:
                    def __init__(self, **kwargs):
                        self._running = False
                        self.fps_display = 0
                        self.active_persons = 0
                        self.frame_count = 0
                        self.runtime_config = {}

                    def _process_frame(self, frame):
                        return frame

                    def flush_pending_clips(self):
                        return None

                    def stop(self):
                        self._running = False

                stub.Detector = _DummyDetector
                sys.modules["backend.detector"] = stub
                cls._injected_stub = True

        cls.app_module = importlib.import_module("backend.app")

    @classmethod
    def tearDownClass(cls):
        if cls._injected_stub:
            sys.modules.pop("backend.detector", None)

    def setUp(self):
        from fastapi.testclient import TestClient

        self.tmpdir = tempfile.TemporaryDirectory()
        tmp = Path(self.tmpdir.name)
        self.app_module.audit_logger = MediaAuditLogger(db_path=tmp / "test_audit.db")
        self.orig_rec_dir = self.app_module.RECORDINGS_DIR
        self.orig_alerts_dir = self.app_module.ALERTS_DIR
        self.app_module.RECORDINGS_DIR = tmp / "recordings"
        self.app_module.ALERTS_DIR = tmp / "alerts"
        self.app_module.RECORDINGS_DIR.mkdir(parents=True)
        self.app_module.ALERTS_DIR.mkdir(parents=True)

        (self.app_module.RECORDINGS_DIR / "aisle04_cam014_1422.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42FAKEVIDEO")
        (self.app_module.ALERTS_DIR / "alert_001.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42ALERTCLIP")

        # Register a test-only session helper route on a clean test client via signed session cookie.
        from itsdangerous import TimestampSigner
        import base64

        secret = os.environ.get("SECRET_KEY", "fallback_secret_12345")
        session_payload = base64.b64encode(
            json.dumps({"user": {"email": "alex.chen@retailops.com", "name": "Alex Chen"}}).encode("utf-8")
        )
        signed_cookie = TimestampSigner(secret).sign(session_payload).decode("utf-8")

        self.client = TestClient(self.app_module.app)
        self.client.cookies.set("session", signed_cookie)

    def tearDown(self):
        self.app_module.RECORDINGS_DIR = self.orig_rec_dir
        self.app_module.ALERTS_DIR = self.orig_alerts_dir
        self.tmpdir.cleanup()

    def test_alerts_and_recordings_cache_control_and_audit_logging(self):
        rec_resp = self.client.get("/recordings/aisle04_cam014_1422.mp4")
        self.assertEqual(rec_resp.status_code, 200)
        self.assertEqual(rec_resp.headers.get("cache-control"), "private, no-store")

        alert_resp = self.client.get("/alerts/alert_001.mp4")
        self.assertEqual(alert_resp.status_code, 200)
        self.assertEqual(alert_resp.headers.get("cache-control"), "private, no-store")

        # Direct ?download=1 bypass must be rejected.
        bypass = self.client.get("/alerts/alert_001.mp4?download=1")
        self.assertEqual(bypass.status_code, 400)

        logs_resp = self.client.get("/api/audit-logs")
        self.assertEqual(logs_resp.status_code, 200)
        logs = logs_resp.json()["logs"]
        actions = {(row["action"], row["resource_path"], row["operator_email"]) for row in logs}
        self.assertIn(("recording_view", "/recordings/aisle04_cam014_1422.mp4", "alex.chen@retailops.com"), actions)
        self.assertIn(("alert_clip_view", "/alerts/alert_001.mp4", "alex.chen@retailops.com"), actions)

    def test_video_feed_and_ws_stream_write_audit_logs(self):
        # Mock _mjpeg_gen to emit one frame and stop so TestClient does not block forever.
        with mock.patch.object(self.app_module, "_mjpeg_gen", return_value=iter([b"--frame\r\nContent-Type: image/jpeg\r\n\r\nJPEG\r\n"])):
            feed_resp = self.client.get("/video_feed")
            self.assertEqual(feed_resp.status_code, 200)
            self.assertEqual(feed_resp.headers.get("cache-control"), "private, no-store")

        with self.client.websocket_connect("/ws/stream") as ws:
            ws.close()

        logs = self.app_module.audit_logger.query_logs()
        actions = {(row["action"], row["resource_path"], row["operator_email"]) for row in logs}
        self.assertIn(("live_stream_view", "/video_feed", "alex.chen@retailops.com"), actions)
        self.assertIn(("webcam_stream", "/ws/stream", "alex.chen@retailops.com"), actions)

    def test_audited_export_requires_reason_and_fails_closed(self):
        # Missing reason -> 400
        missing_reason = self.client.post(
            "/api/media/export",
            json={
                "resource_path": "/recordings/aisle04_cam014_1422.mp4",
                "reason": "",
                "policy_confirmed": True,
            },
        )
        self.assertEqual(missing_reason.status_code, 400)

        # Valid export -> 200 + audit record
        ok_export = self.client.post(
            "/api/media/export",
            json={
                "resource_path": "/recordings/aisle04_cam014_1422.mp4",
                "reason": "Law Enforcement Request",
                "case_reference": "CASE-2026-0419",
                "policy_confirmed": True,
            },
        )
        self.assertEqual(ok_export.status_code, 200)
        self.assertEqual(ok_export.headers.get("cache-control"), "private, no-store")
        self.assertIn("attachment", ok_export.headers.get("content-disposition", ""))
        self.assertIn(b"FAKEVIDEO", ok_export.content)

        logs = self.app_module.audit_logger.query_logs(action="recording_download")
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["reason"], "Law Enforcement Request")
        self.assertEqual(logs[0]["case_reference"], "CASE-2026-0419")

        # Fail-closed: if audit logging fails, clip bytes MUST NOT be returned.
        with mock.patch.object(self.app_module.audit_logger, "log_event", side_effect=RuntimeError("disk full")):
            blocked = self.client.post(
                "/api/media/export",
                json={
                    "resource_path": "/alerts/alert_001.mp4",
                    "reason": "Store Safety Incident",
                    "policy_confirmed": True,
                },
            )
            self.assertEqual(blocked.status_code, 500)
            self.assertNotIn(b"ALERTCLIP", blocked.content)

    def test_egress_validate_endpoint_and_index_csp(self):
        with mock.patch.dict(os.environ, {"ALLOWED_REMOTE_API_HOSTS": "gpu.retailops.internal", "ALLOW_DEV_TUNNEL_HOSTS": "false"}):
            idx = self.client.get("/")
            self.assertEqual(idx.status_code, 200)
            self.assertNotIn("loca.lt", idx.headers.get("content-security-policy", ""))
            self.assertNotIn("https://*.loca.lt", idx.text)
            self.assertNotIn("wss://*.loca.lt", idx.text)

            rejected = self.client.post("/api/egress/validate", json={"url": "https://unapproved.attacker.io"})
            self.assertEqual(rejected.status_code, 403)
            self.assertFalse(rejected.json()["allowed"])

            approved = self.client.post("/api/egress/validate", json={"url": "https://gpu.retailops.internal"})
            self.assertEqual(approved.status_code, 200)
            self.assertTrue(approved.json()["allowed"])

    def test_audit_csv_export_endpoint(self):
        self.client.get("/alerts/alert_001.mp4")
        csv_resp = self.client.get("/api/audit-logs/export.csv?action=alert_clip_view")
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("text/csv", csv_resp.headers.get("content-type", ""))
        self.assertIn("alex.chen@retailops.com", csv_resp.text)
        self.assertIn("alert_clip_view", csv_resp.text)


if __name__ == "__main__":
    unittest.main()
