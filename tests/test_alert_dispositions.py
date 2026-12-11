import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

try:
    import cv2
    import numpy as np
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    from fastapi.testclient import TestClient
    HAS_FASTAPI_TESTCLIENT = True
except (ImportError, RuntimeError):
    HAS_FASTAPI_TESTCLIENT = False


class _FakeSupabaseTable:
    def __init__(self, rows=None):
        self.rows = rows if rows is not None else []
        self.updates = []
        self._last_update = None

    def select(self, *_args, **_kwargs):
        return self

    def eq(self, *_args, **_kwargs):
        return self

    def order(self, *_args, **_kwargs):
        return self

    def limit(self, *_args, **_kwargs):
        return self

    def update(self, payload):
        self._last_update = payload
        self.updates.append(payload)
        return self

    def execute(self):
        return SimpleNamespace(data=self.rows)


class _FakeSupabaseClient:
    def __init__(self, rows=None):
        self.table_mock = _FakeSupabaseTable(rows=rows)

    def table(self, _name):
        return self.table_mock


@unittest.skipUnless(HAS_CV2, "opencv/numpy required for AlertManager tests")
class AlertManagerDispositionTests(unittest.TestCase):
    def setUp(self):
        from backend.alert_manager import AlertManager

        self.manager = AlertManager(side_effects_enabled=False)
        self.alert = self.manager.try_add_alert(
            person_id=1,
            confidence=0.88,
            camera_id="CAM-004",
            description="Concealment near shelf",
        )
        self.alert.video_url = "/alerts/alert_cam004.mp4"

    def test_record_valid_disposition_updates_memory_and_archives(self):
        updated = self.manager.record_disposition(
            alert_id=self.alert.id,
            disposition="confirmed_theft",
            review_notes="  Verified item placed in backpack  ",
            reviewed_by="m.chen@store.io",
        )
        self.assertTrue(updated["archived"])
        self.assertEqual(updated["disposition"], "confirmed_theft")
        self.assertEqual(updated["review_notes"], "Verified item placed in backpack")
        self.assertEqual(updated["reviewed_by"], "m.chen@store.io")
        self.assertIsNotNone(updated["reviewed_at"])
        # Removed from active queue, present in history
        self.assertEqual(len(self.manager.get_recent()), 0)
        history = self.manager.get_history()
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["disposition"], "confirmed_theft")

    def test_record_invalid_disposition_raises(self):
        with self.assertRaises(ValueError):
            self.manager.record_disposition(
                alert_id=self.alert.id,
                disposition="bogus_verdict",
                reviewed_by="m.chen@store.io",
            )

    def test_record_disposition_persists_to_supabase(self):
        import backend.alert_manager as am_mod

        fake_client = _FakeSupabaseClient()
        mgr = am_mod.AlertManager(side_effects_enabled=True)
        with patch.object(am_mod, "supabase", fake_client):
            result = mgr.record_disposition(
                alert_id="alert-supabase-1",
                disposition="false_positive",
                review_notes="Staff restocking aisle 3",
                reviewed_by="j.patel@store.io",
            )
        self.assertEqual(result["disposition"], "false_positive")
        self.assertEqual(len(fake_client.table_mock.updates), 1)
        update_payload = fake_client.table_mock.updates[0]
        self.assertEqual(update_payload["status"], "archived")
        self.assertEqual(update_payload["disposition"], "false_positive")
        self.assertEqual(update_payload["review_notes"], "Staff restocking aisle 3")
        self.assertEqual(update_payload["reviewed_by"], "j.patel@store.io")
        self.assertTrue(update_payload["reviewed_at"].endswith("Z"))

    def test_legacy_supabase_rows_without_disposition_load_cleanly(self):
        import backend.alert_manager as am_mod

        legacy_rows = [
            {
                "id": "legacy-1",
                "camera_id": "CAM-001",
                "description": "Legacy alert",
                "confidence": 0.72,
                "timestamp": "2026-03-01T10:00:00Z",
                "video_url": "/alerts/legacy.mp4",
                "status": "archived",
            },
            {
                "id": "active-1",
                "camera_id": "CAM-002",
                "description": "Unreviewed active alert",
                "confidence": 0.65,
                "timestamp": "2026-03-01T11:00:00Z",
                "video_url": None,
                "status": "active",
            },
        ]
        fake_client = _FakeSupabaseClient(rows=legacy_rows)
        with patch.object(am_mod, "supabase", fake_client):
            history = self.manager.get_history()
        self.assertEqual(len(history), 2)
        self.assertTrue(history[0]["archived"])
        self.assertIsNone(history[0]["disposition"])
        self.assertIsNone(history[0]["reviewed_by"])
        self.assertFalse(history[1]["archived"])
        self.assertIsNone(history[1]["disposition"])

    def test_hard_case_export_manifest_filters_and_maps_labels(self):
        self.manager.record_disposition(
            alert_id=self.alert.id,
            disposition="confirmed_theft",
            review_notes="Confirmed",
            reviewed_by="m.chen@store.io",
        )
        fp_alert = self.manager.try_add_alert(
            person_id=2,
            confidence=0.64,
            camera_id="CAM-002",
            description="Rapid bag movement",
        )
        fp_alert.video_url = "/alerts/fp_clip.mp4"
        self.manager.record_disposition(
            alert_id=fp_alert.id,
            disposition="false_positive",
            review_notes="Staff restocking",
            reviewed_by="j.patel@store.io",
        )
        followup_alert = self.manager.try_add_alert(
            person_id=3,
            confidence=0.71,
            camera_id="CAM-001",
            description="Loitering",
        )
        self.manager.record_disposition(
            alert_id=followup_alert.id,
            disposition="needs_followup",
            review_notes="Check cam 2",
            reviewed_by="m.chen@store.io",
        )

        manifest = self.manager.get_hard_case_export(exported_by="ml@store.io")
        self.assertEqual(manifest["exported_by"], "ml@store.io")
        self.assertEqual(manifest["total_alerts"], 2)
        by_disp = {a["disposition"]: a for a in manifest["alerts"]}
        self.assertEqual(by_disp["false_positive"]["actual_label"], "normal")
        self.assertEqual(by_disp["false_positive"]["outcome"], "FP")
        self.assertEqual(by_disp["false_positive"]["local_video_path"], "backend/alerts/fp_clip.mp4")
        self.assertEqual(by_disp["confirmed_theft"]["actual_label"], "shoplifting")
        self.assertEqual(by_disp["confirmed_theft"]["outcome"], "TP")

        cam_manifest = self.manager.get_hard_case_export(camera_id="CAM-002")
        self.assertEqual(cam_manifest["total_alerts"], 1)
        self.assertEqual(cam_manifest["alerts"][0]["camera_id"], "CAM-002")


@unittest.skipUnless(HAS_CV2, "opencv/numpy required for export_hard_cases script test")
class ExportHardCasesFeedbackManifestTests(unittest.TestCase):
    def test_feedback_manifest_exports_frames_and_csv(self):
        from scripts import export_hard_cases

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            clips_dir = tmp / "alerts"
            clips_dir.mkdir()
            clip_path = clips_dir / "fp_sample.mp4"

            # Create a tiny synthetic 10-frame video at 10 fps
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(clip_path), fourcc, 10.0, (64, 48))
            for i in range(10):
                frame = np.full((48, 64, 3), i * 20, dtype=np.uint8)
                writer.write(frame)
            writer.release()

            manifest_path = tmp / "feedback_manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "alerts": [
                            {
                                "id": "alert-fp-1",
                                "camera_id": "CAM-002",
                                "disposition": "false_positive",
                                "actual_label": "normal",
                                "outcome": "FP",
                                "video_url": "/alerts/fp_sample.mp4",
                                "local_video_path": "nonexistent/path.mp4",
                            },
                            {
                                "id": "alert-followup-1",
                                "camera_id": "CAM-001",
                                "disposition": "needs_followup",
                                "video_url": "/alerts/fp_sample.mp4",
                            },
                        ],
                    }
                )
            )

            out_dir = tmp / "hard_cases"
            export_hard_cases.main(
                [
                    "--feedback-manifest",
                    str(manifest_path),
                    "--clips-dir",
                    str(clips_dir),
                    "--output-dir",
                    str(out_dir),
                    "--every-seconds",
                    "0.5",
                    "--max-frames-per-video",
                    "4",
                ]
            )

            csv_path = out_dir / "hard_case_frames.csv"
            self.assertTrue(csv_path.exists())
            with csv_path.open() as handle:
                rows = list(csv.DictReader(handle))

            self.assertGreaterEqual(len(rows), 2)
            self.assertTrue(all(r["actual_label"] == "normal" for r in rows))
            self.assertTrue(all(r["outcome"] == "FP" for r in rows))
            for r in rows:
                self.assertTrue(Path(r["frame_path"]).exists())


@unittest.skipUnless(HAS_CV2 and HAS_FASTAPI_TESTCLIENT, "fastapi TestClient and cv2 required")
class AlertDispositionApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend_dir = str(Path(__file__).resolve().parent.parent / "backend")
        if backend_dir not in sys.path:
            sys.path.insert(0, backend_dir)
        # Stub heavy ML dependencies if not installed in test env so backend/app.py imports cleanly
        for mod_name in ("ultralytics", "torch", "detector"):
            if mod_name not in sys.modules:
                try:
                    __import__(mod_name)
                except ImportError:
                    sys.modules[mod_name] = MagicMock()
        import app as backend_app

        cls.backend_app = backend_app

    def setUp(self):
        self.backend_app.alert_manager._alerts.clear()
        self.backend_app.alert_manager._last_alert_time.clear()
        self.backend_app.alert_manager.side_effects_enabled = False
        self.alert = self.backend_app.alert_manager.try_add_alert(
            person_id=7,
            confidence=0.91,
            camera_id="CAM-004",
            description="Shelf sweep detected",
        )
        self.alert.video_url = "/alerts/sweep.mp4"
        self.client = TestClient(self.backend_app.app)

    def tearDown(self):
        self.backend_app.app.dependency_overrides.clear()

    def test_disposition_and_export_require_auth(self):
        r1 = self.client.post(
            f"/api/alerts/{self.alert.id}/disposition",
            json={"disposition": "confirmed_theft"},
        )
        self.assertEqual(r1.status_code, 401)
        r2 = self.client.get("/api/alerts/export/hard-cases")
        self.assertEqual(r2.status_code, 401)

    def test_authenticated_disposition_and_hard_case_export(self):
        self.backend_app.app.dependency_overrides[self.backend_app.require_auth] = lambda: {
            "email": "a.rivera@store.io",
            "name": "A. Rivera",
        }
        broadcast_mock = MagicMock()
        with patch.object(self.backend_app, "_schedule_broadcast", broadcast_mock):
            resp = self.client.post(
                f"/api/alerts/{self.alert.id}/disposition",
                json={"disposition": "confirmed_theft", "review_notes": "Security intervened at exit"},
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["alert"]["disposition"], "confirmed_theft")
        self.assertEqual(body["alert"]["reviewed_by"], "a.rivera@store.io")
        self.assertEqual(body["alert"]["review_notes"], "Security intervened at exit")
        broadcast_mock.assert_called_once()
        ws_msg = broadcast_mock.call_args[0][0]
        self.assertEqual(ws_msg["type"], "alert_disposition_updated")
        self.assertEqual(ws_msg["alert_id"], self.alert.id)

        # Invalid disposition returns 400
        bad = self.client.post(
            f"/api/alerts/{self.alert.id}/disposition",
            json={"disposition": "invalid_value"},
        )
        self.assertEqual(bad.status_code, 400)

        # Export hard cases returns manifest with attachment header
        exp = self.client.get("/api/alerts/export/hard-cases")
        self.assertEqual(exp.status_code, 200)
        self.assertIn("hard_cases_manifest.json", exp.headers.get("content-disposition", ""))
        manifest = exp.json()
        self.assertEqual(manifest["total_alerts"], 1)
        self.assertEqual(manifest["exported_by"], "a.rivera@store.io")
        self.assertEqual(manifest["alerts"][0]["actual_label"], "shoplifting")


if __name__ == "__main__":
    unittest.main()
