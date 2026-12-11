import json
import math
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient

import backend.alert_manager as alert_manager_mod
import backend.app as app_mod
import backend.camera_config_store as camera_store_mod
from backend.alert_manager import AlertManager
from backend.camera_config_store import (
    CameraConfigStore,
    MAX_KINEMATIC_THRESHOLD,
    MIN_KINEMATIC_THRESHOLD,
    clamp_kinematic_threshold,
)
from backend.detector import Detector


def _make_fake_supabase():
    client = MagicMock()
    table = MagicMock()
    client.table.return_value = table
    table.insert.return_value = table
    table.update.return_value = table
    table.upsert.return_value = table
    table.select.return_value = table
    table.eq.return_value = table
    table.order.return_value = table
    table.limit.return_value = table
    res = MagicMock()
    res.data = []
    table.execute.return_value = res
    return client, table


class CameraConfigStoreTests(unittest.TestCase):
    def test_clamp_kinematic_threshold_bounds(self):
        self.assertEqual(clamp_kinematic_threshold(0.01), MIN_KINEMATIC_THRESHOLD)
        self.assertEqual(clamp_kinematic_threshold(-5.0), MIN_KINEMATIC_THRESHOLD)
        self.assertEqual(clamp_kinematic_threshold(0.65), 0.65)
        self.assertEqual(clamp_kinematic_threshold(0.99), MAX_KINEMATIC_THRESHOLD)
        self.assertEqual(clamp_kinematic_threshold(2.5), MAX_KINEMATIC_THRESHOLD)
        with self.assertRaises(ValueError):
            clamp_kinematic_threshold(float("nan"))
        with self.assertRaises(ValueError):
            clamp_kinematic_threshold(float("inf"))

    def test_local_json_persistence_and_reload(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "camera_configs.json"
            with patch.object(camera_store_mod, "supabase", None):
                store1 = CameraConfigStore(storage_path=path)
                saved = store1.set_camera_config(
                    "CAM-AISLE-3",
                    kinematic_threshold=0.72,
                    scoring_mode="heuristic",
                    updated_by="ops@store.example",
                )
                self.assertEqual(saved["kinematic_threshold"], 0.72)
                self.assertEqual(saved["scoring_mode"], "heuristic")
                self.assertEqual(saved["updated_by"], "ops@store.example")

                store2 = CameraConfigStore(storage_path=path)
                reloaded = store2.get_camera_config("CAM-AISLE-3")
                self.assertIsNotNone(reloaded)
                self.assertEqual(reloaded["kinematic_threshold"], 0.72)
                self.assertEqual(reloaded["scoring_mode"], "heuristic")

    def test_supabase_upsert_and_graceful_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "camera_configs.json"
            fake_sb, table = _make_fake_supabase()
            with patch.object(camera_store_mod, "supabase", fake_sb):
                store = CameraConfigStore(storage_path=path)
                store.set_camera_config("DEMO-CAM", kinematic_threshold=0.65, updated_by="op@test.com")
                fake_sb.table.assert_called_with("camera_configs")
                table.upsert.assert_called_once()

                # Simulate Supabase failure on read -> falls back to local cache
                table.execute.side_effect = RuntimeError("db offline")
                cfg = store.get_camera_config("DEMO-CAM")
                self.assertEqual(cfg["kinematic_threshold"], 0.65)


class AlertManagerDispositionTests(unittest.TestCase):
    def test_disposition_persistence_and_metrics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(alert_manager_mod, "supabase", None):
                mgr = AlertManager(side_effects_enabled=False, data_dir=tmpdir)
                mgr.cooldown_seconds = 0

                a1 = mgr.try_add_alert(1, 0.88, "CAM-A", "Concealment in bag")
                a2 = mgr.try_add_alert(2, 0.62, "CAM-A", "Shelf reach")
                a3 = mgr.try_add_alert(3, 0.55, "CAM-A", "Unclear hand motion")
                self.assertEqual(a1.disposition, "pending")

                updated1 = mgr.set_disposition(a1.id, "true_positive", "alice@store.com", "Confirmed on clip")
                updated2 = mgr.set_disposition(a2.id, "false_positive", "alice@store.com", "Customer put item back")
                updated3 = mgr.set_disposition(a3.id, "uncertain", "bob@store.com")

                self.assertEqual(updated1["disposition"], "true_positive")
                self.assertEqual(updated1["reviewed_by"], "alice@store.com")
                self.assertEqual(updated1["review_note"], "Confirmed on clip")
                self.assertTrue(updated1["archived"])
                self.assertEqual(updated2["disposition"], "false_positive")
                self.assertEqual(updated3["disposition"], "uncertain")

                # Add missed event for CAM-A
                missed = mgr.add_missed_event(
                    recording_filename="aisle3_20261211.mp4",
                    camera_id="CAM-A",
                    timestamp_start=12.5,
                    timestamp_end=18.0,
                    reported_by="alice@store.com",
                    note="Item slipped into coat pocket",
                )
                self.assertEqual(missed["type"], "missed_event")
                self.assertEqual(missed["reported_by"], "alice@store.com")

                # Verify rolling precision: TP=1, FP=1 -> 0.5
                metrics = mgr.get_camera_metrics("CAM-A")
                self.assertEqual(metrics["true_positives"], 1)
                self.assertEqual(metrics["false_positives"], 1)
                self.assertEqual(metrics["uncertain"], 1)
                self.assertEqual(metrics["missed_events"], 1)
                self.assertEqual(metrics["precision"], 0.5)

                # Reload from local JSON fallback to confirm durability
                mgr_reloaded = AlertManager(side_effects_enabled=False, data_dir=tmpdir)
                history = mgr_reloaded.get_history()
                by_id = {h["id"]: h for h in history}
                self.assertEqual(by_id[a1.id]["disposition"], "true_positive")
                self.assertEqual(by_id[a2.id]["disposition"], "false_positive")
                self.assertEqual(by_id[a3.id]["disposition"], "uncertain")
                self.assertEqual(len(mgr_reloaded.get_missed_events("CAM-A")), 1)

    def test_disposition_updates_supabase_when_configured(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_sb, table = _make_fake_supabase()
            with patch.object(alert_manager_mod, "supabase", fake_sb):
                mgr = AlertManager(side_effects_enabled=True, data_dir=tmpdir)
                mgr.cooldown_seconds = 0
                with patch.object(mgr, "_send_notification_sync"):
                    a1 = mgr.try_add_alert(1, 0.90, "CAM-B", "Concealment")
                    updated = mgr.set_disposition(a1.id, "false_positive", "op@store.com", "Staff restocking")
                    self.assertEqual(updated["disposition"], "false_positive")
                    # Confirm Supabase update was invoked with disposition fields
                    update_calls = [c.args[0] for c in table.update.call_args_list if c.args]
                    self.assertTrue(
                        any(
                            u.get("disposition") == "false_positive" and u.get("reviewed_by") == "op@store.com"
                            for u in update_calls
                        )
                    )


class DetectorLiveThresholdTests(unittest.TestCase):
    def test_live_threshold_update_applies_to_next_kinematic_window(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = AlertManager(side_effects_enabled=False, data_dir=tmpdir)
            mgr.cooldown_seconds = 0
            det = Detector(
                alert_manager=mgr,
                camera_id="CAM-TEST",
                use_demo_mode=True,
                scoring_mode="kinematic",
                kinematic_threshold=0.50,
            )

            seen_thresholds = []

            class FakeClassifier:
                def predict_frames(self, frames, threshold=0.50):
                    seen_thresholds.append(threshold)
                    prob = 0.60
                    return {
                        "probability": prob,
                        "nn_probability": prob,
                        "tree_probability": prob,
                        "is_shoplifting": prob >= threshold,
                    }

            det._kinematic_classifier = FakeClassifier()
            snap = np.zeros((64, 64, 3), dtype=np.uint8)

            # At 0.50, prob 0.60 triggers an alert
            det._score_kinematic_once([snap], snap, person_id=1)
            self.assertEqual(seen_thresholds[-1], 0.50)
            self.assertEqual(len(mgr.get_history()), 1)

            # Raise threshold live to 0.70 (clamped) -> prob 0.60 no longer triggers
            cfg = det.update_runtime_config(kinematic_threshold=0.70)
            self.assertEqual(cfg["kinematic_threshold"], 0.70)
            det._score_kinematic_once([snap], snap, person_id=2)
            self.assertEqual(seen_thresholds[-1], 0.70)
            self.assertEqual(len(mgr.get_history()), 1)

            # Clamping check
            cfg_low = det.update_runtime_config(kinematic_threshold=0.01)
            self.assertEqual(cfg_low["kinematic_threshold"], MIN_KINEMATIC_THRESHOLD)
            cfg_high = det.update_runtime_config(kinematic_threshold=0.99)
            self.assertEqual(cfg_high["kinematic_threshold"], MAX_KINEMATIC_THRESHOLD)


class AppEndpointsTests(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._orig_alert_mgr = app_mod.alert_manager
        self._orig_cam_store = app_mod.camera_config_store
        self._orig_detector = app_mod.detector
        self._orig_camera_id = app_mod.current_camera_id

        self._sb_patch_am = patch.object(alert_manager_mod, "supabase", None)
        self._sb_patch_cs = patch.object(camera_store_mod, "supabase", None)
        self._sb_patch_am.start()
        self._sb_patch_cs.start()

        app_mod.alert_manager = AlertManager(side_effects_enabled=False, data_dir=self._tmpdir.name)
        app_mod.alert_manager.cooldown_seconds = 0
        app_mod.camera_config_store = CameraConfigStore(
            storage_path=Path(self._tmpdir.name) / "camera_configs.json"
        )
        app_mod.detector = Detector(
            alert_manager=app_mod.alert_manager,
            camera_id="DEMO-CAM",
            use_demo_mode=True,
            scoring_mode="kinematic",
            kinematic_threshold=0.50,
        )
        app_mod.detector._running = True
        app_mod.current_camera_id = "DEMO-CAM"

        self.client = TestClient(app_mod.app)

    def tearDown(self):
        app_mod.app.dependency_overrides.clear()
        if app_mod.detector:
            app_mod.detector.stop()
        app_mod.alert_manager = self._orig_alert_mgr
        app_mod.camera_config_store = self._orig_cam_store
        app_mod.detector = self._orig_detector
        app_mod.current_camera_id = self._orig_camera_id
        self._sb_patch_am.stop()
        self._sb_patch_cs.stop()
        self._tmpdir.cleanup()

    def _authenticate(self, email="operator@store.example"):
        app_mod.app.dependency_overrides[app_mod.require_auth] = lambda: {"email": email}

    def test_mutation_endpoints_require_auth(self):
        self.assertEqual(
            self.client.post("/api/alerts/fake-id/disposition", json={"disposition": "true_positive"}).status_code,
            401,
        )
        self.assertEqual(
            self.client.post(
                "/api/incidents/missed",
                json={"recording_filename": "clip.mp4", "timestamp_start": 4.0},
            ).status_code,
            401,
        )
        self.assertEqual(
            self.client.patch("/api/detector/config", json={"kinematic_threshold": 0.65}).status_code,
            401,
        )
        self.assertEqual(self.client.get("/api/alerts/metrics").status_code, 401)

    def test_disposition_endpoint_persists_and_updates_history_and_metrics(self):
        self._authenticate("triage@store.example")
        alert = app_mod.alert_manager.try_add_alert(7, 0.84, "DEMO-CAM", "Suspected concealment")

        broadcasts = []
        with patch.object(app_mod, "_schedule_broadcast", side_effect=broadcasts.append):
            resp = self.client.post(
                f"/api/alerts/{alert.id}/disposition",
                json={"disposition": "true_positive", "review_note": "Verified item in bag"},
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["alert"]["disposition"], "true_positive")
        self.assertEqual(body["alert"]["reviewed_by"], "triage@store.example")
        self.assertEqual(body["metrics"]["true_positives"], 1)
        self.assertEqual(body["metrics"]["precision"], 1.0)
        self.assertTrue(any(m.get("type") == "alert_disposition_updated" for m in broadcasts))

        # Verify history reflects updated disposition
        hist = self.client.get("/api/alerts/history").json()["alerts"]
        self.assertEqual(hist[0]["disposition"], "true_positive")
        self.assertEqual(hist[0]["reviewed_by"], "triage@store.example")

    def test_missed_event_endpoint_persists_metadata(self):
        self._authenticate("reviewer@store.example")
        resp = self.client.post(
            "/api/incidents/missed",
            json={
                "recording_filename": "store_cam_20261211.mp4",
                "camera_id": "DEMO-CAM",
                "timestamp_start": 21.5,
                "timestamp_end": 26.0,
                "note": "Hidden inside backpack",
            },
        )
        self.assertEqual(resp.status_code, 201)
        rec = resp.json()["missed_event"]
        self.assertEqual(rec["type"], "missed_event")
        self.assertEqual(rec["recording_filename"], "store_cam_20261211.mp4")
        self.assertEqual(rec["camera_id"], "DEMO-CAM")
        self.assertEqual(rec["timestamp_start"], 21.5)
        self.assertEqual(rec["timestamp_end"], 26.0)
        self.assertEqual(rec["reported_by"], "reviewer@store.example")

        listed = self.client.get("/api/incidents/missed").json()["missed_events"]
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["id"], rec["id"])

    def test_detector_config_patch_live_and_persists_across_restart(self):
        self._authenticate("tuner@store.example")
        # Patch threshold live without restarting detector
        det_before = app_mod.detector
        resp = self.client.patch(
            "/api/detector/config",
            json={"kinematic_threshold": 0.65, "scoring_mode": "kinematic"},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["kinematic_threshold"], 0.65)
        self.assertIs(app_mod.detector, det_before)
        self.assertEqual(app_mod.detector.kinematic_threshold, 0.65)

        # GET reflects immediately
        get_resp = self.client.get("/api/detector/config")
        self.assertEqual(get_resp.status_code, 200)
        self.assertEqual(get_resp.json()["kinematic_threshold"], 0.65)

        # Restart camera stream via _build_detector -> reloads 0.65 instead of 0.50 default
        restarted = app_mod._build_detector(use_demo=True, recording_path=None, camera_id="DEMO-CAM")
        self.assertEqual(restarted.kinematic_threshold, 0.65)

        # Out-of-range value is clamped to [0.10, 0.95]
        clamp_resp = self.client.patch("/api/detector/config", json={"kinematic_threshold": 0.99})
        self.assertEqual(clamp_resp.status_code, 200)
        self.assertEqual(clamp_resp.json()["kinematic_threshold"], 0.95)


if __name__ == "__main__":
    unittest.main()
