import csv
import io
import sys
import types
import unittest
from unittest.mock import MagicMock, patch


def _ensure_optional_stubs():
    """Allow unit tests to import backend modules even in minimal Python environments."""
    if "numpy" not in sys.modules:
        try:
            __import__("numpy")
        except ImportError:
            np_stub = types.ModuleType("numpy")
            np_stub.ndarray = object
            np_stub.uint8 = int
            np_stub.zeros = lambda *args, **kwargs: None
            np_stub.frombuffer = lambda *args, **kwargs: None
            sys.modules["numpy"] = np_stub

    if "cv2" not in sys.modules:
        try:
            __import__("cv2")
        except ImportError:
            cv2_stub = types.ModuleType("cv2")
            cv2_stub.IMWRITE_JPEG_QUALITY = 1
            sys.modules["cv2"] = cv2_stub

    if "dotenv" not in sys.modules:
        try:
            __import__("dotenv")
        except ImportError:
            dotenv_stub = types.ModuleType("dotenv")
            dotenv_stub.load_dotenv = lambda *args, **kwargs: False
            sys.modules["dotenv"] = dotenv_stub


_ensure_optional_stubs()

from backend import alert_manager as am_module
from backend.alert_manager import Alert, AlertManager, UNREVIEWED_DISPOSITION


class _FakeSupabaseQuery:
    def __init__(self, store, table_name):
        self.store = store
        self.table_name = table_name
        self._op = None
        self._payload = None
        self._filters = []
        self._limit = None
        self._order = None

    def insert(self, payload):
        self._op = "insert"
        self._payload = dict(payload)
        return self

    def update(self, payload):
        self._op = "update"
        self._payload = dict(payload)
        return self

    def select(self, _cols="*"):
        self._op = "select"
        return self

    def eq(self, key, val):
        self._filters.append((key, val))
        return self

    def order(self, key, desc=False):
        self._order = (key, desc)
        return self

    def limit(self, n):
        self._limit = n
        return self

    def execute(self):
        if self.store.fail_writes and self._op in ("insert", "update"):
            raise RuntimeError("Supabase unavailable")
        if self.store.fail_reads and self._op == "select":
            raise RuntimeError("Supabase unavailable")

        if self._op == "insert":
            self.store.rows.append(dict(self._payload))
            return types.SimpleNamespace(data=[dict(self._payload)])

        if self._op == "update":
            updated = []
            for row in self.store.rows:
                if all(row.get(k) == v for k, v in self._filters):
                    row.update(self._payload)
                    updated.append(dict(row))
            return types.SimpleNamespace(data=updated)

        if self._op == "select":
            matched = [
                dict(row)
                for row in self.store.rows
                if all(row.get(k) == v for k, v in self._filters)
            ]
            if self._order:
                key, desc = self._order
                matched.sort(key=lambda r: r.get(key) or "", reverse=desc)
            if self._limit is not None:
                matched = matched[: self._limit]
            return types.SimpleNamespace(data=matched)

        return types.SimpleNamespace(data=[])


class _FakeSupabaseClient:
    def __init__(self, fail_writes=False, fail_reads=False):
        self.rows = []
        self.fail_writes = fail_writes
        self.fail_reads = fail_reads

    def table(self, name):
        return _FakeSupabaseQuery(self, name)


class AlertManagerDispositionTests(unittest.TestCase):
    def _make_manager_with_alerts(self):
        mgr = AlertManager(side_effects_enabled=False)
        a1 = mgr.try_add_alert(
            person_id=14,
            confidence=0.84,
            camera_id="CAM-004",
            description="Concealment motion near cosmetics shelf",
        )
        a1.video_url = "/alerts/alert_14.mp4"
        a1.frame_b64 = "ZmFrZV90aHVtYm5haWw="
        a1.timestamp = 1765411200.0  # 2025-12-11T00:00:00Z

        a2 = mgr.try_add_alert(
            person_id=9,
            confidence=0.61,
            camera_id="CAM-002",
            description="Rapid shelf sweep detected",
        )
        a2.video_url = "/alerts/alert_09.mp4"
        a2.frame_b64 = "ZmFrZV90aHVtYm5haWxfMg=="
        a2.timestamp = 1765497600.0  # 2025-12-12T00:00:00Z

        a3 = mgr.try_add_alert(
            person_id=3,
            confidence=0.52,
            camera_id="CAM-001",
            description="Unreviewed lingering alert",
        )
        a3.timestamp = 1765584000.0  # 2025-12-13T00:00:00Z
        return mgr, a1, a2, a3

    def test_alert_defaults_to_unreviewed_disposition(self):
        alert = Alert(
            id="a-1",
            person_id=1,
            timestamp=1700000000.0,
            confidence=0.9,
            camera_id="CAM-001",
            description="Test alert",
        )
        data = alert.to_dict()
        self.assertEqual(data["disposition"], UNREVIEWED_DISPOSITION)
        self.assertIsNone(data["reviewed_by"])
        self.assertIsNone(data["reviewed_at"])
        self.assertIsNone(data["review_note"])

    def test_set_disposition_validates_and_persists_in_memory(self):
        with patch.object(am_module, "supabase", None):
            mgr, a1, _, _ = self._make_manager_with_alerts()

            with self.assertRaises(ValueError):
                mgr.set_disposition(a1.id, "invalid_verdict", reviewed_by="lead@store.com")

            updated = mgr.set_disposition(
                a1.id,
                "confirmed_theft",
                reviewed_by="lead@store.com",
                review_note="  Concealed item in jacket  ",
            )
            self.assertIsNotNone(updated)
            self.assertTrue(updated["archived"])
            self.assertEqual(updated["disposition"], "confirmed_theft")
            self.assertEqual(updated["reviewed_by"], "lead@store.com")
            self.assertIsNotNone(updated["reviewed_at"])
            self.assertEqual(updated["review_note"], "Concealed item in jacket")

            # Relabeling updates in-memory record cleanly
            relabeled = mgr.set_disposition(a1.id, "deterred", reviewed_by="supervisor@store.com")
            self.assertEqual(relabeled["disposition"], "deterred")
            self.assertEqual(relabeled["reviewed_by"], "supervisor@store.com")

            # Unknown alert returns None
            self.assertIsNone(mgr.set_disposition("non-existent", "false_positive"))

    def test_archive_alert_keeps_unreviewed_disposition(self):
        with patch.object(am_module, "supabase", None):
            mgr, a1, _, _ = self._make_manager_with_alerts()
            archived = mgr.archive_alert(a1.id)
            self.assertTrue(archived)
            history = {item["id"]: item for item in mgr.get_history()}
            self.assertTrue(history[a1.id]["archived"])
            self.assertEqual(history[a1.id]["disposition"], UNREVIEWED_DISPOSITION)

    def test_supabase_sync_and_fallback(self):
        fake_sb = _FakeSupabaseClient()
        with patch.object(am_module, "supabase", fake_sb):
            mgr = AlertManager(side_effects_enabled=True)
            with patch.object(mgr, "_send_notification_sync", lambda _a: None):
                alert = mgr.try_add_alert(
                    person_id=7,
                    confidence=0.77,
                    camera_id="CAM-007",
                    description="Bag concealment",
                )
            self.assertEqual(len(fake_sb.rows), 1)
            self.assertEqual(fake_sb.rows[0]["disposition"], UNREVIEWED_DISPOSITION)
            self.assertIsNone(fake_sb.rows[0]["reviewed_by"])

            updated = mgr.set_disposition(
                alert.id,
                "false_positive",
                reviewed_by="analyst@store.com",
                review_note="Customer paid at self-checkout",
            )
            self.assertEqual(updated["disposition"], "false_positive")
            self.assertEqual(fake_sb.rows[0]["status"], "archived")
            self.assertEqual(fake_sb.rows[0]["disposition"], "false_positive")
            self.assertEqual(fake_sb.rows[0]["reviewed_by"], "analyst@store.com")
            self.assertEqual(fake_sb.rows[0]["review_note"], "Customer paid at self-checkout")

        # Simulate Supabase outage -> falls back to local memory
        failing_sb = _FakeSupabaseClient(fail_writes=True, fail_reads=True)
        with patch.object(am_module, "supabase", failing_sb):
            relabeled = mgr.set_disposition(
                alert.id,
                "confirmed_theft",
                reviewed_by="lead@store.com",
            )
            self.assertEqual(relabeled["disposition"], "confirmed_theft")
            history = mgr.get_history()
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["disposition"], "confirmed_theft")

    def test_export_labeled_alerts_filters_and_excludes_thumbnails(self):
        with patch.object(am_module, "supabase", None):
            mgr, a1, a2, a3 = self._make_manager_with_alerts()
            mgr.set_disposition(a1.id, "confirmed_theft", reviewed_by="op1@store.com")
            mgr.set_disposition(a2.id, "false_positive", reviewed_by="op2@store.com")
            mgr.archive_alert(a3.id)  # stays unreviewed

            all_labeled = mgr.export_labeled_alerts()
            self.assertEqual(len(all_labeled), 2)
            by_id = {row["alert_id"]: row for row in all_labeled}
            self.assertNotIn(a3.id, by_id)
            self.assertNotIn("frame_b64", by_id[a1.id])
            self.assertEqual(by_id[a1.id]["actual_label"], "shoplifting")
            self.assertEqual(by_id[a1.id]["outcome"], "TP")
            self.assertEqual(by_id[a2.id]["actual_label"], "normal")
            self.assertEqual(by_id[a2.id]["outcome"], "FP")

            # Filter by disposition
            fp_only = mgr.export_labeled_alerts(disposition="false_positive")
            self.assertEqual([r["alert_id"] for r in fp_only], [a2.id])

            # Filter by date range
            day1_only = mgr.export_labeled_alerts(start_date="2025-12-11", end_date="2025-12-11")
            self.assertEqual([r["alert_id"] for r in day1_only], [a1.id])


class AlertDispositionApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Provide lightweight stubs for heavy runtime dependencies if not installed locally
        if "detector" not in sys.modules and "backend.detector" not in sys.modules:
            try:
                __import__("backend.detector")
            except ImportError:
                det_stub = types.ModuleType("backend.detector")
                det_stub.Detector = MagicMock
                sys.modules["backend.detector"] = det_stub
                sys.modules["detector"] = det_stub

        if "authlib.integrations.starlette_client" not in sys.modules:
            try:
                __import__("authlib.integrations.starlette_client")
            except ImportError:
                authlib_mod = types.ModuleType("authlib")
                integrations_mod = types.ModuleType("authlib.integrations")
                starlette_mod = types.ModuleType("authlib.integrations.starlette_client")

                class _DummyOAuth:
                    def register(self, *args, **kwargs):
                        pass

                starlette_mod.OAuth = _DummyOAuth
                sys.modules["authlib"] = authlib_mod
                sys.modules["authlib.integrations"] = integrations_mod
                sys.modules["authlib.integrations.starlette_client"] = starlette_mod

        try:
            from fastapi.testclient import TestClient
            from backend import app as app_module

            cls.TestClient = TestClient
            cls.app_module = app_module
        except Exception as exc:
            cls.TestClient = None
            cls.app_module = None
            cls._import_error = exc

    def setUp(self):
        if self.TestClient is None or self.app_module is None:
            self.skipTest(f"FastAPI TestClient unavailable: {getattr(self, '_import_error', '')}")

        self.orig_manager = self.app_module.alert_manager
        self.manager = AlertManager(side_effects_enabled=False)
        self.app_module.alert_manager = self.manager
        self.a1 = self.manager.try_add_alert(
            person_id=14,
            confidence=0.84,
            camera_id="CAM-004",
            description="Concealment motion near cosmetics shelf",
        )
        self.a1.video_url = "/alerts/cam004_p14.mp4"
        self.a1.frame_b64 = "YmFzZTY0X3RodW1i"

        self.a2 = self.manager.try_add_alert(
            person_id=9,
            confidence=0.61,
            camera_id="CAM-002",
            description="Rapid shelf sweep detected",
        )
        self.a2.video_url = "/alerts/cam002_p09.mp4"

        self.client = self.TestClient(self.app_module.app)

    def tearDown(self):
        if getattr(self, "app_module", None) is not None:
            self.app_module.app.dependency_overrides.clear()
            self.app_module.alert_manager = self.orig_manager

    def _authenticate(self, email="operator@sentryai.local"):
        self.app_module.app.dependency_overrides[self.app_module.require_auth] = lambda: {
            "email": email,
            "name": "Test Operator",
        }

    def test_auth_enforced_on_disposition_and_export(self):
        with patch.object(am_module, "supabase", None):
            r1 = self.client.post(
                f"/api/alerts/{self.a1.id}/disposition",
                json={"disposition": "confirmed_theft"},
            )
            self.assertEqual(r1.status_code, 401)

            r2 = self.client.get("/api/alerts/export?format=csv")
            self.assertEqual(r2.status_code, 401)

    def test_disposition_endpoint_validates_persists_and_broadcasts(self):
        self._authenticate("lead@sentryai.local")
        broadcasts = []

        with patch.object(am_module, "supabase", None), patch.object(
            self.app_module, "_schedule_broadcast", side_effect=broadcasts.append
        ):
            # Invalid verdict rejected
            bad = self.client.post(
                f"/api/alerts/{self.a1.id}/disposition",
                json={"disposition": "maybe"},
            )
            self.assertEqual(bad.status_code, 422)

            # Valid verdict accepted
            ok = self.client.post(
                f"/api/alerts/{self.a1.id}/disposition",
                json={"disposition": "confirmed_theft", "review_note": "Confirmed on aisle 3"},
            )
            self.assertEqual(ok.status_code, 200)
            body = ok.json()
            self.assertTrue(body["archived"])
            self.assertEqual(body["alert"]["disposition"], "confirmed_theft")
            self.assertEqual(body["alert"]["reviewed_by"], "lead@sentryai.local")
            self.assertEqual(body["alert"]["review_note"], "Confirmed on aisle 3")

            # Broadcast emitted
            self.assertEqual(len(broadcasts), 1)
            self.assertEqual(broadcasts[0]["type"], "alert_updated")
            self.assertEqual(broadcasts[0]["data"]["id"], self.a1.id)

            # Unknown alert returns 404
            missing = self.client.post(
                "/api/alerts/does-not-exist/disposition",
                json={"disposition": "deterred"},
            )
            self.assertEqual(missing.status_code, 404)

    def test_archive_endpoint_remains_backward_compatible(self):
        self._authenticate()
        with patch.object(am_module, "supabase", None):
            res = self.client.post(f"/api/alerts/{self.a2.id}/archive")
            self.assertEqual(res.status_code, 200)
            self.assertTrue(res.json()["archived"])
            self.assertEqual(res.json()["disposition"], UNREVIEWED_DISPOSITION)

            history = {a["id"]: a for a in self.manager.get_history()}
            self.assertTrue(history[self.a2.id]["archived"])
            self.assertEqual(history[self.a2.id]["disposition"], UNREVIEWED_DISPOSITION)

    def test_export_endpoint_csv_and_json(self):
        self._authenticate("ml-eng@sentryai.local")
        with patch.object(am_module, "supabase", None):
            self.client.post(
                f"/api/alerts/{self.a1.id}/disposition",
                json={"disposition": "false_positive", "review_note": "False alarm"},
            )
            # Leave a2 archived as unreviewed
            self.client.post(f"/api/alerts/{self.a2.id}/archive")

            csv_res = self.client.get("/api/alerts/export?format=csv")
            self.assertEqual(csv_res.status_code, 200)
            self.assertIn("text/csv", csv_res.headers["content-type"])
            rows = list(csv.DictReader(io.StringIO(csv_res.text)))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["alert_id"], self.a1.id)
            self.assertEqual(rows[0]["video_url"], "/alerts/cam004_p14.mp4")
            self.assertEqual(rows[0]["video_path"], "/alerts/cam004_p14.mp4")
            self.assertEqual(rows[0]["disposition"], "false_positive")
            self.assertEqual(rows[0]["actual_label"], "normal")
            self.assertEqual(rows[0]["outcome"], "FP")
            self.assertEqual(rows[0]["reviewed_by"], "ml-eng@sentryai.local")
            self.assertNotIn("frame_b64", rows[0])

            json_res = self.client.get("/api/alerts/export?format=json&disposition=false_positive")
            self.assertEqual(json_res.status_code, 200)
            payload = json_res.json()
            self.assertEqual(payload["count"], 1)
            self.assertEqual(payload["alerts"][0]["alert_id"], self.a1.id)
            self.assertNotIn("frame_b64", payload["alerts"][0])

            bad_fmt = self.client.get("/api/alerts/export?format=xml")
            self.assertEqual(bad_fmt.status_code, 400)


if __name__ == "__main__":
    unittest.main()
