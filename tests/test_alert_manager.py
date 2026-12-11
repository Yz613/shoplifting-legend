import importlib
import sys
import types
import unittest
from unittest.mock import MagicMock, patch


def _import_alert_manager():
    """Import backend.alert_manager, stubbing optional heavy deps only if absent."""
    stubs = {}
    if "numpy" not in sys.modules:
        try:
            importlib.import_module("numpy")
        except ImportError:
            np_stub = types.ModuleType("numpy")
            np_stub.ndarray = object
            stubs["numpy"] = np_stub
    if "cv2" not in sys.modules:
        try:
            importlib.import_module("cv2")
        except ImportError:
            cv2_stub = types.ModuleType("cv2")
            cv2_stub.IMWRITE_JPEG_QUALITY = 1
            cv2_stub.resize = lambda frame, size: frame
            cv2_stub.imencode = lambda ext, img, params=None: (True, b"\xff\xd8\xff\xd9")
            stubs["cv2"] = cv2_stub
    if "dotenv" not in sys.modules:
        try:
            importlib.import_module("dotenv")
        except ImportError:
            dotenv_stub = types.ModuleType("dotenv")
            dotenv_stub.load_dotenv = lambda *args, **kwargs: False
            stubs["dotenv"] = dotenv_stub

    if stubs:
        sys.modules.update(stubs)

    return importlib.import_module("backend.alert_manager")


alert_manager_mod = _import_alert_manager()
Alert = alert_manager_mod.Alert
AlertManager = alert_manager_mod.AlertManager


class _FakeResponse:
    def __init__(self, data):
        self.data = data


class _FakeQuery:
    def __init__(self, table, action, payload=None):
        self._table = table
        self._action = action
        self._payload = payload
        self._filters = []
        self._limit = None

    def eq(self, col, val):
        self._filters.append((col, val))
        return self

    def order(self, col, desc=False):
        return self

    def limit(self, n):
        self._limit = n
        return self

    def execute(self):
        if self._action == "insert":
            return self._table.handle_insert(self._payload)
        if self._action == "select":
            return _FakeResponse(self._table.handle_select(self._filters, self._limit))
        raise AssertionError(f"Unsupported action: {self._action}")


class _FakeAlertsTable:
    def __init__(self, rows=None, insert_side_effects=None):
        self.rows = list(rows or [])
        self.insert_calls = []
        self._insert_side_effects = list(insert_side_effects or [])

    def insert(self, payload):
        return _FakeQuery(self, "insert", payload=dict(payload))

    def select(self, columns="*"):
        return _FakeQuery(self, "select")

    def handle_insert(self, payload):
        self.insert_calls.append(payload)
        if self._insert_side_effects:
            effect = self._insert_side_effects.pop(0)
            if isinstance(effect, Exception):
                raise effect
        self.rows.append(payload)
        return _FakeResponse([payload])

    def handle_select(self, filters, limit):
        result = list(self.rows)
        for col, val in filters:
            result = [r for r in result if r.get(col) == val]
        if limit is not None:
            result = result[:limit]
        return result


class _FakeSupabaseClient:
    def __init__(self, alerts_table):
        self._alerts_table = alerts_table

    def table(self, name):
        assert name == "alerts"
        return self._alerts_table


class AlertManagerSupabaseTests(unittest.TestCase):
    def _make_manager(self):
        return AlertManager(max_alerts=50, side_effects_enabled=True)

    @patch.object(alert_manager_mod.AlertManager, "_send_notification_sync")
    def test_try_add_alert_inserts_person_id_and_frame_b64(self, _mock_notify):
        table = _FakeAlertsTable()
        fake_sb = _FakeSupabaseClient(table)
        manager = self._make_manager()

        fake_frame = MagicMock()
        fake_frame.shape = (480, 640, 3)

        with (
            patch.object(alert_manager_mod, "supabase", fake_sb),
            patch.object(alert_manager_mod.cv2, "resize", return_value=fake_frame),
            patch.object(alert_manager_mod.cv2, "imencode", return_value=(True, b"jpeg-bytes")),
        ):
            alert = manager.try_add_alert(
                person_id=7,
                confidence=0.912,
                camera_id="CAM-001",
                description="Concealment detected",
                frame=fake_frame,
            )

        self.assertIsNotNone(alert)
        self.assertEqual(len(table.insert_calls), 1)
        payload = table.insert_calls[0]
        self.assertEqual(payload["id"], alert.id)
        self.assertEqual(payload["person_id"], 7)
        self.assertEqual(payload["frame_b64"], alert.frame_b64)
        self.assertIsNotNone(payload["frame_b64"])
        self.assertEqual(payload["camera_id"], "CAM-001")
        self.assertEqual(payload["status"], "active")

    @patch.object(alert_manager_mod.AlertManager, "_send_notification_sync")
    def test_try_add_alert_retries_legacy_payload_on_unknown_column(self, _mock_notify):
        schema_err = Exception(
            "Could not find the 'frame_b64' column of 'alerts' in the schema cache (PGRST204)"
        )
        table = _FakeAlertsTable(insert_side_effects=[schema_err, None])
        fake_sb = _FakeSupabaseClient(table)
        manager = self._make_manager()

        with patch.object(alert_manager_mod, "supabase", fake_sb):
            alert = manager.try_add_alert(
                person_id=12,
                confidence=0.88,
                camera_id="CAM-002",
                description="Suspicious pocketing",
                frame=None,
            )

        self.assertIsNotNone(alert)
        self.assertEqual(len(table.insert_calls), 2)
        self.assertIn("person_id", table.insert_calls[0])
        self.assertIn("frame_b64", table.insert_calls[0])
        self.assertNotIn("person_id", table.insert_calls[1])
        self.assertNotIn("frame_b64", table.insert_calls[1])
        self.assertEqual(table.insert_calls[1]["id"], alert.id)
        self.assertEqual(table.insert_calls[1]["camera_id"], "CAM-002")

    @patch.object(alert_manager_mod.AlertManager, "_send_notification_sync")
    def test_try_add_alert_does_not_retry_unrelated_insert_error(self, _mock_notify):
        table = _FakeAlertsTable(insert_side_effects=[RuntimeError("connection timed out")])
        fake_sb = _FakeSupabaseClient(table)
        manager = self._make_manager()

        with patch.object(alert_manager_mod, "supabase", fake_sb):
            alert = manager.try_add_alert(
                person_id=3,
                confidence=0.81,
                camera_id="CAM-003",
                description="Alert during outage",
                frame=None,
            )

        self.assertIsNotNone(alert)
        self.assertEqual(len(table.insert_calls), 1)

    def test_get_recent_returns_populated_and_fallback_metadata(self):
        rows = [
            {
                "id": "alert-populated",
                "person_id": 42,
                "timestamp": "2026-04-01T12:00:00Z",
                "confidence": 0.95,
                "camera_id": "CAM-101",
                "description": "Populated row",
                "video_url": "/alerts/a1.mp4",
                "status": "active",
                "frame_b64": "YWJj",
            },
            {
                "id": "alert-in-memory",
                "person_id": None,
                "timestamp": "2026-04-01T11:59:00Z",
                "confidence": 0.85,
                "camera_id": "CAM-102",
                "description": "Legacy row with local cache",
                "video_url": None,
                "status": "active",
                "frame_b64": None,
            },
            {
                "id": "alert-legacy-only",
                "timestamp": "2026-04-01T11:58:00Z",
                "confidence": 0.77,
                "camera_id": "CAM-103",
                "description": "Legacy row without columns",
                "video_url": None,
                "status": "active",
            },
        ]
        table = _FakeAlertsTable(rows=rows)
        fake_sb = _FakeSupabaseClient(table)
        manager = self._make_manager()
        manager._alerts.appendleft(
            Alert(
                id="alert-in-memory",
                person_id=9,
                timestamp=1700000000.0,
                confidence=0.85,
                camera_id="CAM-102",
                description="Legacy row with local cache",
                frame_b64="bG9jYWw=",
            )
        )

        with patch.object(alert_manager_mod, "supabase", fake_sb):
            recent = manager.get_recent(limit=10)

        self.assertEqual(len(recent), 3)
        by_id = {item["id"]: item for item in recent}

        self.assertEqual(by_id["alert-populated"]["person_id"], 42)
        self.assertEqual(by_id["alert-populated"]["frame_b64"], "YWJj")
        self.assertFalse(by_id["alert-populated"]["archived"])

        self.assertEqual(by_id["alert-in-memory"]["person_id"], 9)
        self.assertEqual(by_id["alert-in-memory"]["frame_b64"], "bG9jYWw=")

        self.assertEqual(by_id["alert-legacy-only"]["person_id"], 0)
        self.assertIsNone(by_id["alert-legacy-only"]["frame_b64"])

    def test_get_history_preserves_metadata_and_archived_status(self):
        rows = [
            {
                "id": "hist-1",
                "person_id": 15,
                "timestamp": "2026-04-01T10:00:00Z",
                "confidence": 0.92,
                "camera_id": "CAM-201",
                "description": "Archived incident",
                "video_url": "https://proj.supabase.co/storage/v1/object/public/alert-videos/h1.mp4",
                "status": "archived",
                "frame_b64": "ZGF0YQ==",
            },
            {
                "id": "hist-2",
                "person_id": None,
                "timestamp": "2026-04-01T09:00:00Z",
                "confidence": 0.80,
                "camera_id": "CAM-202",
                "description": "Active legacy incident",
                "video_url": None,
                "status": "active",
                "frame_b64": None,
            },
        ]
        table = _FakeAlertsTable(rows=rows)
        fake_sb = _FakeSupabaseClient(table)
        manager = self._make_manager()

        with patch.object(alert_manager_mod, "supabase", fake_sb):
            history = manager.get_history(limit=100)

        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["id"], "hist-1")
        self.assertEqual(history[0]["person_id"], 15)
        self.assertEqual(history[0]["frame_b64"], "ZGF0YQ==")
        self.assertTrue(history[0]["archived"])

        self.assertEqual(history[1]["id"], "hist-2")
        self.assertEqual(history[1]["person_id"], 0)
        self.assertIsNone(history[1]["frame_b64"])
        self.assertFalse(history[1]["archived"])


if __name__ == "__main__":
    unittest.main()
