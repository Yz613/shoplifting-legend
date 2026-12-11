import asyncio
import importlib
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import urlencode


def _ensure_optional_stubs():
    """Allow importing backend modules in minimal environments without CV/OAuth packages."""
    if "numpy" not in sys.modules:
        try:
            importlib.import_module("numpy")
        except ImportError:
            np_stub = types.ModuleType("numpy")
            np_stub.ndarray = object
            np_stub.uint8 = int
            np_stub.zeros = lambda *args, **kwargs: None
            sys.modules["numpy"] = np_stub

    if "cv2" not in sys.modules:
        try:
            importlib.import_module("cv2")
        except ImportError:
            sys.modules["cv2"] = types.ModuleType("cv2")

    if "dotenv" not in sys.modules:
        try:
            importlib.import_module("dotenv")
        except ImportError:
            dotenv_stub = types.ModuleType("dotenv")
            dotenv_stub.load_dotenv = lambda *args, **kwargs: None
            sys.modules["dotenv"] = dotenv_stub


def _ensure_app_stubs():
    """Allow importing backend.app in minimal environments without authlib/ultralytics."""
    _ensure_optional_stubs()
    if "authlib.integrations.starlette_client" not in sys.modules:
        try:
            importlib.import_module("authlib.integrations.starlette_client")
        except ImportError:
            authlib_mod = types.ModuleType("authlib")
            integrations_mod = types.ModuleType("authlib.integrations")
            starlette_client_mod = types.ModuleType("authlib.integrations.starlette_client")

            class _DummyOAuth:
                def register(self, *args, **kwargs):
                    return None

            starlette_client_mod.OAuth = _DummyOAuth
            sys.modules["authlib"] = authlib_mod
            sys.modules["authlib.integrations"] = integrations_mod
            sys.modules["authlib.integrations.starlette_client"] = starlette_client_mod

    if "detector" not in sys.modules:
        try:
            importlib.import_module("detector")
        except ImportError:
            detector_stub = types.ModuleType("detector")

            class _DummyDetector:
                pass

            detector_stub.Detector = _DummyDetector
            sys.modules["detector"] = detector_stub

    if "itsdangerous" not in sys.modules:
        try:
            importlib.import_module("itsdangerous")
        except ImportError:
            its_mod = types.ModuleType("itsdangerous")

            class _BadTimeSignature(Exception):
                pass

            class _TimestampSigner:
                def __init__(self, secret_key, *args, **kwargs):
                    self.secret_key = secret_key

                def sign(self, value):
                    return value if isinstance(value, bytes) else str(value).encode("utf-8")

                def unsign(self, value, max_age=None):
                    return value if isinstance(value, bytes) else str(value).encode("utf-8")

            its_exc_mod = types.ModuleType("itsdangerous.exc")
            its_exc_mod.BadSignature = _BadTimeSignature
            its_exc_mod.BadTimeSignature = _BadTimeSignature
            its_mod.BadSignature = _BadTimeSignature
            its_mod.TimestampSigner = _TimestampSigner
            its_mod.exc = its_exc_mod
            sys.modules["itsdangerous"] = its_mod
            sys.modules["itsdangerous.exc"] = its_exc_mod

    if "uvicorn.middleware.proxy_headers" not in sys.modules:
        try:
            importlib.import_module("uvicorn.middleware.proxy_headers")
        except ImportError:
            uvicorn_mod = sys.modules.setdefault("uvicorn", types.ModuleType("uvicorn"))
            mw_mod = types.ModuleType("uvicorn.middleware")
            ph_mod = types.ModuleType("uvicorn.middleware.proxy_headers")

            class _PassThroughMiddleware:
                def __init__(self, app, **kwargs):
                    self.app = app

                async def __call__(self, scope, receive, send):
                    await self.app(scope, receive, send)

            ph_mod.ProxyHeadersMiddleware = _PassThroughMiddleware
            uvicorn_mod.middleware = mw_mod
            sys.modules["uvicorn.middleware"] = mw_mod
            sys.modules["uvicorn.middleware.proxy_headers"] = ph_mod


BACKEND_DIR = str(Path(__file__).resolve().parent.parent / "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

_ensure_optional_stubs()
import alert_manager as alert_manager_module  # noqa: E402
from alert_manager import Alert, AlertManager  # noqa: E402


class _FakeSupabaseResponse:
    def __init__(self, data, count):
        self.data = data
        self.count = count


class _FakeSupabaseQuery:
    def __init__(self, rows, total_count):
        self._rows = rows
        self._total_count = total_count
        self.select_args = None
        self.or_filter = None
        self.order_args = None
        self.range_args = None

    def select(self, columns, count=None):
        self.select_args = (columns, count)
        return self

    def or_(self, expr):
        self.or_filter = expr
        return self

    def order(self, column, desc=False):
        self.order_args = (column, desc)
        return self

    def range(self, start, end):
        self.range_args = (start, end)
        return self

    def execute(self):
        return _FakeSupabaseResponse(self._rows, self._total_count)


class _FakeSupabaseClient:
    def __init__(self, query):
        self._query = query
        self.table_name = None

    def table(self, name):
        self.table_name = name
        return self._query


async def _asgi_get(asgi_app, path, params=None):
    query_string = urlencode(params or {}, doseq=True).encode("utf-8")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": query_string,
        "headers": [(b"host", b"testserver")],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    await asgi_app(scope, receive, send)
    status_code = next(m["status"] for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status_code, json.loads(body.decode("utf-8"))


class AlertManagerHistoryTests(unittest.TestCase):
    def _build_local_manager(self, count=60):
        mgr = AlertManager(max_alerts=count + 10, side_effects_enabled=False)
        # Insert oldest first via appendleft so index 0 is newest (alert-{count-1})
        for i in range(count):
            alert = Alert(
                id=f"alert-{i:04d}-abcd1234",
                person_id=i,
                timestamp=1700000000.0 + i,
                confidence=0.91,
                camera_id=f"CAM-{i % 5:03d}",
                description=f"Suspected shoplifting aisle {i}" if i % 2 == 0 else f"Perimeter breach dock {i}",
                frame_b64="BASE64_THUMBNAIL_DATA",
                video_url=f"/alerts/alert-{i:04d}.mp4" if i != 0 else None,
                archived=(i % 3 == 0),
            )
            mgr._alerts.appendleft(alert)
            mgr._total_count += 1
        return mgr

    def test_local_fallback_default_page_size_below_500(self):
        mgr = self._build_local_manager(count=60)
        with patch.object(alert_manager_module, "supabase", None):
            result = mgr.get_history()

        self.assertEqual(result["limit"], 25)
        self.assertLess(result["limit"], 500)
        self.assertEqual(result["offset"], 0)
        self.assertEqual(result["total"], 60)
        self.assertEqual(len(result["alerts"]), 25)
        self.assertTrue(result["has_more"])
        # Newest alert first
        self.assertEqual(result["alerts"][0]["id"], "alert-0059-abcd1234")

    def test_local_fallback_pagination_and_omits_frame_b64_when_video_url_present(self):
        mgr = self._build_local_manager(count=60)
        with patch.object(alert_manager_module, "supabase", None):
            page2 = mgr.get_history(limit=25, offset=25)
            page3 = mgr.get_history(limit=25, offset=50)

        self.assertEqual(len(page2["alerts"]), 25)
        self.assertEqual(page2["offset"], 25)
        self.assertEqual(page2["total"], 60)
        self.assertTrue(page2["has_more"])

        self.assertEqual(len(page3["alerts"]), 10)
        self.assertEqual(page3["offset"], 50)
        self.assertEqual(page3["total"], 60)
        self.assertFalse(page3["has_more"])

        # Alerts with video_url must omit frame_b64
        with_video = page3["alerts"][0]
        self.assertIsNotNone(with_video["video_url"])
        self.assertNotIn("frame_b64", with_video)

        # Oldest alert (index 0) has video_url=None, so frame_b64 is preserved
        without_video = page3["alerts"][-1]
        self.assertIsNone(without_video["video_url"])
        self.assertEqual(without_video["frame_b64"], "BASE64_THUMBNAIL_DATA")

    def test_local_fallback_search_across_description_camera_id_and_status(self):
        mgr = self._build_local_manager(count=30)
        with patch.object(alert_manager_module, "supabase", None):
            by_desc = mgr.get_history(limit=25, offset=0, q="PERIMETER BREACH")
            by_cam = mgr.get_history(limit=25, offset=0, q="cam-004")
            by_id = mgr.get_history(limit=25, offset=0, q="alert-0007")
            by_archived = mgr.get_history(limit=25, offset=0, q="ARCHIVED")
            by_active = mgr.get_history(limit=25, offset=0, q="active")

        self.assertEqual(by_desc["total"], 15)
        self.assertTrue(all("perimeter breach" in a["description"].lower() for a in by_desc["alerts"]))

        self.assertEqual(by_cam["total"], 6)
        self.assertTrue(all(a["camera_id"] == "CAM-004" for a in by_cam["alerts"]))

        self.assertEqual(by_id["total"], 1)
        self.assertEqual(by_id["alerts"][0]["id"], "alert-0007-abcd1234")

        self.assertEqual(by_archived["total"], 10)
        self.assertTrue(all(a["archived"] for a in by_archived["alerts"]))

        self.assertEqual(by_active["total"], 20)
        self.assertTrue(all(not a["archived"] for a in by_active["alerts"]))

    def test_supabase_path_explicit_projection_range_count_and_search(self):
        rows = [
            {
                "id": "uuid-12345678",
                "camera_id": "CAM-042",
                "description": "Kinematic ensemble shoplifting",
                "confidence": 0.94,
                "timestamp": "2026-01-15T12:00:00Z",
                "video_url": "https://demo.supabase.co/storage/v1/object/public/alert-videos/clip1.mp4",
                "status": "active",
            },
            {
                "id": "uuid-87654321",
                "camera_id": "CAM-042",
                "description": "Loitering detected",
                "confidence": 0.81,
                "timestamp": "2026-01-15T11:55:00Z",
                "video_url": None,
                "status": "archived",
            },
        ]
        fake_query = _FakeSupabaseQuery(rows=rows, total_count=142)
        fake_client = _FakeSupabaseClient(fake_query)
        mgr = AlertManager(side_effects_enabled=False)

        with patch.object(alert_manager_module, "supabase", fake_client):
            result = mgr.get_history(limit=25, offset=50, q="CAM-042")

        self.assertEqual(fake_client.table_name, "alerts")
        self.assertEqual(
            fake_query.select_args,
            ("id,camera_id,description,confidence,timestamp,video_url,status", "exact"),
        )
        self.assertEqual(fake_query.order_args, ("timestamp", True))
        self.assertEqual(fake_query.range_args, (50, 74))
        self.assertIn("description.ilike.*CAM-042*", fake_query.or_filter)
        self.assertIn("camera_id.ilike.*CAM-042*", fake_query.or_filter)
        self.assertIn("id.ilike.*CAM-042*", fake_query.or_filter)
        self.assertIn("status.ilike.*CAM-042*", fake_query.or_filter)

        self.assertEqual(result["total"], 142)
        self.assertEqual(result["limit"], 25)
        self.assertEqual(result["offset"], 50)
        self.assertTrue(result["has_more"])
        self.assertEqual(len(result["alerts"]), 2)
        self.assertNotIn("frame_b64", result["alerts"][0])
        self.assertFalse(result["alerts"][0]["archived"])
        self.assertTrue(result["alerts"][1]["archived"])


class HistoryApiRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ensure_app_stubs()
        import app as backend_app_module

        cls.app_module = backend_app_module
        cls.app = backend_app_module.app

    def tearDown(self):
        self.app.dependency_overrides.clear()

    def test_history_route_requires_auth(self):
        status_code, _ = asyncio.run(_asgi_get(self.app, "/api/alerts/history"))
        self.assertEqual(status_code, 401)

    def test_history_route_defaults_and_forwards_params(self):
        self.app.dependency_overrides[self.app_module.require_auth] = lambda: {"email": "op@example.com"}

        mock_result = {
            "alerts": [{"id": "a1", "description": "Test", "camera_id": "CAM-001", "archived": False}],
            "total": 142,
            "limit": 25,
            "offset": 0,
            "has_more": True,
        }
        with patch.object(self.app_module.alert_manager, "get_history", return_value=mock_result) as mock_get:
            status_code, payload = asyncio.run(_asgi_get(self.app, "/api/alerts/history"))

        self.assertEqual(status_code, 200)
        mock_get.assert_called_once_with(limit=25, offset=0, q=None)
        self.assertLess(payload["limit"], 500)
        self.assertEqual(set(payload.keys()), {"alerts", "total", "limit", "offset", "has_more"})

    def test_history_route_validates_bounds(self):
        self.app.dependency_overrides[self.app_module.require_auth] = lambda: {"email": "op@example.com"}

        status_too_high, _ = asyncio.run(_asgi_get(self.app, "/api/alerts/history", {"limit": 500}))
        status_zero, _ = asyncio.run(_asgi_get(self.app, "/api/alerts/history", {"limit": 0}))
        status_neg_offset, _ = asyncio.run(_asgi_get(self.app, "/api/alerts/history", {"offset": -1}))

        self.assertEqual(status_too_high, 422)
        self.assertEqual(status_zero, 422)
        self.assertEqual(status_neg_offset, 422)

    def test_history_route_forwards_custom_query_params(self):
        self.app.dependency_overrides[self.app_module.require_auth] = lambda: {"email": "op@example.com"}

        mock_result = {
            "alerts": [],
            "total": 0,
            "limit": 10,
            "offset": 20,
            "has_more": False,
        }
        with patch.object(self.app_module.alert_manager, "get_history", return_value=mock_result) as mock_get:
            status_code, payload = asyncio.run(
                _asgi_get(self.app, "/api/alerts/history", {"limit": 10, "offset": 20, "q": "dock"})
            )

        self.assertEqual(status_code, 200)
        mock_get.assert_called_once_with(limit=10, offset=20, q="dock")
        self.assertEqual(payload["limit"], 10)
        self.assertEqual(payload["offset"], 20)


if __name__ == "__main__":
    unittest.main()
