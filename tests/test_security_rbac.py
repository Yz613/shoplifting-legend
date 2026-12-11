import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend import alert_manager as alert_manager_mod
from backend.alert_manager import AlertManager
from backend.app import create_app
from backend.notifier import _resolve_store_target
from backend.security import (
    authorize_oauth_user,
    load_security_config,
    resolve_store_media_path,
    sanitize_upload_filename,
)


STRONG_SECRET = "s" * 40

BASE_OAUTH_ENV = {
    "ENV": "development",
    "DEMO_MODE": "false",
    "SECRET_KEY": STRONG_SECRET,
    "GOOGLE_CLIENT_ID": "test-client-id",
    "GOOGLE_CLIENT_SECRET": "test-client-secret",
    "OAUTH_ALLOWED_DOMAINS": "acme.com",
    "STORE_MEMBERSHIPS": json.dumps(
        {
            "viewer-a@acme.com": {"store_id": "store-a", "role": "viewer"},
            "operator-a@acme.com": {"store_id": "store-a", "role": "operator"},
            "admin-a@acme.com": {"store_id": "store-a", "role": "admin"},
            "admin-b@acme.com": {"store_id": "store-b", "role": "admin"},
            "viewer-b@acme.com": {"store_id": "store-b", "role": "viewer"},
        }
    ),
}


class FakeSupabaseQuery:
    """In-memory mock of Supabase table query builder for alerts."""

    def __init__(self, rows: list[dict]):
        self._rows = rows
        self._op = None
        self._payload = None
        self._filters: list[tuple[str, object]] = []
        self._limit = None

    def insert(self, payload: dict):
        self._op = "insert"
        self._payload = dict(payload)
        return self

    def update(self, payload: dict):
        self._op = "update"
        self._payload = dict(payload)
        return self

    def select(self, _cols: str):
        self._op = "select"
        return self

    def eq(self, col: str, val: object):
        self._filters.append((col, val))
        return self

    def order(self, _col: str, desc: bool = False):
        return self

    def limit(self, n: int):
        self._limit = n
        return self

    def _matches(self, row: dict) -> bool:
        return all(row.get(col) == val for col, val in self._filters)

    def execute(self):
        res = MagicMock()
        if self._op == "insert":
            self._rows.append(self._payload)
            res.data = [self._payload]
        elif self._op == "update":
            updated = []
            for row in self._rows:
                if self._matches(row):
                    row.update(self._payload)
                    updated.append(dict(row))
            res.data = updated
        elif self._op == "select":
            matched = [dict(r) for r in self._rows if self._matches(r)]
            if self._limit is not None:
                matched = matched[: self._limit]
            res.data = matched
        else:
            res.data = []
        return res


class FakeSupabaseBucket:
    def __init__(self, uploads: dict[str, bytes]):
        self._uploads = uploads

    def upload(self, path: str, content: bytes, file_options: dict | None = None):
        self._uploads[path] = content
        return {"Key": path}

    def get_public_url(self, path: str) -> str:
        return f"https://supabase.test/storage/v1/object/public/alert-videos/{path}"


class FakeSupabaseClient:
    def __init__(self):
        self.rows: list[dict] = []
        self.uploads: dict[str, bytes] = {}
        self.storage = MagicMock()
        self.storage.from_.side_effect = lambda _bucket: FakeSupabaseBucket(self.uploads)

    def table(self, name: str):
        assert name == "alerts"
        return FakeSupabaseQuery(self.rows)


def _login_client(app, email: str, *, email_verified: bool = True):
    """Create a TestClient and complete a mocked Google OAuth callback for `email`."""
    client = TestClient(app)
    token = {
        "userinfo": {
            "email": email,
            "name": email.split("@")[0],
            "picture": "",
            "email_verified": email_verified,
        }
    }
    with patch.object(
        app.state.oauth.google,
        "authorize_access_token",
        new=AsyncMock(return_value=token),
    ):
        resp = client.get("/auth", follow_redirects=False)
    return client, resp


class SecurityConfigTests(unittest.TestCase):
    def test_missing_secret_key_fails_in_non_demo_mode(self):
        with self.assertRaises(RuntimeError) as ctx:
            load_security_config({"ENV": "development", "DEMO_MODE": "false"})
        self.assertIn("SECRET_KEY", str(ctx.exception))

    def test_fallback_secret_key_rejected_everywhere(self):
        with self.assertRaises(RuntimeError):
            load_security_config(
                {"ENV": "development", "DEMO_MODE": "false", "SECRET_KEY": "fallback_secret_12345"}
            )
        with self.assertRaises(RuntimeError):
            load_security_config(
                {"ENV": "development", "DEMO_MODE": "true", "SECRET_KEY": "fallback_secret_12345"}
            )

    def test_short_secret_key_rejected_in_non_demo_mode(self):
        with self.assertRaises(RuntimeError):
            load_security_config(
                {"ENV": "development", "DEMO_MODE": "false", "SECRET_KEY": "too-short-secret"}
            )

    def test_demo_mode_refuses_production_env(self):
        with self.assertRaises(RuntimeError) as ctx:
            load_security_config({"ENV": "production", "DEMO_MODE": "true"})
        self.assertIn("production", str(ctx.exception).lower())

    def test_demo_mode_refuses_configured_oauth_secrets(self):
        with self.assertRaises(RuntimeError):
            load_security_config(
                {"ENV": "development", "DEMO_MODE": "true", "GOOGLE_CLIENT_ID": "prod-id"}
            )
        with self.assertRaises(RuntimeError):
            load_security_config(
                {"ENV": "development", "DEMO_MODE": "true", "GOOGLE_CLIENT_SECRET": "prod-secret"}
            )

    def test_production_defaults_session_https_only_true(self):
        cfg = load_security_config(
            {"ENV": "production", "DEMO_MODE": "false", "SECRET_KEY": STRONG_SECRET}
        )
        self.assertTrue(cfg.session_https_only)

    def test_demo_mode_generates_ephemeral_secret_and_https_only_false(self):
        cfg = load_security_config({"DEMO_MODE": "true"})
        self.assertTrue(cfg.demo_mode)
        self.assertFalse(cfg.session_https_only)
        self.assertGreaterEqual(len(cfg.secret_key), 32)

    def test_authorize_oauth_user_checks_allowlist_and_membership(self):
        cfg = load_security_config(BASE_OAUTH_ENV)
        self.assertIsNone(authorize_oauth_user({"email": "stranger@gmail.com"}, cfg))
        self.assertIsNone(authorize_oauth_user({"email": "unlisted@acme.com"}, cfg))
        self.assertIsNone(
            authorize_oauth_user({"email": "admin-a@acme.com", "email_verified": False}, cfg)
        )
        user = authorize_oauth_user({"email": "ADMIN-A@acme.com", "email_verified": True}, cfg)
        self.assertIsNotNone(user)
        self.assertEqual(user["store_id"], "store-a")
        self.assertEqual(user["role"], "admin")

    def test_notifier_store_level_env_override(self):
        with patch.dict(os.environ, {"ALERT_TARGET_EMAIL_STORE_A": "store-a@acme.com"}):
            self.assertEqual(
                _resolve_store_target("ALERT_TARGET_EMAIL", "default@acme.com", "store-a"),
                "store-a@acme.com",
            )
            self.assertEqual(
                _resolve_store_target("ALERT_TARGET_EMAIL", "default@acme.com", "store-b"),
                "default@acme.com",
            )


class PathValidationTests(unittest.TestCase):
    def test_resolve_store_media_path_rejects_traversal_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store_a = root / "store-a"
            store_b = root / "store-b"
            store_a.mkdir()
            store_b.mkdir()
            secret_file = store_b / "secret.mp4"
            secret_file.write_bytes(b"secret")
            valid_file = store_a / "clip.mp4"
            valid_file.write_bytes(b"ok")
            symlink_file = store_a / "link.mp4"
            symlink_file.symlink_to(secret_file)

            self.assertEqual(resolve_store_media_path(store_a, "clip.mp4"), valid_file.resolve())
            for bad in [
                "../../app.py",
                "../store-b/secret.mp4",
                "/etc/passwd",
                "sub/clip.mp4",
                "link.mp4",
                "..",
                ".",
                "",
                "clip.mp4\x00.txt",
            ]:
                with self.assertRaises(ValueError, msg=f"Expected rejection for {bad!r}"):
                    resolve_store_media_path(store_a, bad)

    def test_sanitize_upload_filename(self):
        self.assertEqual(sanitize_upload_filename("../../evil.mp4"), "evil.mp4")
        self.assertEqual(sanitize_upload_filename("..\\..\\evil.mp4"), "evil.mp4")
        self.assertEqual(sanitize_upload_filename("..."), "upload.mp4")


class OAuthAndRBACEndpointTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        root = Path(self.tmpdir.name)
        self.app = create_app(
            BASE_OAUTH_ENV,
            uploads_dir=root / "uploads",
            recordings_dir=root / "recordings",
            alerts_dir=root / "alerts",
        )

    def tearDown(self):
        self.app.state.store_registry.stop_all()
        self.tmpdir.cleanup()

    def test_unlisted_google_account_returns_403_and_sets_no_session_cookie(self):
        client, resp = _login_client(self.app, "personal@gmail.com")
        self.assertEqual(resp.status_code, 403)
        self.assertNotIn("session", client.cookies)
        self.assertIsNone(resp.headers.get("set-cookie"))

        # Subsequent REST and WebSocket calls remain blocked
        self.assertEqual(client.get("/api/alerts").status_code, 401)
        with self.assertRaises(WebSocketDisconnect) as ctx:
            with client.websocket_connect("/ws"):
                pass
        self.assertEqual(ctx.exception.code, 1008)

    def test_viewer_permissions_across_routes_and_websockets(self):
        client, resp = _login_client(self.app, "viewer-a@acme.com")
        self.assertEqual(resp.status_code, 307)
        self.assertEqual(resp.headers["location"], "/")

        # Read routes allowed (HTTP 200)
        self.assertEqual(client.get("/api/alerts").status_code, 200)
        self.assertEqual(client.get("/api/alerts/history").status_code, 200)
        self.assertEqual(client.get("/api/stats").status_code, 200)
        self.assertEqual(client.get("/api/detector/config").status_code, 200)
        self.assertEqual(client.get("/api/recordings").status_code, 200)

        with client.stream("GET", "/video_feed") as stream_resp:
            self.assertEqual(stream_resp.status_code, 200)
            chunk = next(stream_resp.iter_bytes())
            self.assertIn(b"--frame", chunk)

        with client.websocket_connect("/ws") as ws:
            msg = ws.receive_json()
            self.assertEqual(msg["type"], "connected")
            self.assertEqual(msg["store_id"], "store-a")

        # Write routes forbidden (HTTP 403)
        self.assertEqual(client.post("/api/alerts/clear").status_code, 403)
        self.assertEqual(client.post("/api/alerts/abc/archive").status_code, 403)
        self.assertEqual(client.post("/api/zones", json={"zone": [[0, 0], [1, 1]]}).status_code, 403)
        self.assertEqual(client.delete("/api/zones").status_code, 403)
        self.assertEqual(
            client.post("/api/upload", files={"file": ("clip.mp4", b"fake", "video/mp4")}).status_code,
            403,
        )
        self.assertEqual(client.post("/api/source/demo").status_code, 403)
        self.assertEqual(client.post("/api/source/webcam").status_code, 403)

        # Streaming webcam frames mutates detector state -> forbidden for viewer
        with self.assertRaises(WebSocketDisconnect) as ctx:
            with client.websocket_connect("/ws/stream"):
                pass
        self.assertEqual(ctx.exception.code, 1008)

    def test_operator_permissions_vs_admin_only_clear(self):
        client, resp = _login_client(self.app, "operator-a@acme.com")
        self.assertEqual(resp.status_code, 307)

        # Operator can edit zones, archive single alert, and switch source to demo
        self.assertEqual(
            client.post("/api/zones", json={"zone": [[10, 10], [50, 50]]}).status_code,
            200,
        )
        self.assertEqual(client.delete("/api/zones").status_code, 200)
        self.assertEqual(client.post("/api/alerts/nonexistent/archive").status_code, 200)
        self.assertEqual(client.post("/api/source/demo").status_code, 200)

        # Operator CANNOT archive_all (/api/alerts/clear is admin-only)
        self.assertEqual(client.post("/api/alerts/clear").status_code, 403)

    def test_multi_store_isolation_supabase_websockets_and_media(self):
        fake_sb = FakeSupabaseClient()
        with patch.object(alert_manager_mod, "supabase", fake_sb):
            client_a, _ = _login_client(self.app, "admin-a@acme.com")
            client_b, _ = _login_client(self.app, "admin-b@acme.com")

            rt_a = self.app.state.store_registry.get_or_create("store-a")
            rt_b = self.app.state.store_registry.get_or_create("store-b")

            # Seed alerts in both stores
            a1 = rt_a.alert_manager.try_add_alert(1, 0.91, "CAM-A1", "Store A theft")
            b1 = rt_b.alert_manager.try_add_alert(2, 0.88, "CAM-B1", "Store B theft")
            self.assertIsNotNone(a1)
            self.assertIsNotNone(b1)

            # Verify Supabase rows carry store_id
            self.assertEqual(len(fake_sb.rows), 2)
            self.assertEqual({r["store_id"] for r in fake_sb.rows}, {"store-a", "store-b"})

            # Verify Storage upload namespaces under <store_id>/<filename>
            clip_a = rt_a.alerts_dir / f"alert_{a1.id}.mp4"
            clip_a.write_bytes(b"store-a-video")
            rt_a.alert_manager.notify_video_ready(a1.id, clip_a.name)
            self.assertIn(f"store-a/{clip_a.name}", fake_sb.uploads)

            # Store A sees only Store A alerts; Store B sees only Store B alerts
            alerts_a = client_a.get("/api/alerts").json()["alerts"]
            alerts_b = client_b.get("/api/alerts").json()["alerts"]
            self.assertEqual([a["id"] for a in alerts_a], [a1.id])
            self.assertEqual([a["id"] for a in alerts_b], [b1.id])

            # Store A cannot read Store B's recordings or alert clips; traversal returns 400/404
            rec_b = rt_b.recordings_dir / "store_b_rec.mp4"
            rec_b.write_bytes(b"mp4-bytes-b")
            rec_a = rt_a.recordings_dir / "store_a_rec.mp4"
            rec_a.write_bytes(b"mp4-bytes-a")

            self.assertEqual(client_a.get("/recordings/store_a_rec.mp4").status_code, 200)
            self.assertEqual(client_a.get("/recordings/store_b_rec.mp4").status_code, 404)
            self.assertIn(client_a.get("/recordings/../../app.py").status_code, (400, 404))
            self.assertIn(client_a.get("/recordings/..%2F..%2Fapp.py").status_code, (400, 404))
            self.assertIn(client_a.get("/alerts/..%2F..%2Fapp.py").status_code, (400, 404))
            self.assertEqual(client_b.get(f"/alerts/{clip_a.name}").status_code, 404)

            # Connect WebSockets for Store A and Store B; clear Store A alerts
            with client_a.websocket_connect("/ws") as ws_a, client_b.websocket_connect("/ws") as ws_b:
                self.assertEqual(ws_a.receive_json()["type"], "connected")
                self.assertEqual(ws_b.receive_json()["type"], "connected")

                clear_resp = client_a.post("/api/alerts/clear")
                self.assertEqual(clear_resp.status_code, 200)

                # Store A WS immediately receives alerts_cleared
                msg_a = ws_a.receive_json()
                self.assertEqual(msg_a["type"], "alerts_cleared")

                # Store A rows archived in Supabase, Store B rows untouched!
                statuses = {r["store_id"]: r["status"] for r in fake_sb.rows}
                self.assertEqual(statuses["store-a"], "archived")
                self.assertEqual(statuses["store-b"], "active")

                # Store B WS does NOT receive alerts_cleared (next message is periodic stats)
                msg_b = ws_b.receive_json()
                self.assertNotEqual(msg_b["type"], "alerts_cleared")
                self.assertEqual(msg_b["store_id"], "store-b")


class DemoModeTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        root = Path(self.tmpdir.name)
        self.app = create_app(
            {"DEMO_MODE": "true"},
            uploads_dir=root / "uploads",
            recordings_dir=root / "recordings",
            alerts_dir=root / "alerts",
        )

    def tearDown(self):
        self.app.state.store_registry.stop_all()
        self.tmpdir.cleanup()

    def test_demo_mode_loads_dashboard_and_streams_without_oauth(self):
        client = TestClient(self.app)

        # Dashboard loads immediately without OAuth redirect
        index_resp = client.get("/", follow_redirects=False)
        self.assertEqual(index_resp.status_code, 200)
        self.assertIn("demo-store", index_resp.text)

        # Demo user has operator privileges scoped to demo-store
        self.assertEqual(client.post("/api/source/demo").status_code, 200)
        stats = client.get("/api/stats").json()
        self.assertEqual(stats["store_id"], "demo-store")
        self.assertEqual(stats["source"], "DEMO")

        # MJPEG stream works
        with client.stream("GET", "/video_feed") as stream_resp:
            self.assertEqual(stream_resp.status_code, 200)
            chunk = next(stream_resp.iter_bytes())
            self.assertIn(b"--frame", chunk)

        # WebSocket works scoped to demo-store
        with client.websocket_connect("/ws") as ws:
            msg = ws.receive_json()
            self.assertEqual(msg["type"], "connected")
            self.assertEqual(msg["store_id"], "demo-store")

        # Admin-only clear is still forbidden for demo operator
        self.assertEqual(client.post("/api/alerts/clear").status_code, 403)


if __name__ == "__main__":
    unittest.main()
