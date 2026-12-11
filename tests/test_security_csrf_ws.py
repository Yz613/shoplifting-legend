import base64
import json
import os
import re
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from itsdangerous import TimestampSigner
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _ensure_optional_ml_stubs():
    """Allow importing backend/app.py in minimal environments without heavy CV/ML packages."""
    if "numpy" not in sys.modules:
        try:
            __import__("numpy")
        except ImportError:
            np_stub = types.ModuleType("numpy")
            np_stub.ndarray = object
            np_stub.uint8 = int
            np_stub.zeros = lambda *a, **kw: []
            np_stub.frombuffer = lambda *a, **kw: b""
            sys.modules["numpy"] = np_stub

    if "cv2" not in sys.modules:
        try:
            __import__("cv2")
        except ImportError:
            cv2_stub = types.ModuleType("cv2")
            cv2_stub.IMWRITE_JPEG_QUALITY = 1
            cv2_stub.IMREAD_COLOR = 1
            cv2_stub.FONT_HERSHEY_SIMPLEX = 0
            cv2_stub.CAP_PROP_FPS = 5
            cv2_stub.CAP_PROP_FRAME_COUNT = 7
            cv2_stub.imdecode = lambda *a, **kw: None
            cv2_stub.imencode = lambda *a, **kw: (True, b"")
            sys.modules["cv2"] = cv2_stub

    if "torch" not in sys.modules:
        try:
            __import__("torch")
        except ImportError:
            sys.modules["torch"] = types.ModuleType("torch")


_ensure_optional_ml_stubs()

import app as backend_app  # noqa: E402


def _make_session_cookie(session_data: dict) -> str:
    secret = os.environ.get("SECRET_KEY", "fallback_secret_12345")
    signer = TimestampSigner(secret)
    raw = base64.b64encode(json.dumps(session_data).encode("utf-8"))
    return signer.sign(raw).decode("utf-8")


class SecurityCsrfAndWsOriginTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(backend_app.app)
        self.csrf_token = "test-csrf-token-1234567890abcdef"
        self.session_cookie = _make_session_cookie(
            {
                "user": {"email": "operator@example.com", "name": "Operator"},
                "csrf_token": self.csrf_token,
            }
        )

    def _auth_cookies(self) -> dict:
        return {"session": self.session_cookie}

    def test_normalize_origin(self):
        self.assertEqual(
            backend_app._normalize_origin("HTTP://127.0.0.1:80/"),
            "http://127.0.0.1",
        )
        self.assertEqual(
            backend_app._normalize_origin("https://ShopliftGuard-Backend.onrender.com:443"),
            "https://shopliftguard-backend.onrender.com",
        )
        self.assertEqual(
            backend_app._normalize_origin("http://127.0.0.1:8000"),
            "http://127.0.0.1:8000",
        )
        self.assertIsNone(backend_app._normalize_origin(None))
        self.assertIsNone(backend_app._normalize_origin(""))
        self.assertIsNone(backend_app._normalize_origin("null"))
        self.assertIsNone(backend_app._normalize_origin("https://example.com/path"))
        self.assertIsNone(backend_app._normalize_origin("ftp://example.com"))

    def test_index_injects_csrf_meta_tag_and_generates_token_if_missing(self):
        cookie_without_csrf = _make_session_cookie(
            {"user": {"email": "operator@example.com"}}
        )
        res = self.client.get("/", cookies={"session": cookie_without_csrf})
        self.assertEqual(res.status_code, 200)
        match = re.search(r'<meta name="csrf-token" content="([^"]+)"', res.text)
        self.assertIsNotNone(match, "Expected <meta name='csrf-token'> in index HTML")
        self.assertGreaterEqual(len(match.group(1)), 32)

    def test_get_logout_returns_405_and_preserves_session(self):
        res = self.client.get(
            "/logout", cookies=self._auth_cookies(), follow_redirects=False
        )
        self.assertEqual(res.status_code, 405)

        stats = self.client.get("/api/stats", cookies=self._auth_cookies())
        self.assertEqual(stats.status_code, 200)

    def test_post_logout_requires_valid_csrf_token(self):
        # Missing CSRF token -> 403
        res_missing = self.client.post(
            "/logout", cookies=self._auth_cookies(), follow_redirects=False
        )
        self.assertEqual(res_missing.status_code, 403)

        # Invalid CSRF token -> 403
        res_invalid = self.client.post(
            "/logout",
            cookies=self._auth_cookies(),
            headers={"X-CSRF-Token": "wrong-token"},
            follow_redirects=False,
        )
        self.assertEqual(res_invalid.status_code, 403)

        # Valid CSRF token -> 303 and clears session
        client = TestClient(backend_app.app, base_url="http://127.0.0.1:8000")
        client.cookies.set("session", self.session_cookie, domain="127.0.0.1")
        res_valid = client.post(
            "/logout",
            headers={"X-CSRF-Token": self.csrf_token},
            follow_redirects=False,
        )
        self.assertEqual(res_valid.status_code, 303)
        self.assertIn("session=null;", res_valid.headers.get("set-cookie", ""))
        after_logout = client.get("/api/stats")
        self.assertEqual(after_logout.status_code, 401)

    def test_all_seven_mutating_api_routes_enforce_csrf(self):
        mutating_requests = [
            ("POST", "/api/alerts/clear", {}),
            ("POST", "/api/alerts/alert-123/archive", {}),
            ("POST", "/api/source/webcam", {}),
            ("POST", "/api/source/demo", {}),
            (
                "POST",
                "/api/upload",
                {"files": {"file": ("clip.mp4", b"fake-mp4-bytes", "video/mp4")}},
            ),
            (
                "POST",
                "/api/zones",
                {"json": {"zone": [[0.1, 0.1], [0.2, 0.1], [0.2, 0.2]]}},
            ),
            ("DELETE", "/api/zones", {}),
        ]

        with patch.object(backend_app, "start_detector"):
            for method, path, kwargs in mutating_requests:
                with self.subTest(method=method, path=path, case="missing_csrf"):
                    res = self.client.request(
                        method,
                        path,
                        cookies=self._auth_cookies(),
                        headers={"Origin": "https://untrusted.example.invalid"},
                        **kwargs,
                    )
                    self.assertEqual(res.status_code, 403)

                with self.subTest(method=method, path=path, case="invalid_csrf"):
                    res = self.client.request(
                        method,
                        path,
                        cookies=self._auth_cookies(),
                        headers={"X-CSRF-Token": "invalid-token"},
                        **kwargs,
                    )
                    self.assertEqual(res.status_code, 403)

                with self.subTest(method=method, path=path, case="valid_csrf"):
                    res = self.client.request(
                        method,
                        path,
                        cookies=self._auth_cookies(),
                        headers={"X-CSRF-Token": self.csrf_token},
                        **kwargs,
                    )
                    self.assertEqual(res.status_code, 200)

        # Clean up test uploaded file
        uploaded = backend_app.UPLOADS_DIR / "clip.mp4"
        if uploaded.exists():
            uploaded.unlink()

    def test_read_only_get_endpoints_do_not_require_csrf(self):
        for path in ("/api/alerts", "/api/stats", "/api/recordings"):
            with self.subTest(path=path):
                res = self.client.get(path, cookies=self._auth_cookies())
                self.assertEqual(res.status_code, 200)

    def test_ws_rejects_missing_and_cross_origin(self):
        for endpoint in ("/ws", "/ws/stream"):
            with self.subTest(endpoint=endpoint, case="missing_origin"):
                with self.assertRaises(WebSocketDisconnect) as ctx:
                    with self.client.websocket_connect(
                        endpoint,
                        headers={"Cookie": f"session={self.session_cookie}"},
                    ):
                        pass
                self.assertEqual(ctx.exception.code, 1008)

            with self.subTest(endpoint=endpoint, case="cross_origin"):
                with self.assertRaises(WebSocketDisconnect) as ctx:
                    with self.client.websocket_connect(
                        endpoint,
                        headers={
                            "Cookie": f"session={self.session_cookie}",
                            "Origin": "https://untrusted.example.invalid",
                        },
                    ):
                        pass
                self.assertEqual(ctx.exception.code, 1008)

    def test_ws_accepts_same_origin_and_allowed_origins_env(self):
        # Same-origin (TestClient uses http://testserver)
        with self.client.websocket_connect(
            "/ws",
            headers={
                "Cookie": f"session={self.session_cookie}",
                "Origin": "http://testserver",
            },
        ) as ws:
            msg = ws.receive_json()
            self.assertEqual(msg["type"], "connected")

        # Explicitly configured ALLOWED_ORIGINS env var
        with patch.dict(os.environ, {"ALLOWED_ORIGINS": "https://trusted.example.com"}):
            with self.client.websocket_connect(
                "/ws",
                headers={
                    "Cookie": f"session={self.session_cookie}",
                    "Origin": "https://trusted.example.com",
                },
            ) as ws:
                msg = ws.receive_json()
                self.assertEqual(msg["type"], "connected")

        # Reverse proxy X-Forwarded-Proto: https
        with self.client.websocket_connect(
            "/ws",
            headers={
                "Cookie": f"session={self.session_cookie}",
                "Host": "shopliftguard-backend.onrender.com",
                "X-Forwarded-Proto": "https",
                "Origin": "https://shopliftguard-backend.onrender.com",
            },
        ) as ws:
            msg = ws.receive_json()
            self.assertEqual(msg["type"], "connected")


if __name__ == "__main__":
    unittest.main()
