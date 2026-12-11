import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

BACKEND_DIR = str(Path(__file__).resolve().parent.parent / "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

# Allow importing backend/app.py in lightweight environments where torch/ultralytics
# are not installed, while using the real detector module whenever available (e.g. CI).
try:
    import torch  # noqa: F401
except ImportError:
    if "detector" not in sys.modules:
        stub_detector = types.ModuleType("detector")

        class _StubDetector:
            pass

        stub_detector.Detector = _StubDetector
        sys.modules["detector"] = stub_detector

import app as app_module  # noqa: E402


class OAuthAllowlistUnitTests(unittest.TestCase):
    def test_fail_closed_when_allowlists_unset_or_empty(self):
        user = {
            "sub": "user-1",
            "email": "operator@store.example",
            "email_verified": True,
            "hd": "store.example",
            "name": "Operator",
        }
        for env in (
            {},
            {"ALLOWED_EMAILS": "", "ALLOWED_DOMAINS": ""},
            {"ALLOWED_EMAILS": " , , ", "ALLOWED_DOMAINS": "   "},
        ):
            with patch.dict(os.environ, env, clear=True):
                self.assertFalse(app_module.is_authorized_user(user))

    def test_email_allowlist_normalization_and_verification(self):
        with patch.dict(
            os.environ,
            {"ALLOWED_EMAILS": "  Operator@Store.Example , , admin@store.example "},
            clear=True,
        ):
            self.assertTrue(
                app_module.is_authorized_user(
                    {
                        "sub": "u1",
                        "email": " OPERATOR@store.example ",
                        "email_verified": True,
                    }
                )
            )
            self.assertFalse(
                app_module.is_authorized_user(
                    {
                        "sub": "u1",
                        "email": "operator@store.example",
                        "email_verified": False,
                    }
                )
            )
            self.assertFalse(
                app_module.is_authorized_user(
                    {
                        "sub": "u1",
                        "email": "operator@store.example",
                        "email_verified": "true",
                    }
                )
            )
            self.assertFalse(
                app_module.is_authorized_user(
                    {
                        "sub": "u1",
                        "email": "operator@store.example",
                        "email_verified": 1,
                    }
                )
            )
            self.assertFalse(
                app_module.is_authorized_user(
                    {
                        "sub": "u1",
                        "email": "outsider@example.invalid",
                        "email_verified": True,
                    }
                )
            )
            self.assertFalse(app_module.is_authorized_user(None))
            self.assertFalse(app_module.is_authorized_user({"email": "", "email_verified": True}))

    def test_domain_allowlist_requires_hd_claim_and_verified_email(self):
        with patch.dict(
            os.environ,
            {"ALLOWED_DOMAINS": " Store.Example , partner.example "},
            clear=True,
        ):
            # Matching hd + verified email succeeds
            self.assertTrue(
                app_module.is_authorized_user(
                    {
                        "sub": "u2",
                        "email": "staff@store.example",
                        "email_verified": True,
                        "hd": "STORE.EXAMPLE",
                    }
                )
            )
            # Email domain alone without hd must be rejected
            self.assertFalse(
                app_module.is_authorized_user(
                    {
                        "sub": "u3",
                        "email": "staff@store.example",
                        "email_verified": True,
                    }
                )
            )
            # Mismatched hd must be rejected
            self.assertFalse(
                app_module.is_authorized_user(
                    {
                        "sub": "u4",
                        "email": "staff@store.example",
                        "email_verified": True,
                        "hd": "other.example",
                    }
                )
            )
            # Unverified email with matching hd must be rejected
            self.assertFalse(
                app_module.is_authorized_user(
                    {
                        "sub": "u5",
                        "email": "staff@store.example",
                        "email_verified": False,
                        "hd": "store.example",
                    }
                )
            )


class OAuthAllowlistEndpointTests(unittest.TestCase):
    def setUp(self):
        self._orig_authorize = app_module.oauth.google.authorize_access_token

    def tearDown(self):
        app_module.oauth.google.authorize_access_token = self._orig_authorize

    def _mock_oauth_userinfo(self, userinfo: dict):
        async def fake_authorize_access_token(request):
            return {
                "access_token": "inert-test-token",
                "id_token": "inert-id-token",
                "userinfo": userinfo,
            }

        app_module.oauth.google.authorize_access_token = fake_authorize_access_token

    def test_auth_fails_closed_when_no_allowlist_configured(self):
        self._mock_oauth_userinfo(
            {
                "sub": "u-any",
                "email": "operator@store.example",
                "email_verified": True,
                "hd": "store.example",
                "name": "Operator",
            }
        )
        with patch.dict(os.environ, {}, clear=True):
            client = TestClient(app_module.app)
            resp = client.get("/auth", follow_redirects=False)
            self.assertEqual(resp.status_code, 403)
            self.assertEqual(client.get("/api/stats").status_code, 401)
            self.assertEqual(client.get("/api/recordings").status_code, 401)
            self.assertEqual(client.get("/video_feed", follow_redirects=False).status_code, 401)

    def test_outsider_and_unverified_rejected_across_http_and_ws(self):
        # Proof harness scenario from acceptance criteria
        for userinfo in (
            {
                "sub": "inert-external-user-001",
                "email": "outsider@example.invalid",
                "email_verified": False,
                "name": "Inert External User",
            },
            {
                "sub": "unverified-operator",
                "email": "operator@store.example",
                "email_verified": False,
                "name": "Unverified Operator",
            },
        ):
            self._mock_oauth_userinfo(userinfo)
            with patch.dict(os.environ, {"ALLOWED_EMAILS": "operator@store.example"}, clear=True):
                client = TestClient(app_module.app)
                resp = client.get("/auth", follow_redirects=False)
                self.assertEqual(resp.status_code, 403)
                self.assertEqual(client.get("/api/stats").status_code, 401)
                self.assertEqual(client.get("/api/recordings").status_code, 401)
                self.assertEqual(client.get("/video_feed", follow_redirects=False).status_code, 401)
                self.assertEqual(client.get("/", follow_redirects=False).status_code, 307)

                with self.assertRaises(WebSocketDisconnect) as ws_ctx:
                    with client.websocket_connect("/ws"):
                        pass
                self.assertEqual(ws_ctx.exception.code, 1008)

                with self.assertRaises(WebSocketDisconnect) as ws_stream_ctx:
                    with client.websocket_connect("/ws/stream"):
                        pass
                self.assertEqual(ws_stream_ctx.exception.code, 1008)

    def test_authorized_email_succeeds_and_stores_minimal_session_fields(self):
        self._mock_oauth_userinfo(
            {
                "sub": "op-123",
                "email": "Operator@Store.Example",
                "email_verified": True,
                "hd": "store.example",
                "name": "Store Operator",
                "picture": "https://example.invalid/pic.png",
                "access_token": "should-not-be-stored",
            }
        )
        with patch.dict(os.environ, {"ALLOWED_EMAILS": "operator@store.example"}, clear=True):
            client = TestClient(app_module.app)
            resp = client.get("/auth", follow_redirects=False)
            self.assertEqual(resp.status_code, 307)
            self.assertEqual(resp.headers["location"], "/")

            # Dashboard and API endpoints succeed
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/api/stats").status_code, 200)
            self.assertEqual(client.get("/api/recordings").status_code, 200)

            # WebSocket /ws succeeds and sends connected message
            with client.websocket_connect("/ws") as ws:
                msg = ws.receive_json()
                self.assertEqual(msg["type"], "connected")

            # Verify minimal session fields helper strips extra fields
            minimal = app_module._build_session_user(
                {
                    "sub": "op-123",
                    "email": "Operator@Store.Example",
                    "email_verified": True,
                    "hd": "Store.Example",
                    "name": "Store Operator",
                    "picture": "https://example.invalid/pic.png",
                    "access_token": "secret",
                }
            )
            self.assertEqual(
                minimal,
                {
                    "sub": "op-123",
                    "email": "operator@store.example",
                    "email_verified": True,
                    "hd": "store.example",
                    "name": "Store Operator",
                },
            )

    def test_revoked_session_immediately_rejected_on_http_and_ws(self):
        self._mock_oauth_userinfo(
            {
                "sub": "op-123",
                "email": "operator@store.example",
                "email_verified": True,
                "name": "Store Operator",
            }
        )
        client = TestClient(app_module.app)

        # Log in while authorized
        with patch.dict(os.environ, {"ALLOWED_EMAILS": "operator@store.example"}, clear=True):
            resp = client.get("/auth", follow_redirects=False)
            self.assertEqual(resp.status_code, 307)
            self.assertEqual(client.get("/api/stats").status_code, 200)

        # Now revoke operator@store.example from ALLOWED_EMAILS
        with patch.dict(os.environ, {"ALLOWED_EMAILS": "other@store.example"}, clear=True):
            # WebSocket endpoints must close with 1008 even with existing session cookie
            with self.assertRaises(WebSocketDisconnect) as ws_ctx:
                with client.websocket_connect("/ws"):
                    pass
            self.assertEqual(ws_ctx.exception.code, 1008)

            with self.assertRaises(WebSocketDisconnect) as ws_stream_ctx:
                with client.websocket_connect("/ws/stream"):
                    pass
            self.assertEqual(ws_stream_ctx.exception.code, 1008)

            # HTTP API and stream endpoints must reject with 401
            self.assertEqual(client.get("/api/stats").status_code, 401)
            self.assertEqual(client.get("/api/recordings").status_code, 401)
            self.assertEqual(client.get("/video_feed", follow_redirects=False).status_code, 401)
            self.assertEqual(client.get("/", follow_redirects=False).status_code, 307)

    def test_allowed_domains_requires_hd_end_to_end(self):
        with patch.dict(os.environ, {"ALLOWED_DOMAINS": "store.example"}, clear=True):
            # Missing hd claim -> rejected with 403
            self._mock_oauth_userinfo(
                {
                    "sub": "no-hd",
                    "email": "operator@store.example",
                    "email_verified": True,
                    "name": "No HD",
                }
            )
            client = TestClient(app_module.app)
            self.assertEqual(client.get("/auth", follow_redirects=False).status_code, 403)
            self.assertEqual(client.get("/api/stats").status_code, 401)

            # Valid hd claim -> accepted
            self._mock_oauth_userinfo(
                {
                    "sub": "with-hd",
                    "email": "operator@store.example",
                    "email_verified": True,
                    "hd": "store.example",
                    "name": "With HD",
                }
            )
            self.assertEqual(client.get("/auth", follow_redirects=False).status_code, 307)
            self.assertEqual(client.get("/api/stats").status_code, 200)


if __name__ == "__main__":
    unittest.main()
