import base64
import importlib
import importlib.util
import json
import os
import sys
import types
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from itsdangerous import TimestampSigner
from starlette.websockets import WebSocketDisconnect

from backend.auth import (
    DEFAULT_ROLE,
    INSECURE_DEFAULT_SECRET_KEY,
    AuthConfig,
    load_auth_config,
)

TEST_SECRET = "test-secret-key-at-least-32-bytes-long"


def _make_session_cookie(secret_key: str, data: dict) -> str:
    payload = base64.b64encode(json.dumps(data).encode("utf-8"))
    return TimestampSigner(secret_key).sign(payload).decode("utf-8")


def _set_session_cookie(client: TestClient, secret_key: str, data: dict) -> None:
    client.cookies.clear()
    client.cookies.set(
        "session",
        _make_session_cookie(secret_key, data),
        domain="testserver.local",
    )


def _decode_session_cookie(secret_key: str, cookie_value: str) -> dict:
    unsigned = TimestampSigner(secret_key).unsign(cookie_value)
    return json.loads(base64.b64decode(unsigned).decode("utf-8"))


def _ensure_optional_heavy_stubs() -> None:
    """Stub heavy CV/ML dependencies only if they are not installed in this environment."""
    for mod_name in ("cv2", "numpy", "torch"):
        if mod_name not in sys.modules and importlib.util.find_spec(mod_name) is None:
            stub = types.ModuleType(mod_name)
            if mod_name == "numpy":
                stub.ndarray = object  # type: ignore[attr-defined]
            sys.modules[mod_name] = stub


def _load_backend_app(env_overrides: dict[str, str]):
    """Import backend.app freshly under a controlled environment."""
    _ensure_optional_heavy_stubs()
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"SECRET_KEY", "ALLOWED_EMAILS", "ALLOWED_DOMAINS", "SESSION_HTTPS_ONLY"}
    }
    clean_env.update(env_overrides)

    with patch.dict(os.environ, clean_env, clear=True):
        with patch("dotenv.load_dotenv", return_value=False):
            sys.modules.pop("backend.app", None)
            return importlib.import_module("backend.app")


class AuthConfigTests(unittest.TestCase):
    def test_missing_or_fallback_secret_key_raises_runtime_error(self):
        for bad_env in [
            {},
            {"SECRET_KEY": ""},
            {"SECRET_KEY": "   "},
            {"SECRET_KEY": INSECURE_DEFAULT_SECRET_KEY},
        ]:
            with self.subTest(bad_env=bad_env):
                with self.assertRaises(RuntimeError):
                    load_auth_config(bad_env)

    def test_session_https_only_defaults_true_and_can_be_disabled(self):
        default_cfg = load_auth_config({"SECRET_KEY": TEST_SECRET})
        self.assertTrue(default_cfg.session_https_only)

        dev_cfg = load_auth_config(
            {"SECRET_KEY": TEST_SECRET, "SESSION_HTTPS_ONLY": "false"}
        )
        self.assertFalse(dev_cfg.session_https_only)

        prod_cfg = load_auth_config(
            {"SECRET_KEY": TEST_SECRET, "SESSION_HTTPS_ONLY": "true"}
        )
        self.assertTrue(prod_cfg.session_https_only)

    def test_empty_allowlists_fail_closed(self):
        cfg = load_auth_config({"SECRET_KEY": TEST_SECRET})
        self.assertFalse(cfg.is_email_allowed("operator@example.com"))
        self.assertIsNone(
            cfg.authorize_oidc_userinfo(
                {"email": "operator@example.com", "email_verified": True}
            )
        )

    def test_allowlist_email_and_domain_matching(self):
        cfg = load_auth_config(
            {
                "SECRET_KEY": TEST_SECRET,
                "ALLOWED_EMAILS": " Alice@Example.com , bob@store.org ",
                "ALLOWED_DOMAINS": " @GuardCorp.com, security.io ",
            }
        )
        self.assertTrue(cfg.is_email_allowed("alice@example.com"))
        self.assertTrue(cfg.is_email_allowed("  BOB@STORE.ORG "))
        self.assertTrue(cfg.is_email_allowed("ops@guardcorp.com"))
        self.assertTrue(cfg.is_email_allowed("lead@security.io"))
        self.assertFalse(cfg.is_email_allowed("intruder@other.com"))
        self.assertFalse(cfg.is_email_allowed("fake-guardcorp.com"))
        self.assertFalse(cfg.is_email_allowed("not-an-email"))

    def test_unverified_email_rejected(self):
        cfg = load_auth_config(
            {
                "SECRET_KEY": TEST_SECRET,
                "ALLOWED_EMAILS": "operator@example.com",
            }
        )
        for bad_userinfo in [
            {"email": "operator@example.com", "email_verified": False},
            {"email": "operator@example.com"},
            {"email": "operator@example.com", "email_verified": "true"},
            {"email": "operator@example.com", "email_verified": 1},
            None,
        ]:
            with self.subTest(userinfo=bad_userinfo):
                self.assertIsNone(cfg.authorize_oidc_userinfo(bad_userinfo))

    def test_authorize_oidc_assigns_operator_role(self):
        cfg = load_auth_config(
            {
                "SECRET_KEY": TEST_SECRET,
                "ALLOWED_EMAILS": "operator@example.com",
            }
        )
        session_user = cfg.authorize_oidc_userinfo(
            {
                "email": " Operator@Example.com ",
                "email_verified": True,
                "role": "superadmin",  # Untrusted OIDC claim must be overwritten
            }
        )
        self.assertIsNotNone(session_user)
        self.assertEqual(session_user["email"], "operator@example.com")
        self.assertTrue(session_user["email_verified"])
        self.assertEqual(session_user["role"], DEFAULT_ROLE)

    def test_role_enforcement_in_session_validation(self):
        cfg = load_auth_config(
            {
                "SECRET_KEY": TEST_SECRET,
                "ALLOWED_EMAILS": "operator@example.com",
            }
        )
        valid = cfg.validate_session_user(
            {
                "email": "operator@example.com",
                "email_verified": True,
                "role": "operator",
            }
        )
        self.assertIsNotNone(valid)

        for bad_session in [
            {"email": "operator@example.com", "email_verified": True},
            {"email": "operator@example.com", "email_verified": True, "role": ""},
            {"email": "operator@example.com", "email_verified": True, "role": "guest"},
            {"email": "operator@example.com", "email_verified": False, "role": "operator"},
            {"email": "other@example.com", "email_verified": True, "role": "operator"},
        ]:
            with self.subTest(session=bad_session):
                self.assertIsNone(cfg.validate_session_user(bad_session))


class AppAuthEndpointTests(unittest.TestCase):
    def setUp(self):
        self.app_module = _load_backend_app(
            {
                "SECRET_KEY": TEST_SECRET,
                "ALLOWED_EMAILS": "operator@example.com",
                "ALLOWED_DOMAINS": "allowed-store.com",
            }
        )
        self.client = TestClient(self.app_module.app, base_url="https://testserver")

    def tearDown(self):
        self.client.close()

    def test_app_startup_fails_on_missing_or_fallback_secret(self):
        with self.assertRaises(RuntimeError):
            _load_backend_app({})
        with self.assertRaises(RuntimeError):
            _load_backend_app({"SECRET_KEY": INSECURE_DEFAULT_SECRET_KEY})

    def test_health_endpoint_stays_public(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"status": "ok"})

    def test_unauthenticated_requests_return_401_or_login_redirect(self):
        self.assertEqual(self.client.get("/api/alerts").status_code, 401)
        self.assertEqual(self.client.get("/api/stats").status_code, 401)
        self.assertEqual(self.client.get("/video_feed").status_code, 401)

        root_resp = self.client.get("/", follow_redirects=False)
        self.assertEqual(root_resp.status_code, 307)
        self.assertEqual(root_resp.headers["location"], "/login")

    def test_auth_callback_allows_verified_allowlisted_user_and_sets_secure_cookie(self):
        token = {
            "userinfo": {
                "email": "Operator@Example.com",
                "email_verified": True,
                "name": "Store Operator",
            }
        }
        with patch.object(
            self.app_module.oauth.google,
            "authorize_access_token",
            new=AsyncMock(return_value=token),
        ):
            resp = self.client.get("/auth", follow_redirects=False)

        self.assertEqual(resp.status_code, 307)
        self.assertEqual(resp.headers["location"], "/")

        set_cookie = resp.headers.get("set-cookie", "")
        self.assertIn("secure", set_cookie.lower())

        session_cookie = self.client.cookies.get("session")
        self.assertIsNotNone(session_cookie)
        decoded = _decode_session_cookie(TEST_SECRET, session_cookie)
        self.assertEqual(decoded["user"]["email"], "operator@example.com")
        self.assertEqual(decoded["user"]["role"], DEFAULT_ROLE)

        api_resp = self.client.get("/api/alerts")
        self.assertEqual(api_resp.status_code, 200)

    def test_auth_callback_allows_domain_match(self):
        token = {
            "userinfo": {
                "email": "guard@allowed-store.com",
                "email_verified": True,
            }
        }
        with patch.object(
            self.app_module.oauth.google,
            "authorize_access_token",
            new=AsyncMock(return_value=token),
        ):
            resp = self.client.get("/auth", follow_redirects=False)

        self.assertEqual(resp.status_code, 307)
        self.assertEqual(self.client.get("/api/stats").status_code, 200)

    def test_auth_callback_rejects_unauthorized_and_unverified_with_403_and_clears_session(self):
        # Seed an initially valid session cookie to verify /auth clears it on failure.
        valid_session = {
            "user": {
                "email": "operator@example.com",
                "email_verified": True,
                "role": "operator",
            }
        }
        for bad_userinfo in [
            {"email": "intruder@gmail.com", "email_verified": True},
            {"email": "operator@example.com", "email_verified": False},
            {"email": "operator@example.com"},
        ]:
            with self.subTest(userinfo=bad_userinfo):
                _set_session_cookie(self.client, TEST_SECRET, valid_session)
                with patch.object(
                    self.app_module.oauth.google,
                    "authorize_access_token",
                    new=AsyncMock(return_value={"userinfo": bad_userinfo}),
                ):
                    resp = self.client.get("/auth", follow_redirects=False)

                self.assertEqual(resp.status_code, 403)
                self.assertIn("session=null", resp.headers.get("set-cookie", ""))
                # Session must be cleared so subsequent requests are unauthenticated (401).
                self.assertEqual(self.client.get("/api/alerts").status_code, 401)

    def test_unauthorized_session_returns_403_without_redirect_loop(self):
        for bad_user in [
            {"email": "operator@example.com", "email_verified": True},  # missing role
            {"email": "operator@example.com", "email_verified": True, "role": "guest"},
            {"email": "revoked@other.com", "email_verified": True, "role": "operator"},
            {"email": "operator@example.com", "email_verified": False, "role": "operator"},
        ]:
            with self.subTest(bad_user=bad_user):
                # REST endpoint returns 403 and clears session
                _set_session_cookie(self.client, TEST_SECRET, {"user": bad_user})
                api_resp = self.client.get("/api/alerts")
                self.assertEqual(api_resp.status_code, 403)
                self.assertIn("session=null", api_resp.headers.get("set-cookie", ""))
                self.assertEqual(self.client.get("/api/alerts").status_code, 401)

                # /video_feed returns 403
                _set_session_cookie(self.client, TEST_SECRET, {"user": bad_user})
                video_resp = self.client.get("/video_feed", follow_redirects=False)
                self.assertEqual(video_resp.status_code, 403)

                # / returns 403 instead of redirecting to /login
                _set_session_cookie(self.client, TEST_SECRET, {"user": bad_user})
                root_resp = self.client.get("/", follow_redirects=False)
                self.assertEqual(root_resp.status_code, 403)

    def test_authorized_video_feed_succeeds(self):
        _set_session_cookie(
            self.client,
            TEST_SECRET,
            {
                "user": {
                    "email": "operator@example.com",
                    "email_verified": True,
                    "role": "operator",
                }
            },
        )
        with patch.object(
            self.app_module,
            "_mjpeg_gen",
            return_value=iter([b"--frame\r\nContent-Type: image/jpeg\r\n\r\njpeg\r\n"]),
        ):
            resp = self.client.get("/video_feed")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"--frame", resp.content)

    def test_session_https_only_false_allows_http_dev_cookies(self):
        dev_app = _load_backend_app(
            {
                "SECRET_KEY": TEST_SECRET,
                "ALLOWED_EMAILS": "operator@example.com",
                "SESSION_HTTPS_ONLY": "false",
            }
        )
        with TestClient(dev_app.app, base_url="http://testserver") as http_client:
            token = {
                "userinfo": {
                    "email": "operator@example.com",
                    "email_verified": True,
                }
            }
            with patch.object(
                dev_app.oauth.google,
                "authorize_access_token",
                new=AsyncMock(return_value=token),
            ):
                resp = http_client.get("/auth", follow_redirects=False)
            self.assertEqual(resp.status_code, 307)
            self.assertNotIn("secure", resp.headers.get("set-cookie", "").lower())
            self.assertEqual(http_client.get("/api/alerts").status_code, 200)

    def test_websockets_reject_unauthenticated_and_unauthorized_with_1008(self):
        for path in ("/ws", "/ws/stream"):
            # Unauthenticated
            with self.subTest(path=path, case="unauthenticated"):
                self.client.cookies.clear()
                with self.assertRaises(WebSocketDisconnect) as ctx:
                    with self.client.websocket_connect(path):
                        pass
                self.assertEqual(ctx.exception.code, 1008)

            # Authenticated session missing role
            with self.subTest(path=path, case="missing_role"):
                cookie = _make_session_cookie(
                    TEST_SECRET,
                    {
                        "user": {
                            "email": "operator@example.com",
                            "email_verified": True,
                        }
                    },
                )
                self.client.cookies.set("session", cookie)
                with self.assertRaises(WebSocketDisconnect) as ctx:
                    with self.client.websocket_connect(path):
                        pass
                self.assertEqual(ctx.exception.code, 1008)

            # Authenticated session with disallowed email
            with self.subTest(path=path, case="unauthorized_email"):
                cookie = _make_session_cookie(
                    TEST_SECRET,
                    {
                        "user": {
                            "email": "intruder@gmail.com",
                            "email_verified": True,
                            "role": "operator",
                        }
                    },
                )
                self.client.cookies.set("session", cookie)
                with self.assertRaises(WebSocketDisconnect) as ctx:
                    with self.client.websocket_connect(path):
                        pass
                self.assertEqual(ctx.exception.code, 1008)

    def test_ws_allows_authorized_session(self):
        cookie = _make_session_cookie(
            TEST_SECRET,
            {
                "user": {
                    "email": "operator@example.com",
                    "email_verified": True,
                    "role": "operator",
                }
            },
        )
        self.client.cookies.set("session", cookie)
        with self.client.websocket_connect("/ws") as ws:
            msg = ws.receive_json()
            self.assertEqual(msg["type"], "connected")


if __name__ == "__main__":
    unittest.main()
