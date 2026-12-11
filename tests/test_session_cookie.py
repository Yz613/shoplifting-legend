import base64
import importlib.util
import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from itsdangerous import TimestampSigner
from starlette.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
APP_PATH = BACKEND_DIR / "app.py"


def _make_signed_session_cookie(data: dict, secret_key: str) -> str:
    payload = base64.b64encode(json.dumps(data).encode("utf-8"))
    return TimestampSigner(secret_key).sign(payload).decode("utf-8")


def _parse_cookie_attrs(set_cookie_header: str) -> list[str]:
    return [part.strip().lower() for part in set_cookie_header.split(";")[1:]]


def _load_backend_app(env_overrides: dict[str, str | None]):
    """Load backend/app.py in isolation with the given environment overrides."""
    saved_env = os.environ.copy()
    saved_sys_path = list(sys.path)
    injected_stubs: list[str] = []

    try:
        for key, value in env_overrides.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

        if str(BACKEND_DIR) not in sys.path:
            sys.path.insert(0, str(BACKEND_DIR))

        # Stub heavy CV/ML dependencies only when they are not installed locally
        # so session middleware tests still run without OpenCV/PyTorch.
        for mod_name in ("cv2", "numpy"):
            if mod_name not in sys.modules:
                try:
                    __import__(mod_name)
                except ImportError:
                    stub = types.ModuleType(mod_name)
                    if mod_name == "numpy":
                        stub.ndarray = object
                    sys.modules[mod_name] = stub
                    injected_stubs.append(mod_name)

        if "alert_manager" not in sys.modules:
            try:
                __import__("alert_manager")
            except ImportError:
                stub = types.ModuleType("alert_manager")

                class _StubAlertManager:
                    total_count = 0

                    def register_callback(self, _cb):
                        pass

                stub.AlertManager = _StubAlertManager
                sys.modules["alert_manager"] = stub
                injected_stubs.append("alert_manager")

        if "detector" not in sys.modules:
            try:
                __import__("detector")
            except ImportError:
                stub = types.ModuleType("detector")

                class _StubDetector:
                    pass

                stub.Detector = _StubDetector
                sys.modules["detector"] = stub
                injected_stubs.append("detector")

        module_name = f"_test_backend_app_{abs(hash(tuple(sorted(env_overrides.items()))))}"
        spec = importlib.util.spec_from_file_location(module_name, APP_PATH)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        with mock.patch("dotenv.load_dotenv", return_value=False):
            spec.loader.exec_module(module)
        return module
    finally:
        for mod_name in injected_stubs:
            sys.modules.pop(mod_name, None)
        sys.path[:] = saved_sys_path
        os.environ.clear()
        os.environ.update(saved_env)


class SessionCookieSecurityTests(unittest.TestCase):
    def test_session_https_only_helper_defaults_true_and_parses_opt_out(self):
        app_mod = _load_backend_app({"SESSION_HTTPS_ONLY": None, "SECRET_KEY": "test-secret"})
        self.assertTrue(app_mod._session_https_only(None))
        self.assertTrue(app_mod._session_https_only(""))
        self.assertTrue(app_mod._session_https_only("true"))
        self.assertTrue(app_mod._session_https_only("1"))
        self.assertTrue(app_mod._session_https_only("unexpected"))
        self.assertFalse(app_mod._session_https_only("false"))
        self.assertFalse(app_mod._session_https_only("FALSE"))
        self.assertFalse(app_mod._session_https_only(" false "))
        self.assertFalse(app_mod._session_https_only("0"))
        self.assertFalse(app_mod._session_https_only("no"))
        self.assertFalse(app_mod._session_https_only("off"))

    def test_logout_sets_secure_session_cookie_by_default(self):
        secret = "test-secret-default"
        app_mod = _load_backend_app({"SESSION_HTTPS_ONLY": None, "SECRET_KEY": secret})
        signed_cookie = _make_signed_session_cookie({"user": {"email": "test@example.com"}}, secret)

        client = TestClient(app_mod.app)
        resp = client.get(
            "/logout",
            headers={
                "X-Forwarded-Proto": "https",
                "Cookie": f"session={signed_cookie}",
            },
            follow_redirects=False,
        )

        self.assertEqual(resp.status_code, 307)
        self.assertEqual(resp.headers.get("location"), "/")
        set_cookies = resp.headers.get_list("set-cookie")
        self.assertTrue(set_cookies, "Expected Set-Cookie header on /logout")
        attrs = _parse_cookie_attrs(set_cookies[0])
        self.assertIn("secure", attrs)
        self.assertIn("httponly", attrs)
        self.assertIn("samesite=lax", attrs)

    def test_logout_omits_secure_only_when_explicitly_disabled(self):
        for disabled_value in ("false", "0"):
            with self.subTest(SESSION_HTTPS_ONLY=disabled_value):
                secret = f"test-secret-{disabled_value}"
                app_mod = _load_backend_app(
                    {"SESSION_HTTPS_ONLY": disabled_value, "SECRET_KEY": secret}
                )
                signed_cookie = _make_signed_session_cookie(
                    {"user": {"email": "test@example.com"}}, secret
                )

                client = TestClient(app_mod.app)
                resp = client.get(
                    "/logout",
                    headers={
                        "X-Forwarded-Proto": "https",
                        "Cookie": f"session={signed_cookie}",
                    },
                    follow_redirects=False,
                )

                self.assertEqual(resp.status_code, 307)
                set_cookies = resp.headers.get_list("set-cookie")
                self.assertTrue(set_cookies, "Expected Set-Cookie header on /logout")
                attrs = _parse_cookie_attrs(set_cookies[0])
                self.assertNotIn("secure", attrs)
                self.assertIn("httponly", attrs)
                self.assertIn("samesite=lax", attrs)

    def test_logout_keeps_secure_when_env_is_true_or_empty(self):
        for enabled_value in ("true", ""):
            with self.subTest(SESSION_HTTPS_ONLY=enabled_value):
                secret = f"test-secret-{enabled_value or 'empty'}"
                app_mod = _load_backend_app(
                    {"SESSION_HTTPS_ONLY": enabled_value, "SECRET_KEY": secret}
                )
                signed_cookie = _make_signed_session_cookie(
                    {"user": {"email": "test@example.com"}}, secret
                )

                client = TestClient(app_mod.app)
                resp = client.get(
                    "/logout",
                    headers={
                        "X-Forwarded-Proto": "https",
                        "Cookie": f"session={signed_cookie}",
                    },
                    follow_redirects=False,
                )

                self.assertEqual(resp.status_code, 307)
                set_cookies = resp.headers.get_list("set-cookie")
                self.assertTrue(set_cookies, "Expected Set-Cookie header on /logout")
                attrs = _parse_cookie_attrs(set_cookies[0])
                self.assertIn("secure", attrs)
                self.assertIn("httponly", attrs)
                self.assertIn("samesite=lax", attrs)


if __name__ == "__main__":
    unittest.main()
