import importlib
import os
import sys
import types
import unittest
from contextlib import contextmanager
from urllib.parse import parse_qs, urlparse

from fastapi.testclient import TestClient
from starlette.middleware.trustedhost import TrustedHostMiddleware
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware


@contextmanager
def _stub_missing_cv_deps():
    """Allow importing backend.app in minimal environments without OpenCV/PyTorch."""
    injected = []

    def _ensure_stub(name: str, attrs: dict):
        if name in sys.modules:
            return
        try:
            importlib.import_module(name)
        except ModuleNotFoundError:
            mod = types.ModuleType(name)
            for key, value in attrs.items():
                setattr(mod, key, value)
            sys.modules[name] = mod
            injected.append(name)

    _ensure_stub("cv2", {})
    _ensure_stub("numpy", {"ndarray": object})
    _ensure_stub("torch", {})
    try:
        yield
    finally:
        for name in injected:
            sys.modules.pop(name, None)


def _load_app_module(env_overrides: dict[str, str]):
    """Load backend.app freshly with controlled environment variables and local OIDC metadata."""
    keys = (
        "PUBLIC_BASE_URL",
        "OAUTH_REDIRECT_URI",
        "ALLOWED_HOSTS",
        "TRUSTED_PROXY_HOSTS",
        "GOOGLE_CLIENT_ID",
        "GOOGLE_CLIENT_SECRET",
        "SECRET_KEY",
    )
    previous = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
            os.environ.pop(k, None)
        os.environ["GOOGLE_CLIENT_ID"] = "test-google-client-id"
        os.environ["GOOGLE_CLIENT_SECRET"] = "test-google-client-secret"
        os.environ["SECRET_KEY"] = "test-secret-key"
        for k, v in env_overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

        with _stub_missing_cv_deps():
            sys.modules.pop("backend.app", None)
            module = importlib.import_module("backend.app")
            # Preload OIDC metadata locally so /login does not contact Google.
            module.oauth.google._server_metadata = {
                "authorization_endpoint": "https://accounts.google.com/o/oauth2/v2/auth",
                "token_endpoint": "https://oauth2.googleapis.com/token",
            }
            return module
    finally:
        for k, val in previous.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


class OAuthConfigHelperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app_module = _load_app_module({})

    def test_resolve_oauth_redirect_uri_unset_returns_none(self):
        self.assertIsNone(self.app_module.resolve_oauth_redirect_uri({}))

    def test_resolve_oauth_redirect_uri_normalizes_trailing_slashes(self):
        self.assertEqual(
            self.app_module.resolve_oauth_redirect_uri(
                {"PUBLIC_BASE_URL": "https://shopliftguard.onrender.com"}
            ),
            "https://shopliftguard.onrender.com/auth",
        )
        self.assertEqual(
            self.app_module.resolve_oauth_redirect_uri(
                {"PUBLIC_BASE_URL": "https://shopliftguard.onrender.com///"}
            ),
            "https://shopliftguard.onrender.com/auth",
        )
        self.assertEqual(
            self.app_module.resolve_oauth_redirect_uri(
                {"PUBLIC_BASE_URL": "http://localhost:8000/"}
            ),
            "http://localhost:8000/auth",
        )

    def test_resolve_oauth_redirect_uri_explicit_override(self):
        self.assertEqual(
            self.app_module.resolve_oauth_redirect_uri(
                {
                    "PUBLIC_BASE_URL": "https://ignored.example.com",
                    "OAUTH_REDIRECT_URI": "https://explicit.example.com/custom/auth",
                }
            ),
            "https://explicit.example.com/custom/auth",
        )

    def test_resolve_oauth_redirect_uri_rejects_invalid_urls(self):
        invalid_values = [
            "ftp://example.com",
            "javascript:alert(1)",
            "https://",
            "/relative/path",
            "example.com",
            "https://example.com?foo=bar",
            "https://example.com#frag",
        ]
        for bad in invalid_values:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.app_module.resolve_oauth_redirect_uri({"PUBLIC_BASE_URL": bad})

    def test_allowed_hosts_defaults_and_parsing(self):
        self.assertEqual(self.app_module.get_allowed_hosts({}), ["localhost", "127.0.0.1"])
        self.assertEqual(
            self.app_module.get_allowed_hosts({"ALLOWED_HOSTS": "app.example.com, localhost "}),
            ["app.example.com", "localhost"],
        )
        self.assertEqual(
            self.app_module.get_allowed_hosts({"PUBLIC_BASE_URL": "https://app.example.com/"}),
            ["localhost", "127.0.0.1", "app.example.com"],
        )

    def test_trusted_proxy_hosts_defaults_and_parsing(self):
        self.assertEqual(self.app_module.get_trusted_proxy_hosts({}), ["127.0.0.1"])
        self.assertEqual(
            self.app_module.get_trusted_proxy_hosts({"TRUSTED_PROXY_HOSTS": "10.0.0.1, 10.0.0.2"}),
            ["10.0.0.1", "10.0.0.2"],
        )


class OAuthLoginSecurityTests(unittest.TestCase):
    def test_default_middleware_restricts_proxies_and_hosts(self):
        module = _load_app_module({})
        proxy_mw = [m for m in module.app.user_middleware if m.cls is ProxyHeadersMiddleware]
        host_mw = [m for m in module.app.user_middleware if m.cls is TrustedHostMiddleware]
        self.assertEqual(len(proxy_mw), 1)
        self.assertEqual(len(host_mw), 1)
        self.assertEqual(proxy_mw[0].kwargs.get("trusted_hosts"), ["127.0.0.1"])
        self.assertNotEqual(proxy_mw[0].kwargs.get("trusted_hosts"), "*")
        self.assertEqual(host_mw[0].kwargs.get("allowed_hosts"), ["localhost", "127.0.0.1"])

    def test_login_rejects_untrusted_host_header(self):
        module = _load_app_module({})
        client = TestClient(module.app, base_url="http://localhost:8000")
        resp = client.get(
            "/login",
            headers={
                "Host": "untrusted.example.invalid",
                "X-Forwarded-Proto": "http",
            },
            follow_redirects=False,
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIsNone(resp.headers.get("location"))

    def test_login_uses_canonical_public_base_url_ignoring_forwarded_proto_and_host(self):
        module = _load_app_module(
            {
                "PUBLIC_BASE_URL": "https://shopliftguard.example.com/",
                "ALLOWED_HOSTS": "localhost,127.0.0.1,shopliftguard.example.com",
            }
        )
        client = TestClient(module.app, base_url="http://localhost:8000")
        resp = client.get(
            "/login",
            headers={
                "Host": "localhost:8000",
                "X-Forwarded-Proto": "http",
            },
            follow_redirects=False,
        )
        self.assertEqual(resp.status_code, 302)
        location = resp.headers.get("location", "")
        redirect_uri = parse_qs(urlparse(location).query).get("redirect_uri", [""])[0]
        self.assertEqual(redirect_uri, "https://shopliftguard.example.com/auth")

    def test_login_local_dev_fallback_and_ignores_spoofed_forwarded_proto_from_untrusted_proxy(self):
        module = _load_app_module({"TRUSTED_PROXY_HOSTS": "10.0.0.1"})
        client = TestClient(module.app, base_url="http://localhost:8000")
        resp = client.get(
            "/login",
            headers={
                "Host": "localhost:8000",
                "X-Forwarded-Proto": "https",
            },
            follow_redirects=False,
        )
        self.assertEqual(resp.status_code, 302)
        location = resp.headers.get("location", "")
        redirect_uri = parse_qs(urlparse(location).query).get("redirect_uri", [""])[0]
        self.assertEqual(redirect_uri, "http://localhost:8000/auth")


if __name__ == "__main__":
    unittest.main()
