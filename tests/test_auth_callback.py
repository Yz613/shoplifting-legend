import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app as backend_app  # noqa: E402


class AuthCallbackTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(backend_app.app)

    def test_auth_oauth_error_does_not_reflect_html_marker(self):
        marker = '<span data-xss-marker="oauth-err-check">inert</span>'
        resp = self.client.get(
            "/auth",
            params={
                "error": marker,
                "error_description": marker,
            },
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("text/html", resp.headers.get("content-type", ""))
        self.assertEqual(
            resp.headers.get("content-security-policy"),
            "default-src 'none'; frame-ancestors 'none'",
        )
        self.assertEqual(resp.headers.get("x-content-type-options"), "nosniff")
        self.assertNotIn(marker, resp.text)
        self.assertNotIn("data-xss-marker", resp.text)
        self.assertIn("Authentication Failed", resp.text)
        self.assertIn('href="/login"', resp.text)

    def test_auth_access_denied_with_html_description_returns_400(self):
        marker = '<span data-xss-marker="oauth-err-check">inert</span>'
        resp = self.client.get(
            "/auth",
            params={
                "error": "access_denied",
                "error_description": marker,
            },
        )
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn(marker, resp.text)
        self.assertEqual(
            resp.headers.get("content-security-policy"),
            "default-src 'none'; frame-ancestors 'none'",
        )
        self.assertEqual(resp.headers.get("x-content-type-options"), "nosniff")

    def test_auth_unexpected_exception_returns_500_without_leaking_details(self):
        secret_payload = '<script>alert("internal-secret")</script>'
        with patch.object(
            backend_app.oauth.google,
            "authorize_access_token",
            new=AsyncMock(side_effect=RuntimeError(secret_payload)),
        ):
            resp = self.client.get("/auth")

        self.assertEqual(resp.status_code, 500)
        self.assertNotIn(secret_payload, resp.text)
        self.assertNotIn("internal-secret", resp.text)
        self.assertEqual(
            resp.headers.get("content-security-policy"),
            "default-src 'none'; frame-ancestors 'none'",
        )
        self.assertEqual(resp.headers.get("x-content-type-options"), "nosniff")
        self.assertIn("Authentication Failed", resp.text)

    def test_auth_success_sets_session_and_redirects_home(self):
        with patch.object(
            backend_app.oauth.google,
            "authorize_access_token",
            new=AsyncMock(return_value={"userinfo": {"email": "tester@example.com"}}),
        ):
            resp = self.client.get("/auth", follow_redirects=False)

        self.assertEqual(resp.status_code, 307)
        self.assertEqual(resp.headers.get("location"), "/")


if __name__ == "__main__":
    unittest.main()
