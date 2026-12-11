import base64
import json
import os
import sys
import unittest
from html.parser import HTMLParser
from pathlib import Path

from fastapi.testclient import TestClient
from itsdangerous import TimestampSigner

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app as backend_app  # noqa: E402


EXPECTED_SECURITY_HEADERS = (
    "content-security-policy",
    "x-frame-options",
    "x-content-type-options",
    "referrer-policy",
)


def _make_session_cookie(user_payload: dict) -> str:
    secret_key = os.environ.get("SECRET_KEY", "fallback_secret_12345")
    signer = TimestampSigner(secret_key)
    encoded = base64.b64encode(json.dumps({"user": user_payload}).encode("utf-8"))
    return signer.sign(encoded).decode("utf-8")


def _parse_csp(csp_header: str) -> dict[str, str]:
    directives: dict[str, str] = {}
    for part in csp_header.split(";"):
        part = part.strip()
        if not part:
            continue
        tokens = part.split(None, 1)
        directives[tokens[0].lower()] = tokens[1] if len(tokens) > 1 else ""
    return directives


class _MarkupInspector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.meta_tags: list[dict[str, str]] = []
        self.scripts: list[dict[str, object]] = []
        self.inline_event_handlers: list[tuple[str, str]] = []
        self._current_script: dict[str, object] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]):
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        for attr_name in attr_map:
            if attr_name.startswith("on"):
                self.inline_event_handlers.append((tag.lower(), attr_name))

        if tag.lower() == "meta":
            self.meta_tags.append(attr_map)
        elif tag.lower() == "script":
            self._current_script = {"attrs": attr_map, "text": ""}
            self.scripts.append(self._current_script)

    def handle_data(self, data: str):
        if self._current_script is not None:
            self._current_script["text"] = f"{self._current_script['text']}{data}"

    def handle_endtag(self, tag: str):
        if tag.lower() == "script":
            self._current_script = None


class SecurityHeadersTests(unittest.TestCase):
    def _assert_security_headers(self, headers, *, expect_hsts: bool = False):
        lower_headers = {k.lower(): v for k, v in headers.items()}
        for header_name in EXPECTED_SECURITY_HEADERS:
            self.assertIn(header_name, lower_headers, f"Missing header: {header_name}")

        self.assertEqual(lower_headers["x-frame-options"], "DENY")
        self.assertEqual(lower_headers["x-content-type-options"], "nosniff")
        self.assertEqual(
            lower_headers["referrer-policy"],
            "strict-origin-when-cross-origin",
        )

        csp = _parse_csp(lower_headers["content-security-policy"])
        self.assertEqual(csp.get("frame-ancestors"), "'none'")

        script_src = csp.get("script-src", "")
        self.assertIn("'self'", script_src)
        self.assertNotIn("'unsafe-inline'", script_src)
        self.assertNotIn("'unsafe-eval'", script_src)

        img_src = csp.get("img-src", "")
        self.assertIn("data:", img_src)
        self.assertIn("blob:", img_src)

        media_src = csp.get("media-src", "")
        self.assertIn("blob:", media_src)
        self.assertIn("https://*.supabase.co", media_src)

        connect_src = csp.get("connect-src", "")
        self.assertIn("ws:", connect_src)
        self.assertIn("wss:", connect_src)

        if expect_hsts:
            self.assertEqual(
                lower_headers.get("strict-transport-security"),
                "max-age=31536000; includeSubDomains",
            )
        else:
            self.assertNotIn("strict-transport-security", lower_headers)

    def test_health_returns_security_headers_without_hsts_over_http(self):
        client = TestClient(backend_app.app, base_url="http://testserver")
        response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        self._assert_security_headers(response.headers, expect_hsts=False)

    def test_hsts_emitted_for_https_and_forwarded_https(self):
        https_client = TestClient(backend_app.app, base_url="https://testserver")
        https_response = https_client.get("/health")
        self.assertEqual(https_response.status_code, 200)
        self._assert_security_headers(https_response.headers, expect_hsts=True)

        proxied_client = TestClient(backend_app.app, base_url="http://testserver")
        proxied_response = proxied_client.get(
            "/health",
            headers={"X-Forwarded-Proto": "https"},
        )
        self.assertEqual(proxied_response.status_code, 200)
        self._assert_security_headers(proxied_response.headers, expect_hsts=True)

    def test_auth_route_returns_security_headers(self):
        client = TestClient(backend_app.app, base_url="http://testserver")
        response = client.get("/auth", follow_redirects=False)
        self.assertEqual(response.status_code, 200)
        self._assert_security_headers(response.headers, expect_hsts=False)

    def test_authenticated_index_headers_and_strict_markup(self):
        client = TestClient(backend_app.app, base_url="http://testserver")
        client.cookies.set("session", _make_session_cookie({"email": "analyst@example.com"}))
        response = client.get("/", follow_redirects=False)
        self.assertEqual(response.status_code, 200)
        self._assert_security_headers(response.headers, expect_hsts=False)

        inspector = _MarkupInspector()
        inspector.feed(response.text)

        # No ineffective meta CSP or X-Frame-Options tags
        for meta in inspector.meta_tags:
            http_equiv = meta.get("http-equiv", "").lower()
            self.assertNotIn(http_equiv, {"content-security-policy", "x-frame-options"})

        # No inline event handlers (onclick, onkeyup, onchange, etc.)
        self.assertEqual(inspector.inline_event_handlers, [])

        # Every script must either have src or be a non-executable JSON data block;
        # any external script must include an integrity attribute and crossorigin.
        user_context_found = False
        for script in inspector.scripts:
            attrs = script["attrs"]
            src = attrs.get("src", "")
            if src:
                self.assertNotIn("cdn.tailwindcss.com", src)
                if src.startswith(("http://", "https://", "//")):
                    integrity = attrs.get("integrity", "")
                    self.assertTrue(
                        integrity.startswith(("sha256-", "sha384-", "sha512-")),
                        f"External script missing SRI integrity attribute: {src}",
                    )
                    self.assertEqual(attrs.get("crossorigin"), "anonymous")
            else:
                self.assertEqual(attrs.get("type"), "application/json")
                if attrs.get("id") == "user-context":
                    user_context_found = True
                    payload = json.loads(script["text"])
                    self.assertEqual(payload["email"], "analyst@example.com")

        self.assertTrue(user_context_found, "Expected #user-context JSON data element")

    def test_user_context_prevents_script_tag_breakout(self):
        client = TestClient(backend_app.app, base_url="http://testserver")
        malicious_email = "x'</script><script>alert(1)</script>@example.com"
        client.cookies.set("session", _make_session_cookie({"email": malicious_email}))
        response = client.get("/", follow_redirects=False)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("</script><script>alert(1)</script>", response.text)

        inspector = _MarkupInspector()
        inspector.feed(response.text)
        user_scripts = [
            s for s in inspector.scripts if s["attrs"].get("id") == "user-context"
        ]
        self.assertEqual(len(user_scripts), 1)
        payload = json.loads(user_scripts[0]["text"])
        self.assertEqual(payload["email"], malicious_email)

    def test_static_assets_served_with_security_headers(self):
        client = TestClient(backend_app.app, base_url="http://testserver")
        for asset in ("/static/tailwind.css", "/static/purify.min.js", "/static/app.js"):
            response = client.get(asset)
            self.assertEqual(response.status_code, 200, f"Failed to load {asset}")
            self._assert_security_headers(response.headers, expect_hsts=False)


if __name__ == "__main__":
    unittest.main()
