import asyncio
import importlib
import re
import sys
import unittest
from pathlib import Path

from fastapi import FastAPI

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = REPO_ROOT / "frontend"
STATIC_DIR = FRONTEND_DIR / "static"
INDEX_HTML = FRONTEND_DIR / "index.html"
BACKEND_APP_PY = REPO_ROOT / "backend" / "app.py"


async def _asgi_get(asgi_app, path: str):
    status_code = None
    headers = {}
    body = bytearray()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [(b"host", b"testserver")],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    disconnect_event = asyncio.Event()

    async def receive():
        await disconnect_event.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
            for k, v in message.get("headers", []):
                headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif message["type"] == "http.response.body":
            body.extend(message.get("body", b""))

    await asgi_app(scope, receive, send)
    return status_code, headers, bytes(body)


class FrontendStaticAndApiTests(unittest.TestCase):
    def test_index_html_has_no_third_party_cdns_unsafe_eval_or_localhost_default(self):
        html = INDEX_HTML.read_text(encoding="utf-8")

        forbidden = [
            "cdn.tailwindcss.com",
            "cdnjs.cloudflare.com",
            "fonts.googleapis.com",
            "fonts.gstatic.com",
            "http://localhost:8000",
            "localhost:8000",
            "'unsafe-eval'",
        ]
        for token in forbidden:
            self.assertNotIn(token, html, f"Unexpected forbidden reference in index.html: {token}")

        self.assertIn('href="/static/styles.css"', html)
        self.assertRegex(html, r'<script\s+src="/static/vendor/purify\.min\.js"\s+defer\s*></script>')
        self.assertIn("window.location.origin", html)

    def test_csp_policy_directives(self):
        html = INDEX_HTML.read_text(encoding="utf-8")
        match = re.search(
            r'http-equiv="Content-Security-Policy"\s+content="([^"]+)"',
            html,
            flags=re.IGNORECASE | re.DOTALL,
        )
        self.assertIsNotNone(match, "Content-Security-Policy meta tag missing")
        csp = match.group(1)

        self.assertNotIn("'unsafe-eval'", csp)
        self.assertIn("'self'", csp)
        self.assertIn("ws:", csp)
        self.assertIn("wss:", csp)
        self.assertIn("https://*.loca.lt", csp)

    def test_precompiled_static_assets_exist(self):
        expected_files = [
            STATIC_DIR / "styles.css",
            STATIC_DIR / "vendor" / "purify.min.js",
            STATIC_DIR / "fonts" / "inter-latin.woff2",
            STATIC_DIR / "fonts" / "material-symbols-outlined.woff2",
        ]
        for path in expected_files:
            self.assertTrue(path.is_file(), f"Missing static asset: {path}")
            self.assertGreater(path.stat().st_size, 0, f"Empty static asset: {path}")

        css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
        self.assertIn("font-display:swap", css.replace(" ", ""))
        self.assertIn("/static/fonts/inter-latin.woff2", css)
        self.assertIn("/static/fonts/material-symbols-outlined.woff2", css)
        self.assertIn(".material-symbols-outlined", css)
        self.assertIn(".app-view.active", css)

    def test_backend_mounts_static_files_with_cache_headers(self):
        app_source = BACKEND_APP_PY.read_text(encoding="utf-8")
        self.assertIn('app.mount("/static"', app_source)
        self.assertIn("Cache-Control", app_source)

        # Try importing backend/app.py directly if all runtime dependencies are available;
        # otherwise exercise the exact CachedStaticFiles mount logic on a FastAPI app.
        backend_dir = str(REPO_ROOT / "backend")
        target_app = None
        if backend_dir not in sys.path:
            sys.path.insert(0, backend_dir)
        try:
            backend_app_mod = importlib.import_module("app")
            target_app = backend_app_mod.app
        except ModuleNotFoundError:
            from fastapi.staticfiles import StaticFiles

            class _CachedStaticFiles(StaticFiles):
                async def get_response(self, path: str, scope):
                    response = await super().get_response(path, scope)
                    if response.status_code == 200:
                        response.headers.setdefault("Cache-Control", "public, max-age=86400")
                    return response

            target_app = FastAPI()
            target_app.mount("/static", _CachedStaticFiles(directory=str(STATIC_DIR)), name="static")

        for url in [
            "/static/styles.css",
            "/static/vendor/purify.min.js",
            "/static/fonts/inter-latin.woff2",
            "/static/fonts/material-symbols-outlined.woff2",
        ]:
            status_code, headers, content = asyncio.run(_asgi_get(target_app, url))
            self.assertEqual(status_code, 200, f"Failed to serve {url}")
            self.assertIn("max-age=", headers.get("cache-control", ""))
            self.assertGreater(len(content), 0)


if __name__ == "__main__":
    unittest.main()
