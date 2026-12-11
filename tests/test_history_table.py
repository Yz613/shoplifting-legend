import functools
import http.server
import json
import threading
import unittest
from pathlib import Path

try:
    from playwright.sync_api import sync_playwright

    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = REPO_ROOT / "frontend"

# 1x1 transparent JPEG (base64) for thumbnail fallback tests.
SAMPLE_JPEG_B64 = (
    "/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////"
    "////////////////////////////////////////////wgALCAABAAEBAREA/8QAFAABAAAAAAAA"
    "AAAAAAAAAAAAAP/aAAgBAQAAAABT/9k="
)


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


class HistoryTableStaticTests(unittest.TestCase):
    def test_load_history_avoids_dompurify_table_fragment_sanitization(self):
        html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
        start = html.index("async function loadHistory()")
        end = html.index("// --- INCIDENT RECORDINGS VIEW ---", start)
        load_history_src = html[start:end]

        self.assertNotIn("DOMPurify.sanitize", load_history_src)
        self.assertNotIn("onclick=", load_history_src)
        self.assertIn("setHistoryStatusRow", load_history_src)
        self.assertIn("resolveSafeVideoUrl", load_history_src)
        self.assertIn("addEventListener('click'", load_history_src)


@unittest.skipUnless(PLAYWRIGHT_AVAILABLE, "playwright is not installed")
class HistoryTablePlaywrightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        handler = functools.partial(_QuietHandler, directory=str(FRONTEND_DIR))
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.port = cls.server.server_address[1]
        cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.server_thread.start()

        cls.playwright = sync_playwright().start()
        cls.browser = cls.playwright.chromium.launch(headless=True)

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.playwright.stop()
        cls.server.shutdown()
        cls.server.server_close()

    def _open_history_page(self, history_payload, history_status=200):
        context = self.browser.new_context(viewport={"width": 1280, "height": 800})
        page = context.new_page()
        page_errors = []
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        # Block external CDN requests that aren't needed for DOM logic tests,
        # while stubbing API endpoints cleanly.
        page.route("**/api/alerts", lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps({"alerts": [], "total": 0}),
        ))
        page.route("**/api/stats", lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps({"fps": 30, "active_persons": 0, "total_alerts": 0, "frame_count": 0}),
        ))
        page.route("**/api/recordings", lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps({"recordings": []}),
        ))
        page.route("**/api/alerts/history", lambda route: route.fulfill(
            status=history_status,
            content_type="application/json",
            body=json.dumps(history_payload),
        ))

        page.goto(f"http://127.0.0.1:{self.port}/index.html", wait_until="domcontentloaded")
        return context, page, page_errors

    def test_renders_five_cells_per_row_and_handles_valid_and_null_video_urls(self):
        payload = {
            "alerts": [
                {
                    "id": "alert-0000-9f42c1a8",
                    "camera_id": "CAM-01",
                    "description": "Concealment Detected",
                    "video_url": "https://example.supabase.co/storage/v1/object/public/clips/clip1.mp4",
                    "archived": False,
                },
                {
                    "id": "alert-0000-4b18e7d0",
                    "camera_id": "CAM-03",
                    "description": "Suspicious Bag Packing",
                    "video_url": "/recordings/clip2.mp4",
                    "archived": True,
                },
                {
                    "id": "short",
                    "camera_id": "CAM-02",
                    "description": None,
                    "frame_b64": SAMPLE_JPEG_B64,
                    "video_url": None,
                    "archived": False,
                },
                {
                    "id": None,
                    "camera_id": None,
                    "description": "Unsafe URL Alert",
                    "video_url": "javascript:alert(1)",
                    "archived": True,
                },
            ]
        }

        context, page, page_errors = self._open_history_page(payload)
        try:
            page.click("#nav-history")
            page.wait_for_selector("#history-table-body tr:nth-child(4)")

            rows_info = page.eval_on_selector_all(
                "#history-table-body tr",
                """rows => rows.map(r => {
                    const tds = Array.from(r.children).filter(el => el.tagName === 'TD');
                    const btn = r.querySelector('button');
                    return {
                        tdCount: tds.length,
                        hasVideoThumb: Boolean(r.querySelector('td:nth-child(1) video')),
                        hasImgThumb: Boolean(r.querySelector('td:nth-child(1) img')),
                        hasMovieFallback: r.querySelector('td:nth-child(1)').textContent.includes('movie'),
                        eventText: tds[1] ? tds[1].textContent.trim() : '',
                        cameraText: tds[2] ? tds[2].textContent.trim() : '',
                        decisionText: tds[3] ? tds[3].textContent.trim() : '',
                        buttonDisabled: btn ? btn.disabled : null,
                        buttonText: btn ? btn.textContent.trim() : '',
                        hasInlineOnclick: btn ? btn.hasAttribute('onclick') : null,
                    };
                })""",
            )

            self.assertEqual(len(rows_info), 4)
            for info in rows_info:
                self.assertEqual(info["tdCount"], 5)
                self.assertFalse(info["hasInlineOnclick"])

            # Row 1: HTTPS video URL, ACTIVE
            self.assertTrue(rows_info[0]["hasVideoThumb"])
            self.assertIn("Concealment Detected", rows_info[0]["eventText"])
            self.assertIn("ID: ...9f42c1a8", rows_info[0]["eventText"])
            self.assertEqual(rows_info[0]["cameraText"], "CAM-01")
            self.assertEqual(rows_info[0]["decisionText"], "ACTIVE")
            self.assertFalse(rows_info[0]["buttonDisabled"])
            self.assertIn("Review Video", rows_info[0]["buttonText"])

            # Row 2: Relative / video URL, ARCHIVED
            self.assertTrue(rows_info[1]["hasVideoThumb"])
            self.assertEqual(rows_info[1]["decisionText"], "ARCHIVED")
            self.assertFalse(rows_info[1]["buttonDisabled"])

            # Row 3: null video_url with frame_b64 fallback, short id, null description
            self.assertFalse(rows_info[2]["hasVideoThumb"])
            self.assertTrue(rows_info[2]["hasImgThumb"])
            self.assertIn("ID: ...short", rows_info[2]["eventText"])
            self.assertTrue(rows_info[2]["buttonDisabled"])
            self.assertIn("No Video", rows_info[2]["buttonText"])

            # Row 4: javascript: URL rejected -> movie icon fallback and disabled button
            self.assertFalse(rows_info[3]["hasVideoThumb"])
            self.assertTrue(rows_info[3]["hasMovieFallback"])
            self.assertTrue(rows_info[3]["buttonDisabled"])
            self.assertIn("No Video", rows_info[3]["buttonText"])

            # Clicking Review Video on Row 1 navigates to #view-incident
            page.locator("#history-table-body tr:nth-child(1) button").click()
            self.assertTrue(page.eval_on_selector("#view-incident", "el => el.classList.contains('active')"))
            self.assertTrue(page.eval_on_selector("#incident-empty", "el => el.classList.contains('hidden')"))
            self.assertEqual(
                page.eval_on_selector("#incident-video", "el => el.src"),
                "https://example.supabase.co/storage/v1/object/public/clips/clip1.mp4",
            )
            self.assertEqual(
                page.eval_on_selector("#player-title", "el => el.textContent"),
                "Concealment Detected",
            )

            # Switch back and verify relative / video_url resolves against API_URL
            page.click("#nav-history")
            page.wait_for_selector("#history-table-body tr:nth-child(2) button")
            page.locator("#history-table-body tr:nth-child(2) button").click()
            self.assertTrue(page.eval_on_selector("#view-incident", "el => el.classList.contains('active')"))
            self.assertTrue(
                page.eval_on_selector("#incident-video", "el => el.src").endswith("/recordings/clip2.mp4")
            )

            self.assertEqual(page_errors, [])
        finally:
            context.close()

    def test_status_rows_use_colspan_five_and_filter_history_skips_them(self):
        # Empty state
        context, page, page_errors = self._open_history_page({"alerts": []})
        try:
            page.click("#nav-history")
            page.wait_for_function(
                "() => document.querySelector('#history-table-body td')?.textContent.includes('No cloud alerts found.')"
            )
            status_cell = page.eval_on_selector(
                "#history-table-body tr",
                """tr => ({
                    childCount: tr.children.length,
                    colSpan: tr.children[0].colSpan,
                    text: tr.children[0].textContent.trim(),
                    centered: tr.children[0].classList.contains('text-center'),
                })""",
            )
            self.assertEqual(status_cell["childCount"], 1)
            self.assertEqual(status_cell["colSpan"], 5)
            self.assertEqual(status_cell["text"], "No cloud alerts found.")
            self.assertTrue(status_cell["centered"])

            # filterHistory should keep the single-cell status row visible
            page.fill("#history-search-input", "nonexistent-filter-query")
            page.dispatch_event("#history-search-input", "keyup")
            display = page.eval_on_selector("#history-table-body tr", "tr => tr.style.display")
            self.assertEqual(display, "")
            self.assertEqual(page_errors, [])
        finally:
            context.close()

        # Error state (HTTP 500)
        context, page, page_errors = self._open_history_page({"error": "db down"}, history_status=500)
        try:
            page.click("#nav-history")
            page.wait_for_function(
                "() => document.querySelector('#history-table-body td')?.textContent.includes('Failed to fetch history')"
            )
            col_span = page.eval_on_selector("#history-table-body td", "td => td.colSpan")
            self.assertEqual(col_span, 5)
            self.assertEqual(page_errors, [])
        finally:
            context.close()

    def test_escapes_untrusted_html_payloads_safely(self):
        xss_desc = '<img src=x onerror="window.__xss=1"><script>window.__xss=2</script>"quote"'
        xss_cam = '<svg onload="window.__xss=3">CAM-99</svg>'
        xss_id = '<b onclick="window.__xss=4">12345678</b>'
        payload = {
            "alerts": [
                {
                    "id": xss_id,
                    "camera_id": xss_cam,
                    "description": xss_desc,
                    "video_url": "https://example.supabase.co/clip.mp4",
                    "archived": False,
                }
            ]
        }

        context, page, page_errors = self._open_history_page(payload)
        try:
            page.click("#nav-history")
            page.wait_for_selector("#history-table-body tr td:nth-child(5)")

            self.assertIsNone(page.evaluate("() => window.__xss || null"))
            self.assertEqual(page.locator("#history-table-body script").count(), 0)
            self.assertEqual(page.locator("#history-table-body img").count(), 0)
            self.assertEqual(page.locator("#history-table-body svg").count(), 0)

            event_text = page.locator("#history-table-body tr td:nth-child(2)").text_content()
            cam_text = page.locator("#history-table-body tr td:nth-child(3)").text_content()
            self.assertIn(xss_desc, event_text)
            self.assertIn(xss_cam, cam_text)
            self.assertEqual(page_errors, [])
        finally:
            context.close()


if __name__ == "__main__":
    unittest.main()
