import http.server
import json
import socketserver
import threading
import unittest
from html.parser import HTMLParser
from pathlib import Path

try:
    from playwright.sync_api import sync_playwright

    PLAYWRIGHT_AVAILABLE = True
except Exception:
    PLAYWRIGHT_AVAILABLE = False

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = REPO_ROOT / "frontend"
INDEX_HTML = FRONTEND_DIR / "index.html"


class _ElementLookupParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.elements_by_id = {}

    def handle_starttag(self, tag, attrs):
        attr_dict = dict(attrs)
        el_id = attr_dict.get("id")
        if el_id:
            self.elements_by_id[el_id] = {"tag": tag, "attrs": attr_dict}


class ZoneCanvasAriaMarkupTests(unittest.TestCase):
    """Static markup assertions that always run even without a browser."""

    @classmethod
    def setUpClass(cls):
        html = INDEX_HTML.read_text(encoding="utf-8")
        parser = _ElementLookupParser()
        parser.feed(html)
        cls.elements = parser.elements_by_id

    def test_draw_zone_button_has_aria_pressed(self):
        btn = self.elements.get("btn-draw-zone")
        self.assertIsNotNone(btn)
        self.assertEqual(btn["attrs"].get("aria-pressed"), "false")
        self.assertEqual(btn["attrs"].get("type"), "button")

    def test_zone_canvas_has_application_role_label_and_describedby(self):
        canvas = self.elements.get("zone-canvas")
        self.assertIsNotNone(canvas)
        self.assertEqual(canvas["attrs"].get("role"), "application")
        self.assertEqual(canvas["attrs"].get("aria-label"), "Custom zone drawing canvas")
        self.assertEqual(canvas["attrs"].get("aria-describedby"), "zone-draw-instructions")
        self.assertEqual(canvas["attrs"].get("tabindex"), "-1")
        self.assertIn("focus:ring-2", canvas["attrs"].get("class", ""))

    def test_instruction_bar_and_live_status_exist(self):
        instructions = self.elements.get("zone-draw-instructions")
        self.assertIsNotNone(instructions)
        for btn_id in ("btn-zone-undo", "btn-zone-save", "btn-zone-cancel"):
            self.assertIn(btn_id, self.elements)
            self.assertEqual(self.elements[btn_id]["attrs"].get("type"), "button")

        status = self.elements.get("zone-draw-status")
        self.assertIsNotNone(status)
        self.assertEqual(status["attrs"].get("aria-live"), "polite")
        self.assertEqual(status["attrs"].get("role"), "status")


class _MockZoneServer:
    """Serves frontend/ and records /api/zones POST and DELETE requests."""

    def __init__(self):
        self.zone_posts = []
        self.zone_deletes = 0
        self._httpd = None
        self._thread = None
        self.port = None

    def start(self):
        server_state = self

        class Handler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

            def log_message(self, format, *args):
                pass

            def _send_json(self, payload, status=200):
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.startswith("/api/stats"):
                    self._send_json({"running": True, "source": "TEST_FEED"})
                elif self.path.startswith("/api/alerts"):
                    self._send_json([])
                elif self.path.startswith("/api/recordings"):
                    self._send_json([])
                else:
                    super().do_GET()

            def do_POST(self):
                if self.path.startswith("/api/zones"):
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length).decode("utf-8")
                    data = json.loads(raw) if raw else {}
                    server_state.zone_posts.append(data)
                    self._send_json({"status": "ok", "zone": data.get("zone")})
                else:
                    self._send_json({"status": "ok"})

            def do_DELETE(self):
                if self.path.startswith("/api/zones"):
                    server_state.zone_deletes += 1
                    self._send_json({"status": "ok"})
                else:
                    self._send_json({"status": "ok"})

        class ReusableTCPServer(socketserver.TCPServer):
            allow_reuse_address = True

        self._httpd = ReusableTCPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread:
            self._thread.join(timeout=2)


@unittest.skipUnless(PLAYWRIGHT_AVAILABLE, "playwright is required for browser keyboard tests")
class ZoneCanvasKeyboardInteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = _MockZoneServer()
        cls.server.start()
        cls.playwright = sync_playwright().start()
        cls.browser = cls.playwright.chromium.launch(headless=True)

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.playwright.stop()
        cls.server.stop()

    def setUp(self):
        self.server.zone_posts.clear()
        self.server.zone_deletes = 0
        self.context = self.browser.new_context(viewport={"width": 1280, "height": 800})
        self.page = self.context.new_page()

        # Block external CDN requests so tests stay fast and offline-safe
        def _route_filter(route):
            url = route.request.url
            if url.startswith(f"http://127.0.0.1:{self.server.port}") or url.startswith("data:"):
                route.continue_()
            else:
                route.abort()

        self.page.route("**/*", _route_filter)
        self.page.goto(f"http://127.0.0.1:{self.server.port}/index.html", wait_until="domcontentloaded")

        # Simulate active video feed with deterministic canvas layout dimensions
        self.page.add_style_tag(content=".hidden { display: none !important; }")
        self.page.evaluate(
            """() => {
                window.API_URL = '';
                document.getElementById('video-empty').classList.add('hidden');
                document.getElementById('hud-elements').classList.remove('hidden');
                const container = document.getElementById('video-container');
                container.style.position = 'relative';
                container.style.width = '800px';
                container.style.height = '500px';
                const canvas = document.getElementById('zone-canvas');
                canvas.style.position = 'absolute';
                canvas.style.inset = '0';
                canvas.style.width = '800px';
                canvas.style.height = '500px';
            }"""
        )

    def tearDown(self):
        self.context.close()

    def _enter_draw_mode_by_keyboard(self):
        btn = self.page.locator("#btn-draw-zone")
        btn.focus()
        self.page.keyboard.press("Enter")

    def test_aria_pressed_focus_transfer_and_escape_cancel(self):
        btn = self.page.locator("#btn-draw-zone")
        canvas = self.page.locator("#zone-canvas")
        instructions = self.page.locator("#zone-draw-instructions")

        self.assertEqual(btn.get_attribute("aria-pressed"), "false")
        self.assertEqual(canvas.get_attribute("tabindex"), "-1")
        self.assertIn("hidden", instructions.get_attribute("class") or "")

        self._enter_draw_mode_by_keyboard()

        self.assertEqual(btn.get_attribute("aria-pressed"), "true")
        self.assertEqual(canvas.get_attribute("tabindex"), "0")
        self.assertEqual(self.page.evaluate("() => document.activeElement.id"), "zone-canvas")
        self.assertNotIn("hidden", instructions.get_attribute("class") or "")

        # Place two points, then cancel with Escape: must NOT send DELETE /api/zones
        self.page.keyboard.press("Enter")
        self.page.keyboard.press("Shift+ArrowRight")
        self.page.keyboard.press("Enter")
        self.page.keyboard.press("Escape")

        self.assertEqual(btn.get_attribute("aria-pressed"), "false")
        self.assertEqual(canvas.get_attribute("tabindex"), "-1")
        self.assertEqual(self.page.evaluate("() => document.activeElement.id"), "btn-draw-zone")
        self.assertIn("hidden", instructions.get_attribute("class") or "")
        self.assertEqual(self.server.zone_deletes, 0)
        self.assertEqual(len(self.server.zone_posts), 0)
        self.assertIn("cancelled", self.page.locator("#zone-draw-status").text_content().lower())

    def test_arrow_movement_and_edge_clamping(self):
        self._enter_draw_mode_by_keyboard()

        cursor = self.page.evaluate("() => ({ ...keyboardCursor, w: document.getElementById('zone-canvas').width, h: document.getElementById('zone-canvas').height })")
        self.assertEqual(cursor["x"], round(cursor["w"] / 2))
        self.assertEqual(cursor["y"], round(cursor["h"] / 2))

        self.page.keyboard.press("ArrowRight")
        after_right = self.page.evaluate("() => ({ ...keyboardCursor })")
        self.assertEqual(after_right["x"], cursor["x"] + 10)
        self.assertEqual(after_right["y"], cursor["y"])

        self.page.keyboard.press("Shift+ArrowDown")
        after_fast_down = self.page.evaluate("() => ({ ...keyboardCursor })")
        self.assertEqual(after_fast_down["x"], cursor["x"] + 10)
        self.assertEqual(after_fast_down["y"], cursor["y"] + 40)

        # Clamp at top-left (0, 0)
        for _ in range(30):
            self.page.keyboard.press("Shift+ArrowLeft")
            self.page.keyboard.press("Shift+ArrowUp")
        top_left = self.page.evaluate("() => ({ ...keyboardCursor })")
        self.assertEqual(top_left, {"x": 0, "y": 0})

        # Clamp at bottom-right (w, h)
        for _ in range(30):
            self.page.keyboard.press("Shift+ArrowRight")
            self.page.keyboard.press("Shift+ArrowDown")
        bottom_right = self.page.evaluate("() => ({ ...keyboardCursor })")
        self.assertEqual(bottom_right["x"], cursor["w"])
        self.assertEqual(bottom_right["y"], cursor["h"])

    def test_keyboard_draw_undo_tab_and_save_three_point_polygon(self):
        self._enter_draw_mode_by_keyboard()

        # Point 1 via Enter
        self.page.keyboard.press("Enter")
        self.assertEqual(self.page.locator("#zone-point-count").text_content(), "1 point")
        self.assertIn("Point 1 placed at", self.page.locator("#zone-draw-status").text_content())

        # Move & Point 2 via Space
        self.page.keyboard.press("Shift+ArrowRight")
        self.page.keyboard.press("Shift+ArrowRight")
        self.page.keyboard.press("Space")
        self.assertEqual(self.page.locator("#zone-point-count").text_content(), "2 points")

        # Undo via Backspace
        self.page.keyboard.press("Backspace")
        self.assertEqual(self.page.locator("#zone-point-count").text_content(), "1 point")
        self.assertIn("Removed last point", self.page.locator("#zone-draw-status").text_content())

        # Re-place Point 2 and add Point 3
        self.page.keyboard.press("Enter")
        self.page.keyboard.press("Shift+ArrowDown")
        self.page.keyboard.press("Shift+ArrowDown")
        self.page.keyboard.press("Shift+ArrowLeft")
        self.page.keyboard.press("Enter")
        self.assertEqual(self.page.locator("#zone-point-count").text_content(), "3 points")
        self.assertFalse(self.page.locator("#btn-zone-save").is_disabled())

        # Tab freely from canvas to overlay buttons (no keyboard trap)
        self.page.keyboard.press("Tab")
        self.assertEqual(self.page.evaluate("() => document.activeElement.id"), "btn-zone-undo")
        self.page.keyboard.press("Tab")
        self.assertEqual(self.page.evaluate("() => document.activeElement.id"), "btn-zone-save")

        # Save by keyboard alone
        self.page.keyboard.press("Enter")
        self.page.wait_for_function(
            "() => document.getElementById('zone-draw-status').textContent.includes('Zone saved')"
        )

        self.assertEqual(len(self.server.zone_posts), 1)
        zone = self.server.zone_posts[0]["zone"]
        self.assertEqual(len(zone), 3)
        for pt in zone:
            self.assertGreaterEqual(pt["x"], 0.0)
            self.assertLessEqual(pt["x"], 1.0)
            self.assertGreaterEqual(pt["y"], 0.0)
            self.assertLessEqual(pt["y"], 1.0)

        self.assertEqual(self.page.locator("#btn-draw-zone").get_attribute("aria-pressed"), "false")
        self.assertEqual(self.page.locator("#zone-canvas").get_attribute("tabindex"), "-1")
        self.assertEqual(self.page.evaluate("() => document.activeElement.id"), "btn-draw-zone")

    def test_pointer_click_workflow_remains_intact(self):
        self.page.locator("#btn-draw-zone").click()
        canvas = self.page.locator("#zone-canvas")
        box = canvas.bounding_box()
        self.page.mouse.click(box["x"] + 100, box["y"] + 100)
        self.page.mouse.click(box["x"] + 300, box["y"] + 100)
        self.page.mouse.click(box["x"] + 200, box["y"] + 260)
        self.assertEqual(self.page.locator("#zone-point-count").text_content(), "3 points")

        self.page.locator("#btn-draw-zone").click()
        self.page.wait_for_function(
            "() => document.getElementById('zone-draw-status').textContent.includes('Zone saved')"
        )
        self.assertEqual(len(self.server.zone_posts), 1)
        self.assertEqual(len(self.server.zone_posts[0]["zone"]), 3)


if __name__ == "__main__":
    unittest.main()
