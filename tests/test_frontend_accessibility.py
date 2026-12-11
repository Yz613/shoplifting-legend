from html.parser import HTMLParser
from pathlib import Path
import re
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_HTML = REPO_ROOT / "frontend" / "index.html"

SCRIPT_IMG_TAG_RE = re.compile(r"<img(?=\s|/?>)[^>]*>", re.IGNORECASE | re.DOTALL)
ALT_ATTR_RE = re.compile(r"\balt\s*=", re.IGNORECASE)


class _FrontendImageParser(HTMLParser):
    """Collects static <img> elements and raw <script> bodies from HTML."""

    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.static_imgs = []
        self.script_blocks = []
        self._in_script = False
        self._current_script = []

    def handle_starttag(self, tag, attrs):
        tag_lower = tag.lower()
        if tag_lower == "script":
            self._in_script = True
            self._current_script = []
        elif tag_lower == "img" and not self._in_script:
            self.static_imgs.append(
                {
                    "line": self.getpos()[0],
                    "attrs": {k.lower(): v for k, v in attrs},
                }
            )

    def handle_startendtag(self, tag, attrs):
        if tag.lower() == "img" and not self._in_script:
            self.static_imgs.append(
                {
                    "line": self.getpos()[0],
                    "attrs": {k.lower(): v for k, v in attrs},
                }
            )

    def handle_endtag(self, tag):
        if tag.lower() == "script" and self._in_script:
            self.script_blocks.append("".join(self._current_script))
            self._in_script = False
            self._current_script = []

    def handle_data(self, data):
        if self._in_script:
            self._current_script.append(data)


def find_missing_alt_violations(html_text: str) -> list[str]:
    """Return human-readable violations for any static or script <img> missing alt."""
    parser = _FrontendImageParser()
    parser.feed(html_text)
    parser.close()

    violations = []
    for img in parser.static_imgs:
        attrs = img["attrs"]
        if "alt" not in attrs or attrs["alt"] is None:
            violations.append(
                f"Static <img> at line {img['line']} is missing an alt attribute."
            )

    for block_idx, script in enumerate(parser.script_blocks, start=1):
        for match in SCRIPT_IMG_TAG_RE.finditer(script):
            snippet = match.group(0)
            if not ALT_ATTR_RE.search(snippet):
                violations.append(
                    f"Script block #{block_idx} contains <img> template without alt: {snippet}"
                )

    return violations


class FrontendImageAccessibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html_text = FRONTEND_HTML.read_text(encoding="utf-8")
        cls.parser = _FrontendImageParser()
        cls.parser.feed(cls.html_text)
        cls.parser.close()

    def test_all_static_and_template_img_tags_have_alt_attribute(self):
        self.assertGreaterEqual(
            len(self.parser.static_imgs),
            2,
            "Expected at least two static <img> elements in frontend/index.html",
        )
        violations = find_missing_alt_violations(self.html_text)
        self.assertEqual(
            violations,
            [],
            "Found <img> elements missing alt attributes:\n" + "\n".join(violations),
        )

    def test_sidebar_avatar_is_decorative_without_title(self):
        avatar_imgs = [
            img
            for img in self.parser.static_imgs
            if "lh3.googleusercontent.com" in (img["attrs"].get("src") or "")
        ]
        self.assertEqual(len(avatar_imgs), 1, "Expected sidebar avatar <img> element")
        attrs = avatar_imgs[0]["attrs"]
        self.assertEqual(attrs.get("alt"), "")
        self.assertNotIn("title", attrs)

    def test_video_stream_has_default_descriptive_alt(self):
        stream_imgs = [
            img
            for img in self.parser.static_imgs
            if img["attrs"].get("id") == "video-stream"
        ]
        self.assertEqual(len(stream_imgs), 1, "Expected #video-stream <img> element")
        self.assertEqual(
            stream_imgs[0]["attrs"].get("alt"),
            "Live surveillance video feed",
        )

    def test_dynamic_image_paths_use_shared_accessible_helper(self):
        scripts = "\n".join(self.parser.script_blocks)
        self.assertIn("function renderAccessibleImage(", scripts)
        self.assertIn("function setAccessibleImageAlt(", scripts)
        self.assertIn("function escapeHtmlAttr(", scripts)
        self.assertIn("function formatAlertImageAlt(", scripts)
        # Ensure dynamic renderers route through the shared helper
        self.assertGreaterEqual(scripts.count("renderAccessibleImage("), 3)
        self.assertGreaterEqual(scripts.count("setAccessibleImageAlt("), 3)

    def test_guard_detects_missing_alt_in_static_and_template_markup(self):
        bad_static = '<html><body><img src="/a.jpg" /></body></html>'
        self.assertEqual(len(find_missing_alt_violations(bad_static)), 1)

        bad_template = (
            '<html><body><script>'
            'const el = `<img src="data:image/jpeg;base64,${b64}" class="thumb" />`;'
            '</script></body></html>'
        )
        self.assertEqual(len(find_missing_alt_violations(bad_template)), 1)

        good_markup = (
            '<html><body>'
            '<img src="/decor.png" alt="" />'
            '<script>const el = `<img src="${u}" alt="${a}" />`;</script>'
            '</body></html>'
        )
        self.assertEqual(find_missing_alt_violations(good_markup), [])


if __name__ == "__main__":
    unittest.main()
