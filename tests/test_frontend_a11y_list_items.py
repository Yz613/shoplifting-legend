import pathlib
import re
import unittest

INDEX_HTML = pathlib.Path(__file__).resolve().parent.parent / "frontend" / "index.html"


class FrontendA11yListItemsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = INDEX_HTML.read_text(encoding="utf-8")

    def test_semantic_ul_containers_present(self):
        self.assertRegex(self.html, r'<ul\b[^>]*\bid="alerts-list"')
        self.assertRegex(self.html, r'<ul\b[^>]*\bid="recordings-list"')
        self.assertNotRegex(self.html, r'<div\b[^>]*\bid="alerts-list"')
        self.assertNotRegex(self.html, r'<div\b[^>]*\bid="recordings-list"')

    def test_shared_interactive_list_item_helper(self):
        self.assertIn("function createInteractiveListItem(", self.html)
        self.assertIn("document.createElement('li')", self.html)
        self.assertIn("document.createElement('button')", self.html)
        self.assertIn("button.type = 'button'", self.html)
        self.assertIn("DOMPurify.sanitize(html)", self.html)

    def test_both_lists_use_shared_helper(self):
        add_alert_match = re.search(
            r"function addLiveAlert\([\s\S]*?\n\s{8}\}", self.html
        )
        self.assertIsNotNone(add_alert_match)
        self.assertIn("createInteractiveListItem(", add_alert_match.group(0))
        self.assertNotIn("document.createElement('div')", add_alert_match.group(0))

        fetch_rec_match = re.search(
            r"async function fetchRecordings\([\s\S]*?\n\s{8}\}", self.html
        )
        self.assertIsNotNone(fetch_rec_match)
        self.assertIn("createInteractiveListItem(", fetch_rec_match.group(0))
        self.assertNotIn("document.createElement('div')", fetch_rec_match.group(0))

    def test_focus_visible_and_aria_attributes(self):
        self.assertIn(".interactive-list-btn:focus-visible", self.html)
        self.assertIn("aria-hidden=\"true\">chevron_right<", self.html)
        self.assertIn("aria-hidden=\"true\">movie<", self.html)
        self.assertIn("setAttribute('aria-current', 'true')", self.html)
        self.assertRegex(self.html, r'id="player-title"[^>]*tabindex="-1"')
        self.assertIn("playerTitle.focus()", self.html)


if __name__ == "__main__":
    unittest.main()
