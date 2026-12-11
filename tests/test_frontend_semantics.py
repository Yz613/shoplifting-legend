from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
import re
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
INDEX_HTML = REPO_ROOT / "frontend" / "index.html"

VOID_ELEMENTS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}


@dataclass
class Node:
    tag: str
    attrs: dict[str, str | None]
    children: list["Node"] = field(default_factory=list)
    text_parts: list[str] = field(default_factory=list)
    parent: "Node | None" = None

    @property
    def classes(self) -> set[str]:
        raw = self.attrs.get("class") or ""
        return set(raw.split())

    @property
    def text(self) -> str:
        parts = list(self.text_parts)
        for child in self.children:
            parts.append(child.text)
        return " ".join(" ".join(parts).split())

    def iter_descendants(self):
        for child in self.children:
            yield child
            yield from child.iter_descendants()


class DOMTreeBuilder(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node(tag="document", attrs={})
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag=tag.lower(), attrs=dict(attrs), parent=self.stack[-1])
        self.stack[-1].children.append(node)
        if node.tag not in VOID_ELEMENTS:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        node = Node(tag=tag.lower(), attrs=dict(attrs), parent=self.stack[-1])
        self.stack[-1].children.append(node)

    def handle_endtag(self, tag):
        tag_lower = tag.lower()
        for idx in range(len(self.stack) - 1, 0, -1):
            if self.stack[idx].tag == tag_lower:
                del self.stack[idx:]
                break

    def handle_data(self, data):
        if self.stack:
            self.stack[-1].text_parts.append(data)


def parse_index_html() -> tuple[str, Node]:
    html_text = INDEX_HTML.read_text(encoding="utf-8")
    parser = DOMTreeBuilder()
    parser.feed(html_text)
    parser.close()
    return html_text, parser.root


class FrontendSemanticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html_text, cls.root = parse_index_html()
        cls.all_nodes = list(cls.root.iter_descendants())
        cls.nodes_by_id = {
            node.attrs["id"]: node
            for node in cls.all_nodes
            if node.attrs.get("id")
        }

    def _accessible_name(self, node: Node) -> str:
        aria_label = (node.attrs.get("aria-label") or "").strip()
        if aria_label:
            return aria_label
        labelledby = (node.attrs.get("aria-labelledby") or "").strip()
        if labelledby:
            labels = []
            for ref_id in labelledby.split():
                target = self.nodes_by_id.get(ref_id)
                self.assertIsNotNone(
                    target,
                    f"<{node.tag}> aria-labelledby references missing id '{ref_id}'",
                )
                labels.append(target.text)
            return " ".join(part for part in labels if part).strip()
        return ""

    def test_landmarks_are_labeled_with_unique_names(self):
        asides = [n for n in self.all_nodes if n.tag == "aside"]
        navs = [n for n in self.all_nodes if n.tag == "nav"]

        self.assertEqual(len(asides), 3, "Expected 3 <aside> landmarks")
        self.assertEqual(len(navs), 1, "Expected 1 <nav> landmark")

        aside_names = [self._accessible_name(a) for a in asides]
        for name in aside_names:
            self.assertTrue(name, "Every <aside> must have an accessible label")
        self.assertEqual(
            len(set(aside_names)),
            len(aside_names),
            f"<aside> landmark labels must be unique, got {aside_names}",
        )

        nav_name = self._accessible_name(navs[0])
        self.assertEqual(nav_name, "Primary")

        self.assertEqual(asides[0].attrs.get("aria-label"), "Application sidebar")
        self.assertEqual(asides[1].attrs.get("aria-labelledby"), "alerts-feed-heading")
        self.assertEqual(asides[2].attrs.get("aria-labelledby"), "saved-clips-heading")

    def test_initial_view_visibility_and_single_visible_main_and_h1(self):
        views = [n for n in self.all_nodes if "app-view" in n.classes]
        view_ids = [v.attrs.get("id") for v in views]
        self.assertEqual(view_ids, ["view-live", "view-incident", "view-history"])

        visible_views = [v for v in views if "hidden" not in v.attrs]
        self.assertEqual([v.attrs.get("id") for v in visible_views], ["view-live"])
        self.assertIn("active", visible_views[0].classes)

        for inactive_id in ("view-incident", "view-history"):
            view = self.nodes_by_id[inactive_id]
            self.assertIn("hidden", view.attrs, f"{inactive_id} must start with hidden attribute")
            self.assertNotIn("active", view.classes)

    def test_each_view_has_one_main_one_h1_and_valid_heading_order(self):
        for view_id in ("view-live", "view-incident", "view-history"):
            view = self.nodes_by_id[view_id]
            descendants = list(view.iter_descendants())

            mains = [n for n in descendants if n.tag == "main"]
            self.assertEqual(
                len(mains),
                1,
                f"{view_id} must contain exactly 1 <main>, found {len(mains)}",
            )

            headings = [
                n for n in descendants if n.tag in {"h1", "h2", "h3", "h4", "h5", "h6"}
            ]
            h1s = [h for h in headings if h.tag == "h1"]
            self.assertEqual(
                len(h1s),
                1,
                f"{view_id} must contain exactly 1 <h1>, found {len(h1s)}",
            )
            self.assertEqual(
                headings[0].tag,
                "h1",
                f"{view_id} must begin its heading hierarchy with <h1>",
            )

            prev_level = 1
            for heading in headings[1:]:
                level = int(heading.tag[1])
                self.assertLessEqual(
                    level,
                    prev_level + 1,
                    f"{view_id} skips heading level from h{prev_level} to h{level} ({heading.text})",
                )
                prev_level = level

    def test_history_table_has_caption_and_scoped_headers(self):
        history_view = self.nodes_by_id["view-history"]
        tables = [n for n in history_view.iter_descendants() if n.tag == "table"]
        self.assertEqual(len(tables), 1, "view-history must contain 1 <table>")

        table = tables[0]
        captions = [n for n in table.iter_descendants() if n.tag == "caption"]
        self.assertEqual(len(captions), 1, "History table must include a <caption>")
        self.assertIn("sr-only", captions[0].classes)
        self.assertTrue(captions[0].text)

        all_ths = [n for n in self.all_nodes if n.tag == "th"]
        self.assertEqual(len(all_ths), 5, "Expected 5 <th> column headers")
        unscoped = [th.text for th in all_ths if th.attrs.get("scope") != "col"]
        self.assertEqual(
            unscoped,
            [],
            f"All <th> elements must have scope='col'; unscoped: {unscoped}",
        )

    def test_nav_switch_synchronizes_hidden_attribute(self):
        start_match = re.search(r"function\s+navSwitch\s*\([^)]*\)\s*\{", self.html_text)
        self.assertIsNotNone(start_match, "navSwitch function not found in frontend/index.html")
        idx = start_match.end()
        depth = 1
        while idx < len(self.html_text) and depth > 0:
            ch = self.html_text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            idx += 1
        self.assertEqual(depth, 0, "Unbalanced braces in navSwitch")
        body = self.html_text[start_match.end():idx - 1]
        self.assertIn(".hidden = true", body)
        self.assertIn(".hidden = false", body)


if __name__ == "__main__":
    unittest.main()
