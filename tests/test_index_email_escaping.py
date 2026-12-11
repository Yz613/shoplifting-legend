import base64
import importlib.util
import json
import os
import re
import sys
import types
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from itsdangerous import TimestampSigner


def _load_backend_app():
    backend_dir = str(Path(__file__).resolve().parent.parent / "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)

    # Allow importing backend/app.py in minimal environments where heavy CV/ML
    # dependencies are not installed, while using real modules when available.
    fallback_attrs = {
        "numpy": {"ndarray": object},
        "cv2": {"VideoWriter": object},
        "torch": {},
    }
    for mod_name, attrs in fallback_attrs.items():
        if mod_name not in sys.modules and importlib.util.find_spec(mod_name) is None:
            stub = types.ModuleType(mod_name)
            for attr_name, attr_val in attrs.items():
                setattr(stub, attr_name, attr_val)
            sys.modules[mod_name] = stub

    import app as backend_app

    return backend_app.app


def _make_session_cookie(session_data: dict) -> str:
    secret_key = os.environ.get("SECRET_KEY", "fallback_secret_12345")
    payload = base64.b64encode(json.dumps(session_data).encode("utf-8"))
    return TimestampSigner(secret_key).sign(payload).decode("utf-8")


class IndexEmailEscapingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = _load_backend_app()
        cls.client = TestClient(cls.app)

    def _get_index_with_user(self, user: dict):
        cookie = _make_session_cookie({"user": user})
        return self.client.get("/", headers={"cookie": f"session={cookie}"}, follow_redirects=False)

    def test_unauthenticated_index_redirects_to_login(self):
        resp = self.client.get("/", follow_redirects=False)
        self.assertEqual(resp.status_code, 307)
        self.assertEqual(resp.headers["location"], "/login")

    def test_standard_email_is_serialized_as_js_string(self):
        email = "alice@example.com"
        resp = self._get_index_with_user({"email": email})
        self.assertEqual(resp.status_code, 200)
        self.assertIn(
            '<script>window.USER_EMAIL = "alice@example.com";</script></head>',
            resp.text,
        )

    def test_single_quote_email_cannot_break_out_of_script_literal(self):
        inert_email = "test'marker@example.invalid"
        resp = self._get_index_with_user({"email": inert_email})
        self.assertEqual(resp.status_code, 200)

        vulnerable_snippet = f"window.USER_EMAIL = '{inert_email}';"
        self.assertNotIn(vulnerable_snippet, resp.text)

        match = re.search(
            r"<script>window\.USER_EMAIL = (.*?);</script></head>",
            resp.text,
        )
        self.assertIsNotNone(match, "Expected injected USER_EMAIL script before </head>")
        self.assertEqual(json.loads(match.group(1)), inert_email)

    def test_closing_script_tag_and_special_chars_are_escaped(self):
        payload_email = 'test"quote\\slash\n</script><script>alert(1)</script>&x=1'
        resp = self._get_index_with_user({"email": payload_email})
        self.assertEqual(resp.status_code, 200)

        match = re.search(
            r"<script>window\.USER_EMAIL = (.*?);</script></head>",
            resp.text,
        )
        self.assertIsNotNone(match, "Expected injected USER_EMAIL script before </head>")
        js_literal = match.group(1)

        # No raw HTML/script tag characters may appear inside the injected JS literal.
        self.assertNotIn("</script>", js_literal.lower())
        self.assertNotIn("<", js_literal)
        self.assertNotIn(">", js_literal)
        self.assertNotIn("&", js_literal)
        self.assertIn("\\u003c/script\\u003e", js_literal)

        # Decoding the JSON literal reproduces the exact original email string.
        self.assertEqual(json.loads(js_literal), payload_email)

    def test_none_or_missing_email_serializes_to_empty_string(self):
        for user in ({"email": None}, {"name": "No Email"}):
            with self.subTest(user=user):
                resp = self._get_index_with_user(user)
                self.assertEqual(resp.status_code, 200)
                self.assertNotIn("window.USER_EMAIL = 'None';", resp.text)
                self.assertIn('<script>window.USER_EMAIL = "";</script></head>', resp.text)


if __name__ == "__main__":
    unittest.main()
