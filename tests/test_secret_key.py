import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
START_SCRIPT = REPO_ROOT / "start.sh"

# Helper snippet executed inside a clean subprocess so backend/app.py runs
# module-level startup validation in complete isolation.
_IMPORT_BOOTSTRAP = """
import importlib.util
import sys
import types

# Only stub heavy ML modules when running outside full ML dependency installs
# (e.g. lightweight local environments); full CI installs all requirements.
if importlib.util.find_spec("torch") is None:
    detector_stub = types.ModuleType("detector")
    class _StubDetector:
        pass
    detector_stub.Detector = _StubDetector
    sys.modules["detector"] = detector_stub

import app
"""


def _run_app_import(env_overrides, extra_code=""):
    env = os.environ.copy()
    env.pop("SECRET_KEY", None)
    for key, value in env_overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    env["PYTHONPATH"] = str(BACKEND_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    script = _IMPORT_BOOTSTRAP + "\n" + extra_code
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(BACKEND_DIR),
        env=env,
        capture_output=True,
        text=True,
    )


class SecretKeyStartupTests(unittest.TestCase):
    def test_startup_fails_when_secret_key_is_unset(self):
        result = _run_app_import({})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("RuntimeError", result.stderr)
        self.assertIn("SECRET_KEY", result.stderr)

    def test_startup_fails_when_secret_key_is_empty(self):
        result = _run_app_import({"SECRET_KEY": ""})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("RuntimeError", result.stderr)
        self.assertIn("SECRET_KEY", result.stderr)

    def test_startup_fails_when_secret_key_is_whitespace_only(self):
        result = _run_app_import({"SECRET_KEY": "   \t\n   "})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("RuntimeError", result.stderr)
        self.assertIn("SECRET_KEY", result.stderr)

    def test_startup_fails_when_secret_key_is_too_short(self):
        result = _run_app_import({"SECRET_KEY": "a" * 31})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("RuntimeError", result.stderr)
        self.assertIn("SECRET_KEY", result.stderr)

    def test_startup_fails_when_padded_secret_key_is_too_short(self):
        result = _run_app_import({"SECRET_KEY": "   " + ("a" * 31) + "   "})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("RuntimeError", result.stderr)
        self.assertIn("SECRET_KEY", result.stderr)

    def test_startup_succeeds_with_32_char_secret_and_rejects_forged_cookies(self):
        valid_secret = "s" * 32
        check_code = f"""
import base64
import json
from fastapi.testclient import TestClient
from itsdangerous import TimestampSigner

client = TestClient(app.app)

# 1. Unauthenticated request must be rejected with 401
resp_unauth = client.get("/api/stats")
assert resp_unauth.status_code == 401, f"Expected 401 unauth, got {{resp_unauth.status_code}}"

# 2. Forged cookie signed with the legacy fallback secret must be rejected with 401
payload = {{"user": {{"email": "verify-test@example.invalid"}}}}
encoded = base64.b64encode(json.dumps(payload).encode("utf-8"))
forged_cookie = TimestampSigner("fallback_secret_12345").sign(encoded).decode("utf-8")
resp_forged = client.get("/api/stats", cookies={{"session": forged_cookie}})
assert resp_forged.status_code == 401, f"Expected 401 forged, got {{resp_forged.status_code}}"

# 3. Forged cookie signed with another arbitrary strong secret must be rejected with 401
other_cookie = TimestampSigner("x" * 32).sign(encoded).decode("utf-8")
resp_other = client.get("/api/stats", cookies={{"session": other_cookie}})
assert resp_other.status_code == 401, f"Expected 401 wrong key, got {{resp_other.status_code}}"

# 4. Cookie signed with the configured SECRET_KEY must succeed with 200
valid_cookie = TimestampSigner({valid_secret!r}).sign(encoded).decode("utf-8")
resp_valid = client.get("/api/stats", cookies={{"session": valid_cookie}})
assert resp_valid.status_code == 200, f"Expected 200 valid, got {{resp_valid.status_code}}"
print("ALL_CHECKS_PASSED")
"""
        result = _run_app_import({"SECRET_KEY": valid_secret}, extra_code=check_code)
        self.assertEqual(
            result.returncode,
            0,
            f"Expected startup and HTTP checks to succeed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )
        self.assertIn("ALL_CHECKS_PASSED", result.stdout)

    def test_start_script_fails_when_secret_key_missing_or_short(self):
        for env_val in (None, "", "   ", "too_short_secret"):
            env = os.environ.copy()
            if env_val is None:
                env.pop("SECRET_KEY", None)
            else:
                env["SECRET_KEY"] = env_val
            result = subprocess.run(
                ["bash", str(START_SCRIPT)],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0, f"start.sh should fail for SECRET_KEY={env_val!r}")
            combined = result.stdout + result.stderr
            self.assertIn("SECRET_KEY", combined)
            self.assertIn("secrets.token_hex(32)", combined)


if __name__ == "__main__":
    unittest.main()
