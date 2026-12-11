import asyncio
import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


class ArchiveBroadcastTests(unittest.TestCase):
    def test_archive_alert_broadcasts_single_alert_event(self):
        repo_root = Path(__file__).resolve().parent.parent
        backend_dir = str(repo_root / "backend")

        stubs = {}
        for mod_name in [
            "cv2",
            "numpy",
            "itsdangerous",
            "authlib",
            "authlib.integrations",
            "authlib.integrations.starlette_client",
            "dotenv",
            "uvicorn",
            "uvicorn.middleware",
            "uvicorn.middleware.proxy_headers",
            "alert_manager",
            "detector",
            "runtime_config",
        ]:
            if mod_name not in sys.modules:
                try:
                    importlib.import_module(mod_name)
                except ImportError:
                    stubs[mod_name] = types.ModuleType(mod_name)

        if "itsdangerous" in stubs:
            class _DummyBadTimeSignature(Exception):
                pass

            class _DummyTimestampSigner:
                def __init__(self, *args, **kwargs):
                    pass

            stubs["itsdangerous"].BadTimeSignature = _DummyBadTimeSignature
            stubs["itsdangerous"].TimestampSigner = _DummyTimestampSigner
            stubs["itsdangerous.exc"] = types.ModuleType("itsdangerous.exc")
            stubs["itsdangerous.exc"].BadSignature = Exception

        if "authlib.integrations.starlette_client" in stubs:
            class _DummyOAuth:
                def register(self, *args, **kwargs):
                    pass

            stubs["authlib.integrations.starlette_client"].OAuth = _DummyOAuth

        if "dotenv" in stubs:
            stubs["dotenv"].load_dotenv = lambda *args, **kwargs: None

        if "uvicorn.middleware.proxy_headers" in stubs:
            class _PassthroughMiddleware:
                def __init__(self, app, **kwargs):
                    self.app = app

                async def __call__(self, scope, receive, send):
                    await self.app(scope, receive, send)

            stubs["uvicorn.middleware.proxy_headers"].ProxyHeadersMiddleware = _PassthroughMiddleware

        if "alert_manager" in stubs:
            class _DummyAlertManager:
                def __init__(self):
                    self.archived_ids = []

                def register_callback(self, cb):
                    pass

                def archive_alert(self, alert_id):
                    self.archived_ids.append(alert_id)
                    return True

                @property
                def total_count(self):
                    return 0

            stubs["alert_manager"].AlertManager = _DummyAlertManager

        if "detector" in stubs:
            stubs["detector"].Detector = MagicMock

        if "runtime_config" in stubs:
            stubs["runtime_config"].load_runtime_config = MagicMock()

        added_path = False
        if backend_dir not in sys.path:
            sys.path.insert(0, backend_dir)
            added_path = True

        try:
            with patch.dict(sys.modules, stubs):
                sys.modules.pop("app", None)
                backend_app = importlib.import_module("app")

                captured = []
                with patch.object(backend_app, "_schedule_broadcast", side_effect=captured.append):
                    with patch.object(backend_app.alert_manager, "archive_alert", return_value=True):
                        resp = asyncio.run(backend_app.archive_alert("alert-123", user={"email": "op@example.com"}))

                self.assertEqual(resp.status_code, 200)
                self.assertEqual(captured, [{"type": "alert_archived", "alert_id": "alert-123"}])
        finally:
            sys.modules.pop("app", None)
            if added_path:
                sys.path.remove(backend_dir)


if __name__ == "__main__":
    unittest.main()
