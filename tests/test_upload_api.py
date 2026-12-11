import asyncio
import importlib
import importlib.util
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from fastapi import HTTPException, UploadFile
from fastapi.testclient import TestClient


def _load_backend_app():
    repo_root = Path(__file__).resolve().parent.parent
    backend_dir = str(repo_root / "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)

    if "app" in sys.modules:
        return sys.modules["app"]

    # Provide lightweight stubs only when heavy CV/ML dependencies are not installed
    # in the local environment (CI installs backend/requirements.txt in full).
    has_cv2 = "cv2" in sys.modules or importlib.util.find_spec("cv2") is not None
    has_numpy = "numpy" in sys.modules or importlib.util.find_spec("numpy") is not None
    has_torch = "torch" in sys.modules or importlib.util.find_spec("torch") is not None

    if not has_cv2:
        sys.modules["cv2"] = types.ModuleType("cv2")

    if not has_numpy:
        sys.modules["numpy"] = types.ModuleType("numpy")

    if not has_cv2 or not has_torch:
        if "alert_manager" not in sys.modules:
            am_mod = types.ModuleType("alert_manager")

            class _StubAlertManager:
                total_count = 0

                def register_callback(self, cb):
                    pass

            am_mod.AlertManager = _StubAlertManager
            sys.modules["alert_manager"] = am_mod

        if "detector" not in sys.modules:
            det_mod = types.ModuleType("detector")

            class _StubDetector:
                pass

            det_mod.Detector = _StubDetector
            sys.modules["detector"] = det_mod

    return importlib.import_module("app")


backend_app = _load_backend_app()


class UploadApiTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.uploads_dir = Path(self.tmpdir.name) / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

        backend_app.app.dependency_overrides[backend_app.require_auth] = lambda: {
            "email": "tester@example.com"
        }
        self.uploads_patch = mock.patch.object(backend_app, "UPLOADS_DIR", self.uploads_dir)
        self.detector_patch = mock.patch.object(backend_app, "start_detector")
        self.uploads_patch.start()
        self.mock_start_detector = self.detector_patch.start()

        self.client = TestClient(backend_app.app)

    def tearDown(self):
        self.detector_patch.stop()
        self.uploads_patch.stop()
        backend_app.app.dependency_overrides.clear()
        self.tmpdir.cleanup()

    def _post_upload(self, filename: str, content_type: str, data: bytes):
        return self.client.post(
            "/api/upload",
            files={"file": (filename, io.BytesIO(data), content_type)},
        )

    def test_dot_and_dotdot_filenames_rejected_without_leaking_paths(self):
        for bad_name in (".", "..", "..."):
            res = self._post_upload(bad_name, "text/plain", b"inert-probe")
            self.assertNotEqual(res.status_code, 500)
            self.assertGreaterEqual(res.status_code, 400)
            self.assertLess(res.status_code, 500)
            self.assertNotIn(str(self.uploads_dir), res.text)
            self.assertEqual(list(self.uploads_dir.iterdir()), [])
        self.mock_start_detector.assert_not_called()

    def test_missing_filename_rejected_with_400(self):
        # Empty filename via multipart request returns 4xx and writes nothing.
        res = self._post_upload("", "video/mp4", b"fake-video")
        self.assertGreaterEqual(res.status_code, 400)
        self.assertLess(res.status_code, 500)
        self.assertEqual(list(self.uploads_dir.iterdir()), [])

        # Direct call with UploadFile(filename=None) raises HTTP 400.
        upload = UploadFile(
            file=io.BytesIO(b"fake-video"),
            filename=None,
            headers={"content-type": "video/mp4"},
        )
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(backend_app.upload_video(file=upload, user={"email": "tester@example.com"}))
        self.assertEqual(ctx.exception.status_code, 400)
        self.mock_start_detector.assert_not_called()

    def test_non_video_txt_upload_rejected_and_not_written(self):
        res = self._post_upload("canary.txt", "text/plain", b"inert-non-video-1")
        self.assertEqual(res.status_code, 400)
        self.assertFalse((self.uploads_dir / "canary.txt").exists())
        self.assertEqual(list(self.uploads_dir.iterdir()), [])
        self.mock_start_detector.assert_not_called()

    def test_disallowed_content_type_rejected_even_with_mp4_extension(self):
        for bad_type in ("text/plain", "application/octet-stream"):
            res = self._post_upload("clip.mp4", bad_type, b"not-a-video")
            self.assertEqual(res.status_code, 400)
        self.assertEqual(list(self.uploads_dir.iterdir()), [])
        self.mock_start_detector.assert_not_called()

    def test_valid_video_upload_generates_unique_name_and_starts_detector(self):
        payload = b"\x00\x00\x00\x18ftypmp42valid-video-bytes"
        res = self._post_upload("../../my clip.MP4", "video/mp4", payload)
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["status"], "ok")
        generated_name = body["filename"]
        self.assertTrue(generated_name.endswith(".mp4"))
        self.assertNotIn("..", generated_name)
        self.assertNotIn("my clip", generated_name)

        saved_path = self.uploads_dir / generated_name
        self.assertTrue(saved_path.exists())
        self.assertEqual(saved_path.read_bytes(), payload)
        self.mock_start_detector.assert_called_once_with(
            source=str(saved_path.resolve()),
            use_demo=False,
            filename=generated_name,
        )

    def test_duplicate_filename_uploads_write_distinct_files(self):
        res1 = self._post_upload("store.mp4", "video/mp4", b"video-one")
        res2 = self._post_upload("store.mp4", "video/mp4", b"video-two")
        self.assertEqual(res1.status_code, 200)
        self.assertEqual(res2.status_code, 200)

        name1 = res1.json()["filename"]
        name2 = res2.json()["filename"]
        self.assertNotEqual(name1, name2)
        self.assertEqual((self.uploads_dir / name1).read_bytes(), b"video-one")
        self.assertEqual((self.uploads_dir / name2).read_bytes(), b"video-two")
        self.assertEqual(len(list(self.uploads_dir.iterdir())), 2)

    def test_oversized_upload_returns_413_and_cleans_up_partial_file(self):
        with mock.patch.object(backend_app, "MAX_UPLOAD_BYTES", 1024), mock.patch.object(
            backend_app, "UPLOAD_CHUNK_SIZE", 256
        ):
            # Exact limit succeeds
            ok_res = self._post_upload("exact.mp4", "video/mp4", b"a" * 1024)
            self.assertEqual(ok_res.status_code, 200)
            saved_ok = self.uploads_dir / ok_res.json()["filename"]
            self.assertTrue(saved_ok.exists())
            saved_ok.unlink()

            # Over limit fails with 413 and leaves no partial file
            over_res = self._post_upload("too_big.mp4", "video/mp4", b"b" * 1025)
            self.assertEqual(over_res.status_code, 413)
            self.assertEqual(list(self.uploads_dir.iterdir()), [])

    def test_unexpected_error_returns_sanitized_500_without_internal_paths(self):
        secret_err = RuntimeError(f"Disk failure at {self.uploads_dir}/internal.db")
        self.mock_start_detector.side_effect = secret_err

        with mock.patch.object(backend_app.logger, "exception") as mock_log:
            res = self._post_upload("clip.mp4", "video/mp4", b"video-data")

        self.assertEqual(res.status_code, 500)
        self.assertEqual(res.json(), {"detail": "Upload failed."})
        self.assertNotIn(str(self.uploads_dir), res.text)
        self.assertNotIn("Disk failure", res.text)
        mock_log.assert_called_once()

    def test_io_error_during_stream_cleans_up_partial_file_and_returns_500(self):
        class _FailingUploadFile:
            filename = "clip.mp4"
            content_type = "video/mp4"

            def __init__(self):
                self._calls = 0
                self.closed = False

            async def read(self, size=-1):
                self._calls += 1
                if self._calls == 1:
                    return b"partial-video-chunk"
                raise OSError(f"Simulated I/O error on {self.filename}")

            async def close(self):
                self.closed = True

        failing = _FailingUploadFile()
        with mock.patch.object(backend_app.logger, "exception") as mock_log:
            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(
                    backend_app.upload_video(file=failing, user={"email": "tester@example.com"})
                )

        self.assertEqual(ctx.exception.status_code, 500)
        self.assertEqual(ctx.exception.detail, "Upload failed.")
        self.assertTrue(failing.closed)
        self.assertEqual(list(self.uploads_dir.iterdir()), [])
        self.mock_start_detector.assert_not_called()
        mock_log.assert_called_once()


if __name__ == "__main__":
    unittest.main()
