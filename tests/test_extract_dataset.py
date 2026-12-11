import importlib.util
import io
import os
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HELPER_PATH = REPO_ROOT / ".github" / "scripts" / "extract_dataset.py"


def _load_extract_dataset_module():
    spec = importlib.util.spec_from_file_location("extract_dataset", HELPER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


extract_dataset = _load_extract_dataset_module()


def _add_tar_bytes(tf: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    tf.addfile(info, io.BytesIO(payload))


class ExtractDatasetTests(unittest.TestCase):
    def test_valid_tar_archive_prepares_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            archive_path = tmp_path / "dataset.tar.gz"
            extract_root = tmp_path / "extract"
            dataset_dir = tmp_path / "dataset"

            with tarfile.open(archive_path, "w:gz") as tf:
                _add_tar_bytes(tf, "nested/shoplifting/clip1.mp4", b"fake-mp4-1")
                _add_tar_bytes(tf, "nested/normal/clip2.mp4", b"fake-mp4-2")
                _add_tar_bytes(tf, "nested/normal/clip3.mp4", b"fake-mp4-3")

            shop_count, normal_count = extract_dataset.prepare_dataset(
                archive_path, extract_root, dataset_dir
            )

            self.assertEqual(shop_count, 1)
            self.assertEqual(normal_count, 2)
            self.assertEqual(
                (dataset_dir / "shoplifting" / "clip1.mp4").read_bytes(), b"fake-mp4-1"
            )
            self.assertEqual(
                (dataset_dir / "normal" / "clip2.mp4").read_bytes(), b"fake-mp4-2"
            )

    def test_valid_zip_archive_prepares_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            archive_path = tmp_path / "dataset.zip"
            extract_root = tmp_path / "extract"
            dataset_dir = tmp_path / "dataset"

            with zipfile.ZipFile(archive_path, "w") as zf:
                zf.writestr("bundle/shoplifting/a.mp4", b"video-a")
                zf.writestr("bundle/shoplifting/b.mp4", b"video-b")
                zf.writestr("bundle/normal/c.mp4", b"video-c")

            shop_count, normal_count = extract_dataset.prepare_dataset(
                archive_path, extract_root, dataset_dir
            )

            self.assertEqual(shop_count, 2)
            self.assertEqual(normal_count, 1)
            self.assertEqual(
                (dataset_dir / "shoplifting" / "a.mp4").read_bytes(), b"video-a"
            )
            self.assertEqual(
                (dataset_dir / "normal" / "c.mp4").read_bytes(), b"video-c"
            )

    def test_tar_parent_traversal_is_rejected_without_outside_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            archive_path = tmp_path / "malicious.tar"
            extract_root = tmp_path / "dataset_extract"
            canary_path = tmp_path / "ci_tar_slip_canary.txt"

            with tarfile.open(archive_path, "w") as tf:
                _add_tar_bytes(tf, "dataset/shoplifting/ok.mp4", b"ok")
                _add_tar_bytes(tf, "dataset/normal/ok.mp4", b"ok")
                _add_tar_bytes(
                    tf,
                    "../ci_tar_slip_canary.txt",
                    b"CANARY_ESCAPED_EXTRACT_ROOT\n",
                )

            with self.assertRaises(tarfile.OutsideDestinationError):
                extract_dataset.extract_archive(archive_path, extract_root)
            self.assertFalse(canary_path.exists())

            proc = subprocess.run(
                [
                    sys.executable,
                    str(HELPER_PATH),
                    "--archive",
                    str(archive_path),
                    "--extract-root",
                    str(extract_root),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(canary_path.exists())

    def test_tar_symlink_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            archive_path = tmp_path / "symlink_escape.tar"
            extract_root = tmp_path / "dataset_extract"
            escaped_target = tmp_path / "outside_secret.txt"

            with tarfile.open(archive_path, "w") as tf:
                link_info = tarfile.TarInfo(name="dataset/shoplifting/escape_link")
                link_info.type = tarfile.SYMTYPE
                link_info.linkname = "../../../outside_secret.txt"
                tf.addfile(link_info)

            with self.assertRaises(tarfile.FilterError):
                extract_dataset.extract_archive(archive_path, extract_root)
            self.assertFalse(escaped_target.exists())

    def test_zip_parent_traversal_is_rejected_without_outside_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            archive_path = tmp_path / "malicious.zip"
            extract_root = tmp_path / "dataset_extract"
            canary_path = tmp_path / "ci_zip_slip_canary.txt"

            with zipfile.ZipFile(archive_path, "w") as zf:
                zf.writestr("dataset/shoplifting/ok.mp4", b"ok")
                zf.writestr("../ci_zip_slip_canary.txt", b"ZIP_SLIP_ESCAPED\n")

            with self.assertRaises(extract_dataset.UnsafeArchiveError):
                extract_dataset.extract_archive(archive_path, extract_root)
            self.assertFalse(canary_path.exists())

    def test_zip_symlink_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            archive_path = tmp_path / "symlink_escape.zip"
            extract_root = tmp_path / "dataset_extract"

            with zipfile.ZipFile(archive_path, "w") as zf:
                info = zipfile.ZipInfo("dataset/escape_link")
                info.create_system = 3  # Unix
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                zf.writestr(info, "../../outside_target.txt")

            with self.assertRaises(extract_dataset.UnsafeArchiveError):
                extract_dataset.extract_archive(archive_path, extract_root)
            self.assertFalse((extract_root / "dataset" / "escape_link").exists())

    def test_ci_scripts_require_dataset_sha256_and_delegate_extraction(self):
        scripts = [
            REPO_ROOT / ".github" / "scripts" / "run_benchmark_vm.sh",
            REPO_ROOT / ".github" / "scripts" / "run_hard_case_mining_vm.sh",
        ]

        for script_path in scripts:
            content = script_path.read_text()
            self.assertNotIn("extractall(", content)
            self.assertIn(".github/scripts/extract_dataset.py", content)

            with tempfile.TemporaryDirectory() as tmp:
                env = os.environ.copy()
                env["DATASET_SHA256"] = ""
                env["DATASET_URL"] = "https://example.com/dataset.tar.gz"
                env["LOG_PATH"] = str(Path(tmp) / "run.log")

                proc = subprocess.run(
                    ["bash", str(script_path)],
                    cwd=str(REPO_ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(proc.returncode, 0, msg=f"{script_path} should fail without DATASET_SHA256")
                combined = proc.stdout + proc.stderr
                self.assertIn("dataset_sha256", combined)
                self.assertIn("DATASET_ARCHIVE_SHA256", combined)


if __name__ == "__main__":
    unittest.main()
