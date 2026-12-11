#!/usr/bin/env python3
"""Safely extract dataset tar/zip archives and prepare the dataset directory."""

from __future__ import annotations

import argparse
import os
import shutil
import stat
import sys
import tarfile
import zipfile
from pathlib import Path


class UnsafeArchiveError(ValueError):
    """Raised when an archive contains unsafe paths, symlinks, or invalid layout."""


def _is_within_directory(base: Path, target: Path) -> bool:
    return target.is_relative_to(base)


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    return stat.S_ISLNK(info.external_attr >> 16)


def _validate_zip_member_path(resolved_root: Path, member_name: str) -> Path:
    normalized_name = member_name.replace("\\", "/")
    candidate = (resolved_root / normalized_name).resolve()
    if not _is_within_directory(resolved_root, candidate):
        raise UnsafeArchiveError(
            f"Zip member {member_name!r} resolves outside extraction root {resolved_root}"
        )
    return candidate


def extract_tar_archive(archive_path: Path, extract_root: Path) -> None:
    """Safely extract a tar archive using Python's data filter."""
    extract_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path) as tf:
        tf.extractall(extract_root, filter="data")


def extract_zip_archive(archive_path: Path, extract_root: Path) -> None:
    """Safely extract a zip archive, rejecting path traversal and escaping symlinks."""
    extract_root.mkdir(parents=True, exist_ok=True)
    resolved_root = extract_root.resolve()

    with zipfile.ZipFile(archive_path) as zf:
        members = zf.infolist()

        # Pass 1: validate every member before writing anything to disk.
        validated_symlinks: dict[str, str] = {}
        for info in members:
            target = _validate_zip_member_path(resolved_root, info.filename)
            if not info.is_dir() and target == resolved_root:
                raise UnsafeArchiveError(
                    f"Zip member {info.filename!r} targets extraction root directly"
                )
            if _is_zip_symlink(info):
                link_target = zf.read(info).decode("utf-8", errors="surrogateescape")
                normalized_link = link_target.replace("\\", "/")
                if Path(normalized_link).is_absolute():
                    raise UnsafeArchiveError(
                        f"Zip symlink {info.filename!r} points to absolute path {link_target!r}"
                    )
                resolved_link = (target.parent / normalized_link).resolve()
                if not _is_within_directory(resolved_root, resolved_link):
                    raise UnsafeArchiveError(
                        f"Zip symlink {info.filename!r} -> {link_target!r} escapes extraction root {resolved_root}"
                    )
                validated_symlinks[info.filename] = link_target

        # Pass 2: extract validated members while re-checking resolved paths on disk.
        for info in members:
            target = _validate_zip_member_path(resolved_root, info.filename)

            if info.is_dir():
                if not _is_within_directory(resolved_root, target.resolve()):
                    raise UnsafeArchiveError(
                        f"Zip directory {info.filename!r} escapes extraction root {resolved_root}"
                    )
                target.mkdir(parents=True, exist_ok=True)
                continue

            parent_resolved = target.parent.resolve()
            if not _is_within_directory(resolved_root, parent_resolved):
                raise UnsafeArchiveError(
                    f"Zip member parent for {info.filename!r} escapes extraction root {resolved_root}"
                )
            target.parent.mkdir(parents=True, exist_ok=True)

            if info.filename in validated_symlinks:
                link_target = validated_symlinks[info.filename]
                resolved_link = (target.parent.resolve() / link_target.replace("\\", "/")).resolve()
                if not _is_within_directory(resolved_root, resolved_link):
                    raise UnsafeArchiveError(
                        f"Zip symlink {info.filename!r} -> {link_target!r} escapes extraction root {resolved_root}"
                    )
                if target.exists() or target.is_symlink():
                    target.unlink()
                os.symlink(link_target, target)
                continue

            if target.is_symlink():
                raise UnsafeArchiveError(
                    f"Zip member {info.filename!r} attempts to overwrite symlink {target}"
                )
            if not _is_within_directory(resolved_root, target.resolve()):
                raise UnsafeArchiveError(
                    f"Zip member {info.filename!r} resolves outside extraction root {resolved_root}"
                )

            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def extract_archive(archive_path: Path, extract_root: Path) -> None:
    """Safely extract a zip or tar archive into extract_root."""
    if zipfile.is_zipfile(archive_path):
        extract_zip_archive(archive_path, extract_root)
    elif tarfile.is_tarfile(archive_path):
        extract_tar_archive(archive_path, extract_root)
    else:
        raise UnsafeArchiveError("Archive is neither zip nor tar.* format")


def prepare_dataset(
    archive_path: Path, extract_root: Path, dataset_dir: Path
) -> tuple[int, int]:
    """Extract archive_path into a fresh extract_root and copy shoplifting/ and normal/ into dataset_dir."""
    if extract_root.exists():
        shutil.rmtree(extract_root)
    extract_root.mkdir(parents=True)

    extract_archive(archive_path, extract_root)

    candidates = []
    for candidate in [extract_root, *[d for d in extract_root.rglob("*") if d.is_dir()]]:
        if (candidate / "shoplifting").is_dir() and (candidate / "normal").is_dir():
            candidates.append(candidate)

    if not candidates:
        raise UnsafeArchiveError(
            "Could not find dataset structure with shoplifting/ and normal/ folders"
        )

    base = min(candidates, key=lambda p: len(p.parts))
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    dataset_dir.mkdir(parents=True)
    shutil.copytree(base / "shoplifting", dataset_dir / "shoplifting")
    shutil.copytree(base / "normal", dataset_dir / "normal")

    shop_count = len(list((dataset_dir / "shoplifting").glob("*.mp4")))
    normal_count = len(list((dataset_dir / "normal").glob("*.mp4")))
    return shop_count, normal_count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Safely extract a dataset tar or zip archive."
    )
    parser.add_argument(
        "--archive",
        required=True,
        type=Path,
        help="Path to the downloaded zip or tar archive.",
    )
    parser.add_argument(
        "--extract-root",
        default=Path("/tmp/dataset_extract"),
        type=Path,
        help="Directory where archive contents are extracted.",
    )
    parser.add_argument(
        "--dataset-dir",
        default=None,
        type=Path,
        help="Optional target dataset directory to populate with shoplifting/ and normal/.",
    )
    args = parser.parse_args(argv)

    try:
        if args.dataset_dir is not None:
            shop_count, normal_count = prepare_dataset(
                args.archive, args.extract_root, args.dataset_dir
            )
            print(
                f"Dataset prepared: shoplifting={shop_count}, normal={normal_count}, total={shop_count + normal_count}"
            )
        else:
            if args.extract_root.exists():
                shutil.rmtree(args.extract_root)
            args.extract_root.mkdir(parents=True)
            extract_archive(args.archive, args.extract_root)
    except (
        tarfile.FilterError,
        UnsafeArchiveError,
        tarfile.TarError,
        zipfile.BadZipFile,
        OSError,
    ) as exc:
        print(f"ERROR: Unsafe or invalid dataset archive: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
