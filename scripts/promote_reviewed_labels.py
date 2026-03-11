#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Promote reviewed hard-case labels into YOLO train/val/test splits."
    )
    parser.add_argument(
        "--images-dir",
        default="dataset/training_workspace/hard_cases",
        help="Root directory containing reviewed hard-case JPG frames.",
    )
    parser.add_argument(
        "--labels-dir",
        default="dataset/training_workspace/pseudo_labels/hard_cases_seed",
        help="Root directory containing reviewed YOLO txt labels.",
    )
    parser.add_argument(
        "--workspace",
        default="dataset/training_workspace",
        help="Training workspace that contains images/ and labels/ split folders.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Fraction of case groups to route into the validation split.",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.0,
        help="Fraction of case groups to route into the test split.",
    )
    parser.add_argument(
        "--manifest-path",
        default="dataset/training_workspace/manifests/reviewed_split.csv",
        help="CSV manifest describing promoted files and assigned splits.",
    )
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="Do not clear existing split directories before writing new files.",
    )
    return parser.parse_args()


def split_for_case(case_key: str, val_ratio: float, test_ratio: float) -> str:
    digest = hashlib.sha1(case_key.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    if test_ratio > 0 and bucket < test_ratio:
        return "test"
    if bucket < (test_ratio + val_ratio):
        return "val"
    return "train"


def clear_split_roots(workspace: Path) -> None:
    for root_name in ("images", "labels"):
        root = workspace / root_name
        for split in ("train", "val", "test"):
            target = root / split
            if target.exists():
                shutil.rmtree(target)
            target.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    workspace = Path(args.workspace)
    manifest_path = Path(args.manifest_path)

    if not images_dir.exists():
        raise SystemExit(f"Images dir not found: {images_dir}")
    if not labels_dir.exists():
        raise SystemExit(f"Labels dir not found: {labels_dir}")
    if args.val_ratio < 0 or args.test_ratio < 0 or (args.val_ratio + args.test_ratio) >= 1:
        raise SystemExit("val-ratio and test-ratio must be non-negative and sum to less than 1.")

    if not args.keep_existing:
        clear_split_roots(workspace)

    manifest_rows = []
    split_counts = {split: 0 for split in ("train", "val", "test")}
    box_counts = {split: 0 for split in ("train", "val", "test")}

    label_paths = sorted(path for path in labels_dir.rglob("*.txt") if "/raw/" not in path.as_posix())
    if not label_paths:
        raise SystemExit(f"No label txt files found under {labels_dir}")

    for label_path in label_paths:
        relative = label_path.relative_to(labels_dir)
        image_path = (images_dir / relative).with_suffix(".jpg")
        if not image_path.exists():
            print(f"[skip] missing image for label: {label_path}")
            continue

        parts = relative.parts
        if len(parts) >= 3:
            outcome, case_id = parts[0], parts[1]
        elif len(parts) >= 2:
            outcome, case_id = parts[0], parts[0]
        else:
            outcome, case_id = "unknown", relative.stem
        case_key = f"{outcome}/{case_id}"
        split = split_for_case(case_key, val_ratio=args.val_ratio, test_ratio=args.test_ratio)

        split_image = workspace / "images" / split / relative.with_suffix(".jpg")
        split_label = workspace / "labels" / split / relative
        split_image.parent.mkdir(parents=True, exist_ok=True)
        split_label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, split_image)
        shutil.copy2(label_path, split_label)

        line_count = 0
        text = label_path.read_text().strip()
        if text:
            line_count = len(text.splitlines())

        split_counts[split] += 1
        box_counts[split] += line_count
        manifest_rows.append(
            {
                "split": split,
                "case_key": case_key,
                "outcome": outcome,
                "image_path": str(split_image),
                "label_path": str(split_label),
                "source_image_path": str(image_path),
                "source_label_path": str(label_path),
                "box_count": line_count,
            }
        )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "split",
                "case_key",
                "outcome",
                "image_path",
                "label_path",
                "source_image_path",
                "source_label_path",
                "box_count",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Promoted images: {sum(split_counts.values())}")
    for split in ("train", "val", "test"):
        print(f"{split}: images={split_counts[split]} boxes={box_counts[split]}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
