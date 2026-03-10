#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a clip manifest for X3D/SlowFast temporal-classifier training."
    )
    parser.add_argument(
        "--positive-glob",
        action="append",
        default=[],
        help="Glob of positive clips. Pass more than once if needed.",
    )
    parser.add_argument(
        "--negative-glob",
        action="append",
        default=[],
        help="Glob of negative clips. Pass more than once if needed.",
    )
    parser.add_argument(
        "--output",
        default="dataset/training_workspace/temporal_manifest.csv",
        help="CSV file to write.",
    )
    return parser.parse_args()


def rows_for(globs: list[str], label: int) -> list[dict]:
    rows = []
    for pattern in globs:
        for clip_path in sorted(glob.glob(pattern)):
            rows.append(
                {
                    "clip_path": clip_path,
                    "label": label,
                    "split": "train",
                }
            )
    return rows


def main() -> None:
    args = parse_args()
    rows = rows_for(args.positive_glob, 1) + rows_for(args.negative_glob, 0)
    if not rows:
        raise SystemExit("No clips matched the provided globs.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["clip_path", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} clip entries to {output_path}")


if __name__ == "__main__":
    main()
