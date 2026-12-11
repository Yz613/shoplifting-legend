#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2

try:
    from scripts.face_redaction import redact_faces
except ImportError:
    from face_redaction import redact_faces


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export frames for benchmark false negatives and false positives into a training workspace."
    )
    parser.add_argument("--details-json", required=True, help="Path to EVAL_OUTPUT_DETAILS_JSON payload.")
    parser.add_argument(
        "--output-dir",
        default="dataset/training_workspace/hard_cases",
        help="Directory where exported frames and manifests will be written.",
    )
    parser.add_argument(
        "--every-seconds",
        type=float,
        default=1.5,
        help="Frame stride in seconds for hard-case exports.",
    )
    parser.add_argument(
        "--max-frames-per-video",
        type=int,
        default=24,
        help="Maximum frames to export per video.",
    )
    parser.add_argument(
        "--no-redact",
        action="store_true",
        help="Disable default face blurring (not recommended for retail shopper footage).",
    )
    return parser.parse_args()


def export_frames(
    video_path: Path,
    destination: Path,
    stride_seconds: float,
    max_frames: int,
    *,
    redact: bool = True,
) -> list[dict]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[skip] cannot open {video_path}")
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    stride_frames = max(1, int(round(fps * max(stride_seconds, 0.1))))
    destination.mkdir(parents=True, exist_ok=True)

    rows = []
    frame_idx = 0
    emitted = 0
    while emitted < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % stride_frames == 0:
            frame_path = destination / f"frame_{frame_idx:06d}.jpg"
            faces_blurred = 0
            out_frame = frame
            if redact:
                out_frame, faces_blurred = redact_faces(frame)
            cv2.imwrite(str(frame_path), out_frame)
            rows.append(
                {
                    "video_path": str(video_path),
                    "frame_path": str(frame_path),
                    "frame_index": frame_idx,
                    "timestamp_s": f"{frame_idx / fps:.2f}",
                    "redacted": "true" if redact else "false",
                    "faces_blurred": faces_blurred,
                }
            )
            emitted += 1
        frame_idx += 1

    cap.release()
    return rows


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    payload = json.loads(Path(args.details_json).read_text())
    video_rows = payload.get("videos", [])

    redact_enabled = not args.no_redact
    hard_rows = [row for row in video_rows if row.get("outcome") in {"FN", "FP"}]
    manifest_rows = []
    for row in hard_rows:
        video_path = Path(row["video_path"])
        case_dir = output_dir / row["outcome"] / video_path.stem
        exported = export_frames(
            video_path=video_path,
            destination=case_dir,
            stride_seconds=args.every_seconds,
            max_frames=args.max_frames_per_video,
            redact=redact_enabled,
        )
        for frame_row in exported:
            manifest_rows.append(
                {
                    **frame_row,
                    "actual_label": row["actual_label"],
                    "outcome": row["outcome"],
                }
            )

    manifest_path = output_dir / "hard_case_frames.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "video_path",
                "frame_path",
                "frame_index",
                "timestamp_s",
                "actual_label",
                "outcome",
                "redacted",
                "faces_blurred",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Hard-case videos: {len(hard_rows)}")
    print(f"Exported frames: {len(manifest_rows)} (redacted={redact_enabled})")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
