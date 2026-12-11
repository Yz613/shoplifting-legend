#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path

import cv2

try:
    from scripts.face_redaction import redact_faces
except ImportError:
    from face_redaction import redact_faces


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract representative frames from benchmark videos for manual labeling or pseudo-labeling."
    )
    parser.add_argument(
        "--input-glob",
        action="append",
        required=True,
        help="Glob of input videos. Pass more than once to combine sources.",
    )
    parser.add_argument(
        "--output-dir",
        default="dataset/training_workspace/frame_exports",
        help="Directory where extracted frames and manifests will be written.",
    )
    parser.add_argument(
        "--every-seconds",
        type=float,
        default=1.5,
        help="Sample one frame every N seconds from each video.",
    )
    parser.add_argument(
        "--max-frames-per-video",
        type=int,
        default=24,
        help="Cap the number of extracted frames per source video.",
    )
    parser.add_argument(
        "--no-redact",
        action="store_true",
        help="Disable default face blurring (not recommended for retail shopper footage).",
    )
    return parser.parse_args()


def extract_frames(
    video_path: Path,
    output_dir: Path,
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
    label_hint = video_path.parent.name
    target_dir = output_dir / label_hint / video_path.stem
    target_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    frame_idx = 0
    emitted = 0
    while emitted < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % stride_frames == 0:
            timestamp_s = frame_idx / fps
            frame_path = target_dir / f"frame_{frame_idx:06d}.jpg"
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
                    "timestamp_s": f"{timestamp_s:.2f}",
                    "label_hint": label_hint,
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
    output_dir.mkdir(parents=True, exist_ok=True)

    video_paths = sorted({Path(path) for pattern in args.input_glob for path in glob.glob(pattern)})
    if not video_paths:
        raise SystemExit("No videos matched the provided globs.")

    redact_enabled = not args.no_redact
    manifest_rows = []
    for video_path in video_paths:
        manifest_rows.extend(
            extract_frames(
                video_path=video_path,
                output_dir=output_dir,
                stride_seconds=args.every_seconds,
                max_frames=args.max_frames_per_video,
                redact=redact_enabled,
            )
        )

    manifest_path = output_dir / "frame_manifest.csv"
    with manifest_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "video_path",
                "frame_path",
                "frame_index",
                "timestamp_s",
                "label_hint",
                "redacted",
                "faces_blurred",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Wrote {len(manifest_rows)} frames to {output_dir} (redacted={redact_enabled})")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
