#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import tempfile
import urllib.request
from pathlib import Path
from typing import Optional

import cv2

DISPOSITION_LABELS = {
    "false_positive": ("normal", "FP"),
    "confirmed_theft": ("shoplifting", "TP"),
    "needs_followup": ("unknown", "REVIEW"),
}


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export frames for benchmark hard cases or operator-reviewed alert feedback manifests into a training workspace."
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--details-json",
        help="Path to EVAL_OUTPUT_DETAILS_JSON payload (offline benchmark mode).",
    )
    input_group.add_argument(
        "--feedback-manifest",
        help="Path to exported production feedback JSON manifest from /api/alerts/export/hard-cases.",
    )
    parser.add_argument(
        "--output-dir",
        default="dataset/training_workspace/hard_cases",
        help="Directory where exported frames and manifests will be written.",
    )
    parser.add_argument(
        "--clips-dir",
        default="backend/alerts",
        help="Local directory used to resolve relative /alerts/<clip>.mp4 URLs in feedback manifest mode.",
    )
    parser.add_argument(
        "--dispositions",
        default="false_positive,confirmed_theft",
        help="Comma-separated dispositions to include in feedback manifest mode.",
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
    return parser.parse_args(argv)


def export_frames(video_path: Path, destination: Path, stride_seconds: float, max_frames: int) -> list[dict]:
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
            cv2.imwrite(str(frame_path), frame)
            rows.append(
                {
                    "video_path": str(video_path),
                    "frame_path": str(frame_path),
                    "frame_index": frame_idx,
                    "timestamp_s": f"{frame_idx / fps:.2f}",
                }
            )
            emitted += 1
        frame_idx += 1

    cap.release()
    return rows


def _resolve_feedback_video(
    alert_row: dict,
    clips_dir: Path,
    temp_dir: Path,
) -> tuple[Optional[Path], str]:
    """Resolves a feedback manifest alert's video clip to a local readable path."""
    local_candidate = alert_row.get("local_video_path")
    if local_candidate:
        p = Path(local_candidate)
        if p.exists():
            return p, str(p)

    video_url = alert_row.get("video_url")
    if isinstance(video_url, str) and video_url:
        if video_url.startswith("/alerts/"):
            p = clips_dir / Path(video_url).name
            if p.exists():
                return p, str(p)
        elif video_url.startswith(("http://", "https://")):
            filename = Path(video_url.split("?")[0]).name or f"{alert_row.get('id', 'clip')}.mp4"
            local_copy = clips_dir / filename
            if local_copy.exists():
                return local_copy, str(local_copy)
            dl_path = temp_dir / filename
            try:
                urllib.request.urlretrieve(video_url, str(dl_path))
                return dl_path, video_url
            except Exception as exc:
                print(f"[skip] failed to download {video_url}: {exc}")
                return None, video_url
        else:
            p = Path(video_url)
            if p.exists():
                return p, str(p)
            p_in_clips = clips_dir / p.name
            if p_in_clips.exists():
                return p_in_clips, str(p_in_clips)

    return None, str(local_candidate or video_url or "")


def export_from_details_json(
    details_json: Path,
    output_dir: Path,
    every_seconds: float,
    max_frames_per_video: int,
) -> tuple[int, list[dict]]:
    payload = json.loads(details_json.read_text())
    video_rows = payload.get("videos", [])

    hard_rows = [row for row in video_rows if row.get("outcome") in {"FN", "FP"}]
    manifest_rows = []
    for row in hard_rows:
        video_path = Path(row["video_path"])
        case_dir = output_dir / row["outcome"] / video_path.stem
        exported = export_frames(
            video_path=video_path,
            destination=case_dir,
            stride_seconds=every_seconds,
            max_frames=max_frames_per_video,
        )
        for frame_row in exported:
            manifest_rows.append(
                {
                    **frame_row,
                    "actual_label": row["actual_label"],
                    "outcome": row["outcome"],
                }
            )
    return len(hard_rows), manifest_rows


def export_from_feedback_manifest(
    feedback_manifest: Path,
    output_dir: Path,
    clips_dir: Path,
    dispositions: set[str],
    every_seconds: float,
    max_frames_per_video: int,
) -> tuple[int, list[dict]]:
    payload = json.loads(feedback_manifest.read_text())
    alerts = payload.get("alerts", []) if isinstance(payload, dict) else payload

    selected = [row for row in alerts if row.get("disposition") in dispositions]
    manifest_rows = []
    processed = 0
    with tempfile.TemporaryDirectory(prefix="hard_cases_") as tmp:
        temp_dir = Path(tmp)
        for row in selected:
            disp = row.get("disposition")
            default_label, default_outcome = DISPOSITION_LABELS.get(disp, ("unknown", "REVIEW"))
            actual_label = row.get("actual_label") or default_label
            outcome = row.get("outcome") or default_outcome

            resolved_path, source_ref = _resolve_feedback_video(row, clips_dir=clips_dir, temp_dir=temp_dir)
            if resolved_path is None:
                print(f"[skip] clip not found for alert {row.get('id')}: {source_ref}")
                continue

            clip_stem = resolved_path.stem or str(row.get("id") or f"alert_{processed}")
            case_dir = output_dir / outcome / clip_stem
            exported = export_frames(
                video_path=resolved_path,
                destination=case_dir,
                stride_seconds=every_seconds,
                max_frames=max_frames_per_video,
            )
            processed += 1
            for frame_row in exported:
                manifest_rows.append(
                    {
                        **frame_row,
                        "video_path": source_ref or frame_row["video_path"],
                        "actual_label": actual_label,
                        "outcome": outcome,
                    }
                )
    return processed, manifest_rows


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)

    if args.details_json:
        video_count, manifest_rows = export_from_details_json(
            details_json=Path(args.details_json),
            output_dir=output_dir,
            every_seconds=args.every_seconds,
            max_frames_per_video=args.max_frames_per_video,
        )
    else:
        allowed_dispositions = {d.strip() for d in args.dispositions.split(",") if d.strip()}
        video_count, manifest_rows = export_from_feedback_manifest(
            feedback_manifest=Path(args.feedback_manifest),
            output_dir=output_dir,
            clips_dir=Path(args.clips_dir),
            dispositions=allowed_dispositions,
            every_seconds=args.every_seconds,
            max_frames_per_video=args.max_frames_per_video,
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
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Hard-case videos: {video_count}")
    print(f"Exported frames: {len(manifest_rows)}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
