#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge sharded hard-case summaries and detail manifests into a single result."
    )
    parser.add_argument(
        "--summary-glob",
        action="append",
        required=True,
        help="Glob pattern for shard hard_case_summary.json files. Pass more than once to combine patterns.",
    )
    parser.add_argument(
        "--details-glob",
        action="append",
        required=True,
        help="Glob pattern for shard hard_case_details.json files. Pass more than once to combine patterns.",
    )
    parser.add_argument(
        "--output-summary",
        default="hard_case_summary.json",
        help="Path for the merged summary JSON.",
    )
    parser.add_argument(
        "--output-details",
        default="hard_case_details.json",
        help="Path for the merged details JSON.",
    )
    return parser.parse_args()


def _expand(patterns: list[str]) -> list[Path]:
    return sorted({Path(path) for pattern in patterns for path in glob.glob(pattern, recursive=True)})


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    args = parse_args()
    summary_paths = _expand(args.summary_glob)
    details_paths = _expand(args.details_glob)

    if not summary_paths:
        raise SystemExit("No shard summaries matched the provided globs.")
    if not details_paths:
        raise SystemExit("No shard detail manifests matched the provided globs.")

    summaries = [_load_json(path) for path in summary_paths]
    total = {"tp": 0, "fn": 0, "fp": 0, "tn": 0}
    for summary in summaries:
        total["tp"] += int(summary.get("tp", 0))
        total["fn"] += int(summary.get("fn", 0))
        total["fp"] += int(summary.get("fp", 0))
        total["tn"] += int(summary.get("tn", 0))

    denom_p = total["tp"] + total["fp"]
    denom_r = total["tp"] + total["fn"]
    total_videos = total["tp"] + total["fn"] + total["fp"] + total["tn"]
    precision = (total["tp"] / denom_p) if denom_p else 0.0
    recall = (total["tp"] / denom_r) if denom_r else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    accuracy = ((total["tp"] + total["tn"]) / total_videos) if total_videos else 0.0

    template = summaries[0]
    merged_summary = {
        "model": template.get("model"),
        "detector_weights": template.get("detector_weights"),
        "pose_weights": template.get("pose_weights"),
        "tracker_config": template.get("tracker_config"),
        "detector_imgsz": template.get("detector_imgsz"),
        "pose_imgsz": template.get("pose_imgsz"),
        "confidence": template.get("confidence"),
        "benchmark_mode": template.get("benchmark_mode"),
        "pos_start": min(int(summary.get("pos_start", 0)) for summary in summaries),
        "pos_end": max(int(summary.get("pos_end", 0)) for summary in summaries),
        "neg_start": min(int(summary.get("neg_start", 0)) for summary in summaries),
        "neg_end": max(int(summary.get("neg_end", 0)) for summary in summaries),
        "shoplifting_videos": total["tp"] + total["fn"],
        "normal_videos": total["fp"] + total["tn"],
        "tp": total["tp"],
        "fn": total["fn"],
        "fp": total["fp"],
        "tn": total["tn"],
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "shards_merged": len(summary_paths),
    }

    merged_videos: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for path in details_paths:
        payload = _load_json(path)
        for row in payload.get("videos", []):
            key = (row.get("video_path", ""), row.get("outcome", ""))
            if key in seen:
                continue
            merged_videos.append(row)
            seen.add(key)

    output_summary = Path(args.output_summary)
    output_summary.parent.mkdir(parents=True, exist_ok=True)
    output_summary.write_text(json.dumps(merged_summary, indent=2))

    output_details = Path(args.output_details)
    output_details.parent.mkdir(parents=True, exist_ok=True)
    output_details.write_text(json.dumps({"videos": merged_videos}, indent=2))

    print(f"Merged shard summaries: {len(summary_paths)}")
    print(f"Merged detail rows: {len(merged_videos)}")
    print(f"Summary: {output_summary}")
    print(f"Details: {output_details}")


if __name__ == "__main__":
    main()
