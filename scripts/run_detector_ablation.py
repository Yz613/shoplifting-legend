#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a detector ablation matrix over eval_dataset.py and aggregate metrics."
    )
    parser.add_argument("--detector", action="append", required=True, help="Detector checkpoint or model name.")
    parser.add_argument("--pose", action="append", required=True, help="Pose checkpoint or model name.")
    parser.add_argument("--tracker", action="append", default=None, help="Tracker config path.")
    parser.add_argument("--imgsz", action="append", type=int, default=None, help="Shared detector/pose image size.")
    parser.add_argument("--confidence", action="append", type=float, default=None, help="Confidence threshold.")
    parser.add_argument("--pos-range", default="0:-1", help="Positive subset slice as start:end.")
    parser.add_argument("--neg-range", default="0:-1", help="Negative subset slice as start:end.")
    parser.add_argument(
        "--output",
        default=f"tmp/ablation_matrix_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        help="Where to write the aggregated JSON report.",
    )
    return parser.parse_args()


def parse_slice(value: str) -> tuple[str, str]:
    try:
        start, end = value.split(":", 1)
    except ValueError as exc:
        raise SystemExit(f"Invalid range {value!r}; expected start:end") from exc
    return start, end


def main() -> None:
    args = parse_args()
    pos_start, pos_end = parse_slice(args.pos_range)
    neg_start, neg_end = parse_slice(args.neg_range)
    trackers = args.tracker or ["botsort.yaml"]
    imgsz_values = args.imgsz or [480]
    confidences = args.confidence or [0.35]

    matrix = []
    for detector_weights, pose_weights, tracker, imgsz, confidence in itertools.product(
        args.detector, args.pose, trackers, imgsz_values, confidences
    ):
        with tempfile.NamedTemporaryFile(prefix="ablation_", suffix=".json", delete=False) as temp_file:
            temp_output = temp_file.name

        env = dict(os.environ)
        env.update(
            {
                "EVAL_OUTPUT_JSON": temp_output,
                "BENCHMARK_MODE": "true",
                "DETECTOR_WEIGHTS": detector_weights,
                "DETECTOR_POSE_WEIGHTS": pose_weights,
                "DETECTOR_TRACKER": tracker,
                "DETECTOR_IMGSZ": str(imgsz),
                "DETECTOR_CONFIDENCE": str(confidence),
                "EVAL_MODEL": Path(detector_weights).stem,
                "EVAL_POS_START": pos_start,
                "EVAL_POS_END": pos_end,
                "EVAL_NEG_START": neg_start,
                "EVAL_NEG_END": neg_end,
            }
        )

        print(
            f"[run] detector={detector_weights} pose={pose_weights} "
            f"tracker={tracker} imgsz={imgsz} conf={confidence}"
        )
        subprocess.run([sys.executable, "eval_dataset.py"], check=True, env=env)
        payload = json.loads(Path(temp_output).read_text())
        Path(temp_output).unlink(missing_ok=True)
        matrix.append(payload)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"runs": matrix}, indent=2))
    print(f"Wrote {len(matrix)} ablation results to {output_path}")


if __name__ == "__main__":
    main()
