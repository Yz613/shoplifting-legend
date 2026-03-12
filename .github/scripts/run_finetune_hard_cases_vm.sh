#!/usr/bin/env bash
set -euo pipefail

LOG_PATH="${LOG_PATH:-finetune_hard_cases.log}"
touch "${LOG_PATH}"
exec > >(tee -a "${LOG_PATH}") 2>&1

SOURCE_ARTIFACT_DIR="${SOURCE_ARTIFACT_DIR:-source_artifact}"
SEED_TARBALL="${SEED_TARBALL:-${SOURCE_ARTIFACT_DIR}/training_workspace_seed.tar.gz}"
TRAIN_WORKSPACE="${TRAIN_WORKSPACE:-dataset/training_workspace}"
PROMOTE_VAL_RATIO="${PROMOTE_VAL_RATIO:-0.2}"
PROMOTE_TEST_RATIO="${PROMOTE_TEST_RATIO:-0.0}"
SKIP_SETUP="${SKIP_SETUP:-false}"
SKIP_WORKSPACE_PREP="${SKIP_WORKSPACE_PREP:-false}"

DETECTOR_BASE="${DETECTOR_BASE:-yolo11s.pt}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-20}"
TRAIN_IMGSZ="${TRAIN_IMGSZ:-640}"
TRAIN_BATCH="${TRAIN_BATCH:-8}"
TRAIN_WORKERS="${TRAIN_WORKERS:-2}"
TRAIN_RUN_NAME="${TRAIN_RUN_NAME:-yolo11s-hardcases}"

if [[ "${SKIP_SETUP}" != "true" ]]; then
  echo "==> Python environment"
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  pip install -r backend/requirements.txt
else
  source .venv/bin/activate
fi

if [[ "${SKIP_WORKSPACE_PREP}" != "true" ]]; then
  echo "==> Prepare workspace from hard-case artifact"
  if [[ ! -f "${SEED_TARBALL}" ]]; then
    echo "ERROR: Missing seed tarball: ${SEED_TARBALL}"
    exit 1
  fi

  rm -rf "${TRAIN_WORKSPACE}"
  tar -xzf "${SEED_TARBALL}"
else
  echo "==> Using existing workspace at ${TRAIN_WORKSPACE}"
fi

if [[ ! -d "${TRAIN_WORKSPACE}" ]]; then
  echo "ERROR: Missing workspace directory ${TRAIN_WORKSPACE}"
  exit 1
fi

echo "==> Promote reviewed labels into train/val/test splits"
python scripts/promote_reviewed_labels.py \
  --images-dir "${TRAIN_WORKSPACE}/hard_cases" \
  --labels-dir "${TRAIN_WORKSPACE}/pseudo_labels/hard_cases_seed" \
  --workspace "${TRAIN_WORKSPACE}" \
  --val-ratio "${PROMOTE_VAL_RATIO}" \
  --test-ratio "${PROMOTE_TEST_RATIO}"

echo "==> Fine-tune detector"
pushd "${TRAIN_WORKSPACE}" >/dev/null
yolo detect train \
  model="${DETECTOR_BASE}" \
  data="retail_detector.yaml" \
  epochs="${TRAIN_EPOCHS}" \
  imgsz="${TRAIN_IMGSZ}" \
  batch="${TRAIN_BATCH}" \
  workers="${TRAIN_WORKERS}" \
  device=cpu \
  project="runs" \
  name="${TRAIN_RUN_NAME}" \
  exist_ok=true
popd >/dev/null

BEST_WEIGHTS_PATH="${TRAIN_WORKSPACE}/runs/detect/${TRAIN_RUN_NAME}/weights/best.pt"
if [[ ! -f "${BEST_WEIGHTS_PATH}" ]]; then
  echo "ERROR: Missing best weights: ${BEST_WEIGHTS_PATH}"
  exit 1
fi

echo "==> Build fine-tune summary"
python - <<'PY'
import csv
import json
import os
from pathlib import Path

workspace = Path(os.environ["TRAIN_WORKSPACE"])
run_name = os.environ["TRAIN_RUN_NAME"]
manifest = workspace / "manifests" / "reviewed_split.csv"
results_csv = workspace / "runs" / "detect" / run_name / "results.csv"
best_weights = workspace / "runs" / "detect" / run_name / "weights" / "best.pt"

frame_counts = {"train": 0, "val": 0, "test": 0}
case_keys = {"train": set(), "val": set(), "test": set()}
if manifest.exists():
    with manifest.open() as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            split = row.get("split", "")
            if split in frame_counts:
                frame_counts[split] += 1
                case_keys[split].add(row.get("case_key", ""))

train_metrics = {}
if results_csv.exists():
    with results_csv.open() as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        if rows:
            last = rows[-1]
            for key in (
                "metrics/precision(B)",
                "metrics/recall(B)",
                "metrics/mAP50(B)",
                "metrics/mAP50-95(B)",
            ):
                if key in last:
                    train_metrics[key] = last[key]

summary = {
    "model_base": os.environ["DETECTOR_BASE"],
    "epochs": int(os.environ["TRAIN_EPOCHS"]),
    "imgsz": int(os.environ["TRAIN_IMGSZ"]),
    "batch": int(os.environ["TRAIN_BATCH"]),
    "run_name": run_name,
    "best_weights_path": str(best_weights),
    "reviewed_split_frames": frame_counts,
    "reviewed_split_cases": {k: len(v) for k, v in case_keys.items()},
    "final_train_metrics": train_metrics,
}

Path("finetune_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
PY

echo "==> Fine-tune workflow complete"
