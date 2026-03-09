#!/usr/bin/env bash
set -euo pipefail

DATASET_URL="${DATASET_URL:-}"
DATASET_SHA256="${DATASET_SHA256:-}"
EVAL_MODEL="${EVAL_MODEL:-yolo11n}"
EVAL_CONFIDENCE="${EVAL_CONFIDENCE:-0.35}"

if [[ -z "${DATASET_URL}" ]]; then
  echo "ERROR: DATASET_URL is empty. Provide workflow input 'dataset_url' or set secret DATASET_ARCHIVE_URL."
  exit 1
fi

echo "==> Python environment"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements.txt

echo "==> Download dataset archive"
ARCHIVE_PATH="/tmp/dataset_archive"
curl -fL --retry 5 --retry-all-errors "${DATASET_URL}" -o "${ARCHIVE_PATH}"

if [[ -n "${DATASET_SHA256}" ]]; then
  echo "==> Verifying SHA256"
  echo "${DATASET_SHA256}  ${ARCHIVE_PATH}" | sha256sum -c -
fi

echo "==> Extract dataset archive"
python - <<'PY'
import shutil
import tarfile
import zipfile
from pathlib import Path

archive = Path("/tmp/dataset_archive")
extract_root = Path("/tmp/dataset_extract")

if extract_root.exists():
    shutil.rmtree(extract_root)
extract_root.mkdir(parents=True)

if zipfile.is_zipfile(archive):
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(extract_root)
elif tarfile.is_tarfile(archive):
    with tarfile.open(archive) as tf:
        tf.extractall(extract_root)
else:
    raise SystemExit("Archive is neither zip nor tar.* format")

candidates = []
for p in [extract_root, *[d for d in extract_root.rglob("*") if d.is_dir()]]:
    if (p / "shoplifting").is_dir() and (p / "normal").is_dir():
        candidates.append(p)

if not candidates:
    raise SystemExit("Could not find dataset structure with shoplifting/ and normal/ folders")

base = min(candidates, key=lambda x: len(x.parts))
dst = Path("dataset")
if dst.exists():
    shutil.rmtree(dst)
dst.mkdir(parents=True)
shutil.copytree(base / "shoplifting", dst / "shoplifting")
shutil.copytree(base / "normal", dst / "normal")

shop_count = len(list((dst / "shoplifting").glob("*.mp4")))
normal_count = len(list((dst / "normal").glob("*.mp4")))
print(f"Dataset prepared: shoplifting={shop_count}, normal={normal_count}, total={shop_count + normal_count}")
PY

echo "==> Run benchmark"
export SUPABASE_URL=
export SUPABASE_KEY=
export SMTP_SERVER=
export SMTP_PORT=
export SMTP_USERNAME=
export SMTP_PASSWORD=
export ALERT_TARGET_EMAIL=
export TWILIO_ACCOUNT_SID=
export TWILIO_AUTH_TOKEN=
export TWILIO_FROM_NUMBER=
export ALERT_TARGET_PHONE=
export PYTHONUNBUFFERED=1
export EVAL_MODEL
export EVAL_CONFIDENCE

python eval_dataset.py | tee benchmark.log

echo "==> Build benchmark summary"
python - <<'PY'
import json
import re
from datetime import datetime, timezone
from pathlib import Path

log_text = Path("benchmark.log").read_text(errors="ignore")

def get_int(pattern: str) -> int:
    m = re.search(pattern, log_text)
    return int(m.group(1)) if m else 0

def get_float(pattern: str) -> float:
    m = re.search(pattern, log_text)
    return float(m.group(1)) if m else 0.0

tp = get_int(r"True Positives .*?:\s+(\d+)")
fn = get_int(r"False Negatives .*?:\s+(\d+)")
fp = get_int(r"False Positives .*?:\s+(\d+)")
tn = get_int(r"True Negatives .*?:\s+(\d+)")
precision = get_float(r"Precision:\s+([0-9.]+)")
recall = get_float(r"Recall:\s+([0-9.]+)")
f1 = get_float(r"F1 Score:\s+([0-9.]+)")
total = tp + fn + fp + tn
accuracy = ((tp + tn) / total) if total else 0.0

summary = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "tp": tp,
    "fn": fn,
    "fp": fp,
    "tn": tn,
    "precision": round(precision, 4),
    "recall": round(recall, 4),
    "f1": round(f1, 4),
    "accuracy": round(accuracy, 4),
    "total_videos": total,
}

Path("benchmark_summary.json").write_text(json.dumps(summary, indent=2))

md = "\n".join([
    "# 182-Video Benchmark Summary",
    "",
    f"- Timestamp (UTC): {summary['timestamp_utc']}",
    f"- Total videos: {summary['total_videos']}",
    f"- TP: {summary['tp']}",
    f"- FN: {summary['fn']}",
    f"- FP: {summary['fp']}",
    f"- TN: {summary['tn']}",
    f"- Precision: {summary['precision']}",
    f"- Recall: {summary['recall']}",
    f"- F1: {summary['f1']}",
    f"- Accuracy: {summary['accuracy']}",
    "",
])
Path("benchmark_summary.md").write_text(md)
print(md)
PY
