#!/usr/bin/env bash
set -euo pipefail

LOG_PATH="${LOG_PATH:-benchmark.log}"
touch "${LOG_PATH}"
exec > >(tee -a "${LOG_PATH}") 2>&1

DATASET_URL="${DATASET_URL:-}"
DATASET_SHA256="${DATASET_SHA256:-}"
DATASET_RELEASE_TAG="${DATASET_RELEASE_TAG:-}"
DATASET_RELEASE_ASSET_NAME="${DATASET_RELEASE_ASSET_NAME:-}"
GITHUB_REPOSITORY="${GITHUB_REPOSITORY:-}"
GITHUB_TOKEN="${GITHUB_TOKEN:-}"
EVAL_MODEL="${EVAL_MODEL:-yolo11n}"
EVAL_CONFIDENCE="${EVAL_CONFIDENCE:-0.35}"
EVAL_MODE="${EVAL_MODE:-kinematic_live}"
EVAL_POS_START="${EVAL_POS_START:-0}"
EVAL_POS_END="${EVAL_POS_END:--1}"
EVAL_NEG_START="${EVAL_NEG_START:-0}"
EVAL_NEG_END="${EVAL_NEG_END:--1}"
EVAL_OUTPUT_JSON="${EVAL_OUTPUT_JSON:-}"

echo "==> Python environment"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements.txt

echo "==> Download dataset archive"
ARCHIVE_PATH="/tmp/dataset_archive"

if [[ -n "${DATASET_URL}" ]]; then
  echo "Using DATASET_URL input/secret"
  if [[ "${DATASET_URL}" =~ ^https://github.com/([^/]+)/([^/]+)/releases/tag/(.+)$ ]]; then
    URL_OWNER="${BASH_REMATCH[1]}"
    URL_REPO="${BASH_REMATCH[2]}"
    URL_TAG="${BASH_REMATCH[3]}"
    if [[ -z "${GITHUB_TOKEN}" ]]; then
      echo "ERROR: DATASET_URL points to a GitHub release tag page and requires GITHUB_TOKEN to resolve private assets."
      exit 1
    fi
    echo "Detected release tag URL. Resolving assets via GitHub API (${URL_OWNER}/${URL_REPO} tag=${URL_TAG})"
    RELEASE_JSON="/tmp/release_from_url.json"
    curl -fsSL \
      -H "Authorization: Bearer ${GITHUB_TOKEN}" \
      -H "Accept: application/vnd.github+json" \
      "https://api.github.com/repos/${URL_OWNER}/${URL_REPO}/releases/tags/${URL_TAG}" \
      -o "${RELEASE_JSON}"

    ASSET_ID="$(python - <<'PY'
import json
import os
from pathlib import Path

release = json.loads(Path("/tmp/release_from_url.json").read_text())
prefer_name = os.environ.get("DATASET_RELEASE_ASSET_NAME", "").strip()
assets = release.get("assets", [])

if prefer_name:
    for asset in assets:
        if asset.get("name") == prefer_name:
            print(asset.get("id", ""))
            raise SystemExit(0)

allowed = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.xz")
for asset in assets:
    n = (asset.get("name") or "").lower()
    if n.endswith(allowed):
        print(asset.get("id", ""))
        raise SystemExit(0)

print("")
PY
)"

    if [[ -z "${ASSET_ID}" ]]; then
      echo "ERROR: Could not resolve a downloadable archive asset from release tag URL."
      echo "Set release_asset_name input explicitly, or upload a .zip/.tar.* asset."
      python - <<'PY'
import json
from pathlib import Path
release = json.loads(Path("/tmp/release_from_url.json").read_text())
print("Available assets:")
for asset in release.get("assets", []):
    print(f"- {asset.get('name')}")
PY
      exit 1
    fi

    curl -fL --retry 5 --retry-all-errors \
      -H "Authorization: Bearer ${GITHUB_TOKEN}" \
      -H "Accept: application/octet-stream" \
      "https://api.github.com/repos/${URL_OWNER}/${URL_REPO}/releases/assets/${ASSET_ID}" \
      -o "${ARCHIVE_PATH}"
  else
    curl -fL --retry 5 --retry-all-errors "${DATASET_URL}" -o "${ARCHIVE_PATH}"
  fi
elif [[ -n "${DATASET_RELEASE_TAG}" && -n "${DATASET_RELEASE_ASSET_NAME}" ]]; then
  if [[ -z "${GITHUB_REPOSITORY}" || -z "${GITHUB_TOKEN}" ]]; then
    echo "ERROR: Missing GITHUB_REPOSITORY or GITHUB_TOKEN for private release asset download."
    exit 1
  fi
  echo "Using GitHub release asset: tag=${DATASET_RELEASE_TAG} asset=${DATASET_RELEASE_ASSET_NAME}"
  RELEASE_JSON="/tmp/release.json"
  curl -fsSL \
    -H "Authorization: Bearer ${GITHUB_TOKEN}" \
    -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/${GITHUB_REPOSITORY}/releases/tags/${DATASET_RELEASE_TAG}" \
    -o "${RELEASE_JSON}"

  ASSET_ID="$(python - <<'PY'
import json
import os
from pathlib import Path

release = json.loads(Path("/tmp/release.json").read_text())
name = os.environ["DATASET_RELEASE_ASSET_NAME"]
for asset in release.get("assets", []):
    if asset.get("name") == name:
        print(asset.get("id", ""))
        break
else:
    print("")
PY
)"

  if [[ -z "${ASSET_ID}" ]]; then
    echo "ERROR: Asset '${DATASET_RELEASE_ASSET_NAME}' not found under release tag '${DATASET_RELEASE_TAG}'."
    echo "Available assets:"
    python - <<'PY'
import json
from pathlib import Path
release = json.loads(Path("/tmp/release.json").read_text())
for asset in release.get("assets", []):
    print(f"- {asset.get('name')}")
PY
    exit 1
  fi

  curl -fL --retry 5 --retry-all-errors \
    -H "Authorization: Bearer ${GITHUB_TOKEN}" \
    -H "Accept: application/octet-stream" \
    "https://api.github.com/repos/${GITHUB_REPOSITORY}/releases/assets/${ASSET_ID}" \
    -o "${ARCHIVE_PATH}"
else
  echo "ERROR: No dataset source configured."
  echo "Provide one of:"
  echo "  1) DATASET_URL (workflow input dataset_url or secret DATASET_ARCHIVE_URL)"
  echo "  2) release_tag + release_asset_name workflow inputs for private GitHub release asset download"
  exit 1
fi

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
export EVAL_MODE
export EVAL_POS_START
export EVAL_POS_END
export EVAL_NEG_START
export EVAL_NEG_END
export EVAL_OUTPUT_JSON

python eval_dataset.py

echo "==> Build benchmark summary"
python - <<'PY'
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

metrics_path = Path("benchmark_metrics.json")
log_text = Path("benchmark.log").read_text(errors="ignore")

def get_int(pattern: str) -> int:
    m = re.search(pattern, log_text)
    return int(m.group(1)) if m else 0

def get_float(pattern: str) -> float:
    m = re.search(pattern, log_text)
    return float(m.group(1)) if m else 0.0

if metrics_path.exists():
    metrics = json.loads(metrics_path.read_text())
    eval_mode = str(metrics.get("eval_mode") or os.environ.get("EVAL_MODE", "kinematic_live"))
    fallback_active = bool(metrics.get("fallback_active", False))
    fallback_reason = metrics.get("fallback_reason")
    tp = int(metrics.get("tp", 0))
    fn = int(metrics.get("fn", 0))
    fp = int(metrics.get("fp", 0))
    tn = int(metrics.get("tn", 0))
    precision = float(metrics.get("precision", 0.0))
    recall = float(metrics.get("recall", 0.0))
    f1 = float(metrics.get("f1", 0.0))
    accuracy = float(metrics.get("accuracy", 0.0))
    total = tp + fn + fp + tn
else:
    eval_mode = os.environ.get("EVAL_MODE", "kinematic_live")
    fallback_active = False
    fallback_reason = None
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
    "eval_mode": eval_mode,
    "fallback_active": fallback_active,
    "fallback_reason": fallback_reason,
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
    f"- Eval mode: {summary['eval_mode']}",
    f"- Fallback active: {summary['fallback_active']}",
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
