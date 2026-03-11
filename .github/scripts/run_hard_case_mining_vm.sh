#!/usr/bin/env bash
set -euo pipefail

LOG_PATH="${LOG_PATH:-hard_case_mining.log}"
touch "${LOG_PATH}"
exec > >(tee -a "${LOG_PATH}") 2>&1

DATASET_URL="${DATASET_URL:-}"
DATASET_SHA256="${DATASET_SHA256:-}"
DATASET_RELEASE_TAG="${DATASET_RELEASE_TAG:-}"
DATASET_RELEASE_ASSET_NAME="${DATASET_RELEASE_ASSET_NAME:-}"
GITHUB_REPOSITORY="${GITHUB_REPOSITORY:-}"
GITHUB_TOKEN="${GITHUB_TOKEN:-}"
DETECTOR_MODEL="${DETECTOR_MODEL:-yolo11s}"
DETECTOR_WEIGHTS="${DETECTOR_WEIGHTS:-yolo11s.pt}"
DETECTOR_POSE_WEIGHTS="${DETECTOR_POSE_WEIGHTS:-yolo11s-pose.pt}"
DETECTOR_TRACKER="${DETECTOR_TRACKER:-bytetrack.yaml}"
DETECTOR_IMGSZ="${DETECTOR_IMGSZ:-480}"
DETECTOR_CONFIDENCE="${DETECTOR_CONFIDENCE:-0.35}"
EVAL_POS_START="${EVAL_POS_START:-0}"
EVAL_POS_END="${EVAL_POS_END:-20}"
EVAL_NEG_START="${EVAL_NEG_START:-0}"
EVAL_NEG_END="${EVAL_NEG_END:-20}"
EVAL_POS_CAP="${EVAL_POS_CAP:-}"
EVAL_NEG_CAP="${EVAL_NEG_CAP:-}"
HARD_CASE_SKIP_BENCHMARK="${HARD_CASE_SKIP_BENCHMARK:-false}"
HARD_CASE_GENERATE_WORKSPACE="${HARD_CASE_GENERATE_WORKSPACE:-true}"
HARD_CASE_SUMMARY_JSON="${HARD_CASE_SUMMARY_JSON:-hard_case_summary.json}"
HARD_CASE_DETAILS_JSON="${HARD_CASE_DETAILS_JSON:-hard_case_details.json}"
HARD_CASE_WORKSPACE="${HARD_CASE_WORKSPACE:-dataset/training_workspace}"

if [[ -n "${EVAL_POS_CAP}" ]]; then
  if (( EVAL_POS_END < 0 || EVAL_POS_END > EVAL_POS_CAP )); then
    EVAL_POS_END="${EVAL_POS_CAP}"
  fi
fi

if [[ -n "${EVAL_NEG_CAP}" ]]; then
  if (( EVAL_NEG_END < 0 || EVAL_NEG_END > EVAL_NEG_CAP )); then
    EVAL_NEG_END="${EVAL_NEG_CAP}"
  fi
fi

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
    exit 1
  fi

  curl -fL --retry 5 --retry-all-errors \
    -H "Authorization: Bearer ${GITHUB_TOKEN}" \
    -H "Accept: application/octet-stream" \
    "https://api.github.com/repos/${GITHUB_REPOSITORY}/releases/assets/${ASSET_ID}" \
    -o "${ARCHIVE_PATH}"
else
  echo "ERROR: No dataset source configured."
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

echo "==> Run hard-case benchmark"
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
export BENCHMARK_MODE=true
export DETECTOR_MODEL
export DETECTOR_WEIGHTS
export DETECTOR_POSE_WEIGHTS
export DETECTOR_TRACKER
export DETECTOR_IMGSZ
export DETECTOR_CONFIDENCE
export EVAL_POS_START
export EVAL_POS_END
export EVAL_NEG_START
export EVAL_NEG_END
export EVAL_OUTPUT_JSON="${HARD_CASE_SUMMARY_JSON}"
export EVAL_OUTPUT_DETAILS_JSON="${HARD_CASE_DETAILS_JSON}"

if [[ "${HARD_CASE_SKIP_BENCHMARK}" != "true" ]]; then
  python eval_dataset.py
else
  echo "Skipping benchmark phase; using existing ${HARD_CASE_SUMMARY_JSON} and ${HARD_CASE_DETAILS_JSON}"
fi

echo "==> Build training workspace and hard-case exports"
if [[ "${HARD_CASE_GENERATE_WORKSPACE}" == "true" ]]; then
  python scripts/prepare_retail_training.py --workspace "${HARD_CASE_WORKSPACE}"
  python scripts/export_hard_cases.py \
    --details-json "${HARD_CASE_DETAILS_JSON}" \
    --output-dir "${HARD_CASE_WORKSPACE}/hard_cases"
  python scripts/bootstrap_pseudo_labels.py \
    --images-dir "${HARD_CASE_WORKSPACE}/hard_cases" \
    --model "${DETECTOR_WEIGHTS}" \
    --labels-dir "${HARD_CASE_WORKSPACE}/pseudo_labels/hard_cases_seed"

  echo "==> Create artifact tarball"
  tar -czf training_workspace_seed.tar.gz "${HARD_CASE_WORKSPACE}"
else
  echo "Skipping workspace export phase"
fi

echo "==> Hard-case mining complete"
