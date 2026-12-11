# ShopliftGuard AI

Real-time shoplifting detection MVP with FastAPI, configurable YOLO tracking/pose models, and a live web dashboard.

## Current Capabilities
- Detects and tracks people, bags, and merchandise with configurable Ultralytics detectors + pose + tracking.
- Applies an evidence-chain state machine (Flow 1) and context-zone suppression (Flow 3).
- Streams annotated video, pushes real-time alerts over WebSocket, and saves alert clips.
- Supports uploaded videos, demo source, and browser webcam streaming (`/ws/stream`).
- Can persist alerts/clips to Supabase and send optional Twilio/SMTP notifications.

## Project Structure
- `backend/`: FastAPI server + detection pipeline.
- `frontend/`: single-page command center UI.
- `shopliftguard-mobile/`: Expo WebView wrapper.
- `ISSUES/`: flow evaluation notes and benchmark reports.
- `eval_dataset.py`: full dataset benchmark runner.

## Prerequisites
- Python 3.11+ (3.11 recommended)
- pip
- Git
- Optional: Docker + Docker Compose
- Optional (mobile): Node.js + npm

## Required Environment Variables
The app currently requires Google OAuth for dashboard access.

- `GOOGLE_CLIENT_ID`
- `GOOGLE_CLIENT_SECRET`
- `SECRET_KEY`

Optional integrations:
- Supabase: `SUPABASE_URL`, `SUPABASE_KEY`
- SMTP: `SMTP_SERVER`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `ALERT_TARGET_EMAIL`
- Twilio: `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_FROM_NUMBER`, `ALERT_TARGET_PHONE`
- Detector/runtime overrides:
  - `DETECTOR_MODEL` (default family label: `yolo11s`)
  - `DETECTOR_WEIGHTS` / `DETECTOR_POSE_WEIGHTS`
  - `DETECTOR_TRACKER` (`botsort.yaml` or `bytetrack.yaml`, default `bytetrack.yaml`)
  - `DETECTOR_IMGSZ` or `DETECTOR_DET_IMGSZ` + `DETECTOR_POSE_IMGSZ`
  - `DETECTOR_CONFIDENCE`
  - `BENCHMARK_MODE`
  - `DETECTOR_SCORING_MODE` (`kinematic` default / `heuristic` fallback) — live scorer; see below
  - `KINEMATIC_THRESHOLD` (default `0.50`) and `KINEMATIC_SCORE_EVERY_FRAMES` (default `30`)
- Privacy governance & egress controls (see [Retail Privacy Governance Policy](docs/PRIVACY_GOVERNANCE.md)):
  - `ALLOWED_REMOTE_API_HOSTS` (default `localhost:8000,127.0.0.1:8000`) — server-managed allowlist for remote GPU endpoints
  - `ALLOW_DEV_TUNNEL_HOSTS` (default `false`) — enable `*.loca.lt` in CSP and egress policy only during local development
  - `EGRESS_APPROVAL_CONTACT` — contact displayed when a remote host is rejected
  - `AUDIT_DB_PATH` (default `backend/audit_logs.db`) — SQLite store for media access audit logs

## Live Scoring (Kinematic Ensemble)
The live pipeline scores with the trained Temporal Pose Sequence + Multi-Window
Trees ensemble by default (`DETECTOR_SCORING_MODE=kinematic`). Per-frame YOLO
tracking/annotation still runs on every frame; every 3rd frame is sampled into
a rolling 32-frame window, which is scored in a background thread every 30
frames (about once a second at 25fps) once the window is full. A score at or
above `KINEMATIC_THRESHOLD` fires one alert (with the usual 60s per-person
cooldown and 6s clip), attributed to the most recently active tracked person.
- Live alerts are delayed by the scoring time (~1s per score) — an incident is
  not alerted the instant it happens, but after the next window score.
- If the ensemble weights are missing or fail to load, the Detector logs a
  warning and falls back to the heuristic pickup-chain FSM for that instance.
  Set `DETECTOR_SCORING_MODE=heuristic` to use the FSM explicitly.
- Uploaded videos get one final synchronous score on the buffered window when
  the file is exhausted, so the tail of a video is not missed.
- The HUD shows the scoring mode and the last kinematic probability.
- Eval/predict still use `EVAL_MODE=kinematic` (`python eval_dataset.py`,
  `python scripts/predict_kinematic.py <video.mp4>`); that path is unchanged.

## Local Setup (Fresh Clone)

### 1) Clone
```bash
git clone https://github.com/Yz613/shoplifting-detector.git
cd shoplifting-detector
```

### 2) Create virtualenv and install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

### 3) Configure env
```bash
cp backend/.env.example backend/.env
```
Fill in at least:
- `GOOGLE_CLIENT_ID`
- `GOOGLE_CLIENT_SECRET`
- `SECRET_KEY`

Google OAuth redirect URIs must include:
- `http://localhost:8000/auth` (local)
- your deployed `/auth` URL (for production)

### 4) Run backend
```bash
cd backend
python app.py
```

### 5) Use the dashboard
Open `http://localhost:8000`, login with Google, then select a source from the UI:
- `Demo`
- `Upload`
- `Webcam` (browser camera stream to backend)

## Workflows

### A) Local Development
Use this when editing backend/frontend behavior.
```bash
cd backend
python app.py
```

### B) Demo Smoke Test
Use this for fast validation without camera hardware.
1. Start backend.
2. Click `Demo` in the UI.

### C) Upload Video Workflow
Use this for deterministic reproduction.
1. Start backend.
2. Click `Upload` and choose a local mp4.

### D) Browser Webcam Workflow
Use this when server-side camera capture is unavailable.
1. Start backend.
2. Click `Webcam`.
3. Allow browser camera permission.

### E) Full Benchmark Evaluation
Runs against `dataset/shoplifting/*.mp4` and `dataset/normal/*.mp4`.
```bash
cd /path/to/shoplifting-detector
source .venv/bin/activate
python eval_dataset.py
```

Useful eval overrides:
```bash
BENCHMARK_MODE=true \
DETECTOR_WEIGHTS=yolo26m.pt \
DETECTOR_POSE_WEIGHTS=yolo26s-pose.pt \
DETECTOR_TRACKER=bytetrack.yaml \
DETECTOR_IMGSZ=640 \
DETECTOR_CONFIDENCE=0.35 \
python eval_dataset.py
```

Best measured profile from the 2026-03-10 ablation pass:
```bash
BENCHMARK_MODE=true \
DETECTOR_MODEL=yolo11s \
DETECTOR_WEIGHTS=yolo11s.pt \
DETECTOR_POSE_WEIGHTS=yolo11s-pose.pt \
DETECTOR_TRACKER=bytetrack.yaml \
DETECTOR_IMGSZ=480 \
DETECTOR_CONFIDENCE=0.35 \
python eval_dataset.py
```

### E3) Detector Ablation Matrix
Runs a small grid over detector/pose/tracker/imgsz/confidence and writes an aggregate JSON report.
```bash
python scripts/run_detector_ablation.py \
  --detector yolo11n.pt \
  --detector yolo26s.pt \
  --pose yolo11n-pose.pt \
  --pose yolo26s-pose.pt \
  --tracker botsort.yaml \
  --tracker bytetrack.yaml \
  --imgsz 480 \
  --imgsz 640 \
  --confidence 0.35 \
  --pos-range 0:10 \
  --neg-range 0:10
```

### E2) Full Benchmark On GitHub VM (No Local Compute)
Use this to run the full 182-video benchmark in GitHub Actions instead of your local machine.

1. Prepare a dataset archive (`zip` or `tar.*`) that contains:
   - `shoplifting/*.mp4`
   - `normal/*.mp4`
2. In GitHub repo settings, add secret (public/signed URL path):
   - `DATASET_ARCHIVE_URL` (required unless you pass `dataset_url` manually at dispatch time)
3. Optional secret:
   - `DATASET_ARCHIVE_SHA256` (recommended integrity check)
4. Open Actions -> `Full Benchmark VM` -> `Run workflow`.
5. For private repos, prefer release asset mode:
   - Leave `dataset_url` empty
   - Set `release_tag` (for example `dataset-v1`)
   - Set `release_asset_name` (exact filename, for example `dataset-182.zip`)
6. If you accidentally pass a GitHub release tag page URL as `dataset_url` (for example `.../releases/tag/...`), the workflow now auto-resolves a zip/tar asset from that release.

Optional CLI trigger:
```bash
gh workflow run "Full Benchmark VM" \
  --field release_tag="dataset-v1" \
  --field release_asset_name="dataset-182.zip" \
  --field model="yolo11n" \
  --field confidence="0.35"
```

Artifacts uploaded by workflow:
- `benchmark.log`
- `benchmark_summary.json`
- `benchmark_summary.md`

### E4) Hard-Case Mining On GitHub VM
Use this to run the best known benchmark profile remotely and produce a fine-tuning seed set from false negatives and false positives.

Workflow:
- `Actions` -> `Hard Case Mining VM` -> `Run workflow`

Recommended defaults:
- `detector_model`: `yolo11s`
- `detector_weights`: `yolo11s.pt`
- `pose_weights`: `yolo11s-pose.pt`
- `tracker`: `bytetrack.yaml`
- `imgsz`: `480`
- `confidence`: `0.35`
- `pos_end`: `20`
- `neg_end`: `20`

Artifacts uploaded by workflow:
- `hard_case_mining.log`
- `hard_case_summary.json`
- `hard_case_details.json`
- `training_workspace_seed.tar.gz`

### F) Single Video Analysis
```bash
cd /path/to/shoplifting-detector
source .venv/bin/activate
python test_accuracy.py
```

### F2) Detector Runtime Introspection
The backend exposes the active runtime config at:
- `GET /api/detector/config`

### I) Training Workspace Bootstrap
Prepares a local workspace for custom retail detector experiments.
```bash
python scripts/prepare_retail_training.py
```

This creates:
- `dataset/training_workspace/retail_detector.yaml`
- `dataset/training_workspace/teacher_prompts.txt`
- `dataset/training_workspace/TRAINING_PLAN.md`

### J) Labeling Frame Export
Extract representative frames from the benchmark videos for manual review or pseudo-labeling.
```bash
python scripts/extract_labeling_frames.py \
  --input-glob 'dataset/shoplifting/*.mp4' \
  --input-glob 'dataset/normal/*.mp4'
```

### J2) Hard-Case Mining From Benchmark Runs
After a benchmark run with `EVAL_OUTPUT_DETAILS_JSON=...`, export false-negative and false-positive frames into the training workspace.
```bash
python scripts/export_hard_cases.py \
  --details-json tmp/finetune_seed_20x20_details.json \
  --output-dir dataset/training_workspace/hard_cases
```

### J3) Pseudo-Label Bootstrap
Seed YOLO-format labels for people, bags, and fixtures on the hard-case frames.
```bash
python scripts/bootstrap_pseudo_labels.py \
  --images-dir dataset/training_workspace/hard_cases \
  --model yolo11s.pt \
  --labels-dir dataset/training_workspace/pseudo_labels/hard_cases_seed
```

### K) Temporal Manifest Build
Create a CSV manifest for a second-stage X3D/SlowFast clip verifier.
```bash
python scripts/build_temporal_manifest.py \
  --positive-glob 'dataset/shoplifting/*.mp4' \
  --negative-glob 'dataset/normal/*.mp4'
```

### G) Docker
```bash
cd /path/to/shoplifting-detector
docker compose up --build
```

### H) Mobile Wrapper (Expo)
```bash
cd shopliftguard-mobile
npm install
npm run start
```

## Important Notes
- `DEMO_MODE` / `DEFAULT_SOURCE` env knobs are not used to auto-start a source in current backend flow.
- Detection uses a pickup-chain heuristic: empty-hand source reach -> hand returns with item -> conceal to bag/pocket.
- The detector now supports separate object and pose checkpoints. Use this to benchmark `yolo26m.pt` + `yolo26s-pose.pt` style combinations instead of forcing both tasks onto the same family/size.
- `ByteTrack` is now the default tracker because it outperformed `BoTSORT` in the 2026-03-10 subset ablation.
- `BENCHMARK_MODE=true` disables alert clip buffering/saving so full-dataset evaluation stays closer to pure detection cost.
- The current heuristic still treats a broad set of COCO classes as potential handheld items. The next real accuracy step is a custom retail detector, not just a larger generic checkpoint.
- Precision-first behavior now requires explicit source contact (custom zone or recognized fixture like fridge/freezer). If you want low false positives on real store footage, draw zones over the merchandise areas you want monitored.
- Dataset videos and model weights are local assets (`dataset/`, `*.pt`) and are ignored by git.
- `backend/alerts` and `backend/recordings` can grow quickly; add retention practices for long-running use.

## Tech Stack
- Detection/Tracking: Ultralytics YOLO11 / YOLO26 / RT-DETR checkpoints + BoTSORT or ByteTrack
- Backend: FastAPI + Uvicorn + OpenCV
- Frontend: Vanilla HTML/CSS/JS
- Optional services: Supabase, Twilio, SMTP
