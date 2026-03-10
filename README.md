# ShopliftGuard AI

Real-time shoplifting detection MVP with FastAPI, YOLO11 tracking/pose, and a live web dashboard.

## Current Capabilities
- Detects and tracks people, bags, and merchandise with YOLO11 + BoTSORT.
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
- SMTP: `SMTP_SERVER`, `SMTP_PORT`, `SMTP_SECURITY`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `ALERT_TARGET_EMAIL`
- Twilio: `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_FROM_NUMBER`, `ALERT_TARGET_PHONE`
- Detector model override: `DETECTOR_MODEL` (default: `yolo11s`)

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

### F) Single Video Analysis
```bash
cd /path/to/shoplifting-detector
source .venv/bin/activate
python test_accuracy.py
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

### I) Smoke Validation
Use this before merge or after backend changes.
```bash
.github/scripts/ci_smoke.sh
```

### J) Runtime Artifact Cleanup
Dry-run cleanup for alert clips and recordings older than 14 days while always keeping the newest 25 per category:
```bash
python backend/cleanup_runtime_artifacts.py
```

Apply cleanup:
```bash
python backend/cleanup_runtime_artifacts.py --apply
```

Include uploaded source videos too:
```bash
python backend/cleanup_runtime_artifacts.py --include-uploads --apply
```

## Important Notes
- `DEMO_MODE` / `DEFAULT_SOURCE` env knobs are not used to auto-start a source in current backend flow.
- Detection uses a pickup-chain heuristic: empty-hand source reach -> hand returns with item -> conceal to bag/pocket.
- Precision-first behavior now requires explicit source contact (custom zone or recognized fixture like fridge/freezer). If you want low false positives on real store footage, draw zones over the merchandise areas you want monitored.
- Dataset videos and model weights are local assets (`dataset/`, `*.pt`) and are ignored by git.
- `backend/alerts` and `backend/recordings` can grow quickly; add retention practices for long-running use.
- `SMTP_SECURITY=auto` infers implicit SSL on port `465` and STARTTLS on `587`/`25`/`2525`. Run `python backend/test_notifier.py` before live testing to print transport issues clearly.

## Tech Stack
- Detection/Tracking: Ultralytics YOLO11 + BoTSORT
- Backend: FastAPI + Uvicorn + OpenCV
- Frontend: Vanilla HTML/CSS/JS
- Optional services: Supabase, Twilio, SMTP
