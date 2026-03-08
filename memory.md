# ShopliftGuard Project Handoff (for a new Claude Code session)

## Snapshot
- Project: `shoplifting-detector` (FastAPI + CV detection + dashboard + optional mobile wrapper)
- Local path at handoff: `/Users/yehudazahler/Personal Projects/shoplifting-detector`
- Branch at handoff: `main`
- HEAD commit at handoff: `f895e38` (`chore: checkpoint working tree before handoff docs`)
- Remote: `origin https://github.com/Yz613/shoplifting-detector.git`
- Working tree status at handoff: clean
- Date of this handoff: 2026-03-07 (America/New_York)

## Session Update (2026-03-08)
This follow-up session completed the previously queued execution order:
1. Task 1: `/api/alerts/history` duplication removed (single canonical route in `backend/app.py`)
2. Task 2: setup reproducibility improvements (`README.md`, `.gitignore`, `backend/.env.example`)
3. Task 4: full 182-video benchmark re-run completed and published

Latest benchmark report:
- `ISSUES/06_eval_rerun_2026-03-08.md`
- Final metrics from re-run: TP 39, FN 53, FP 25, TN 65, Precision 0.61, Recall 0.42, F1 0.50

## What The Project Does
This system detects possible shoplifting behavior from video streams by combining:
- YOLO11 object + pose inference
- BoTSORT tracking
- A state-machine concealment heuristic (Flow 1)
- Context-zone suppression and dynamic spatial scaling (Flow 3)

It serves:
- Live annotated video stream
- Real-time alert feed over WebSocket
- Alert history APIs
- Clip recording/export
- Optional cloud persistence (Supabase)
- Optional email/SMS notifications

---

## What Is Already Completed
1. Core backend server is implemented in FastAPI with:
- OAuth login endpoints (`/login`, `/auth`, `/logout`)
- Stream endpoints (`/video_feed`, `/ws`, `/ws/stream`)
- Alert endpoints (`/api/alerts`, `/api/alerts/history`, archive/clear endpoints)
- Upload/recording/clip endpoints

2. Detection logic is implemented and integrated:
- Flow 1 evidence-chain FSM (`IDLE -> HAS_ITEM -> ATTEMPT_CONCEAL -> CONCEAL_LIKELY`)
- Flow 3 context-aware checkout suppression + dynamic pocket scaling (`width * 0.18`)
- Rolling frame buffer and async clip saving

3. Frontend command-center dashboard is implemented:
- Live view, alert feed, history view, recording review
- Upload/demo/webcam controls
- Browser webcam frame streaming through `/ws/stream`
- Zone drawing and save/clear API integration

4. Cloud and notification integrations are present:
- Supabase DB + storage hooks (if env vars are set)
- Twilio SMS + SMTP email hooks (if env vars are set)

5. Performance and reliability improvements already landed in recent commits:
- Reduced webcam frame size and ping-pong flow-control
- Faster clip generation
- Pending clip flush on websocket disconnect
- API URL defaults for local development

6. Evaluation artifacts and flow analysis docs exist:
- Flow 1/3 evaluation notes in `ISSUES/`
- Final integrated benchmark report on 182 videos

---

## Findings, Decisions, Conclusions To Date
1. Flow selection decision:
- Flow 2 was discarded due very low recall.
- The chosen production direction is Flow 1 + Flow 3 integration.

2. Benchmark conclusion from current docs:
- Full-dataset metrics (`ISSUES/05_final_integration_results.md`): Precision 57%, Recall 55%, F1 56%.
- Team conclusion in docs: conservative but viable MVP under free-tier constraints.

3. Architecture decision:
- Browser webcam streaming was added to avoid reliance on direct server camera hardware.

4. Operational decision:
- Cloud integrations are optional; system still runs locally without Supabase/Twilio/SMTP.

5. Version-control safeguard completed in this session:
- Pre-edit checkpoint commit was made before document changes (`f895e38`).

---

## Non-Obvious Constraints and Discoveries
1. Auth is mandatory in current UX:
- `/` redirects to `/login` if no session.
- Without valid Google OAuth credentials, normal app usage is blocked.

2. README drift exists:
- README still references older behavior and env controls (`DEMO_MODE`, `DEFAULT_SOURCE`) that do not actually drive startup behavior in current `app.py`.
- App starts idle and waits for user source selection (upload/demo/webcam button flows).

3. Duplicate route definition exists:
- `/api/alerts/history` appears twice in `backend/app.py` with different behaviors.
- This should be unified to a single source of truth.

4. SMTP default mismatch risk:
- `notifier.py` uses `smtplib.SMTP_SSL` while default port is `587` (commonly STARTTLS, not implicit SSL).
- Notification reliability may vary unless env values are explicitly aligned.

5. Model files are not tracked:
- `*.pt` is ignored in `.gitignore`.
- First run may require model download if local weights are absent.

6. Large local artifacts:
- `backend/alerts` is ~8.3 GB and `backend/recordings` is ~7.9 GB at handoff.
- Disk cleanup/retention policy is needed for sustained local usage.

7. Dataset is local-only and ignored:
- `dataset/` is gitignored; evaluation reproducibility requires local dataset availability.

8. Branch state:
- `main` is far ahead of `feature/flow1-evidence-chain` and `feature/flow3-context-aware-zones`, implying those flow ideas are already integrated and further evolved on `main`.

---

## Key Files and Their Roles
### Root
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/README.md`: legacy overview and quick-start (partially outdated)
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/docker-compose.yml`: container orchestration for backend service
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/Dockerfile`: container build recipe
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/start.sh`: local launch helper
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/render.yaml`: Render deployment config + environment variable declarations
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/eval_dataset.py`: full benchmark runner over `dataset/shoplifting` and `dataset/normal`
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/test_accuracy.py`: single-video analysis helper
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/download_training_data.py`: transfer-learning data prep scaffold
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/export_tensorrt.py`: TensorRT export helper
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/.security-audit.json`: local security scan findings history

### Backend
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/backend/app.py`: FastAPI entrypoint, auth, APIs, ws, source lifecycle
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/backend/detector.py`: core detection + tracking + heuristic state machine + clip buffering
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/backend/alert_manager.py`: alert lifecycle, cooldown, history, cloud writes, callbacks
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/backend/notifier.py`: Twilio + SMTP notification dispatcher
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/backend/requirements.txt`: Python dependencies
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/backend/test_notifier.py`: notification test script
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/backend/uploads/`: uploaded source videos (local runtime data)
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/backend/recordings/`: full recording outputs (local runtime data)
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/backend/alerts/`: generated alert clip outputs (local runtime data)

### Frontend
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/frontend/index.html`: single-page dashboard UI + JS integration logic

### Mobile wrapper (Expo)
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/shopliftguard-mobile/App.js`: WebView wrapper to hosted backend
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/shopliftguard-mobile/package.json`: Expo scripts/dependencies
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/shopliftguard-mobile/app.json`: Expo config

### Evaluation / design history
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/ISSUES/01_flow1_evidence_chain.md`
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/ISSUES/01_flow1_results.md`
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/ISSUES/03_flow3_context_zones.md`
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/ISSUES/03_flow3_results.md`
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/ISSUES/04_integration_plan.md`
- `/Users/yehudazahler/Personal Projects/shoplifting-detector/ISSUES/05_final_integration_results.md`

---

## Prerequisites and Dependencies
1. Required tools
- Git
- Python 3.11+ (3.11 recommended to match Docker base image)
- `pip`
- Optional: Docker + Docker Compose
- Optional (mobile): Node.js + npm + Expo CLI/device simulator

2. Required Python dependencies
- Installed from `backend/requirements.txt`

3. Required runtime credentials for normal UI usage
- `GOOGLE_CLIENT_ID`
- `GOOGLE_CLIENT_SECRET`
- `SECRET_KEY` (session signing)

4. Optional integrations
- Supabase:
  - `SUPABASE_URL`
  - `SUPABASE_KEY`
- SMTP:
  - `SMTP_SERVER`
  - `SMTP_PORT`
  - `SMTP_USERNAME`
  - `SMTP_PASSWORD`
  - `ALERT_TARGET_EMAIL`
- Twilio:
  - `TWILIO_ACCOUNT_SID`
  - `TWILIO_AUTH_TOKEN`
  - `TWILIO_FROM_NUMBER`
  - `ALERT_TARGET_PHONE`

5. Data/model prerequisites
- Evaluation dataset expected at:
  - `dataset/shoplifting/*.mp4`
  - `dataset/normal/*.mp4`
- YOLO weights are not tracked in git (`*.pt` ignored); downloads may occur at first inference run if missing.

---

## Zero-Context Setup From Scratch (Copy/Paste Command Sequence)
### A) Clone and enter project
```bash
git clone https://github.com/Yz613/shoplifting-detector.git
cd shoplifting-detector
```

### B) Create virtual environment and install backend deps
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

### C) Configure environment (backend/.env)
```bash
cat > backend/.env <<'EOF'
GOOGLE_CLIENT_ID=your_google_client_id
GOOGLE_CLIENT_SECRET=your_google_client_secret
SECRET_KEY=replace_with_long_random_secret

# Optional cloud persistence
# SUPABASE_URL=
# SUPABASE_KEY=

# Optional SMTP
# SMTP_SERVER=smtp.gmail.com
# SMTP_PORT=465
# SMTP_USERNAME=
# SMTP_PASSWORD=
# ALERT_TARGET_EMAIL=

# Optional Twilio
# TWILIO_ACCOUNT_SID=
# TWILIO_AUTH_TOKEN=
# TWILIO_FROM_NUMBER=
# ALERT_TARGET_PHONE=
EOF
```

### D) Start backend (local development)
```bash
cd backend
python app.py
```

### E) Open and operate app
```bash
# in browser
open http://localhost:8000
```
Then:
- Login with Google
- Choose one source:
  - `Demo`
  - `Upload` video
  - `Webcam` (browser-streaming via websocket)

---

## Workflow Guide (When/Why To Use Each)
1. Local backend development
- Use when editing Python detection logic, APIs, or frontend integration.
- Command:
```bash
cd /Users/yehudazahler/Personal\ Projects/shoplifting-detector/backend
python app.py
```

2. Demo-mode functional smoke test
- Use to validate UI + ws + alert pipeline quickly without camera hardware.
- Steps:
```bash
cd /Users/yehudazahler/Personal\ Projects/shoplifting-detector/backend
python app.py
```
Then in UI click `Demo`.

3. Upload-video detection workflow
- Use for deterministic reproduction from a known clip.
- Steps:
```bash
cd /Users/yehudazahler/Personal\ Projects/shoplifting-detector/backend
python app.py
```
Then use `Upload` in UI and inspect alerts/history.

4. Browser webcam workflow
- Use when server camera access is unavailable; frames are streamed from browser to backend.
- Steps:
```bash
cd /Users/yehudazahler/Personal\ Projects/shoplifting-detector/backend
python app.py
```
Then click `Webcam` in UI and grant browser camera permissions.

5. Dataset benchmark workflow
- Use for objective metric measurement after heuristic/model changes.
- Preconditions: dataset folders populated locally.
- Command:
```bash
cd /Users/yehudazahler/Personal\ Projects/shoplifting-detector
source .venv/bin/activate
python eval_dataset.py
```

6. Single-video deep dive workflow
- Use for stepwise analysis and trigger inspection.
- Command:
```bash
cd /Users/yehudazahler/Personal\ Projects/shoplifting-detector
source .venv/bin/activate
python test_accuracy.py
```

7. Docker workflow
- Use when testing containerized runtime/parity.
- Command:
```bash
cd /Users/yehudazahler/Personal\ Projects/shoplifting-detector
docker compose up --build
```

8. Notification pipeline test workflow
- Use after changing notifier/cloud settings.
- Command:
```bash
cd /Users/yehudazahler/Personal\ Projects/shoplifting-detector/backend
source ../.venv/bin/activate
python test_notifier.py
```

9. Mobile wrapper workflow (Expo)
- Use when validating WebView app behavior.
- Commands:
```bash
cd /Users/yehudazahler/Personal\ Projects/shoplifting-detector/shopliftguard-mobile
npm install
npm run start
```

---

## What Remains To Be Done Next
The successor should execute work in this exact order:

1. **Task 1**: Backend API consolidation and correctness hardening  
2. **Task 2**: Onboarding/doc/environment reproducibility hardening  
3. **Task 4**: Full regression benchmark rerun and report update  

Why this order:
- Task 1 prevents chasing invalid metrics on unstable APIs.
- Task 2 ensures runs are reproducible and credentials/config are explicit.
- Task 4 must be done only after 1 and 2 so metrics reflect stable code + setup.

Detailed task definitions are in `TASKS.md`.

---

## Exact State Relevant To Continuation
1. Branches present:
- `main`
- `feature/flow1-evidence-chain`
- `feature/flow2-two-stage-verification`
- `feature/flow3-context-aware-zones`

2. Local dataset counts detected at handoff:
- `dataset/shoplifting`: 92 videos
- `dataset/normal`: 90 videos

3. Runtime storage burden at handoff:
- `backend/alerts`: ~8.3 GB
- `backend/recordings`: ~7.9 GB
- `backend/uploads`: ~72 MB

4. Tracked/ignored behavior:
- `dataset/`, `*.mp4`, `*.pt` are ignored by git (local-only assets)

---

## Handoff Notes for New Session
1. Start by reading, in order:
- `TASKS.md`
- `memory.md`
- `backend/app.py`
- `backend/detector.py`
- `backend/alert_manager.py`
- `frontend/index.html`
- `ISSUES/05_final_integration_results.md`

2. Then execute:
- Task 1
- Task 2
- Task 4

3. After each task:
- Commit on `main` or a `codex/*` branch
- Record test/validation evidence in `ISSUES/` or commit message
