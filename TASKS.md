# Outstanding Work Tracker

## Execution Order Required For Continuation
Completed execution order:
1. Task 1
2. Task 2
3. Task 4
4. Task 3
5. Task 5
6. Task 6

## Current Status (Updated 2026-03-10)
- Task 1: Completed
- Task 2: Completed
- Task 3: Completed
- Task 4: Completed
- Task 5: Completed
- Task 6: Completed

---

## Priority Legend
- `P0` = critical now
- `P1` = important, next
- `P2` = useful but can wait

## Complexity Legend
- `Low` = small scoped change
- `Medium` = multi-file but bounded
- `High` = broad/refactor or long-running validation

---

## Task List

### Task 1 - Consolidate Alert History API Behavior
- Status: `Completed (2026-03-08)`
- Priority: `P0`
- Complexity: `Medium`
- Why it exists:
  - `backend/app.py` defines `/api/alerts/history` more than once with inconsistent behavior.
  - Current behavior can be ambiguous and makes frontend/history reliability harder to reason about.
- Scope:
  - Keep one canonical `/api/alerts/history` endpoint.
  - Ensure behavior is explicit: Supabase-backed history when configured, local fallback otherwise.
  - Remove dead/duplicate route code.
  - Validate frontend history tab still works end-to-end.
- Acceptance criteria:
  - Single route definition for `/api/alerts/history`.
  - Manual test: history loads with and without Supabase env vars.
  - No regression in active alerts feed.

### Task 2 - Make Setup and Runtime Reproducible
- Status: `Completed (2026-03-08)`
- Priority: `P0`
- Complexity: `Medium`
- Why it exists:
  - Current README/setup guidance does not fully match current code behavior.
  - New developers can get blocked by hidden auth/env requirements.
- Scope:
  - Add/refresh onboarding docs (`README.md` and/or `.env.example`).
  - Document required OAuth vars and redirect URI expectations.
  - Document optional Supabase/Twilio/SMTP integration paths and safe defaults.
  - Remove or correct stale guidance around unused startup env knobs.
- Acceptance criteria:
  - Fresh clone user can run app locally using only repo docs.
  - Required vs optional env vars are unambiguous.
  - Workflow docs cover demo/upload/webcam paths.

### Task 3 - Notification Transport Hardening
- Status: `Completed (2026-03-10)`
- Priority: `P1`
- Complexity: `Medium`
- Why it exists:
  - SMTP transport defaults may conflict (`SMTP_SSL` usage with port `587` default).
  - Alert delivery reliability is environment-sensitive and currently under-documented.
- Scope:
  - Normalize SMTP transport strategy (SSL on 465 or STARTTLS on 587).
  - Add clear logging/errors for misconfiguration.
  - Update notifier test guidance.
- Acceptance criteria:
  - Deterministic email behavior under documented SMTP config.
  - Explicit error output when config is invalid.
- Completion notes:
  - Added `SMTP_SECURITY` support with `auto`, `ssl`, `starttls`, and `plain`.
  - Added config validation and explicit log output for invalid or partial SMTP config.
  - Updated `.env.example`, `README.md`, and `backend/test_notifier.py` to reflect the supported transport modes.

### Task 4 - Full Regression Benchmark and Report Refresh
- Status: `Completed (2026-03-08)`
- Priority: `P0` (after Tasks 1 and 2)
- Complexity: `High`
- Why it exists:
  - Final quality decisions depend on objective metrics from the 182-video suite.
  - Existing report should be re-validated after API/setup stabilization.
- Scope:
  - Run `eval_dataset.py` on the full dataset.
  - Capture TP/FN/FP/TN, precision/recall/F1, runtime notes.
  - Compare results against `ISSUES/05_final_integration_results.md`.
  - Publish updated report in `ISSUES/` (new markdown file).
- Acceptance criteria:
  - Full evaluation run completed with reproducible command + timestamp.
  - Updated metrics recorded in versioned report.
  - Any metric deltas explained with likely causes.

### Task 5 - Storage Retention Controls for Local Runtime Artifacts
- Status: `Completed (2026-03-10)`
- Priority: `P2`
- Complexity: `Low`
- Why it exists:
  - Local `backend/alerts` and `backend/recordings` directories are very large.
- Scope:
  - Add retention/cleanup script or documented maintenance command.
  - Optionally cap clip generation rate or archive strategy.
- Acceptance criteria:
  - Clear, safe cleanup workflow for local disk management.
- Completion notes:
  - Added `backend/cleanup_runtime_artifacts.py` with dry-run-by-default retention cleanup.
  - Documented cleanup commands in `README.md`.

### Task 6 - Automated Tests and CI Baseline
- Status: `Completed (2026-03-10)`
- Priority: `P2`
- Complexity: `High`
- Why it exists:
  - No reliable automated regression gate for API contracts and critical flows.
- Scope:
  - Add smoke tests for auth-protected APIs and core alert endpoints.
  - Add minimal CI command path (lint/test/smoke).
- Acceptance criteria:
  - A standard command exists to validate baseline health before merge.
- Completion notes:
  - Added pytest smoke coverage for auth-protected APIs, notifier transport logic, and cleanup retention behavior.
  - Added `.github/scripts/ci_smoke.sh` as the standard local validation command.
  - Added `.github/workflows/ci.yml` to run the smoke validation path on push and pull request.

---

## Immediate Next Action
No queued tasks remain in this tracker.
