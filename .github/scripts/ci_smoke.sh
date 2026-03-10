#!/usr/bin/env bash
set -euo pipefail

python3 -m py_compile \
  backend/app.py \
  backend/alert_manager.py \
  backend/notifier.py \
  backend/detector.py \
  backend/cleanup_runtime_artifacts.py \
  eval_dataset.py

python3 -m pytest backend/tests -q
