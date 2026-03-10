#!/usr/bin/env bash
set -euo pipefail

python3 -m compileall backend scripts tests eval_dataset.py download_training_data.py
python3 -m unittest discover -s tests -p 'test_*.py'
