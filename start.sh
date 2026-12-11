#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$SCRIPT_DIR/backend"

echo "╔══════════════════════════════════════════════╗"
echo "║       RetailGuard AI — Shoplifting Detector  ║"
echo "╚══════════════════════════════════════════════╝"
echo ""

# Check Python
if ! command -v python3 &>/dev/null; then
  echo "❌ Python 3 is required. Install it from https://python.org"
  exit 1
fi

# Install deps if needed
if ! python3 -c "import fastapi" 2>/dev/null; then
  echo "📦 Installing dependencies..."
  pip3 install -r "$BACKEND_DIR/requirements.txt"
fi

# Require a strong SECRET_KEY before launching app.py
SECRET_KEY_TRIMMED="${SECRET_KEY:-}"
SECRET_KEY_TRIMMED="${SECRET_KEY_TRIMMED#"${SECRET_KEY_TRIMMED%%[![:space:]]*}"}"
SECRET_KEY_TRIMMED="${SECRET_KEY_TRIMMED%"${SECRET_KEY_TRIMMED##*[![:space:]]}"}"
if [ -z "$SECRET_KEY_TRIMMED" ] || [ "${#SECRET_KEY_TRIMMED}" -lt 32 ]; then
  echo "❌ SECRET_KEY must be set to a strong secret (at least 32 characters)."
  echo "   Generate one with:"
  echo "     export SECRET_KEY=\"\$(python3 -c 'import secrets; print(secrets.token_hex(32))')\""
  exit 1
fi

echo "🚀 Starting server in DEMO mode..."
echo "📺 Open http://localhost:8000 in your browser"
echo ""
echo "Press Ctrl+C to stop."
echo ""

cd "$BACKEND_DIR"
DEMO_MODE=true python3 app.py
