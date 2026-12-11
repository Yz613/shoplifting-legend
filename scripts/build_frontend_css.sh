#!/usr/bin/env bash
# Rebuilds frontend/static/styles.css using the standalone Tailwind CSS v3 CLI
# (includes @tailwindcss/forms and @tailwindcss/container-queries; no Node.js required).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FRONTEND_DIR="${REPO_ROOT}/frontend"
OUTPUT_CSS="${FRONTEND_DIR}/static/styles.css"
TAILWIND_VERSION="${TAILWIND_VERSION:-v3.4.17}"
CACHE_DIR="${TAILWIND_CACHE_DIR:-${TMPDIR:-/tmp}/shopliftguard-tailwind}"

detect_asset() {
  local os arch
  os="$(uname -s | tr '[:upper:]' '[:lower:]')"
  arch="$(uname -m)"
  case "${os}:${arch}" in
    linux:x86_64)  echo "tailwindcss-linux-x64" ;;
    linux:aarch64|linux:arm64) echo "tailwindcss-linux-arm64" ;;
    darwin:x86_64) echo "tailwindcss-macos-x64" ;;
    darwin:arm64)  echo "tailwindcss-macos-arm64" ;;
    *)
      echo "Unsupported platform for standalone Tailwind CLI: ${os}/${arch}" >&2
      exit 1
      ;;
  esac
}

TAILWIND_BIN="${TAILWIND_BIN:-}"
if [[ -z "${TAILWIND_BIN}" ]]; then
  ASSET="$(detect_asset)"
  mkdir -p "${CACHE_DIR}"
  TAILWIND_BIN="${CACHE_DIR}/${ASSET}-${TAILWIND_VERSION}"
  if [[ ! -x "${TAILWIND_BIN}" ]]; then
    URL="https://github.com/tailwindlabs/tailwindcss/releases/download/${TAILWIND_VERSION}/${ASSET}"
    echo "Downloading standalone Tailwind CLI (${TAILWIND_VERSION}) from ${URL}..."
    curl -fsSL "${URL}" -o "${TAILWIND_BIN}"
    chmod +x "${TAILWIND_BIN}"
  fi
fi

mkdir -p "$(dirname "${OUTPUT_CSS}")"
(
  cd "${FRONTEND_DIR}"
  "${TAILWIND_BIN}" \
    -c "${FRONTEND_DIR}/tailwind.config.js" \
    -i "${FRONTEND_DIR}/styles.input.css" \
    -o "${OUTPUT_CSS}" \
    --minify
)

echo "Built ${OUTPUT_CSS} ($(wc -c < "${OUTPUT_CSS}") bytes)"
