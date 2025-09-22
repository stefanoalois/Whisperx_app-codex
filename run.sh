#!/usr/bin/env bash
set -euo pipefail

# Simple launcher for the WhisperX app
# Usage: ./run.sh

# Change to the script's directory (project root)
cd "$(dirname "$0")"

# Activate local venv if present
if [[ -d .venv ]]; then
  # shellcheck source=/dev/null
  source .venv/bin/activate || true
fi

# Defaults (can override via env)
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
RELOAD=${RELOAD:-1}

ARGS=(app.main:app --host "$HOST" --port "$PORT")
if [[ "$RELOAD" == "1" || "$RELOAD" == "true" || "$RELOAD" == "on" ]]; then
  ARGS+=(--reload)
fi

# Prefer uvicorn if available, else python -m uvicorn
if command -v uvicorn >/dev/null 2>&1; then
  exec uvicorn "${ARGS[@]}"
else
  exec python -m uvicorn "${ARGS[@]}"
fi

