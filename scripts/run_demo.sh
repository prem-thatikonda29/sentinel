#!/usr/bin/env bash
# Start the gateway (port 8001) and the Q&A app (port 8000) with a fresh shared key.
# Needs both virtual environments and the built web app; see the README.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GATEWAY_PORT="${GATEWAY_PORT:-8001}"
APP_PORT="${APP_PORT:-8000}"
for port in "$GATEWAY_PORT" "$APP_PORT"; do
  if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
    echo "Port $port is already in use. Stop that program, or set GATEWAY_PORT / APP_PORT." >&2
    exit 1
  fi
done
export GATEWAY_API_KEY="${GATEWAY_API_KEY:-$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')}"

(cd "$ROOT/gateway" && exec .venv/bin/uvicorn gateway.app:app --host 127.0.0.1 --port "$GATEWAY_PORT") &
GATEWAY_PID=$!
trap 'kill "$GATEWAY_PID" 2>/dev/null || true' EXIT

echo "Open http://localhost:$APP_PORT (Ctrl-C stops both)"
cd "$ROOT/qna-app"
GATEWAY_URL="http://127.0.0.1:$GATEWAY_PORT" .venv/bin/uvicorn server.app:app --host 127.0.0.1 --port "$APP_PORT"
