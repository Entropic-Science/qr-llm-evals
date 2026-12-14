#!/usr/bin/env bash
# On the operator's machine: reach the pilot instance on the box through an SSH port
# forward, and serve the web app locally against it (docs/SETUP_GUIDE.md, "A pilot
# instance"). Nothing public is added: the API stays on the box's loopback, and the web
# app at http://localhost:5173 talks to it through the forward. Ctrl-C stops both.
#
#   bash scripts/pilot-web.sh              # forward localhost:8831 to the box's 8831
#   bash scripts/pilot-web.sh --dry-run    # print the two commands, start nothing
#
# Settings: PILOT_HOST (default qr, an ssh alias), PILOT_PORT (8831, the pilot's port on
# the box), LOCAL_PORT (8831). Run it in the checkout of the commit the pilot runs.
set -euo pipefail
cd "$(dirname "$0")/.."
PILOT_HOST=${PILOT_HOST:-qr}
PILOT_PORT=${PILOT_PORT:-8831}
LOCAL_PORT=${LOCAL_PORT:-8831}
API="http://localhost:$LOCAL_PORT"
FORWARD=(ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30
  -L "$LOCAL_PORT:127.0.0.1:$PILOT_PORT" "$PILOT_HOST")
WEB=(pnpm --filter @qr-evals/web dev)

if [[ ${1:-} == --dry-run ]]; then
  echo "forward: ${FORWARD[*]}"
  echo "web:     VITE_API_BASE=$API ${WEB[*]}"
  exit 0
fi
[[ $# -eq 0 ]] || { echo "usage: bash scripts/pilot-web.sh [--dry-run]" >&2; exit 2; }

SSH_PID=
WEB_PID=
stop() {
  # Both are stopped whatever ended first: the forward, the web app, or Ctrl-C.
  trap - EXIT INT TERM
  [[ -z $WEB_PID ]] || kill "$WEB_PID" 2>/dev/null || true
  [[ -z $SSH_PID ]] || kill "$SSH_PID" 2>/dev/null || true
  wait 2>/dev/null || true
  echo "pilot-web: the forward and the web app are stopped"
}
trap stop EXIT INT TERM

"${FORWARD[@]}" &
SSH_PID=$!
echo "pilot-web: forward $API -> $PILOT_HOST:127.0.0.1:$PILOT_PORT (pid $SSH_PID)"
# The pilot answers through the forward, or the forward is given up after 30 seconds.
for _ in {1..30}; do
  if curl --silent --fail --max-time 2 "$API/api/health" >/dev/null; then
    echo "pilot-web: the pilot instance answers at $API/api/health"
    break
  fi
  kill -0 "$SSH_PID" 2>/dev/null || { echo "pilot-web: the forward ended" >&2; exit 1; }
  sleep 1
done
curl --silent --fail --max-time 2 "$API/api/health" >/dev/null || {
  echo "pilot-web: nothing answers at $API: is the pilot instance started on the box?" >&2
  exit 1
}

VITE_API_BASE=$API "${WEB[@]}" &
WEB_PID=$!
echo "pilot-web: web app on http://localhost:5173 against $API (pid $WEB_PID); Ctrl-C stops both"
# Until one of the two ends; then stop() ends the other.
wait -n "$SSH_PID" "$WEB_PID" || true
