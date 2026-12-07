#!/usr/bin/env bash
# Launch the Calley voice agent: web server + public tunnel + Twilio wiring.
#
# Usage (from anywhere):
#   calley/launch.sh              # server + cloudflared tunnel + Twilio webhook update
#   calley/launch.sh --no-tunnel  # local server only (browser calls at http://localhost:7860)
#
# Stops with Ctrl+C; the server and tunnel are stopped together.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$REPO_ROOT/calley/.env"
PORT=7860
LOG_DIR="$REPO_ROOT/calley/data/logs"
TUNNEL=1
[[ "${1:-}" == "--no-tunnel" ]] && TUNNEL=0

export PATH="$PATH:$HOME/.local/bin"
cd "$REPO_ROOT"
mkdir -p "$LOG_DIR"

die() { echo "ERROR: $*" >&2; exit 1; }
env_get() { grep -E "^$1=" "$ENV_FILE" | tail -1 | cut -d= -f2-; }
env_set() {
  if grep -qE "^$1=" "$ENV_FILE"; then
    sed -i.bak "s#^$1=.*#$1=$2#" "$ENV_FILE" && rm -f "$ENV_FILE.bak"
  else
    printf '%s=%s\n' "$1" "$2" >>"$ENV_FILE"
  fi
}

# --- Preflight -------------------------------------------------------------
[[ -f "$ENV_FILE" ]] || die "Missing $ENV_FILE. Copy calley/env.example to calley/.env and fill in keys."
[[ -x .venv/bin/python ]] || die "Missing .venv. Run: uv sync --group dev --all-extras --no-extra gstreamer --no-extra local"
[[ -n "$(env_get SARVAM_API_KEY)" ]] || die "SARVAM_API_KEY is empty in calley/.env"
if [[ "$(env_get LLM_MODEL)" == */* ]] && [[ -z "$(env_get OPENROUTER_API_KEY)" ]]; then
  die "LLM_MODEL uses OpenRouter but OPENROUTER_API_KEY is empty in calley/.env"
fi
if [[ "$(env_get SARVAM_MCP_ENABLED)" == "true" ]] && ! command -v uvx >/dev/null; then
  echo "WARN: SARVAM_MCP_ENABLED=true but uvx not found; Sarvam MCP tools will be skipped." >&2
fi
if lsof -ti ":$PORT" >/dev/null 2>&1; then
  die "Port $PORT is in use. Stop it first: kill \$(lsof -ti :$PORT)"
fi

PIDS=()
cleanup() { for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT INT TERM

# --- Tunnel (Twilio needs a public wss:// URL) -----------------------------
if [[ $TUNNEL == 1 ]]; then
  command -v cloudflared >/dev/null || die "cloudflared not found. Install: brew install cloudflared"
  cloudflared tunnel --no-autoupdate --url "http://localhost:$PORT" >"$LOG_DIR/tunnel.log" 2>&1 &
  PIDS+=($!)
  HOST=""
  for _ in $(seq 1 30); do
    HOST=$(grep -oE "[a-z0-9-]+\.trycloudflare\.com" "$LOG_DIR/tunnel.log" | head -1 || true)
    [[ -n "$HOST" ]] && break
    sleep 1
  done
  [[ -n "$HOST" ]] || die "Tunnel did not start; see $LOG_DIR/tunnel.log"
  env_set PUBLIC_WS_URL "wss://$HOST"
  echo "Tunnel:   https://$HOST  (PUBLIC_WS_URL updated)"
fi

# --- Server -----------------------------------------------------------------
.venv/bin/python -m calley.web_server >"$LOG_DIR/server.log" 2>&1 &
PIDS+=($!)
for _ in $(seq 1 30); do
  curl -s -o /dev/null "http://localhost:$PORT/" && break
  sleep 1
done
curl -s -o /dev/null "http://localhost:$PORT/" || die "Server did not start; see $LOG_DIR/server.log"
echo "Console:  http://localhost:$PORT"

# --- Twilio inbound webhook -------------------------------------------------
SID=$(env_get TWILIO_ACCOUNT_SID)
TOKEN=$(env_get TWILIO_AUTH_TOKEN)
FROM=$(env_get TWILIO_FROM_NUMBER)
if [[ $TUNNEL == 1 && -n "$SID" && -n "$TOKEN" && -n "$FROM" ]]; then
  API="https://api.twilio.com/2010-04-01/Accounts/$SID"
  PN=$(curl -s -u "$SID:$TOKEN" "$API/IncomingPhoneNumbers.json" --data-urlencode "PhoneNumber=$FROM" -G |
    .venv/bin/python -c "import json,sys;n=json.load(sys.stdin).get('incoming_phone_numbers',[]);print(n[0]['sid'] if n else '')")
  if [[ -n "$PN" ]]; then
    curl -s -o /dev/null -u "$SID:$TOKEN" -X POST "$API/IncomingPhoneNumbers/$PN.json" \
      --data-urlencode "VoiceUrl=https://$HOST/twilio/incoming" --data-urlencode "VoiceMethod=POST"
    echo "Twilio:   calls to $FROM now reach the agent (webhook https://$HOST/twilio/incoming)"
  else
    echo "WARN: $FROM not found on the Twilio account; inbound webhook not updated." >&2
  fi
fi

echo "Logs:     $LOG_DIR/server.log"
echo "Running. Press Ctrl+C to stop."
wait
