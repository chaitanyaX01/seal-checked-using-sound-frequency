#!/usr/bin/env bash
# SealCheck QC — One-command launcher for the web server, ESP32 link,
# YOLOv11 camera worker, and live public HTTPS Cloudflare tunnel.
set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# Prevent external PYTHONPATH (e.g. ROS2) from interfering with .venv imports
unset PYTHONPATH

PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

PORT=8000
HTTPS_PORT=8443
USE_TUNNEL=1
FORWARD_ARGS=()

show_help() {
  cat <<'USAGE'
Usage: ./run_project.sh [options] [web_server_args...]

Options:
  --tunnel         Start public HTTPS Cloudflare tunnel (enabled by default)
  --no-tunnel      Disable Cloudflare tunnel (run locally only)
  --port N         HTTP port (default: 8000)
  --https-port N   Companion HTTPS port for mobile live camera (default: 8443, 0 to disable)
  --no-esp32       Run without opening the ESP32 USB serial port
  -h, --help       Show this help message

Examples:
  ./run_project.sh                 # Start server (:8000/:8443) + live Cloudflare URL
  ./run_project.sh --no-tunnel     # Start local server only without Cloudflare
  ./run_project.sh --no-esp32      # Camera/UI-only mode without hardware serial
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tunnel)
      USE_TUNNEL=1
      shift
      ;;
    --no-tunnel)
      USE_TUNNEL=0
      shift
      ;;
    --port)
      PORT="${2:?Missing value for --port}"
      FORWARD_ARGS+=("$1" "$2")
      shift 2
      ;;
    --https-port)
      HTTPS_PORT="${2:?Missing value for --https-port}"
      FORWARD_ARGS+=("$1" "$2")
      shift 2
      ;;
    -h|--help)
      show_help
      exit 0
      ;;
    *)
      FORWARD_ARGS+=("$1")
      shift
      ;;
  esac
done

# Free any stale process already bound to the target ports to avoid Errno 48
free_port() {
  local p="$1"
  [[ "$p" -le 0 ]] 2>/dev/null && return 0
  local pids
  pids="$(lsof -tiTCP:"$p" -sTCP:LISTEN 2>/dev/null || true)"
  if [[ -n "$pids" ]]; then
    echo "Stopping previous listener on port $p ($pids)..."
    kill -9 $pids 2>/dev/null || true
    sleep 0.3
  fi
}

free_port "$PORT"
free_port "$HTTPS_PORT"

SERVER_PID=""
TUNNEL_PID=""
TUNNEL_LOG=""
cleanup() {
  if [[ -n "$TUNNEL_PID" ]] && kill -0 "$TUNNEL_PID" 2>/dev/null; then
    kill "$TUNNEL_PID" 2>/dev/null || true
  fi
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
  fi
  if [[ -n "$TUNNEL_LOG" ]] && [[ -f "$TUNNEL_LOG" ]]; then
    rm -f "$TUNNEL_LOG"
  fi
}
trap cleanup EXIT INT TERM

echo "Starting SealCheck QC with $PYTHON_BIN ..."
if [[ "$USE_TUNNEL" -eq 1 ]]; then
  if command -v cloudflared >/dev/null 2>&1; then
    "$PYTHON_BIN" -m app.web_server ${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"} &
    SERVER_PID=$!

    # Wait briefly for local HTTP server port before opening Cloudflare tunnel
    for _ in $(seq 1 30); do
      if lsof -tiTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
        break
      fi
      sleep 0.2
    done

    TUNNEL_LOG="$(mktemp -t sealcheck_tunnel.XXXXXX.log)"
    NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost" \
      cloudflared tunnel --url "http://127.0.0.1:${PORT}" --no-autoupdate >"$TUNNEL_LOG" 2>&1 &
    TUNNEL_PID=$!
    echo "Starting Cloudflare HTTPS tunnel..."
    PUBLIC_URL=""
    for _ in $(seq 1 30); do
      if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
        echo "Warning: cloudflared exited early:"
        cat "$TUNNEL_LOG" || true
        break
      fi
      PUBLIC_URL="$(grep -oE 'https://[a-zA-Z0-9.-]+\.trycloudflare\.com' "$TUNNEL_LOG" | head -n 1 || true)"
      if [[ -n "$PUBLIC_URL" ]]; then
        echo ""
        echo "  ============================================================"
        echo "  Live Cloudflare URL (Desktop & Mobile) : $PUBLIC_URL"
        echo "  ============================================================"
        echo ""
        break
      fi
      sleep 0.5
    done
    if [[ -z "$PUBLIC_URL" ]] && kill -0 "$TUNNEL_PID" 2>/dev/null; then
      echo "Cloudflare tunnel still connecting — check log: $TUNNEL_LOG"
    fi
    wait "$SERVER_PID"
  else
    echo "Warning: cloudflared not found in PATH; continuing locally without tunnel."
    exec "$PYTHON_BIN" -m app.web_server ${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}
  fi
else
  exec "$PYTHON_BIN" -m app.web_server ${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}
fi
