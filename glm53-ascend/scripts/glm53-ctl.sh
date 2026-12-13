#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${GLM53_BIN:-$ROOT_DIR/target/release/glm53-ascend-serve}"
MODEL_DIR="${GLM53_MODEL_DIR:-}"
MODE="${GLM53_MODE:-perf}"
HOST="${GLM53_HOST:-0.0.0.0}"
PORT="${GLM53_PORT:-8000}"
SPEC_K="${GLM53_SPEC_K:-3}"
SERVED_NAME="${GLM53_MODEL_NAME:-glm-5.3}"
PID_FILE="${GLM53_PID_FILE:-/tmp/glm53-ascend-serve.pid}"
LOG_FILE="${GLM53_LOG_FILE:-/tmp/glm53-ascend-serve.log}"

ASCEND_HOME="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
export ASCEND_HOME_PATH="$ASCEND_HOME"
export ASCEND_OPP_PATH="$ASCEND_HOME/opp"
export ASCEND_AICPU_PATH="$ASCEND_HOME"
export LD_LIBRARY_PATH="$ASCEND_HOME/aarch64-linux/lib64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"
export HCCL_DETERMINISTIC=true

cmd="${1:-status}"
shift || true

case "$cmd" in
  start)
    if [[ -z "$MODEL_DIR" ]]; then
      echo "ERROR: set GLM53_MODEL_DIR=/path/to/GLM-5.3-W4A8" >&2
      exit 1
    fi
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "glm53-ascend-serve already running (PID $(cat "$PID_FILE"))"
      exit 0
    fi
    echo "Starting glm53-ascend-serve (mode=$MODE, spec_k=$SPEC_K, port=$PORT)..."
    nohup "$BIN" \
      --model "$MODEL_DIR" \
      --mode "$MODE" \
      --host "$HOST" \
      --port "$PORT" \
      --spec-k "$SPEC_K" \
      --served-model-name "$SERVED_NAME" \
      "$@" > "$LOG_FILE" 2>&1 &
    echo $! > "$PID_FILE"
    echo "PID=$(cat "$PID_FILE") | log=$LOG_FILE"
    ;;
  stop)
    if [[ -f "$PID_FILE" ]]; then
      pid="$(cat "$PID_FILE")"
      if kill -0 "$pid" 2>/dev/null; then
        echo "Stopping glm53-ascend-serve (PID $pid)..."
        kill "$pid" || true
        for _ in $(seq 1 30); do
          kill -0 "$pid" 2>/dev/null || break
          sleep 1
        done
        kill -9 "$pid" 2>/dev/null || true
      fi
      rm -f "$PID_FILE"
      echo "Stopped."
    else
      echo "Not running."
    fi
    ;;
  status)
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "RUNNING (PID $(cat "$PID_FILE"))"
      curl -sS "http://127.0.0.1:$PORT/health" 2>/dev/null || true
      echo ""
    else
      echo "STOPPED"
    fi
    ;;
  *)
    echo "Usage: $0 {start|stop|status} [extra args]"
    exit 1
    ;;
esac
