#!/usr/bin/env bash
# ==============================================================================
# ominix-ascend-ctl.sh — Pure-Rust Bare-Host Controller for OminiX-ds4f-ascend
#                        DeepSeek-V4.1-Flash (8x Ascend 910B1, ZERO PYTHON, ZERO DOCKER)
#
# Modes:
#   perf        DP1 / TP8 / EP8 + DSpark MTP (K=5/4/3) — lowest single-user latency
#   throughput  DP2 / TP4 / EP8 + DSpark MTP (K=5/4/3) — max high-concurrency throughput
#
# Environment overrides:
#   DSV41_BIN            Path to `dsv41-ascend-serve` binary (auto-detected if unset)
#   DSV41_MODEL_DIR      Path to DeepSeek-V4.1-Flash-1017-w4a8 weights
#   DSV41_MODEL_NAME     Served model name (default: dsv41)
#   DSV41_HOST / PORT    Bind host/port (default: 0.0.0.0:8000)
#   DSV41_LOG_DIR        Log/PID directory (default: /data/gaac/logs if present, else ./logs)
#   ASCEND_HOME_PATH     Huawei CANN 9.3 root (auto-detected if unset)
#   HCCL_IF_IP           Host NIC IP for HCCL control plane (auto-detected if unset)
#   HCCL_SOCKET_IFNAME   Host NIC name for HCCL control plane (auto-detected if unset)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

detect_bin() {
  if [[ -n "${DSV41_BIN:-}" ]]; then
    echo "$DSV41_BIN"
    return
  fi
  for cand in \
    "/data/envs/bin/dsv41-ascend-serve" \
    "${SCRIPT_DIR}/../target/release/dsv41-ascend-serve" \
    "${SCRIPT_DIR}/../../target/release/dsv41-ascend-serve"
  do
    if [[ -x "$cand" ]]; then
      echo "$cand"
      return
    fi
  done
  if command -v dsv41-ascend-serve >/dev/null 2>&1; then
    command -v dsv41-ascend-serve
    return
  fi
  echo "${SCRIPT_DIR}/../target/release/dsv41-ascend-serve"
}

detect_cann_home() {
  if [[ -n "${ASCEND_HOME_PATH:-}" ]]; then
    echo "$ASCEND_HOME_PATH"
    return
  fi
  for cand in \
    "/usr/local/Ascend/ascend-toolkit/latest" \
    "/data/cann/cann-9.3.0.P257"
  do
    if [[ -d "$cand/aarch64-linux/lib64" ]]; then
      echo "$cand"
      return
    fi
  done
  echo "/usr/local/Ascend/ascend-toolkit/latest"
}

BIN="$(detect_bin)"
CANN_HOME="$(detect_cann_home)"
MODEL_DIR="${DSV41_MODEL_DIR:-/data/models/DeepSeek-V4.1-Flash-1017-w4a8}"
MODEL_NAME="${DSV41_MODEL_NAME:-dsv41}"
API_HOST="${DSV41_HOST:-0.0.0.0}"
API_PORT="${DSV41_PORT:-8000}"

if [[ -n "${DSV41_LOG_DIR:-}" ]]; then
  LOG_DIR="$DSV41_LOG_DIR"
elif [[ -d "/data/gaac/logs" ]]; then
  LOG_DIR="/data/gaac/logs"
else
  LOG_DIR="${SCRIPT_DIR}/../logs"
fi

PID_FILE="${LOG_DIR}/dsv41-ascend-rust.pid"
if [[ "$LOG_DIR" == "/data/gaac/logs" ]]; then
  STATE_FILE="/data/gaac/.active_rust_mode"
else
  STATE_FILE="${LOG_DIR}/.active_rust_mode"
fi
LOG_FILE="${LOG_DIR}/dsv41-ascend-rust.log"
LOCK_FILE="${DSV41_LOCK_FILE:-/tmp/ominix-ascend-ctl.lock}"

mkdir -p "$LOG_DIR"

acquire_lock() {
  exec 9>"$LOCK_FILE"
  if ! flock -n 9; then
    echo "ERROR: Another ominix-ascend-ctl.sh operation is in progress." >&2
    exit 1
  fi
}

is_running() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  return 1
}

stop_server() {
  if is_running; then
    local pid
    pid="$(cat "$PID_FILE")"
    echo "Stopping OminiX-ds4f-ascend Pure-Rust server (PID $pid)..."
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
      if ! kill -0 "$pid" 2>/dev/null; then
        break
      fi
      sleep 0.5
    done
    if kill -0 "$pid" 2>/dev/null; then
      kill -9 "$pid" 2>/dev/null || true
      sleep 1
    fi
    rm -f "$PID_FILE"
    echo "Stopped."
  else
    pkill -TERM -f "$BIN" 2>/dev/null || true
    rm -f "$PID_FILE"
    echo "OminiX-ds4f-ascend Pure-Rust server is not running."
  fi
  rm -f "$STATE_FILE"
}

start_server() {
  local mode="${1:-throughput}"
  case "$mode" in
    perf|throughput) ;;
    throughput-max)
      echo "Note: mapping 'throughput-max' -> 'throughput' (DP2/TP4/EP8 + DSpark MTP)"
      mode="throughput"
      ;;
    *)
      echo "ERROR: Unsupported mode '$mode'. Valid modes: perf, throughput" >&2
      exit 1
      ;;
  esac

  if is_running; then
    echo "ERROR: Already running (PID $(cat "$PID_FILE"), mode=$(cat "$STATE_FILE" 2>/dev/null || echo unknown)). Use 'switch $mode'." >&2
    exit 1
  fi

  if [[ ! -x "$BIN" ]]; then
    echo "ERROR: Pure-Rust binary not found or not executable: $BIN" >&2
    echo "Build first with: cargo build --release --bins (or set DSV41_BIN=...)" >&2
    exit 1
  fi

  if [[ ! -d "$MODEL_DIR" ]]; then
    echo "ERROR: Model directory not found: $MODEL_DIR" >&2
    echo "Set DSV41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017-w4a8" >&2
    exit 1
  fi

  if [[ ! -d "${CANN_HOME}/aarch64-linux/lib64" ]]; then
    echo "ERROR: Huawei CANN libraries not found under ASCEND_HOME_PATH=${CANN_HOME}" >&2
    echo "Set ASCEND_HOME_PATH=/path/to/cann-9.3.0" >&2
    exit 1
  fi

  local hccl_ifname="${HCCL_SOCKET_IFNAME:-}"
  local hccl_ip="${HCCL_IF_IP:-}"
  if [[ -z "$hccl_ifname" ]]; then
    hccl_ifname="$(ip -4 route show default table main 2>/dev/null | awk '/default/ {for(i=1;i<=NF;i++) if($i=="dev") {print $(i+1); exit}}' || true)"
  fi
  if [[ -z "$hccl_ip" && -n "$hccl_ifname" ]]; then
    hccl_ip="$(ip -4 -o addr show dev "$hccl_ifname" scope global 2>/dev/null | awk '{split($4,a,"/"); print a[1]; exit}' || true)"
  fi

  local max_seqs_per_dp="${DSV41_MAX_SEQS_PER_DP:-32}"

  echo "Starting OminiX-ds4f-ascend Pure-Rust server (mode=${mode}, CANN=${CANN_HOME}, ZERO PYTHON, ZERO DOCKER)..."
  (
    ulimit -n 65536 || true
    unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
    export ASCEND_HOME_PATH="$CANN_HOME"
    export ASCEND_OPP_PATH="${CANN_HOME}/opp"
    export ASCEND_AICPU_PATH="$CANN_HOME"
    export LD_LIBRARY_PATH="${CANN_HOME}/aarch64-linux/lib64:${CANN_HOME}/aarch64-linux/lib64/plugin/opskernel:${CANN_HOME}/aarch64-linux/lib64/plugin/nnengine:${CANN_HOME}/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver"
    if [[ -n "$hccl_ip" ]]; then
      export HCCL_IF_IP="$hccl_ip"
    fi
    if [[ -n "$hccl_ifname" ]]; then
      export HCCL_SOCKET_IFNAME="$hccl_ifname"
    fi
    export HCCL_INTRA_ROCE_ENABLE="${HCCL_INTRA_ROCE_ENABLE:-1}"
    export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
    export HCCL_DETERMINISTIC="${HCCL_DETERMINISTIC:-true}"
    export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-1400}"

    export DSV41_MODEL_DIR="$MODEL_DIR"
    export DSV41_MODEL_NAME="$MODEL_NAME"
    export DSV41_MODE="$mode"
    export DSV41_HOST="$API_HOST"
    export DSV41_PORT="$API_PORT"
    export DSV41_LOAD_MTP="${DSV41_LOAD_MTP:-1}"
    export DSV41_SPEC_K="${DSV41_SPEC_K:-5}"
    export DSV41_PRE_CAPTURE="${DSV41_PRE_CAPTURE:-1}"
    export DSV41_MAX_SEQS_PER_DP="$max_seqs_per_dp"
    export DSV41_MAX_BATCHED_TOKENS="${DSV41_MAX_BATCHED_TOKENS:-2048}"

    setsid "$BIN" </dev/null >"$LOG_FILE" 2>&1 9>&- &
    echo $! > "$PID_FILE"
  )

  local pid
  pid="$(cat "$PID_FILE")"
  echo "$mode" > "$STATE_FILE"

  for i in $(seq 1 300); do
    if curl -fsS --noproxy '*' "http://127.0.0.1:${API_PORT}/health" >/dev/null 2>&1; then
      echo "Ready in ${i}s (PID=${pid}, mode=${mode}, url=http://127.0.0.1:${API_PORT}, runtime=pure-rust-cann9.3)"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "ERROR: Pure-Rust server exited unexpectedly! Last 40 lines of $LOG_FILE:" >&2
      tail -n 40 "$LOG_FILE" >&2 || true
      rm -f "$PID_FILE" "$STATE_FILE"
      return 1
    fi
    sleep 1
  done

  echo "ERROR: Timed out waiting for http://127.0.0.1:${API_PORT}/health" >&2
  tail -n 40 "$LOG_FILE" >&2 || true
  return 1
}

cmd="${1:-status}"
case "$cmd" in
  start)
    acquire_lock
    start_server "${2:-throughput}"
    ;;
  stop)
    acquire_lock
    stop_server
    ;;
  switch)
    acquire_lock
    mode="${2:-throughput}"
    stop_server
    # Wait for Ascend driver + NPU RoCE port 16666 to release across all 8 NPUs
    for _ in $(seq 1 30); do
      if ! npu-smi info 2>/dev/null | grep -q "dsv41"; then
        break
      fi
      sleep 1
    done
    sleep 15
    if ! start_server "$mode"; then
      echo "First start attempt failed (likely NPU RoCE port 16666 TIME_WAIT); retrying in 20s..." >&2
      stop_server || true
      sleep 20
      start_server "$mode"
    fi
    ;;
  status)
    if is_running; then
      echo "RUNNING | PID=$(cat "$PID_FILE") | mode=$(cat "$STATE_FILE" 2>/dev/null || echo unknown) | runtime=pure-rust (ZERO PYTHON)"
      curl -fsS --noproxy '*' "http://127.0.0.1:${API_PORT}/health" && echo ""
    else
      echo "STOPPED"
    fi
    ;;
  health)
    curl -fsS --noproxy '*' "http://127.0.0.1:${API_PORT}/health" && echo ""
    curl -fsS --noproxy '*' "http://127.0.0.1:${API_PORT}/v1/models" && echo ""
    ;;
  logs)
    tail -n 100 -f "$LOG_FILE"
    ;;
  *)
    echo "Usage: $0 {start|stop|switch|status|health|logs} [perf|throughput]" >&2
    exit 1
    ;;
esac
