#!/usr/bin/env bash
# ==============================================================================
# bench-agent-suite.sh — Portable 3-Stage Harbor / Octos Agent Benchmark Runner
#                        against OminiX-ds4f-ascend via OminiX-API (OASP)
#
# Runs the 3 canonical Harbor suites sequentially:
#   Stage 1/3: Terminal-Bench 2.1 (87 non-qemu tasks, N=4)
#   Stage 2/3: AlgoTune algo20 (20 canonical tasks, N=1 for clean CPU timing)
#   Stage 3/3: Frontier-CS fcs20 (20 canonical problems, N=2, 30m/trial)
#
# Required environment variables / overrides:
#   OASP_BASE_URL       OminiX-API base URL (default: http://127.0.0.1:8088)
#   OCTOS_LINUX_BIN     Path to `octos` binary (default: `command -v octos`)
#   HARBOR_DIR          Directory containing Harbor `.venv`, `agents/`, datasets
#                       (`tb21/tasks`, `algotune-ds/algotune`, `frontiercs-ds/fcs-local`)
#   EFFORT              Reasoning effort (default: low)
#   MODEL               Model spec for Harbor (default: oasp/dsv41)
#   STAMP               Job timestamp suffix (default: YYYYMMDD-HHMM)
#   STAGES              Comma-separated subset to run (default: tb21,algo20,fcs20)
# ==============================================================================
set -euo pipefail

OASP_BASE_URL="${OASP_BASE_URL:-http://127.0.0.1:8088}"
OASP_API_KEY="${OASP_API_KEY:-ominix-local}"
OCTOS_LINUX_BIN="${OCTOS_LINUX_BIN:-$(command -v octos || true)}"
HARBOR_DIR="${HARBOR_DIR:-$(pwd)}"
HARBOR_BIN="${HARBOR_BIN:-${HARBOR_DIR}/.venv/bin/harbor}"
MODEL="${MODEL:-oasp/dsv41}"
EFFORT="${EFFORT:-low}"
STAMP="${STAMP:-$(date +%Y%m%d-%H%M)}"
STAGES="${STAGES:-tb21,algo20,fcs20}"
TB21_CONCURRENCY="${TB21_CONCURRENCY:-4}"
ALGO20_CONCURRENCY="${ALGO20_CONCURRENCY:-1}"
FCS20_CONCURRENCY="${FCS20_CONCURRENCY:-2}"
OCTOS_CLUSTER_LAYOUT="${OCTOS_CLUSTER_LAYOUT:-ascend-8x910b-ominix-v6}"

if [[ -z "$OCTOS_LINUX_BIN" || ! -x "$OCTOS_LINUX_BIN" ]]; then
  echo "ERROR: octos binary not found. Set OCTOS_LINUX_BIN=/path/to/octos" >&2
  exit 1
fi
if [[ ! -x "$HARBOR_BIN" ]]; then
  echo "ERROR: harbor binary not found at $HARBOR_BIN. Set HARBOR_DIR or HARBOR_BIN." >&2
  exit 1
fi

# Preflight OASP /readyz check
if [[ "${SKIP_PREFLIGHT:-0}" != "1" ]]; then
  echo "Checking OminiX-API readiness at ${OASP_BASE_URL%/}/readyz ..."
  READYZ="$(curl -fsS --max-time 10 "${OASP_BASE_URL%/}/readyz")"
  echo "$READYZ" | grep -q '"status":"ready"' || {
    echo "ERROR: OminiX-API is not ready: $READYZ" >&2
    exit 1
  }
fi

cd "$HARBOR_DIR"
export OASP_API_KEY
export PYTHONPATH="${HARBOR_DIR}/agents${PYTHONPATH:+:${PYTHONPATH}}"
export OCTOS_LINUX_BIN
export OCTOS_PROVIDER="oasp"
export OCTOS_BASE_URL="$OASP_BASE_URL"
export OCTOS_API_TYPE="oasp"
export OCTOS_CLUSTER_LAYOUT
export OCTOS_APPEND_ONLY_AUDIT=1

mkdir -p jobs logs

echo "========================================================================"
echo "[$(date)] Starting 3-Stage Agent Benchmark Suite -> ${OASP_BASE_URL}"
echo "  octos   : ${OCTOS_LINUX_BIN} ($("${OCTOS_LINUX_BIN}" --version 2>/dev/null || echo unknown))"
echo "  model   : ${MODEL} | effort=${EFFORT} | stages=${STAGES} | stamp=${STAMP}"
echo "========================================================================"

if [[ ",$STAGES," == *",tb21,"* ]]; then
  JOB_TB="ominix-ds4f-ascend-tb21-${EFFORT}-${STAMP}"
  echo "=== [$(date)] STAGE 1/3: Terminal-Bench 2.1 (N=${TB21_CONCURRENCY}) -> jobs/${JOB_TB} ==="
  "$HARBOR_BIN" run -p "${TB21_TASKS_DIR:-tb21/tasks}" \
    -a octos_harbor:OctosAgent -m "$MODEL" --effort "$EFFORT" \
    -n "$TB21_CONCURRENCY" -o jobs --job-name "$JOB_TB" -y -q \
    -x qemu-startup -x qemu-alpine-ssh
fi

if [[ ",$STAGES," == *",algo20,"* ]]; then
  ALGO20=(
    affine-transform-2d battery-scheduling btsp cholesky-factorization communicability
    count-riemann-zeta-zeros cumulative-simpson-multid elementwise-integration fft-convolution
    graph-isomorphism l0-pruning matrix-exponential matrix-sqrt ode-nbodyproblem
    optimal-advertising polynomial-real rocket-landing-optimization sparse-eigenvectors-complex
    spectral-clustering unit-simplex-projection
  )
  ALGO_INC=()
  for t in "${ALGO20[@]}"; do ALGO_INC+=(-i "algotune-$t"); done
  JOB_ALGO="ominix-ds4f-ascend-algo20-${EFFORT}-${STAMP}"
  echo "=== [$(date)] STAGE 2/3: AlgoTune algo20 (N=${ALGO20_CONCURRENCY}) -> jobs/${JOB_ALGO} ==="
  "$HARBOR_BIN" run -p "${ALGOTUNE_DS_DIR:-algotune-ds/algotune}" \
    -a octos_harbor:OctosAgent -m "$MODEL" --effort "$EFFORT" \
    -n "$ALGO20_CONCURRENCY" -o jobs --job-name "$JOB_ALGO" -y -q \
    "${ALGO_INC[@]}"
fi

if [[ ",$STAGES," == *",fcs20,"* ]]; then
  FCS20=(5 6 11 14 25 27 50 54 68 85 113 120 145 151 158 175 183 187 243 249)
  FCS_INC=()
  for id in "${FCS20[@]}"; do FCS_INC+=(-i "frontier-cs-$id"); done
  export FRONTIER_CS_ALGORITHMIC_PATH="${FRONTIER_CS_ALGORITHMIC_PATH:-${HARBOR_DIR}/Frontier-CS/algorithmic}"
  JOB_FCS="ominix-ds4f-ascend-fcs20-${EFFORT}-${STAMP}"
  echo "=== [$(date)] STAGE 3/3: Frontier-CS fcs20 (N=${FCS20_CONCURRENCY}) -> jobs/${JOB_FCS} ==="
  "$HARBOR_BIN" run -p "${FRONTIERCS_DS_DIR:-frontiercs-ds/fcs-local}" \
    -a octos_harbor:OctosAgent -m "$MODEL" --effort "$EFFORT" \
    --agent-timeout-multiplier 0.16666667 \
    -n "$FCS20_CONCURRENCY" -o jobs --job-name "$JOB_FCS" -y -q \
    "${FCS_INC[@]}"
fi

echo "========================================================================"
echo "[$(date)] Requested benchmark stages complete! Results under ${HARBOR_DIR}/jobs/"
echo "========================================================================"
