#!/usr/bin/env bash
# Usage: bash tests/compare_head_bmm.sh [device] [extra Python arguments...]
# PROJECTION_ELFS can point at the GLM Cargo build script's OUT_DIR.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
device=${1:-7}
output=$(mktemp -d "${TMPDIR:-/tmp}/ascend-projections.XXXXXXXX")
printf 'Saving timings under %s\n' "$output"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
images=${PROJECTION_ELFS:-$output}
if [[ -z ${PROJECTION_ELFS:-} ]]; then
    cann=${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:?source CANN set_env.sh first}}/aarch64-linux
    flags=()
    while IFS= read -r dir; do
        flags+=(-isystem "$dir")
    done < <(g++ -E -x c++ - -v </dev/null 2>&1 | awk '
        /#include <...> search starts here:/ { inside=1; next }
        /End of search list\./ { exit }
        inside { sub(/^[[:space:]]+/, ""); print }')
    compile_image() {
        local name=$1 file=$2 unit
        shift 2
        local -a objects=()
        for unit in "$@"; do
            local obj="$output/${name}_$unit.o"
            "$cann/bin/ccec" --cce-aicore-only --cce-aicore-arch="dav-c220-$unit" \
                "-Dg_tilingKey=g_tilingKey_$unit" -O2 -x cce -std=c++17 \
                -I"$cann/asc" -I"$cann/asc/include" \
                -I"$cann/ascendc/include/basic_api" -I"$cann/ascendc/include/basic_api/interface" \
                -I"$cann/ascendc/include/basic_api/impl" -I"$cann/ascendc/include/basic_api/impl/utils" \
                -I"$cann/include" "${flags[@]}" -c "$here/../ascend_kernels/$file" -o "$obj"
            objects+=("$obj")
        done
        "$cann/bin/ld.lld" -m aicorelinux -Ttext=0 "${objects[@]}" -static -o "$output/$name.elf"
    }
    compile_image heads heads/heads.cpp cube
fi
sha256sum "$images"/heads.elf
python3 -u "$here/compare_head_bmm.py" "$images" --device "$device" "${@:2}" \
    | tee "$output/measurements.csv"
