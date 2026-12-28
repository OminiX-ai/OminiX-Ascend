#!/usr/bin/env bash
# Use an available 910B2 device. Artifacts remain in the reported directory.
# Usage: tests/compare_w4a16_mixed.sh [device] [trials] [extra Python arguments...]
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
source_file="$here/../ascend_kernels/w4a16/routed.cpp"
cann=${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:?source CANN set_env.sh first}}/aarch64-linux
device=${1:-7}
trials=${2:-15}
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
output=$(mktemp -d "${TMPDIR:-/tmp}/routed-w4.XXXXXXXX")
printf 'Saving mixed builds and timings under %s\n' "$output"
flags=()
while IFS= read -r dir; do
    flags+=(-isystem "$dir")
done < <(g++ -E -x c++ - -v </dev/null 2>&1 | awk '
    /#include <...> search starts here:/ { inside=1; next }
    /End of search list\./ { exit }
    inside { sub(/^[[:space:]]+/, ""); print }')
for family in dsv41 glm53; do
    options=()
    if [[ $family == glm53 ]]; then options+=(-DOMINIX_W4_FP16); fi
    for unit in cube vec; do
        "$cann/bin/ccec" --cce-aicore-only --cce-aicore-arch="dav-c220-$unit" \
            "-Dg_tilingKey=g_tilingKey_$unit" -O2 -x cce -std=c++17 \
            -I"$cann/asc" -I"$cann/asc/include" \
            -I"$cann/ascendc/include/basic_api" -I"$cann/ascendc/include/basic_api/interface" \
            -I"$cann/ascendc/include/basic_api/impl" -I"$cann/ascendc/include/basic_api/impl/utils" \
            -I"$cann/include" "${options[@]}" "${flags[@]}" -c "$source_file" \
            -o "$output/${family}_$unit.o"
    done
    "$cann/bin/ld.lld" -m aicorelinux -Ttext=0 "$output/${family}_cube.o" \
        "$output/${family}_vec.o" -static -o "$output/$family.elf"
    sha256sum "$output/$family.elf"
done
python3 -u "$here/compare_w4a16_mixed.py" "$output" --device "$device" \
    --trials "$trials" "${@:3}" | tee "$output/measurements.csv"
