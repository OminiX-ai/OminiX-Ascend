#!/usr/bin/env bash
# Rebuild model-local Ascend C objects with the Cargo flags, outside both trees.
# Usage: tests/compare_decoder_aiv.sh /path/to/baseline-source [device] [trials]
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
candidate=$(dirname -- "$here")
baseline=$(cd -- "${1:?provide the baseline OminiX-Ascend checkout}" && pwd)
shared=${OMINIX_AIV_ELF:-"$candidate/../ominix-aiv-kernels/prebuilt/dav-c220-vec/ominix_aiv_kernels.elf"}
if [[ ! -f "$shared" ]]; then
    echo "Set OMINIX_AIV_ELF to the shared kernel ELF used by GLM" >&2
    exit 1
fi
device=${2:-0}
trials=${3:-15}
cann=${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:?source CANN set_env.sh first}}/aarch64-linux
out=$(mktemp -d "${TMPDIR:-/tmp}/decoder-aiv.XXXXXXXX")
printf 'Saving builds and timings under %s\n' "$out"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
includes=()
while IFS= read -r dir; do
    includes+=(-isystem "$dir")
done < <(g++ -E -x c++ - -v </dev/null 2>&1 | awk '
    /#include <...> search starts here:/ { inside=1; next }
    /End of search list\./ { exit }
    inside { sub(/^[[:space:]]+/, ""); print }')
build_kernel() {
    local src=$1 stem=$2
    "$cann/bin/ccec" --cce-aicore-only --cce-aicore-arch=dav-c220-vec \
        -O2 -x cce -std=c++17 -I"$cann/asc" -I"$cann/asc/include" \
        -I"$cann/ascendc/include/basic_api" -I"$cann/ascendc/include/basic_api/interface" \
        -I"$cann/ascendc/include/basic_api/impl" -I"$cann/ascendc/include/basic_api/impl/utils" \
        -I"$cann/include" "${includes[@]}" -c "$src" -o "$stem.o"
    "$cann/bin/ld.lld" -m aicorelinux -Ttext=0 "$stem.o" -static -o "$stem.elf"
    sha256sum "$stem.elf"
}
# The original Mistral sparse indexer can emit stale bytes on full tiles.
# Keep its arithmetic intact and wait for vector work on the reference side.
python3 "$here/prepare_aiv_reference.py" "$baseline" "$out/synchronized"
for side in baseline candidate; do
    tree=${!side}
    mkdir "$out/$side"
    m5_tree=$tree
    if [[ $side == baseline ]]; then m5_tree=$out/synchronized; fi
    build_kernel "$m5_tree/mistral5-ascend/kernels/mistral5_aiv_kernels.cpp" "$out/$side/mistral5_aiv_kernels"
    build_kernel "$tree/deepseek-v41-ascend/kernels/dsv41_aiv_kernels.cpp" "$out/$side/dsv41_aiv_kernels"
    build_kernel "$tree/glm53-ascend/kernels/glm53_aiv_kernels.cpp" "$out/$side/glm53_aiv_kernels"
done
for case_name in qli rope mhc argmax mistral mistral_mxfp4 indices pool router moe_dispatch; do
    python3 -u "$here/compare_${case_name}_aiv.py" "$out/baseline" "$out/candidate" \
        --device "$device" --trials "$trials" | tee "$out/$case_name.csv"
done
python3 -u "$here/compare_mistral_aiv.py" "$out/baseline" "$out/candidate" \
    --device "$device" --trials "$trials" --group gemv | tee "$out/mistral_gemv.csv"
python3 -u "$here/compare_mistral_logits.py" "$out/candidate" \
    --device "$device" --trials "$trials" | tee "$out/mistral_logits.csv"
python3 -u "$here/compare_routed_swiglu_aiv.py" "$shared" "$out/candidate" \
    --device "$device" --trials "$trials" | tee "$out/routed_swiglu.csv"
python3 -u "$here/compare_routed_swiglu_aiv.py" "$shared" "$out/candidate" \
    --device "$device" --trials "$trials" --family glm --boundary | tee "$out/glm_swiglu_boundary.csv"
python3 -u "$here/compare_mistral_cache_aiv.py" "$shared" "$out/candidate" \
    --device "$device" --trials "$trials" | tee "$out/mistral_cache.csv"
python3 -u "$here/compare_markov_aiv.py" "$out/candidate" \
    --device "$device" --trials "$trials" | tee "$out/markov.csv"
python3 -u "$here/compare_lm_head_aiv.py" "$shared" "$out/candidate" \
    --device "$device" --trials "$trials" | tee "$out/lm_head.csv"
python3 -u "$here/compare_recv_metadata_aiv.py" "$out/candidate" \
    --device "$device" --trials "$trials" | tee "$out/recv_metadata.csv"
python3 -u "$here/compare_expert_pack_aiv.py" "$out/candidate" \
    --device "$device" --trials "$trials" | tee "$out/expert_pack.csv"
for stem in dsv41 glm53; do
    python3 -u "$here/compare_fp8_aiv.py" "$out/candidate/${stem}_aiv_kernels.elf" \
        --device "$device" --trials "$trials" | tee "$out/${stem}_fp8.csv"
    python3 -u "$here/compare_bf16_nz_aiv.py" "$out/candidate/${stem}_aiv_kernels.elf" \
        --device "$device" --trials "$trials" | tee "$out/${stem}_bf16_nz.csv"
done
python3 -u "$here/compare_live_aiv.py" "$out/candidate/dsv41_aiv_kernels.elf" \
    --device "$device" --trials "$trials" | tee "$out/live.csv"
python3 -u "$here/compare_bf16_aiv.py" "$out/candidate/dsv41_aiv_kernels.elf" \
    --device "$device" --trials "$trials" | tee "$out/dsv41_bf16.csv"
python3 -u "$here/compare_partial_rope_aiv.py" "$out/candidate/dsv41_aiv_kernels.elf" \
    --device "$device" --trials "$trials" --extended | tee "$out/partial_rope.csv"
python3 -u "$here/compare_compressor_aiv.py" "$out/candidate/dsv41_aiv_kernels.elf" \
    --device "$device" --trials "$trials" | tee "$out/compressed_write.csv"
python3 -u "$here/compare_glm_restore_add.py" "$out/candidate/glm53_aiv_kernels.elf" \
    --device "$device" --trials "$trials" | tee "$out/glm_restore_add.csv"
python3 -u "$here/compare_glm_dispatch_one.py" "$out/candidate/glm53_aiv_kernels.elf" \
    --device "$device" --trials "$trials" --all --random 8 | tee "$out/glm_dispatch_one.csv"
