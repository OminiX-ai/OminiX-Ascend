#!/usr/bin/env bash
# Recompile the four private media ELFs and pair both revisions on one NPU.
# Usage: tests/compare_media_aiv.sh BASELINE [DEVICE] [TRIALS] [all|speech|visual]
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
src=$(dirname -- "$here")
base=$(cd -- "${1:?provide the baseline OminiX-Ascend checkout}" && pwd)
device=${2:-0}
trials=${3:-15}
group=${4:-all}
case "$group" in all|speech|visual) ;; *) echo "Unknown group $group" >&2; exit 2 ;; esac
out=$(mktemp -d "${TMPDIR:-/tmp}/media-aiv.XXXXXXXX")
work="$out/candidate"
echo "Saving builds and results under $out"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
q=qwen_common/ascend_kernels
mkdir -p "$work/$q"
cp "$src/$q/weight_quant.h" "$src/$q/cp_gemv.h" "$work/$q/"

# Compile only private copies. The caller's checkout and generated headers
# are read-only inputs. CANN 9.3.0 is required to reproduce the exact bytes.
build() {
    local dir=$1 script=$2 name=$3
    mkdir -p "$work/$dir"
    cp "$src/$dir/$script" "$src/$dir/$name.cpp" "$work/$dir/"
    bash "$work/$dir/$script" >"$out/$name.log" 2>&1 || {
        tail -n 30 "$out/$name.log" >&2
        exit 1
    }
    cmp "$work/$dir/${name}_elf.h" "$src/$dir/${name}_elf.h"
    sha256sum "$work/$dir/$name.elf"
}
compare() {
    local name=$1 ref=$2
    python3 -u "$here/compare_${name}_aiv.py" "$ref" "$work" \
        --device "$device" --trials "$trials" | tee "$out/$name.csv"
}
if [[ $group != visual ]]; then
    python3 "$here/prepare_aiv_reference.py" "$base" "$out/reference"
    bash "$out/reference/$q/compile_kernels.sh" >"$out/reference.log" 2>&1 || {
        tail -n 30 "$out/reference.log" >&2
        exit 1
    }
    build "$q" compile_kernels.sh qwen_aiv_kernels
    python3 -u "$here/compare_weight_quant_aiv.py" "$work/$q/qwen_aiv_kernels.elf" \
        --device "$device" --trials "$trials" --speech | tee "$out/weight_speech.csv"
    compare speech "$out/reference"
    compare tts_projection "$base"
    python3 -u "$here/compare_tts_gemv_aiv.py" "$base" "$work" \
        --device "$device" --trials "$trials" --large | tee "$out/tts_gemv.csv"
fi
if [[ $group != speech ]]; then
    cp "$src/$q/ulysses_qkv_pack.h" "$work/$q/"
    build qwen_image21 compile_qimg21_kernels.sh qimg21_aiv_kernels
    build minimax_h3 compile_h3_kernels.sh h3_aiv_kernels
    build minimax_h3 compile_h3_dec_kernels.sh h3_dec_kernels
    python3 -u "$here/compare_weight_quant_aiv.py" "$work/qwen_image21/qimg21_aiv_kernels.elf" \
        --device "$device" --trials "$trials" | tee "$out/weight_image.csv"
    compare model "$base"
    compare vae "$base"
    compare h3_decoder "$base"
    compare h3_sol "$base"
    for step in pixels mask text quant; do
        python3 -u "$here/compare_h3_${step}_aiv.py" "$work/minimax_h3/h3_dec_kernels.elf" \
            --device "$device" --trials "$trials" | tee "$out/h3_${step}.csv"
    done
fi
