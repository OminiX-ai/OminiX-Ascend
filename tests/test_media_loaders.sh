#!/usr/bin/env bash
# CPU only. Requires CANN headers but never loads a device library.
set -euo pipefail
cd "$(dirname "$0")"/..
cann=${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:?source CANN set_env.sh first}}
dir=$(mktemp -d "${TMPDIR:-/tmp}/media-loaders.XXXXXXXX")
trap 'rm -f "$dir/test" && rmdir "$dir"' EXIT
"${CXX:-g++}" -O2 -std=c++17 -pthread -I. -I"$cann/include" -I"$cann/aarch64-linux/include" \
    tests/test_media_loaders.cpp qwen_image21/qimg21_aiv_runtime.cpp \
    minimax_h3/h3_aiv_runtime.cpp minimax_h3/h3_dec_runtime.cpp -o "$dir/test"
"$dir/test"
