#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
root=$(cd -- "$(dirname -- "$0")"/.. && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/h3-projection.XXXXXXXX")
cann=${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:?source CANN set_env.sh first}}
cd "$work"
"${CXX:-g++}" -std=c++17 -O2 -Wno-unknown-pragmas -pthread -march=armv8.2-a+fp16 \
    -DQWEN_TTS_HAS_CP_CANN=1 -I"$root" -I"$root/third_party" -I"$root/qwen_common" \
    -I"$cann/include" -I"$cann/aarch64-linux/include" -Wl,--wrap=pread,--wrap=__pread_chk \
    -fsanitize=undefined -fno-sanitize-recover=all "$root/tests/compare_h3_read.cpp" -o read_test
./read_test
