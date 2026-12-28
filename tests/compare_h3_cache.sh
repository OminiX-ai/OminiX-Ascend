#!/usr/bin/env bash
# Run on a Linux filesystem that supports direct writes to cover the retry.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/h3-cache-test.XXXXXXXX")
cd "$work"
flags=(-std=c++17 -Wall -Wextra -Werror -O2)
src=$here/compare_h3_cache.cpp
"${CXX:-g++}" "${flags[@]}" -fopenmp "$src" -o parallel
./parallel
"${CXX:-g++}" "${flags[@]}" -fopenmp -DH3_INJECT_SHORT_WRITE "$src" -Wl,--wrap=pwrite -o retry
./retry 2>retry.log || { cat retry.log >&2; exit 1; }
if ! grep -q 'Injecting a short direct write' retry.log; then
    echo "Skipped short write injection because $work did not use direct I/O" >&2
else
    echo 'Verified buffered retry after a short direct write'
fi
"${CXX:-g++}" "${flags[@]}" -fsanitize=undefined -fno-sanitize-recover=all "$src" -o serial
./serial
