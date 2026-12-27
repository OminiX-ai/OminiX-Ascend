#!/usr/bin/env bash
# CPU checks for the image and speech loaders. Use the same ggml library as the CLIs.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
src=$(dirname -- "$here")
d=$(mktemp -d "${TMPDIR:-/tmp}/weight-loaders.XXXXXXXX")
flags=(-std=c++17 -O2 -Wall -Wextra)
"${CXX:-g++}" "${flags[@]}" -pthread "$here/test_image_weight_barrier.cpp" -o "$d/barrier"
timeout 30 "$d/barrier"
echo "Passed 59 rank group checks"
ggml=${GGML_SOURCE:-"$src/third_party/ggml"}
lib=${GGML_LIB:-"$src/build/bin"}
"${CXX:-g++}" "${flags[@]}" -I"$ggml/include" "$here/test_qwen_gguf_reader.cpp" \
    -L"$lib" -lggml-base -o "$d/reader"
LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}" "$d/reader" "$d"
