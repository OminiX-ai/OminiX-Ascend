#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANN_HOME="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/cann-9.3.0}}"
CANN_ARCH="$CANN_HOME/aarch64-linux"
ARCH="dav-c220-vec"
SRC="$SCRIPT_DIR/qimg21_aiv_kernels.cpp"
OBJ="$SCRIPT_DIR/qimg21_aiv_kernels.o"
ELF="$SCRIPT_DIR/qimg21_aiv_kernels.elf"
HDR="$SCRIPT_DIR/qimg21_aiv_kernels_elf.h"

SYS_INCS=()
while IFS= read -r dir; do
    [ -n "$dir" ] && SYS_INCS+=("-isystem" "$dir")
done < <(g++ -E -x c++ - -v < /dev/null 2>&1 | awk '
    /#include <...> search starts here:/ { flag=1; next }
    /End of search list\./ { flag=0 }
    flag { gsub(/^[ \t]+|[ \t]+$/, ""); if (length($0) > 0) print $0 }
')

echo "[qimg21_aiv] Compiling $SRC for $ARCH ..."
"$CANN_ARCH/bin/ccec" \
    --cce-aicore-only \
    --cce-aicore-arch="$ARCH" \
    -O2 -x cce -std=c++17 \
    -I"$CANN_ARCH/asc" \
    -I"$CANN_ARCH/asc/include" \
    -I"$CANN_ARCH/ascendc/include/basic_api" \
    -I"$CANN_ARCH/ascendc/include/basic_api/interface" \
    -I"$CANN_ARCH/ascendc/include/basic_api/impl" \
    -I"$CANN_ARCH/ascendc/include/basic_api/impl/utils" \
    -I"$CANN_ARCH/include" \
    "${SYS_INCS[@]}" \
    -c "$SRC" -o "$OBJ"

"$CANN_ARCH/bin/ld.lld" -m aicorelinux -Ttext=0 "$OBJ" -static -o "$ELF"
python3 - "$ELF" "$HDR" <<'PY'
import sys
from pathlib import Path
elf_bytes = Path(sys.argv[1]).read_bytes()
hdr_path = Path(sys.argv[2])
lines = [
    "#pragma once",
    "#include <cstddef>",
    "#include <cstdint>",
    f"static constexpr size_t QIMG21_AIV_ELF_LEN = {len(elf_bytes)};",
    "alignas(64) static const uint8_t QIMG21_AIV_ELF_DATA[] = {",
]
for i in range(0, len(elf_bytes), 16):
    lines.append("    " + ", ".join(f"0x{b:02x}" for b in elf_bytes[i:i+16]) + ",")
lines.append("};")
hdr_path.write_text("\n".join(lines), encoding="utf-8")
print(f"[qimg21_aiv] Wrote {hdr_path} ({len(elf_bytes)} bytes ELF)")
PY
readelf -sW "$ELF" | grep -E "FUNC.*GLOBAL.*qimg21_" || true
