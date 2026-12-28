#pragma once
#include "kernel_operator.h"

namespace ominix {
using namespace AscendC;

// The score bits and local index occupy one aligned pair. While the vector
// pipe reads one tile the copy engine can fetch the next tile for this row.
template<int Tile>
__aicore__ inline void argmax_rows(GM_ADDR in, GM_ADDR pairs, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> source, fp32, work, reduced, output;
    pipe.InitBuffer(source, 2 * Tile * sizeof(bfloat16_t));
    pipe.InitBuffer(fp32, Tile * sizeof(float));
    pipe.InitBuffer(work, 8192);
    pipe.InitBuffer(reduced, 32);
    pipe.InitBuffer(output, 32);
    auto bf = source.Get<bfloat16_t>();
    auto scores = fp32.Get<float>();
    auto tmp = work.Get<float>();
    auto maxima = reduced.Get<float>();
    auto indices = reduced.Get<uint32_t>();
    GlobalTensor<bfloat16_t> src;
    GlobalTensor<int32_t> dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(in));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(pairs));
    const DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, static_cast<bfloat16_t>(0)};
    const DataCopyExtParams write{1, 8, 0, 0, 0};
    for (int r = GetBlockIdx(); r < rows; r += GetBlockNum()) {
        const int64_t base = int64_t(r) * cols;
        float best = -__builtin_inff();
        int index = 0;
        int slot = 0;
        const int n0 = cols < Tile ? cols : Tile;
        if ((cols & 15) == 0) {
            DataCopy(bf, src[base], n0);
        } else {
            const DataCopyExtParams span{1, uint32_t(n0 * 2), 0, 0, 0};
            DataCopyPad(bf, src[base], span, pad);
        }
        PipeBarrier<PIPE_ALL>();
        for (int off = 0; off < cols; off += Tile) {
            const int width = cols - off < Tile ? cols - off : Tile;
            const int left = cols - off - Tile;
            const int n = left < Tile ? left : Tile;
            if (left > 0) {
                if ((cols & 15) == 0) {
                    DataCopy(bf[Tile - slot], src[base + off + Tile], n);
                } else {
                    const DataCopyExtParams span{1, uint32_t(n * 2), 0, 0, 0};
                    DataCopyPad(bf[Tile - slot], src[base + off + Tile], span, pad);
                }
            }
            Cast(scores, bf[slot], RoundMode::CAST_NONE, width);
            PipeBarrier<PIPE_V>();
            ReduceMax(maxima, scores, tmp, width, true);
            PipeBarrier<PIPE_ALL>();
            const float current = maxima.GetValue(0);
            if (current > best) {
                best = current;
                index = off + int(indices.GetValue(1));
            }
            slot = Tile - slot;
        }
        output.Get<float>().SetValue(0, best);
        output.Get<int32_t>().SetValue(1, index);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(dst[2 * r], output.Get<int32_t>(), write);
        PipeBarrier<PIPE_ALL>();
    }
}

} // namespace ominix
