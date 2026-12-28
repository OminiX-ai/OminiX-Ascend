#pragma once
#include "kernel_operator.h"

namespace dsv41_weights {
using namespace AscendC;

// A tile is 16 consecutive output channels by Width input channels.
// All 16 rows share one row of the 32x32 scale grid. The host aligns
// the first row and chooses Width so that the tile has no partial block.
// group_n=0 emits the native [N/16, K/16, 16, 16] BF16 layout.
// A positive group_n emits [N/group_n, K, group_n] for the grouped output.
template<int Width>
__aicore__ inline void convert(GM_ADDR source, GM_ADDR scales, GM_ADDR table,
                               GM_ADDR dest, int32_t n, int32_t k, int32_t group_n) {
    static_assert(Width == 128 || Width == 256 || Width == 512);
    if (n <= 0 || n % 32 || k <= 0 || k % Width || k > 16384 ||
        group_n < 0 || (group_n && (group_n % 32 || n % group_n))) return;
    constexpr int Tiles = 16;
    constexpr int Count = Tiles * Width;
    constexpr int Coeff = Width / 32;
    constexpr int Log = Width == 128 ? 7 : Width == 256 ? 8 : 9;
    int cols = k / Width;
    int steps = n / Tiles * cols;
    if (GetBlockIdx() >= steps) return;
    GlobalTensor<uint8_t> src;
    GlobalTensor<float> scale, lut;
    GlobalTensor<uint16_t> out;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(source));
    scale.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scales));
    lut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(table));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(dest));
    TPipe pipe;
    TQue<QuePosition::VECIN,2> input;
    TQue<QuePosition::VECOUT,2> output;
    TBuf<TPosition::VECCALC> words, data, index, perm, lookup;
    pipe.InitBuffer(input, 2, Count + (Coeff < 8 ? 32 : Coeff * 4));
    pipe.InitBuffer(output, 2, Count * 2);
    pipe.InitBuffer(words, Count * 2);
    pipe.InitBuffer(data, Count * 4);
    pipe.InitBuffer(index, Count * 4);
    pipe.InitBuffer(perm, Count * 4);
    pipe.InitBuffer(lookup, 256 * 4);

    auto f = data.Get<float>();
    auto t = lookup.Get<float>();
    auto h = words.Get<half>();
    auto idx = index.Get<int32_t>();
    auto mul = index.Get<float>();
    auto off = perm.Get<int32_t>();
    // Offset in the scale tile for element i is 4*((i%Width)/32).
    DataCopy(t, lut, 256);
    CreateVecIndex(idx, int32_t(0), Count);
    PipeBarrier<PIPE_V>();
    ShiftRight(off, idx, int32_t(Log), Count);
    PipeBarrier<PIPE_V>();
    ShiftLeft(off, off, int32_t(Log), Count);
    PipeBarrier<PIPE_V>();
    Sub(off, idx, off, Count);
    PipeBarrier<PIPE_V>();
    ShiftRight(off, off, int32_t(5), Count);
    PipeBarrier<PIPE_V>();
    ShiftLeft(off, off, int32_t(2), Count);
    PipeBarrier<PIPE_ALL>();
    for (int step=GetBlockIdx(); step<steps; step+=GetBlockNum()) {
        const int row = step / cols * Tiles;
        const int col = step % cols * Width;
        const int64_t at = int64_t(row) * k + col;
        auto raw = input.AllocTensor<uint8_t>();
        DataCopy(raw, src[at], DataCopyParams{Tiles, Width / 32, uint16_t((k-Width)/32), 0});
        const int pos = row / 32 * (k / 32) + col / 32;
        if constexpr (Coeff >= 8) {
            DataCopy(raw.ReinterpretCast<float>()[Count / 4], scale[pos], Coeff);
        } else {
            DataCopyPad(raw.ReinterpretCast<float>()[Count / 4], scale[pos],
                        DataCopyExtParams{1, Coeff * 4, 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
        }
        input.EnQue(raw);
        auto tile = input.DeQue<uint8_t>();
        Cast(h, tile, RoundMode::CAST_NONE, Count);
        PipeBarrier<PIPE_V>();
        Cast(idx, h, RoundMode::CAST_RINT, Count);
        PipeBarrier<PIPE_V>();
        ShiftLeft(idx, idx, int32_t(2), Count);
        PipeBarrier<PIPE_V>();
        Gather(f, t, idx.ReinterpretCast<uint32_t>(), 0u, Count);
        PipeBarrier<PIPE_V>();
        Gather(mul, tile.ReinterpretCast<float>()[Count / 4], off.ReinterpretCast<uint32_t>(), 0u, Count);
        input.FreeTensor(tile);
        PipeBarrier<PIPE_V>();
        Mul(f, f, mul, Count);
        PipeBarrier<PIPE_V>();
        Cast(words.Get<bfloat16_t>(), f, RoundMode::CAST_RINT, Count);
        PipeBarrier<PIPE_V>();
        auto packed = output.AllocTensor<uint16_t>();
        uint64_t from[16], to[16];
        const uint64_t a = reinterpret_cast<uint64_t>(h.GetPhyAddr());
        const uint64_t b = reinterpret_cast<uint64_t>(packed.GetPhyAddr());
        #pragma unroll
        for (int i=0; i<16; i++) {
            from[i] = a + i * Width * 2;
            to[i] = b + i * 32;
        }
        TransDataTo5HD<uint16_t>(to, from, TransDataTo5HDParams(false, false, Width / 16, 16, 1));
        PipeBarrier<PIPE_V>();
        output.EnQue(packed);
        auto result = output.DeQue<uint16_t>();
        if (group_n) {
            const int64_t begin = int64_t(row / group_n) * k * group_n + col * group_n + row % group_n;
            DataCopy(out[begin], result, DataCopyParams{Width, 1, 0, uint16_t(group_n / 16 - 1)});
        } else {
            DataCopy(out[int64_t(row) * k + col * Tiles], result, Count);
        }
        output.FreeTensor(result);
    }
}
} // namespace dsv41_weights
