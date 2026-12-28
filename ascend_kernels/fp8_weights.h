#pragma once
#include "kernel_operator.h"

namespace ominix_fp8 {
using namespace AscendC;

// Match the CPU E4M3 lookup, float scale multiplication and half-away
// rounding. Keep separate high / 127 and 127 / high divisions.
__aicore__ inline void quantize(GM_ADDR data, GM_ADDR block_scales, GM_ADDR fp8_table,
                                 GM_ADDR row_scales, int32_t rows, int32_t cols,
                                 int32_t group, int32_t row0) {
    if (rows <= 0 || cols <= 0 || cols > 6144 || (cols & 127) != 0 ||
        (group != 32 && group != 128) || row0 < 0 || row0 >= group) return;
    int32_t per = (rows + GetBlockNum() - 1) / GetBlockNum();
    int32_t start = GetBlockIdx() * per;
    if (start >= rows) return;
    const int32_t count = cols / group;
    const int32_t pitch = (count + 7) & ~7;

    TPipe pipe;
    TBuf<TPosition::VECCALC> codes, halves, table, scale_offsets, offsets, values, work, src_s, norm, temp;
    pipe.InitBuffer(codes, cols);
    pipe.InitBuffer(halves, cols * 2);
    pipe.InitBuffer(table, 1024);
    pipe.InitBuffer(scale_offsets, cols * 4);
    pipe.InitBuffer(offsets, cols * 4);
    pipe.InitBuffer(values, cols * 4);
    pipe.InitBuffer(work, cols * 4);
    pipe.InitBuffer(src_s, pitch * 4);
    pipe.InitBuffer(norm, 32);
    pipe.InitBuffer(temp, 2048);
    GlobalTensor<uint8_t> w;
    GlobalTensor<float> scales, lut, out;
    w.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(data));
    scales.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(block_scales));
    lut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fp8_table));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(row_scales));
    auto bytes = codes.Get<uint8_t>();
    auto fp16 = halves.Get<half>();
    auto lookup = table.Get<float>();
    auto idx = offsets.Get<int32_t>();
    auto sc_idx = scale_offsets.Get<int32_t>();
    auto x = values.Get<float>();
    auto f = work.Get<float>();
    auto magnitude = offsets.Get<float>();
    auto peak = norm.Get<float>();
    auto coeff = src_s.Get<float>();
    DataCopy(lookup, lut, 256);
    CreateVecIndex(idx, int32_t(0), cols);
    PipeBarrier<PIPE_V>();
    ShiftRight(sc_idx, idx, int32_t(group == 32 ? 5 : 7), cols);
    PipeBarrier<PIPE_V>();
    ShiftLeft(sc_idx, sc_idx, int32_t(2), cols);
    PipeBarrier<PIPE_V>();
    int32_t cached = -1;
    for (int32_t i = start; i < start + per && i < rows; ++i) {
        const int32_t scale_row = (row0 + i) / group;
        const int64_t offset = int64_t(i) * cols;
        const bool changed = cached != scale_row;
        if (changed) {
            DataCopy(coeff, scales[scale_row * pitch], pitch);
            cached = scale_row;
        }
        DataCopy(bytes, w[offset], cols);
        PipeBarrier<PIPE_ALL>();
        Cast(fp16, bytes, RoundMode::CAST_NONE, cols);
        if (changed) Gather(f, coeff, sc_idx.ReinterpretCast<uint32_t>(), 0, cols);
        PipeBarrier<PIPE_V>();
        Cast(idx, fp16, RoundMode::CAST_RINT, cols);
        PipeBarrier<PIPE_V>();
        ShiftLeft(idx, idx, int32_t(2), cols);
        PipeBarrier<PIPE_V>();
        Gather(x, lookup, idx.ReinterpretCast<uint32_t>(), 0, cols);
        PipeBarrier<PIPE_V>();
        Mul(x, x, f, cols);
        PipeBarrier<PIPE_V>();
        Abs(magnitude, x, cols);
        PipeBarrier<PIPE_V>();
        ReduceMax(peak, magnitude, temp.Get<float>(), cols, false);
        PipeBarrier<PIPE_ALL>();
        const float high = peak.GetValue(0);
        peak.SetValue(0, high / 127.f);
        Muls(x, x, high > 0 ? 127.f / high : 0.f, cols);
        PipeBarrier<PIPE_V>();
        auto rounded = offsets.Get<int16_t>();
        Cast(rounded, x, RoundMode::CAST_ROUND, cols);
        PipeBarrier<PIPE_V>();
        Cast(fp16, rounded, RoundMode::CAST_NONE, cols);
        PipeBarrier<PIPE_V>();
        Cast(codes.Get<int8_t>(), fp16, RoundMode::CAST_RINT, cols);
        PipeBarrier<PIPE_ALL>();
        DataCopy(w[offset], bytes, cols);
        DataCopyPad(out[i], peak, DataCopyExtParams{1, 4, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
    }
}


// A 32-column INT8 block is one row in the physical NZ tile.
// Each NCHW conversion writes one 16 x 16 quadrant. Repeating across
// adjacent K blocks leaves 32 contiguous bytes for each original column.
template<int32_t Width, bool Pad>
__aicore__ inline void pack_bytes(GM_ADDR src, GM_ADDR dst, int32_t n, int32_t k) {
    if (n <= 0 || n % 32 || k <= 0 || k % 128 || k > 6144) return;
    constexpr int32_t gap = Pad ? 32 : 0;
    const int32_t groups = (k + Width - 1) / Width;
    const int32_t tiles = n / 32 * groups;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> input;
    TQue<QuePosition::VECOUT, 2> output;
    pipe.InitBuffer(input, 2, 32 * (Width + gap));
    pipe.InitBuffer(output, 2, 32 * Width);
    GlobalTensor<int8_t> x, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(src));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(dst));
    for (int32_t j = GetBlockIdx(); j < tiles; j += GetBlockNum()) {
        const int32_t col = j % groups * Width;
        const int32_t m = (k - col < Width) ? k - col : Width;
        const int64_t offset = int64_t(j / groups) * 32 * k;
        auto in = input.AllocTensor<int8_t>();
        DataCopy(in, x[offset + col], DataCopyParams{32, uint16_t(m/32), uint16_t((k-m)/32), gap/32});
        input.EnQue(in);
        auto raw = input.DeQue<int8_t>();
        auto packed = output.AllocTensor<int8_t>();
        uint64_t x0[16], x1[16], y0[16], y1[16];
        const uint64_t a = reinterpret_cast<uint64_t>(raw.GetPhyAddr());
        const uint64_t b = reinterpret_cast<uint64_t>(packed.GetPhyAddr());
        #pragma unroll
        for (int32_t i = 0; i < 16; ++i) {
            x0[i] = a + i * (m + gap);
            x1[i] = x0[i] + 16 * (m + gap);
            y0[i] = b + i * 32;
            y1[i] = y0[i] + 512;
        }
        const uint8_t reps = uint8_t(m / 32);
        TransDataTo5HD<int8_t>(y0, x0, TransDataTo5HDParams(false, false, reps, 32, 1));
        PipeBarrier<PIPE_V>();
        TransDataTo5HD<int8_t>(y0, x1, TransDataTo5HDParams(true, false, reps, 32, 1));
        PipeBarrier<PIPE_V>();
        TransDataTo5HD<int8_t>(y1, x0, TransDataTo5HDParams(false, true, reps, 32, 1));
        PipeBarrier<PIPE_V>();
        TransDataTo5HD<int8_t>(y1, x1, TransDataTo5HDParams(true, true, reps, 32, 1));
        input.FreeTensor(raw);
        output.EnQue(packed);
        auto result = output.DeQue<int8_t>();
        DataCopy(y[offset + int64_t(col) * 32], result, 32 * m);
        output.FreeTensor(result);
    }
}


// Copy a transposed 16-column strip straight to the 16-bit NZ layout.
// One extra block separates consecutive rows in UB. No arithmetic
// touches the input bits, including NaNs and negative zero.
template<int Width>
__aicore__ inline void pack_words(GM_ADDR src, GM_ADDR dst, int32_t n, int32_t k) {
    static_assert(Width % 16 == 0 && Width <= 1024);
    if (n <= 0 || n % 16 || k <= 0 || k % 16 || k > 16384) return;
    const int cols = (k + Width - 1) / Width;
    const int count = (n / 16) * cols;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> input;
    TQue<QuePosition::VECOUT, 2> output;
    pipe.InitBuffer(input, 2, 32 * (Width + 16));
    pipe.InitBuffer(output, 2, 32 * Width);
    GlobalTensor<uint16_t> x, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(src));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(dst));
    for (int j = GetBlockIdx(); j < count; j += GetBlockNum()) {
        const int col = (j % cols) * Width;
        const int len = k - col < Width ? k - col : Width;
        const int64_t base = int64_t(j / cols) * 16 * k;
        auto tile = input.AllocTensor<uint16_t>();
        DataCopy(tile, x[base + col], DataCopyParams{16, uint16_t(len / 16), uint16_t((k - len) / 16), 1});
        input.EnQue(tile);
        auto raw = input.DeQue<uint16_t>();
        auto packed = output.AllocTensor<uint16_t>();
        uint64_t from[16], to[16];
        const uint64_t a = reinterpret_cast<uint64_t>(raw.GetPhyAddr());
        const uint64_t b = reinterpret_cast<uint64_t>(packed.GetPhyAddr());
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            from[i] = a + 2 * i * (len + 16);
            to[i] = b + 32 * i;
        }
        const uint8_t reps = uint8_t(len / 16);
        TransDataTo5HD<uint16_t>(to, from, TransDataTo5HDParams(
            false, false, reps, reps == 1 ? 0 : 16, reps == 1 ? 0 : 1));
        input.FreeTensor(raw);
        output.EnQue(packed);
        auto result = output.DeQue<uint16_t>();
        DataCopy(y[base + col * 16], result, len * 16);
        output.FreeTensor(result);
    }
}
} // namespace ominix_fp8
