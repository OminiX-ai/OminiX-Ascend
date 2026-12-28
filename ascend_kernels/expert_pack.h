#pragma once
#include "kernel_operator.h"

namespace ominix_int4 {
using namespace AscendC;

// [64,128/2] packed bytes to [128,64/2]. One uint16_t holds two
// successive K nibbles at offsets 0 and 8. The lookup already applied
// the offset-binary conversion or the per-group MXFP4 quantizer.
__aicore__ inline void transpose(LocalTensor<uint16_t> pairs, LocalTensor<uint32_t> order,
                                LocalTensor<uint16_t> tmp, LocalTensor<uint16_t> even,
                                LocalTensor<uint16_t> odd) {
    constexpr int Count = 1024;
    auto a = tmp;
    auto b = tmp[Count];
    auto c = tmp[2 * Count];
    auto d = tmp[3 * Count];
    Gather(a, pairs, order, 0u, Count);
    Gather(b, pairs, order, 128u, Count);
    Gather(c, pairs, order, 256u, Count);
    Gather(d, pairs, order, 384u, Count);
    PipeBarrier<PIPE_V>();
    ShiftLeft(b, b, uint16_t(4), Count);
    ShiftLeft(d, d, uint16_t(4), Count);
    PipeBarrier<PIPE_V>();
    Or(a, a, b, Count);
    Or(c, c, d, Count);
    PipeBarrier<PIPE_V>();
    Duplicate(b, uint16_t(255), Count);
    Duplicate(d, uint16_t(0xff00), Count);
    PipeBarrier<PIPE_V>();
    And(even, a, b, Count);
    And(odd, c, d, Count);
    ShiftRight(a, a, uint16_t(8), Count);
    ShiftLeft(c, c, uint16_t(8), Count);
    PipeBarrier<PIPE_V>();
    Or(even, even, c, Count);
    Or(odd, odd, a, Count);
}

constexpr int G = 256;
constexpr int B = 16 * G;

// A group has 16 packed bytes, so each histogram digit fits in six
// bits. A sum of four such digits is exactly representable in FP32.
// Accumulate magnitude errors in the same order as the CPU packer.
__aicore__ inline void choose(LocalTensor<uint32_t> idx, LocalTensor<float> table,
                             LocalTensor<float> scratch, LocalTensor<float> result) {
    auto entries = scratch;
    auto hist = scratch[B];
    auto ints = hist.ReinterpretCast<int32_t>();
    auto bins = scratch[B + 2 * G];
    auto work = scratch[B + 9 * G];
    auto x = work.ReinterpretCast<int32_t>();
    auto mask = scratch[B + 10 * G].ReinterpretCast<uint16_t>();
    auto score = scratch[B + 11 * G];
    auto low = scratch[B + 12 * G];
    auto cmp = scratch[B + 13 * G].ReinterpretCast<uint8_t>();
    Duplicate(mask.ReinterpretCast<int32_t>(), int32_t(63), G);
    // The high half of each I32 count is always zero after masking.
    for (int j = 0; j < 2; ++j) {
        Gather(entries, table, idx, uint32_t(1024 * j), B);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(hist[j * G], entries, 16, 128, 1, 1, 2);
        WholeReduceSum(hist[j * G + 128], entries[2048], 16, 128, 1, 1, 2);
        PipeBarrier<PIPE_V>();
    }
    Cast(ints, hist, RoundMode::CAST_RINT, G * 2);
    PipeBarrier<PIPE_V>();
    for (int j = 0; j < 7; ++j) {
        ShiftRight(x, ints[(j / 4) * G], int32_t(6 * (j % 4)), G);
        PipeBarrier<PIPE_V>();
        auto lo = x.ReinterpretCast<uint16_t>();
        And(lo, lo, mask, 2 * G);
        PipeBarrier<PIPE_V>();
        Cast(bins[j * G], x, RoundMode::CAST_NONE, G);
        PipeBarrier<PIPE_V>();
    }
    Duplicate(result, 0.f, G);
    for (int m = 0; m < 8; ++m) {
        auto err = table[512 + m * 8];
        Muls(score, bins, err.GetValue(1), G);
        for (int j = 1; j < 7; ++j) {
            Muls(work, bins[j * G], err.GetValue(j + 1), G);
            PipeBarrier<PIPE_V>();
            Add(score, score, work, G);
            PipeBarrier<PIPE_V>();
        }
        if (m == 0) {
            Adds(low, score, 0.f, G);
        } else {
            Compare(cmp, low, score, CMPMODE::LE, G);
            PipeBarrier<PIPE_V>();
            Select(result, cmp, result, float(m * 512), SELMODE::VSEL_TENSOR_SCALAR_MODE, G);
            Min(low, low, score, G);
        }
        PipeBarrier<PIPE_V>();
    }
}

template<bool MX>
__aicore__ inline void repack(GM_ADDR weights, GM_ADDR scales, GM_ADDR lookup,
                               GM_ADDR out, GM_ADDR out_scales, int matrices, int n, int k) {
    if (matrices <= 0 || n <= 0 || k <= 0 || n % 64 || k % 128) return;
    constexpr int Words = MX ? 4160 : 1152;
    TPipe pipe;
    TBuf<TPosition::VECCALC> table, hbuf, offs, work, winner, pairbuf;
    TQue<QuePosition::VECIN, 2> input;
    TQue<QuePosition::VECOUT, 2> output;
    pipe.InitBuffer(table, Words * 4);
    pipe.InitBuffer(input, 2, B + (MX ? 64 * 32 : 0));
    pipe.InitBuffer(output, 2, B + (MX ? 2 * G : 0));
    pipe.InitBuffer(hbuf, B * 2);
    pipe.InitBuffer(offs, B * 4);
    pipe.InitBuffer(work, (B + 14 * G) * 4);
    pipe.InitBuffer(winner, G * 4);
    pipe.InitBuffer(pairbuf, B * 2);
    GlobalTensor<uint8_t> src, exp;
    GlobalTensor<uint32_t> lut;
    GlobalTensor<uint16_t> dst, sc;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(weights));
    lut.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(lookup));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(out));
    if constexpr (MX) {
        exp.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(scales));
        sc.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(out_scales));
    }
    auto meta = table.Get<uint32_t>();
    auto hf = hbuf.Get<half>();
    auto idx = offs.Get<int32_t>();
    auto pos = offs.Get<uint32_t>();
    auto pairs = pairbuf.Get<uint16_t>();
    const DataCopyParams read{64, 2, uint16_t(k / 64 - 2), 0};
    const DataCopyParams write{64, 1, 0, uint16_t(n / 32 - 1)};
    const DataCopyExtParams ex_read{64, 4, uint32_t(k / 32 - 4), 0, 0};
    const DataCopyParams swrite{4, 4, 0, uint16_t(n / 16 - 4)};
    const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    DataCopy(meta, lut, Words);
    PipeBarrier<PIPE_ALL>();
    const int nx = k / 128, ny = n / 64;
    // Eight neighboring output tiles keep each DMA group contiguous for
    // wide projections. Narrow inputs favor consecutive reads instead.
    const int stripe = k > 2048 && ny % 8 == 0 ? 8 : 1;
    for (int t = GetBlockIdx(); t < matrices * ny * nx; t += GetBlockNum()) {
        const int col = (t / stripe) % nx * 128;
        const int row = ((t / stripe / nx * stripe) % ny + t % stripe) * 64;
        const int64_t base = int64_t(t / nx / ny) * n * k;
        const int64_t src_off = base + row * k + col;
        const int64_t dst_off = base + col * n + row;
        auto next = input.AllocTensor<uint8_t>();
        DataCopy(next, src[src_off / 2], read);
        if constexpr (MX) DataCopyPad(next[B], exp[src_off / 32], ex_read, pad);
        input.EnQue(next);
        auto raw = input.DeQue<uint8_t>();
        auto even = output.AllocTensor<uint16_t>();
        auto odd = even[1024];
        Cast(hf, raw, RoundMode::CAST_NONE, B);
        PipeBarrier<PIPE_V>();
        Muls(hf, hf, half(MX ? 4.f : 2.f), B);
        PipeBarrier<PIPE_V>();
        Cast(idx, hf, RoundMode::CAST_RINT, B);
        PipeBarrier<PIPE_V>();
        if constexpr (MX) {
            auto choice = winner.Get<float>();
            choose(pos, table.Get<float>()[1024], work.Get<float>(), choice);
            auto base32 = winner.Get<int32_t>();
            Cast(base32, choice, RoundMode::CAST_RINT, G);
            ShiftRight(idx, idx, int32_t(1), B);
            PipeBarrier<PIPE_V>();
            auto bias = work.Get<float>();
            Brcb(bias, choice, G/8, BrcbRepeatParams(2, 16));
            Brcb(bias[8], choice, G/8, BrcbRepeatParams(2, 16));
            PipeBarrier<PIPE_V>();
            Add(idx, idx, work.Get<int32_t>(), B);
            PipeBarrier<PIPE_V>();
            Gather(pairs, table.Get<uint16_t>()[2112 * 2], pos, 0u, B);
            Cast(hf, raw[B], RoundMode::CAST_NONE, 64 * 32);
            PipeBarrier<PIPE_V>();
            auto den = hf[2048];
            Gather(den, hf, meta[1600], 0u, G);
            PipeBarrier<PIPE_V>();
            Muls(den, den, half(2.f), G);
            PipeBarrier<PIPE_V>();
            Cast(idx, den, RoundMode::CAST_RINT, G);
            PipeBarrier<PIPE_V>();
            Add(idx, idx, base32, G);
            PipeBarrier<PIPE_V>();
            auto raw_sc = hbuf.Get<uint16_t>();
            auto final_sc = even[B / 2];
            Gather(raw_sc, table.Get<uint16_t>()[3136 * 2], pos, 0u, G);
            PipeBarrier<PIPE_V>();
            Gather(final_sc, raw_sc, meta[1856], 0u, G);
            PipeBarrier<PIPE_V>();
        } else {
            Gather(pairs, table.Get<uint16_t>()[1024 * 2], pos, 0u, B);
            PipeBarrier<PIPE_V>();
        }
        input.FreeTensor(raw);
        transpose(pairs, meta, work.Get<uint16_t>(), even, odd);
        PipeBarrier<PIPE_V>();
        output.EnQue(even);
        auto packed = output.DeQue<uint16_t>();
        if constexpr (MX) DataCopy(sc[base / 32 + col / 32 * n + row], packed[B / 2], swrite);
        DataCopy(dst[dst_off / 4], packed, write);
        DataCopy(dst[dst_off / 4 + n / 4], packed[1024], write);
        output.FreeTensor(packed);
    }
}
} // namespace ominix_int4
