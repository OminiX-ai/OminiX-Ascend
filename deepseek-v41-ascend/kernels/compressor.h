#pragma once
#include "kernel_operator.h"

namespace dsv41_compressor {
using namespace AscendC;

// Update both HBM banks for a given compression ratio. Only complete rows
// have a nonzero slot. Their positions must already be disjoint.
__aicore__ inline void store(
    GM_ADDR latent, GM_ADDR index, GM_ADDR trig_c, GM_ADDR trig_s, GM_ADDR destinations,
    GM_ADDR cache, GM_ADDR keys, GM_ADDR scales, int32_t rows, int32_t capacity) {
    constexpr int HD = 512, ID = 128, R = 64;
    const int start = GetBlockIdx();
    if (start >= rows || rows <= 0) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> raw, trig, slot_buf, input, cross, offsets;
    TBuf<TPosition::VECCALC> peak, tmp, work, q16, hf, q8, out_scale;
    pipe.InitBuffer(raw, (HD + ID) * 2);
    pipe.InitBuffer(trig, 2 * R * sizeof(float));
    pipe.InitBuffer(slot_buf, 32);
    pipe.InitBuffer(input, ID * 4);
    pipe.InitBuffer(cross, ID * 4);
    pipe.InitBuffer(offsets, ID * 4);
    pipe.InitBuffer(peak, 32);
    pipe.InitBuffer(tmp, ID * 4);
    pipe.InitBuffer(work, 512);
    pipe.InitBuffer(q16, ID * 2);
    pipe.InitBuffer(hf, ID * 2);
    pipe.InitBuffer(q8, ID);
    pipe.InitBuffer(out_scale, 32);
    GlobalTensor<int32_t> slot;
    GlobalTensor<bfloat16_t> v, k, target;
    GlobalTensor<float> co, si;
    GlobalTensor<half> scale;
    GlobalTensor<int8_t> code;
    slot.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(destinations));
    v.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(latent));
    k.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(index));
    co.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(trig_c));
    si.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(trig_s));
    target.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(cache));
    code.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(keys));
    scale.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(scales));

    auto idx = slot_buf.Get<int32_t>();
    auto buf = raw.Get<bfloat16_t>();
    auto angles = trig.Get<float>();
    auto a = input.Get<float>();
    auto b = cross.Get<float>();
    auto order = offsets.Get<int32_t>();
    auto sc = peak.Get<float>();
    auto y = tmp.Get<float>();
    uint64_t even[2] = {0x5555555555555555ULL, 0};
    uint64_t odd[2] = {0xaaaaaaaaaaaaaaaaULL, 0};
    const UnaryRepeatParams stride{1, 1, 8, 8};
    const BinaryRepeatParams broadcast{1, 1, 1, 8, 8, 0};
    // Initialize the unused tail of the reduction block as well.
    Duplicate(sc, 1.0f, 8);
    CreateVecIndex(order, int32_t(0), ID);
    PipeBarrier<PIPE_V>();
    ShiftLeft(order, order, int32_t(2), ID);
    PipeBarrier<PIPE_V>();
    Adds(order, order, int32_t(4), even, 2, stride);
    PipeBarrier<PIPE_V>();
    Adds(order, order, int32_t(-4), odd, 2, stride);

    for (int r = start; r < rows; r += GetBlockNum()) {
        DataCopyPad(idx, slot[r], DataCopyExtParams{1, 4, 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        DataCopy(buf, v[int64_t(r) * HD], HD);
        // Place the K suffix directly after the V suffix so both use
        // the same vector instruction and the same trig values.
        DataCopy(buf[HD], k[int64_t(r) * ID + R], R);
        DataCopy(buf[HD + R], k[int64_t(r) * ID], R);
        DataCopy(angles, co[int64_t(r) * R], R);
        DataCopy(angles[R], si[int64_t(r) * R], R);
        PipeBarrier<PIPE_ALL>();
        const int dst = idx.GetValue(0);
        if (dst <= 0 || dst >= capacity) continue;
        Cast(a, buf[HD - R], RoundMode::CAST_NONE, ID);
        PipeBarrier<PIPE_V>();
        Gather(b, a, order.ReinterpretCast<uint32_t>(), 0u, ID);
        PipeBarrier<PIPE_V>();
        Muls(b, b, -1.f, even, 2, stride);
        Mul(a, a, angles, R, 2, broadcast);
        PipeBarrier<PIPE_V>();
        Mul(b, b, angles[R], R, 2, broadcast);
        PipeBarrier<PIPE_V>();
        Add(a, a, b, ID);
        PipeBarrier<PIPE_V>();
        Cast(buf[HD - R], a, RoundMode::CAST_RINT, ID);
        PipeBarrier<PIPE_ALL>();
        DataCopy(target[int64_t(dst) * HD], buf, HD);
        Cast(a, buf[HD + R], RoundMode::CAST_NONE, R);
        Cast(a[R], buf[HD], RoundMode::CAST_NONE, R);
        PipeBarrier<PIPE_V>();
        Abs(y, a, ID);
        PipeBarrier<PIPE_V>();
        ReduceMax(sc, y, work.Get<float>(), ID, false);
        // Preserve DynamicQuant's vector division and rounding, including
        // the INT8 conversion of an overflow at tiny BF16 exponents.
        // Only lane zero of the maximum is needed. Brcb replicates its
        // quotient across the eight values of the first 32-byte block.
        Duplicate(b, 127.0f, 8);
        PipeBarrier<PIPE_V>();
        Div(b, b, sc, 8);
        PipeBarrier<PIPE_V>();
        Brcb(y, b, 1, BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        Mul(b, a, y, 64, 2, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
        Muls(sc, sc, 1.0f / 127.0f, 8);
        PipeBarrier<PIPE_V>();
        Cast(out_scale.Get<half>(), sc, RoundMode::CAST_RINT, 8);
        Cast(q16.Get<int16_t>(), b, RoundMode::CAST_RINT, ID);
        PipeBarrier<PIPE_V>();
        Cast(hf.Get<half>(), q16.Get<int16_t>(), RoundMode::CAST_ROUND, ID);
        PipeBarrier<PIPE_V>();
        Cast(q8.Get<int8_t>(), hf.Get<half>(), RoundMode::CAST_TRUNC, ID);
        PipeBarrier<PIPE_ALL>();
        DataCopy(code[int64_t(dst) * ID], q8.Get<int8_t>(), ID);
        DataCopyPad(scale[dst], out_scale.Get<half>(), DataCopyExtParams{1, 2, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace dsv41_compressor
