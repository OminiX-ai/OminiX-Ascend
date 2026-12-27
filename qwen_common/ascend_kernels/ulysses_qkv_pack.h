#pragma once

#include "kernel_operator.h"

// Ulysses send buffer for Qwen Image and MiniMax H3. Each peer receives
// [3, SL, HL, 128] int8 followed by [3, SL, round_up(HL, 8)] half scales.
// Image uses adjacent pairs and FP32 weights. H3 uses split halves within
// the rotary prefix, optional rotation and FP16 weights.
namespace ominix_sp {
using namespace AscendC;

// vdiv can disagree with scalar FP32 division by one ulp. A reciprocal
// of a rounded half scale is used before INT8 conversion, where that ulp
// can decide a tie. Split the estimate into two parts so each product
// with the 11-bit scale is exact, then add the residual correction.
// For max/127 the denominator fits in 7 bits and is constant.
template<bool Invert>
__aicore__ inline void scale_divide(LocalTensor<float> result, LocalTensor<float> input,
    LocalTensor<float> hi, LocalTensor<float> lo, int32_t n)
{
    if constexpr (Invert) {
        Duplicate(result, 1.0f, n);
        PipeBarrier<PIPE_V>();
        Div(result, result, input, n);
    } else {
        Muls(result, input, 1.0f / 127.0f, n);
    }
    PipeBarrier<PIPE_V>();
    Muls(lo, result, 4096.0f, n);
    PipeBarrier<PIPE_V>();
    Add(hi, lo, result, n);
    PipeBarrier<PIPE_V>();
    Sub(hi, hi, lo, n);
    PipeBarrier<PIPE_V>();
    Sub(lo, result, hi, n);
    if constexpr (Invert) {
        Mul(hi, hi, input, n);
        PipeBarrier<PIPE_V>();
        Mul(lo, lo, input, n);
        Adds(hi, hi, -1.0f, n);
        PipeBarrier<PIPE_V>();
        Add(hi, hi, lo, n);
        PipeBarrier<PIPE_V>();
        Mul(hi, hi, result, n);
        PipeBarrier<PIPE_V>();
        Sub(result, result, hi, n);
    } else {
        Muls(hi, hi, 127.0f, n);
        PipeBarrier<PIPE_V>();
        Muls(lo, lo, 127.0f, n);
        Sub(hi, input, hi, n);
        PipeBarrier<PIPE_V>();
        Sub(hi, hi, lo, n);
        PipeBarrier<PIPE_V>();
        Muls(hi, hi, 1.0f / 127.0f, n);
        PipeBarrier<PIPE_V>();
        Add(result, result, hi, n);
    }
    PipeBarrier<PIPE_V>();
}

template<bool Image>
__aicore__ inline void pack_qkv_i8(
    GM_ADDR qkv, GM_ADDR qw, GM_ADDR kw, GM_ADDR cos_ptr, GM_ADDR sin_ptr, GM_ADDR tx,
    int32_t rows, int32_t peers, int32_t local_heads, int32_t rot, int32_t rope_off,
    int32_t rope_rows, uint64_t eps_bits)
{
    constexpr int32_t HD = 128;
    // Live vectors cost 23 bytes per channel. A 56-head H3 shard
    // needs 161 KiB plus the fixed index, scale and trig buffers.
    constexpr int32_t MAX_HEADS = 56;
    if (rows <= 0 || (rows & 1) || peers < 1 || peers > 64 || local_heads < 1) return;
    if constexpr (Image) {
        if ((peers != 2 && peers != 4 && peers != 8) || local_heads != 32 / peers ||
            rope_rows < 1 || rope_off < 0) return;
    } else {
        if (local_heads > 8 || peers * local_heads > 64 || rot < 0 || rot > HD || (rot & 1)) return;
    }
    const int32_t group = Image ? peers :
        ((peers % 8 == 0 && local_heads <= 7) ? 8 :
        (peers % 4 == 0 ? 4 : (peers % 2 == 0 ? 2 : 1)));
    const int32_t heads = group * local_heads;
    const int32_t width = heads * HD;
    const int32_t peer_width = local_heads * HD;
    const int32_t scale_stride = (local_heads + 7) & ~7;
    const int64_t values = int64_t(rows) * 3 * peer_width;
    const int64_t peer_bytes = values + int64_t(rows) * 3 * scale_stride * 2;
    const bool rotate = Image || rot != 0;
    union { uint32_t u; float f; } ec;
    ec.u = static_cast<uint32_t>(eps_bits);

    GlobalTensor<half> input, scales;
    GlobalTensor<float> cos_gm, sin_gm;
    GlobalTensor<int8_t> data;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qkv), values * peers);
    data.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(tx), peer_bytes * peers);
    scales.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(tx + values), (peer_bytes * peers - values) / 2);
    if (rotate) {
        cos_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_ptr), int64_t(rope_rows) * HD);
        sin_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin_ptr), int64_t(rope_rows) * HD);
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> b16, b8, b_v, b_work, b_swap, b_idx, b_const, b_reduce, b_scale;
    pipe.InitBuffer(b16, 3 * width * sizeof(half));
    pipe.InitBuffer(b8, width);
    pipe.InitBuffer(b_v, width * sizeof(float));
    pipe.InitBuffer(b_work, width * sizeof(float));
    pipe.InitBuffer(b_swap, width * sizeof(float));
    pipe.InitBuffer(b_idx, width * sizeof(int32_t));
    pipe.InitBuffer(b_const, 4 * HD * sizeof(float));
    pipe.InitBuffer(b_reduce, (4 * MAX_HEADS + 2 * HD) * sizeof(float));
    pipe.InitBuffer(b_scale, HD * sizeof(half));
    auto f16 = b16.Get<half>();
    auto i8 = b8.Get<int8_t>();
    auto v = b_v.Get<float>(), work = b_work.Get<float>(), swapped = b_swap.Get<float>();
    auto idx = b_idx.Get<int32_t>();
    auto q_weight = b_const.Get<float>(), k_weight = q_weight[HD];
    auto cosine = q_weight[2 * HD], sine = q_weight[3 * HD];
    auto red = b_reduce.Get<float>(), aux = red[2 * MAX_HEADS], divisor = red[3 * MAX_HEADS];
    auto wire_idx = b_reduce.Get<int32_t>()[4 * MAX_HEADS];
    auto wire = red[4 * MAX_HEADS + HD];
    auto scale16 = b_scale.Get<half>();

    // Broadcast one weight or trigonometric vector across the heads. Each
    // head is two FP32 repeats. The second input restarts every repeat.
    const BinaryRepeatParams per_dim{1, 1, 1, 16, 16, 0};
    auto mul_dim = [&](LocalTensor<float> x, LocalTensor<float> factors) __aicore__ {
        Mul(x, x, factors, 64, heads, per_dim);
        Mul(x[64], x[64], factors[64], 64, heads, per_dim);
    };
    auto mul_heads = [&](LocalTensor<float> factors) __aicore__ {
        Brcb(work, factors, static_cast<uint8_t>((heads + 7) / 8), BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams per_head{1, 1, 0, 16, 16, 1};
        Mul(v, v, work, 64, heads, per_head);
        Mul(v[64], v[64], work, 64, heads, per_head);
        PipeBarrier<PIPE_V>();
    };

    if constexpr (Image) {
        GlobalTensor<float> q, k;
        q.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qw), HD);
        k.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(kw), HD);
        DataCopy(q_weight, q, HD);
        DataCopy(k_weight, k, HD);
    } else {
        GlobalTensor<half> q, k;
        q.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qw), HD);
        k.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kw), HD);
        DataCopy(f16, q, HD);
        DataCopy(scale16, k, HD);
        PipeBarrier<PIPE_ALL>();
        Cast(q_weight, f16, RoundMode::CAST_NONE, HD);
        Cast(k_weight, scale16, RoundMode::CAST_NONE, HD);
    }

    // Form byte offsets from one permutation, independent of head number.
    if (rotate) {
        auto delta = b_work.Get<int32_t>();
        if constexpr (Image) {
            for (int32_t i = 0; i < 8; ++i) delta.SetValue(i, (i & 1) ? -4 : 4);
        } else if (rot % 16 == 0) {
            Duplicate(delta, 2 * rot, rot / 2);
            Duplicate(delta[rot / 2], -2 * rot, rot / 2);
            if (rot < HD) Duplicate(delta[rot], int32_t(0), HD - rot);
        } else {
            for (int32_t i = 0; i < HD; ++i)
                delta.SetValue(i, i < rot / 2 ? 2 * rot : (i < rot ? -2 * rot : 0));
        }
        CreateVecIndex(idx, int32_t(0), width);
        PipeBarrier<PIPE_V>();
        ShiftLeft(idx, idx, int32_t(2), width);
        PipeBarrier<PIPE_ALL>();
        if constexpr (Image) {
            Add(idx, idx, delta, 64, width / 64, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
        } else {
            Add(idx, idx, delta, 64, heads, per_dim);
            Add(idx[64], idx[64], delta[64], 64, heads, per_dim);
        }
    }

    // DataCopyPad advances in whole 32-byte blocks in UB. Keep one such
    // block per peer even when only 8 half scales go to global memory.
    PipeBarrier<PIPE_ALL>();
    red.SetValue(MAX_HEADS, 1.0e-7f);
    Duplicate(wire_idx, int32_t(MAX_HEADS), group * 16);
    PipeBarrier<PIPE_V>();
    for (int32_t p = 0; p < group; ++p) {
        CreateVecIndex(wire_idx[p * 16], p * local_heads, local_heads);
        PipeBarrier<PIPE_V>();
    }
    ShiftLeft(wire_idx, wire_idx, int32_t(2), group * 16);
    PipeBarrier<PIPE_ALL>();
    const DataCopyParams copy_in{3, uint16_t(width / 16), uint16_t((peers * peer_width - width) / 16), 0};
    const DataCopyExtParams copy_d{uint16_t(group), uint32_t(peer_width), 0,
                                   uint32_t(peer_bytes - peer_width), 0};
    const DataCopyExtParams copy_s{uint16_t(group), uint32_t(scale_stride * 2), 0,
                                   uint32_t(peer_bytes - scale_stride * 2), 0};

    const int32_t first = (rows / 2) * int64_t(GetBlockIdx()) / GetBlockNum();
    const int32_t end = (rows / 2) * int64_t(GetBlockIdx() + 1) / GetBlockNum();
    for (int32_t tile = first; tile < end; ++tile) {
        for (int32_t s = 2 * tile; s < 2 * tile + 2; ++s) {
            if (rotate) {
                const int64_t r = int64_t(rope_off) + s;
                const int64_t offset = (r < rope_rows ? r : rope_rows - 1) * HD;
                DataCopy(cosine, cos_gm[offset], HD);
                DataCopy(sine, sin_gm[offset], HD);
            }
            for (int32_t p = 0; p < peers; p += group) {
                // All three planes share one strided read. Once Q has
                // been consumed its slot doubles as the cast scratch.
                const int64_t in = (int64_t(s) * 3 * peers + p) * peer_width;
                DataCopy(f16, input[in], copy_in);
                PipeBarrier<PIPE_ALL>();
                for (int32_t plane = 0; plane < 3; ++plane) {
                    Cast(v, f16[plane * width], RoundMode::CAST_NONE, width);
                    PipeBarrier<PIPE_V>();
                    if (plane < 2) {
                        // Preserve the two 64-element reductions and their
                        // final addition before applying RMSNorm.
                        Mul(work, v, v, width);
                        PipeBarrier<PIPE_V>();
                        WholeReduceSum<float>(red, work, 64, heads, 1, 1, 16);
                        WholeReduceSum<float>(aux, work[64], 64, heads, 1, 1, 16);
                        PipeBarrier<PIPE_V>();
                        Add(red, red, aux, heads);
                        PipeBarrier<PIPE_V>();
                        Muls(red, red, 1.0f / HD, heads);
                        PipeBarrier<PIPE_V>();
                        Adds(red, red, ec.f, heads);
                        PipeBarrier<PIPE_V>();
                        Rsqrt(red, red, heads);
                        PipeBarrier<PIPE_V>();
                        mul_heads(red);
                        mul_dim(v, plane == 0 ? q_weight : k_weight);
                        PipeBarrier<PIPE_V>();
                        if (rotate) {
                            Gather(swapped, v, idx.ReinterpretCast<uint32_t>(), 0u, width);
                            PipeBarrier<PIPE_V>();
                            mul_dim(v, cosine);
                            mul_dim(swapped, sine);
                            PipeBarrier<PIPE_V>();
                            Add(v, v, swapped, width);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    Abs(work, v, width);
                    PipeBarrier<PIPE_V>();
                    Max(work, work, work[64], 64, heads, BinaryRepeatParams{1, 1, 1, 16, 16, 16});
                    PipeBarrier<PIPE_V>();
                    WholeReduceMax<float>(aux, work, 64, heads, 1, 1, 16, ReduceOrder::ORDER_ONLY_VALUE);
                    PipeBarrier<PIPE_V>();
                    scale_divide<false>(red, aux, work, swapped, heads);
                    Maxs(red, red, 1.0e-7f, heads);
                    PipeBarrier<PIPE_V>();
                    // Quantize using the rounded half scale sent on the wire.
                    Cast(scale16, red, RoundMode::CAST_RINT, heads);
                    PipeBarrier<PIPE_V>();
                    Cast(red, scale16, RoundMode::CAST_NONE, heads);
                    PipeBarrier<PIPE_V>();
                    Gather(wire, red, wire_idx.ReinterpretCast<uint32_t>(), 0u, group * 16);
                    scale_divide<true>(divisor, red, work, swapped, heads);
                    Cast(scale16, wire, RoundMode::CAST_RINT, group * 16);
                    mul_heads(divisor);
                    Mins(v, v, 127.0f, width);
                    PipeBarrier<PIPE_V>();
                    Maxs(v, v, -127.0f, width);
                    PipeBarrier<PIPE_V>();
                    Cast(f16, v, RoundMode::CAST_RINT, width);
                    PipeBarrier<PIPE_V>();
                    Cast(i8, f16, RoundMode::CAST_RINT, width);
                    PipeBarrier<PIPE_ALL>();
                    const int64_t row = int64_t(plane) * rows + s;
                    DataCopyPad(data[p * peer_bytes + row * peer_width], i8, copy_d);
                    DataCopyPad(scales[p * (peer_bytes / 2) + row * scale_stride], scale16, copy_s);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }
}
} // namespace ominix_sp
