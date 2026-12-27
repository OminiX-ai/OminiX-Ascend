#pragma once

#include "kernel_operator.h"

// Shared by the two native lightning indexers. GLM reads the first 64
// dimensions as interleaved pairs and writes two contiguous halves.
// DeepSeek rotates the last 64 dimensions and keeps the pairs interleaved.
namespace ominix_qli {
using namespace AscendC;

// For each GLM head gather 32 interleaved FP32 pairs into separate
// vectors and write [even*cos - odd*sin, odd*cos + even*sin]. Offsets
// are byte offsets of the even elements. They can include a head stride.
__aicore__ inline void glm_rotate(
    LocalTensor<float> dst, LocalTensor<float> src,
    LocalTensor<float> cosine, LocalTensor<float> sine, LocalTensor<uint32_t> offsets,
    LocalTensor<float> even, LocalTensor<float> odd, LocalTensor<float> tmp, uint8_t n)
{
    Gather(even, src, offsets, 0u, n * 32);
    Gather(odd, src, offsets, 4u, n * 32);
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams rp{1, 1, 1, 8, 4, 0};
    Mul(dst, even, cosine, 32, n, rp);
    Mul(tmp, odd, sine, 32, n, rp);
    Mul(dst[32], odd, cosine, 32, n, rp);
    Mul(tmp[32], even, sine, 32, n, rp);
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams halves{1, 1, 1, 8, 8, 8};
    Sub(dst, dst, tmp, 32, n, halves);
    Add(dst[32], dst[32], tmp[32], 32, n, halves);
    PipeBarrier<PIPE_V>();
}

template<bool Glm>
__aicore__ inline void prepare_queries(
    GM_ADDR iq_bf16, GM_ADDR cos_f32, GM_ADDR sin_f32, GM_ADDR iw_bf16,
    GM_ADDR iq_i8_out, GM_ADDR iq_sc_f16_out, GM_ADDR iw_f16_out,
    int64_t T64, int64_t pad64, uint64_t iw_scale_bits)
{
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t H_OUT = (pad64 != 0) ? 64 : 32;
    union { uint32_t u; float f; } wsc_cvt;
    wsc_cvt.u = static_cast<uint32_t>(iw_scale_bits);
    const float iw_scale = wsc_cvt.f;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0) {
        return;
    }

    constexpr int32_t H_IN = 32;
    constexpr int32_t HD = 128;
    constexpr int32_t TH = H_IN * HD;   // 4096
    constexpr int32_t HR = H_IN * 64;   // 2048

    constexpr int32_t TRIG = Glm ? 32 : 64;
    constexpr int32_t ROT_OFFSET = Glm ? 0 : 64;
    constexpr int32_t N_OFF = H_IN * TRIG;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_iqbf, buf_iqf, buf_tmp4k, buf_rx, buf_rswap, buf_f16, buf_i8, buf_zero_i8;
    TBuf<TPosition::VECCALC> buf_cos, buf_sin, buf_sign, buf_offsets, buf_iwbf, buf_iwf, buf_iw16, buf_sc16, buf_amax;
    pipe.InitBuffer(buf_iqbf, TH * sizeof(bfloat16_t));  // 8 KB
    pipe.InitBuffer(buf_iqf, TH * sizeof(float));        // 16 KB
    pipe.InitBuffer(buf_tmp4k, TH * sizeof(float));      // 16 KB
    pipe.InitBuffer(buf_rx, HR * sizeof(float));         // 8 KB
    pipe.InitBuffer(buf_rswap, HR * sizeof(float));      // 8 KB
    pipe.InitBuffer(buf_f16, TH * sizeof(half));         // 8 KB
    pipe.InitBuffer(buf_i8, TH * sizeof(int8_t));        // 4 KB
    pipe.InitBuffer(buf_zero_i8, TH * sizeof(int8_t));   // 4 KB
    pipe.InitBuffer(buf_cos, 64 * sizeof(float));        // 256 B
    pipe.InitBuffer(buf_sin, 64 * sizeof(float));        // 256 B
    pipe.InitBuffer(buf_sign, 64 * sizeof(float));       // 256 B
    pipe.InitBuffer(buf_offsets, N_OFF * sizeof(uint32_t));
    pipe.InitBuffer(buf_iwbf, 32 * sizeof(bfloat16_t));  // 64 B
    pipe.InitBuffer(buf_iwf, 64 * sizeof(float));        // 256 B
    pipe.InitBuffer(buf_iw16, 64 * sizeof(half));        // 128 B
    pipe.InitBuffer(buf_sc16, 64 * sizeof(half));        // 128 B
    pipe.InitBuffer(buf_amax, 64 * sizeof(float));       // 256 B

    LocalTensor<bfloat16_t> u_iqbf = buf_iqbf.Get<bfloat16_t>();
    LocalTensor<float> u_iqf = buf_iqf.Get<float>();
    LocalTensor<float> u_tmp4k = buf_tmp4k.Get<float>();
    LocalTensor<float> u_rx = buf_rx.Get<float>();
    LocalTensor<float> u_rswap = buf_rswap.Get<float>();
    LocalTensor<half> u_f16 = buf_f16.Get<half>();
    LocalTensor<int8_t> u_i8 = buf_i8.Get<int8_t>();
    LocalTensor<int8_t> u_zi8 = buf_zero_i8.Get<int8_t>();
    LocalTensor<int32_t> u_zi32 = buf_zero_i8.Get<int32_t>();
    LocalTensor<float> u_cos = buf_cos.Get<float>();
    LocalTensor<float> u_sin = buf_sin.Get<float>();
    LocalTensor<float> u_sign = buf_sign.Get<float>();
    LocalTensor<int32_t> idx = buf_offsets.Get<int32_t>();
    LocalTensor<bfloat16_t> u_iwbf = buf_iwbf.Get<bfloat16_t>();
    LocalTensor<float> u_iwf = buf_iwf.Get<float>();
    LocalTensor<half> u_iw16 = buf_iw16.Get<half>();
    LocalTensor<half> u_sc16 = buf_sc16.Get<half>();
    LocalTensor<float> u_amax = buf_amax.Get<float>();

    GlobalTensor<bfloat16_t> g_iq, g_iw;
    GlobalTensor<float> g_cos, g_sin;
    GlobalTensor<int8_t> g_o_iq;
    GlobalTensor<half> g_o_sc, g_o_iw;
    g_iq.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(iq_bf16), T64 * TH);
    g_cos.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_f32), T64 * TRIG);
    g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin_f32), T64 * TRIG);
    g_iw.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(iw_bf16), T64 * H_IN);
    g_o_iq.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(iq_i8_out), T64 * H_OUT * HD);
    g_o_sc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(iq_sc_f16_out), T64 * H_OUT);
    g_o_iw.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(iw_f16_out), T64 * H_OUT);

    // Head stride is 512 bytes, of which exactly 256 participate.
    // For GLM, gather the even offsets and add four bytes for the odds.
    // For DeepSeek, include the 64-element prefix and swap neighbors.
    auto gap = buf_tmp4k.Get<int32_t>();
    auto pattern = buf_rx.Get<int32_t>();
    if constexpr (!Glm) {
        for (int32_t i = 0; i < 8; ++i) {
            pattern.SetValue(i, (i & 1) ? 252 : 260);
            u_sign.SetValue(i, (i & 1) ? 1.0f : -1.0f);
        }
    }
    CreateVecIndex(idx, int32_t(0), N_OFF);
    PipeBarrier<PIPE_V>();
    ShiftRight(gap, idx, int32_t(Glm ? 5 : 6), N_OFF);
    PipeBarrier<PIPE_V>();
    ShiftLeft(idx, idx, int32_t(Glm ? 3 : 2), N_OFF);
    ShiftLeft(gap, gap, int32_t(8), N_OFF);
    PipeBarrier<PIPE_V>();
    Add(idx, idx, gap, N_OFF);
    PipeBarrier<PIPE_ALL>();
    if constexpr (!Glm) {
        Add(idx, idx, pattern, 64, N_OFF / 64, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
    }
    auto offsets = idx.ReinterpretCast<uint32_t>();
    if (pad64 != 0) {
        Duplicate(u_zi32, static_cast<int32_t>(0), TH / 4);
        Duplicate(u_iwf, 0.0f, 64);
        Duplicate(u_sc16, static_cast<half>(0.0f), 64);
    }
    PipeBarrier<PIPE_ALL>();

    for (int32_t t = blk_idx; t < T; t += blk_dim) {
        DataCopy(u_iqbf, g_iq[int64_t(t) * TH], TH);
        DataCopy(u_cos, g_cos[t * TRIG], TRIG);
        DataCopy(u_sin, g_sin[t * TRIG], TRIG);
        DataCopy(u_iwbf, g_iw[t * H_IN], H_IN);
        PipeBarrier<PIPE_ALL>();

        // 1. Scale indexer weights -> F16 (with optional zero tail 32..64)
        Cast(u_iwf, u_iwbf, RoundMode::CAST_NONE, H_IN);
        PipeBarrier<PIPE_V>();
        Muls(u_iwf, u_iwf, iw_scale, H_IN);
        PipeBarrier<PIPE_V>();
        Cast(u_iw16, u_iwf, RoundMode::CAST_NONE, H_OUT);

        Cast(u_iqf, u_iqbf, RoundMode::CAST_NONE, TH);
        if constexpr (!Glm) {
            Mul(u_sin, u_sin, u_sign, 64, 1, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
        }
        PipeBarrier<PIPE_V>();

        if constexpr (Glm) {
            auto even = u_rswap, odd = u_rswap[HR / 2];
            glm_rotate(u_rx, u_iqf, u_cos, u_sin, offsets, even, odd, u_tmp4k, H_IN);
        } else {
            Mul(u_rx, u_iqf[64], u_cos, 64, H_IN, BinaryRepeatParams{1, 1, 1, 8, 16, 0});
            Gather(u_rswap, u_iqf, offsets, 0u, HR);
            PipeBarrier<PIPE_V>();
            Mul(u_rswap, u_rswap, u_sin, 64, H_IN, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
            PipeBarrier<PIPE_V>();
            Add(u_rx, u_rx, u_rswap, HR);
        }
        PipeBarrier<PIPE_V>();
        // The reference rotates in FP32, then rounds to BF16 before
        // finding the maximum and quantizing.
        Cast(u_iqbf, u_rx, RoundMode::CAST_RINT, HR);
        PipeBarrier<PIPE_V>();
        Cast(u_iqf[ROT_OFFSET], u_iqbf, RoundMode::CAST_NONE, 64, H_IN,
             UnaryRepeatParams{1, 1, 16, 4});
        PipeBarrier<PIPE_V>();

        Abs(u_tmp4k, u_iqf, TH);
        PipeBarrier<PIPE_V>();
        Max(u_rx, u_tmp4k, u_tmp4k[64], 64, H_IN, BinaryRepeatParams{1, 1, 1, 8, 16, 16});
        PipeBarrier<PIPE_V>();
        WholeReduceMax(u_amax, u_rx, 64, H_IN, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();

        // Scaling the operands for the FP32 split can overflow or
        // underflow at extreme BF16 exponents. Preserve the scalar sequence
        // for those rows and zero heads.
        WholeReduceMin<float>(u_rx, u_amax, H_IN, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMax<float>(u_rx[8], u_amax, H_IN, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_ALL>();
        if (u_rx.GetValue(0) < 1.0e-24f || u_rx.GetValue(8) > 1.0e24f) {
            // Keep the scalar division order. A one-ulp change to the
            // reciprocal can alter an INT8 tie.
            #pragma unroll 8
            for (int32_t h = 0; h < H_IN; ++h) {
                const float sc = u_amax.GetValue(h) / 127.0f;
                u_iwf.SetValue(h, sc);
                Muls(u_iqf[h * HD], u_iqf[h * HD], sc > 0.0f ? 1.0f / sc : 0.0f, HD);
            }
            PipeBarrier<PIPE_ALL>();
            Cast(u_sc16, u_iwf, RoundMode::CAST_NONE, H_IN);
        } else {
            // Correct the product estimate before inverting the FP32 scale.
            // Multiplication by the high and low parts of the estimate lets
            // the residual use exact products with 127.
            auto hi = u_rx, lo = u_rx[64];
            Muls(u_iwf, u_amax, 1.0f / 127.0f, H_IN);
            PipeBarrier<PIPE_V>();
            Muls(lo, u_iwf, 4096.0f, H_IN);
            PipeBarrier<PIPE_V>();
            Add(hi, lo, u_iwf, H_IN);
            PipeBarrier<PIPE_V>();
            Sub(hi, hi, lo, H_IN);
            PipeBarrier<PIPE_V>();
            Sub(lo, u_iwf, hi, H_IN);
            Muls(hi, hi, 127.0f, H_IN);
            PipeBarrier<PIPE_V>();
            Muls(lo, lo, 127.0f, H_IN);
            Sub(hi, u_amax, hi, H_IN);
            PipeBarrier<PIPE_V>();
            Sub(hi, hi, lo, H_IN);
            PipeBarrier<PIPE_V>();
            Muls(hi, hi, 1.0f / 127.0f, H_IN);
            PipeBarrier<PIPE_V>();
            Add(u_iwf, u_iwf, hi, H_IN);
            PipeBarrier<PIPE_V>();
            Cast(u_sc16, u_iwf, RoundMode::CAST_NONE, H_IN);

            // Split scale and reciprocal into two 12-bit parts each.
            auto den = u_iwf, inv = u_rx, shi = u_rswap, slo = u_rswap[64];
            auto ihi = u_rswap[128], ilo = u_rswap[192];
            auto err = u_rswap[256], part = u_rswap[320];
            Duplicate(inv, 1.0f, H_IN);
            PipeBarrier<PIPE_V>();
            Div(inv, inv, den, H_IN);
            Muls(slo, den, 8192.0f, H_IN);
            PipeBarrier<PIPE_V>();
            Muls(ilo, inv, 8192.0f, H_IN);
            Add(shi, slo, den, H_IN);
            PipeBarrier<PIPE_V>();
            Add(ihi, ilo, inv, H_IN);
            Sub(shi, shi, slo, H_IN);
            PipeBarrier<PIPE_V>();
            Sub(ihi, ihi, ilo, H_IN);
            Sub(slo, den, shi, H_IN);
            PipeBarrier<PIPE_V>();
            Sub(ilo, inv, ihi, H_IN);
            Mul(err, shi, ihi, H_IN);
            Mul(part, slo, ihi, H_IN);
            PipeBarrier<PIPE_V>();
            Adds(err, err, -1.0f, H_IN);
            Mul(shi, shi, ilo, H_IN);
            Mul(slo, slo, ilo, H_IN);
            PipeBarrier<PIPE_V>();
            Add(err, err, part, H_IN);
            PipeBarrier<PIPE_V>();
            Add(err, err, shi, H_IN);
            PipeBarrier<PIPE_V>();
            Add(err, err, slo, H_IN);
            PipeBarrier<PIPE_V>();
            Mul(err, err, inv, H_IN);
            PipeBarrier<PIPE_V>();
            Sub(inv, inv, err, H_IN);
            PipeBarrier<PIPE_V>();
            Brcb(u_rswap, inv, H_IN / 8, BrcbRepeatParams(1, 8));
            PipeBarrier<PIPE_V>();
            const BinaryRepeatParams by_head{1, 1, 0, 16, 16, 1};
            Mul(u_iqf, u_iqf, u_rswap, 64, H_IN, by_head);
            Mul(u_iqf[64], u_iqf[64], u_rswap, 64, H_IN, by_head);
            PipeBarrier<PIPE_V>();
        }
        Maxs(u_iqf, u_iqf, -127.0f, TH);
        PipeBarrier<PIPE_V>();
        Mins(u_iqf, u_iqf, 127.0f, TH);
        PipeBarrier<PIPE_V>();
        Cast(u_iqf, u_iqf, RoundMode::CAST_RINT, TH);
        PipeBarrier<PIPE_V>();
        Cast(u_f16, u_iqf, RoundMode::CAST_NONE, TH);
        PipeBarrier<PIPE_V>();
        Cast(u_i8, u_f16, RoundMode::CAST_RINT, TH);
        PipeBarrier<PIPE_ALL>();

        DataCopy(g_o_iq[int64_t(t) * H_OUT * HD], u_i8, TH);
        if (pad64 != 0) {
            DataCopy(g_o_iq[int64_t(t) * H_OUT * HD + TH], u_zi8, TH);
        }
        DataCopy(g_o_sc[t * H_OUT], u_sc16, H_OUT);
        DataCopy(g_o_iw[t * H_OUT], u_iw16, H_OUT);
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace ominix_qli
