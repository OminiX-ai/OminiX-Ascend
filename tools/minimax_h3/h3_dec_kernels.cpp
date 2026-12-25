// =============================================================================
// Custom Ascend C (dav-c220-vec) 48-Core Fused AIV Kernels for MiniMax-H3 Decoders:
//   D1: h3_dwd_rmsnorm_q8_f16       - [x += scale*delta] + RMSNorm(D=2048) + DynamicQuant INT8
//   D2: h3_dwd_qkv_rope_f16         - Unaffine QK-RMSNorm + 3D partial RoPE(48/64) on [T, HL, 3, 64]
//   D3: h3_dwd_window_gather_f16    - Gather Q/K/V into BNSD [nW, HL, 1280/1290, 64] for FIAv2
//   D4: h3_dwd_window_scatter_q8_f16- Scatter O_win + O_glob -> [N_pad, HL*64] + DynamicQuant INT8
//   D5: h3_dwd_scale_res_f16        - x += scale * delta (D=2048)
//   A1: h3_audio_snakebeta_f16      - Exact FP32 SnakeBeta: x + inv_beta * sin(alpha * x)^2 for BigVGAN!
// =============================================================================

#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// =============================================================================
// D1: h3_dwd_rmsnorm_q8_f16 (D = 2048)
//   flags: bit0 = do_scale_res, bit1 = emit_f16, bit2 = emit_i8
// =============================================================================
extern "C" __global__ __aicore__ void h3_dwd_rmsnorm_q8_f16(
    GM_ADDR x_f16,        // [T, D] F16 (updated in-place if do_scale_res)
    GM_ADDR delta_f16,    // [T, D] F16 (optional)
    GM_ADDR scale_f16,    // [D] F16 (optional)
    GM_ADDR norm_w_f32,   // [D] F32
    GM_ADDR out_f16,      // [T, D] F16 (optional)
    GM_ADDR out_i8,       // [T, D] INT8 (optional)
    GM_ADDR out_sc_f32,   // [T] F32 (8-aligned padded)
    int64_t T64,
    int64_t D64,
    uint64_t eps_bits,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 4096 || (D & 31) != 0) return;

    union { uint32_t u; float f; } ec;
    ec.u = static_cast<uint32_t>(eps_bits);
    const float eps = ec.f;
    const float inv_d = 1.0f / static_cast<float>(D);

    const bool do_res   = (flags & 1LL) != 0;
    const bool emit_f16 = (flags & 2LL) != 0;
    const bool emit_i8  = (flags & 4LL) != 0;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());
    const int32_t chunk = ((T + bnum - 1) / bnum + 7) & ~7;
    const int32_t t0 = bid * chunk;
    if (t0 >= T) return;
    int32_t t1 = t0 + chunk;
    if (t1 > T) t1 = T;
    const int32_t my_n = t1 - t0;

    constexpr int32_t SC_BLK = 64;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_h16, b_d16, b_xf, b_df, b_scv, b_nw, b_t0, b_i8, b_work, b_sc, b_scbuf;
    pipe.InitBuffer(b_h16,   D * sizeof(half));
    pipe.InitBuffer(b_d16,   D * sizeof(half));
    pipe.InitBuffer(b_xf,    D * sizeof(float));
    pipe.InitBuffer(b_df,    D * sizeof(float));
    pipe.InitBuffer(b_scv,   D * sizeof(float));
    pipe.InitBuffer(b_nw,    D * sizeof(float));
    pipe.InitBuffer(b_t0,    D * sizeof(float));
    pipe.InitBuffer(b_i8,    D * sizeof(int8_t));
    pipe.InitBuffer(b_work,  2048);
    pipe.InitBuffer(b_sc,    64);
    pipe.InitBuffer(b_scbuf, SC_BLK * sizeof(float));

    LocalTensor<half>   u_h16   = b_h16.Get<half>(), u_d16 = b_d16.Get<half>();
    LocalTensor<float>  u_xf    = b_xf.Get<float>(), u_df  = b_df.Get<float>();
    LocalTensor<float>  u_scv   = b_scv.Get<float>(), u_nw = b_nw.Get<float>(), u_t0 = b_t0.Get<float>();
    LocalTensor<int8_t> u_i8    = b_i8.Get<int8_t>();
    LocalTensor<float>  u_work  = b_work.Get<float>(), u_sc = b_sc.Get<float>(), u_scbuf = b_scbuf.Get<float>();

    GlobalTensor<half>   g_x, g_d, g_s, g_of16;
    GlobalTensor<float>  g_nw, g_osc;
    GlobalTensor<int8_t> g_oi8;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), static_cast<int64_t>(T) * D);
    g_nw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(norm_w_f32), D);
    if (do_res) {
        g_d.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(delta_f16), static_cast<int64_t>(T) * D);
        g_s.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(scale_f16), D);
    }
    if (emit_f16) g_of16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_f16), static_cast<int64_t>(T) * D);
    if (emit_i8) {
        g_oi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_i8), static_cast<int64_t>(T) * D);
        g_osc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_sc_f32), ((T + 7) & ~7) + SC_BLK);
    }

    DataCopy(u_nw, g_nw, D);
    if (do_res) {
        DataCopy(u_d16, g_s, D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_scv, u_d16, RoundMode::CAST_NONE, D);
    }
    PipeBarrier<PIPE_ALL>();

    int32_t sc_cnt = 0, sc_base = t0;
    for (int32_t i = 0; i < my_n; ++i) {
        const int64_t row_off = static_cast<int64_t>(t0 + i) * D;
        DataCopy(u_h16, g_x[row_off], D);
        if (do_res) DataCopy(u_d16, g_d[row_off], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_h16, RoundMode::CAST_NONE, D);
        if (do_res) {
            Cast(u_df, u_d16, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Mul(u_df, u_df, u_scv, D);
            PipeBarrier<PIPE_V>();
            Add(u_xf, u_xf, u_df, D);
            PipeBarrier<PIPE_V>();
            Cast(u_h16, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_x[row_off], u_h16, D);
            PipeBarrier<PIPE_ALL>();
            Cast(u_xf, u_h16, RoundMode::CAST_NONE, D);
        }
        PipeBarrier<PIPE_V>();
        Mul(u_t0, u_xf, u_xf, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_t0, u_work, D);
        PipeBarrier<PIPE_ALL>();
        u_sc.SetValue(0, u_sc.GetValue(0) * inv_d + eps);
        PipeBarrier<PIPE_ALL>();
        Rsqrt(u_sc, u_sc, 8);
        PipeBarrier<PIPE_ALL>();
        Muls(u_xf, u_xf, u_sc.GetValue(0), D);
        PipeBarrier<PIPE_V>();
        Mul(u_xf, u_xf, u_nw, D);
        PipeBarrier<PIPE_V>();
        if (emit_f16) {
            Cast(u_h16, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_of16[row_off], u_h16, D);
            PipeBarrier<PIPE_ALL>();
        }
        if (emit_i8) {
            Abs(u_t0, u_xf, D);
            PipeBarrier<PIPE_V>();
            ReduceMax(u_sc, u_t0, u_work, D, false);
            PipeBarrier<PIPE_ALL>();
            float sc = u_sc.GetValue(0) / 127.0f;
            if (sc < 1.0e-8f) sc = 1.0e-8f;
            Muls(u_xf, u_xf, 1.0f / sc, D);
            PipeBarrier<PIPE_V>();
            Mins(u_xf, u_xf, 127.0f, D);
            Maxs(u_xf, u_xf, -127.0f, D);
            PipeBarrier<PIPE_V>();
            Cast(u_h16, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_V>();
            Cast(u_i8, u_h16, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_oi8[row_off], u_i8, D);
            PipeBarrier<PIPE_ALL>();
            u_scbuf.SetValue(sc_cnt++, sc);
            if (sc_cnt == SC_BLK) {
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_osc[sc_base], u_scbuf, SC_BLK);
                PipeBarrier<PIPE_ALL>();
                sc_base += SC_BLK;
                sc_cnt = 0;
            }
        }
    }
    if (emit_i8 && sc_cnt > 0) {
        const int32_t aligned = (sc_cnt + 7) & ~7;
        for (int32_t k = sc_cnt; k < aligned; ++k) u_scbuf.SetValue(k, 1.0e-8f);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_osc[sc_base], u_scbuf, aligned);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// D2: h3_dwd_qkv_rope_f16 (HL heads, HD=64, ROT=48 on rows 0..N-1, ROT=0 on global rows)
//   Input:  qkv_f16 [T_tot, HL * 3 * 64] F16 (interleaved [h, 3, 64])
//           cos_f32, sin_f32 [N, 48] F32 (split-half: [0..23] == [24..47])
//   Output: q_out, k_out, v_out each [T_tot, HL, 64] F16
// =============================================================================
extern "C" __global__ __aicore__ void h3_dwd_qkv_rope_f16(
    GM_ADDR qkv_f16,
    GM_ADDR cos_f32,
    GM_ADDR sin_f32,
    GM_ADDR q_out_f16,
    GM_ADDR k_out_f16,
    GM_ADDR v_out_f16,
    int64_t T_tot64,
    int64_t N_tok64,
    int64_t HL64,
    uint64_t eps_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T_tot = static_cast<int32_t>(T_tot64);
    const int32_t N_tok = static_cast<int32_t>(N_tok64);
    const int32_t HL    = static_cast<int32_t>(HL64);
    constexpr int32_t HD = 64, ROT = 48, HROT = 24;
    if (T_tot <= 0 || HL <= 0 || HL > 32) return;

    union { uint32_t u; float f; } ec;
    ec.u = static_cast<uint32_t>(eps_bits);
    const float eps = ec.f;
    const float inv_hd = 1.0f / 64.0f;
    const int32_t qkv_w = HL * 3 * HD;
    const int32_t out_w = HL * HD;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_in, b_qo, b_ko, b_vo, b_qf, b_kf, b_sw, b_t0, b_t1, b_cos, b_sin, b_idx, b_rsq, b_work;
    pipe.InitBuffer(b_in,  qkv_w * sizeof(half));
    pipe.InitBuffer(b_qo,  out_w * sizeof(half));
    pipe.InitBuffer(b_ko,  out_w * sizeof(half));
    pipe.InitBuffer(b_vo,  out_w * sizeof(half));
    pipe.InitBuffer(b_qf,  HD * sizeof(float));
    pipe.InitBuffer(b_kf,  HD * sizeof(float));
    pipe.InitBuffer(b_sw,  HD * sizeof(float));
    pipe.InitBuffer(b_t0,  HD * sizeof(float));
    pipe.InitBuffer(b_t1,  HD * sizeof(float));
    pipe.InitBuffer(b_cos, HD * sizeof(float));
    pipe.InitBuffer(b_sin, HD * sizeof(float));
    pipe.InitBuffer(b_idx, HD * sizeof(uint32_t));
    pipe.InitBuffer(b_rsq, 64);
    pipe.InitBuffer(b_work, 512);

    LocalTensor<half>     u_in  = b_in.Get<half>();
    LocalTensor<half>     u_qo  = b_qo.Get<half>(), u_ko = b_ko.Get<half>(), u_vo = b_vo.Get<half>();
    LocalTensor<float>    u_qf  = b_qf.Get<float>(), u_kf = b_kf.Get<float>();
    LocalTensor<float>    u_sw  = b_sw.Get<float>(), u_t0 = b_t0.Get<float>(), u_t1 = b_t1.Get<float>();
    LocalTensor<float>    u_cos = b_cos.Get<float>(), u_sin = b_sin.Get<float>();
    LocalTensor<uint32_t> u_idx = b_idx.Get<uint32_t>();
    LocalTensor<float>    u_rsq = b_rsq.Get<float>(), u_work = b_work.Get<float>();

    for (int32_t d = 0; d < HD; ++d) {
        uint32_t src = static_cast<uint32_t>(d);
        if (d < HROT) src = static_cast<uint32_t>(d + HROT);
        else if (d < ROT) src = static_cast<uint32_t>(d - HROT);
        u_idx.SetValue(d, src * 4U);
    }

    GlobalTensor<half>  g_in, g_qo, g_ko, g_vo;
    GlobalTensor<float> g_cos, g_sin;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qkv_f16), static_cast<int64_t>(T_tot) * qkv_w);
    g_qo.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_out_f16), static_cast<int64_t>(T_tot) * out_w);
    g_ko.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_out_f16), static_cast<int64_t>(T_tot) * out_w);
    g_vo.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_out_f16), static_cast<int64_t>(T_tot) * out_w);
    g_cos.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_f32), static_cast<int64_t>(N_tok) * ROT);
    g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin_f32), static_cast<int64_t>(N_tok) * ROT);

    for (int32_t t = bid; t < T_tot; t += bnum) {
        DataCopy(u_in, g_in[static_cast<int64_t>(t) * qkv_w], qkv_w);
        const bool do_rope = (t < N_tok);
        if (do_rope) {
            DataCopy(u_cos, g_cos[static_cast<int64_t>(t) * ROT], ROT);
            DataCopy(u_sin, g_sin[static_cast<int64_t>(t) * ROT], ROT);
        }
        PipeBarrier<PIPE_ALL>();
        if (do_rope) {
            Muls(u_sin, u_sin, -1.0f, HROT);
            PipeBarrier<PIPE_ALL>();
            for (int32_t d = ROT; d < HD; ++d) {
                u_cos.SetValue(d, 1.0f);
                u_sin.SetValue(d, 0.0f);
            }
            PipeBarrier<PIPE_ALL>();
        }

        for (int32_t h = 0; h < HL; ++h) {
            const int32_t hb = h * 3 * HD;
            // V passthrough
            DataCopy(u_vo[h * HD], u_in[hb + 2 * HD], HD);
            // Q norm + rope
            Cast(u_qf, u_in[hb], RoundMode::CAST_NONE, HD);
            Cast(u_kf, u_in[hb + HD], RoundMode::CAST_NONE, HD);
            PipeBarrier<PIPE_V>();

            Mul(u_t0, u_qf, u_qf, HD);
            Mul(u_t1, u_kf, u_kf, HD);
            PipeBarrier<PIPE_V>();
            ReduceSum(u_rsq, u_t0, u_work, HD);
            PipeBarrier<PIPE_ALL>();
            float q_s2 = u_rsq.GetValue(0);
            ReduceSum(u_rsq, u_t1, u_work, HD);
            PipeBarrier<PIPE_ALL>();
            float k_s2 = u_rsq.GetValue(0);
            u_rsq.SetValue(0, q_s2 * inv_hd + eps);
            u_rsq.SetValue(1, k_s2 * inv_hd + eps);
            PipeBarrier<PIPE_ALL>();
            Rsqrt(u_rsq, u_rsq, 8);
            PipeBarrier<PIPE_ALL>();
            Muls(u_qf, u_qf, u_rsq.GetValue(0), HD);
            Muls(u_kf, u_kf, u_rsq.GetValue(1), HD);
            PipeBarrier<PIPE_V>();

            if (do_rope) {
                Gather(u_sw, u_qf, u_idx, 0U, HD);
                PipeBarrier<PIPE_V>();
                Mul(u_t0, u_qf, u_cos, HD);
                Mul(u_t1, u_sw, u_sin, HD);
                PipeBarrier<PIPE_V>();
                Add(u_qf, u_t0, u_t1, HD);

                Gather(u_sw, u_kf, u_idx, 0U, HD);
                PipeBarrier<PIPE_V>();
                Mul(u_t0, u_kf, u_cos, HD);
                Mul(u_t1, u_sw, u_sin, HD);
                PipeBarrier<PIPE_V>();
                Add(u_kf, u_t0, u_t1, HD);
                PipeBarrier<PIPE_V>();
            }
            Cast(u_qo[h * HD], u_qf, RoundMode::CAST_RINT, HD);
            Cast(u_ko[h * HD], u_kf, RoundMode::CAST_RINT, HD);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_qo[static_cast<int64_t>(t) * out_w], u_qo, out_w);
        DataCopy(g_ko[static_cast<int64_t>(t) * out_w], u_ko, out_w);
        DataCopy(g_vo[static_cast<int64_t>(t) * out_w], u_vo, out_w);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// D3: h3_dwd_window_gather_f16
//   Gathers Q/K/V [T_tot, HL, 64] using row index table rows_i32 [n_win, seq_len]
//   into BNSD [n_win, HL, seq_len, 64] FP16!
// =============================================================================
extern "C" __global__ __aicore__ void h3_dwd_window_gather_f16(
    GM_ADDR src_nhd_f16,    // [T_tot, HL, 64]
    GM_ADDR rows_i32,       // [n_win, seq_len]
    GM_ADDR dst_bnsd_f16,   // [n_win, HL, seq_len, 64]
    int64_t T_tot64,
    int64_t n_win64,
    int64_t seq_len64,
    int64_t HL64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T_tot   = static_cast<int32_t>(T_tot64);
    const int32_t n_win   = static_cast<int32_t>(n_win64);
    const int32_t seq_len = static_cast<int32_t>(seq_len64);
    const int32_t HL      = static_cast<int32_t>(HL64);
    constexpr int32_t HD  = 64;
    const int32_t row_w   = HL * HD;
    if (n_win <= 0 || seq_len <= 0 || HL <= 0) return;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_row;
    pipe.InitBuffer(b_row, row_w * sizeof(half));
    LocalTensor<half> u_row = b_row.Get<half>();

    GlobalTensor<half> g_src, g_dst;
    g_src.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(src_nhd_f16), static_cast<int64_t>(T_tot) * row_w);
    g_dst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dst_bnsd_f16), static_cast<int64_t>(n_win) * HL * seq_len * HD);
    const __gm__ int32_t *idx_p = reinterpret_cast<const __gm__ int32_t *>(rows_i32);

    for (int32_t w = bid; w < n_win; w += bnum) {
        const int64_t w_idx_base = static_cast<int64_t>(w) * seq_len;
        const int64_t w_dst_base = static_cast<int64_t>(w) * HL * seq_len * HD;
        for (int32_t s = 0; s < seq_len; ++s) {
            const int32_t r = idx_p[w_idx_base + s];
            DataCopy(u_row, g_src[static_cast<int64_t>(r) * row_w], row_w);
            PipeBarrier<PIPE_ALL>();
            for (int32_t h = 0; h < HL; ++h) {
                DataCopy(g_dst[w_dst_base + (static_cast<int64_t>(h) * seq_len + s) * HD], u_row[h * HD], HD);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// D4: h3_dwd_window_scatter_q8_f16
//   Scatters O_win [n_win, HL, w_len, 64] (via w_out_rows [N]) + O_glob [nb, HL, 5, 64]
//   into row-quantized out_i8 [N_pad, HL*64] + out_sc_f32 [N_pad] (and/or out_f16)!
// =============================================================================
extern "C" __global__ __aicore__ void h3_dwd_window_scatter_q8_f16(
    GM_ADDR o_win_bnsd,     // [n_win, HL, w_len, 64]
    GM_ADDR o_glob_bnsd,    // [nb, HL, 5, 64]
    GM_ADDR w_out_rows_i32, // [N] (flat index win * w_len + local_pos)
    GM_ADDR out_f16,
    GM_ADDR out_i8,
    GM_ADDR out_sc_f32,
    int64_t N64,
    int64_t N_glob64,
    int64_t N_pad64,
    int64_t w_len64,
    int64_t HL64,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t N      = static_cast<int32_t>(N64);
    const int32_t N_glob = static_cast<int32_t>(N_glob64);
    const int32_t N_pad  = static_cast<int32_t>(N_pad64);
    const int32_t w_len  = static_cast<int32_t>(w_len64);
    const int32_t HL     = static_cast<int32_t>(HL64);
    constexpr int32_t HD = 64, GS = 5;
    const int32_t D      = HL * HD; // 4*64 = 256 (or 32*64 = 2048)
    const int32_t N_tot  = N + N_glob;
    if (N_pad <= 0 || D <= 0 || D > 2048) return;

    const bool emit_i8  = (flags & 1LL) != 0;
    const bool emit_f16 = (flags & 2LL) != 0;
    const int32_t bid   = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum  = static_cast<int32_t>(GetBlockNum());
    const int32_t chunk = ((N_pad + bnum - 1) / bnum + 7) & ~7;
    const int32_t t0    = bid * chunk;
    if (t0 >= N_pad) return;
    int32_t t1 = t0 + chunk;
    if (t1 > N_pad) t1 = N_pad;
    const int32_t my_n = t1 - t0;

    constexpr int32_t SC_BLK = 64;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_h16, b_xf, b_abs, b_i8, b_work, b_sc, b_scbuf;
    pipe.InitBuffer(b_h16,   D * sizeof(half));
    pipe.InitBuffer(b_xf,    D * sizeof(float));
    pipe.InitBuffer(b_abs,   D * sizeof(float));
    pipe.InitBuffer(b_i8,    D * sizeof(int8_t));
    pipe.InitBuffer(b_work,  1024);
    pipe.InitBuffer(b_sc,    64);
    pipe.InitBuffer(b_scbuf, SC_BLK * sizeof(float));

    LocalTensor<half>   u_h16   = b_h16.Get<half>();
    LocalTensor<float>  u_xf    = b_xf.Get<float>(), u_abs = b_abs.Get<float>();
    LocalTensor<int8_t> u_i8    = b_i8.Get<int8_t>();
    LocalTensor<float>  u_work  = b_work.Get<float>(), u_sc = b_sc.Get<float>(), u_scbuf = b_scbuf.Get<float>();

    GlobalTensor<half>   g_ow, g_og, g_of16;
    GlobalTensor<int8_t> g_oi8;
    GlobalTensor<float>  g_osc;
    g_ow.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o_win_bnsd), 1LL << 32);
    g_og.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o_glob_bnsd), static_cast<int64_t>(N_glob + 1) * D);
    if (emit_f16) g_of16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_f16), static_cast<int64_t>(N_pad) * D);
    if (emit_i8) {
        g_oi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_i8), static_cast<int64_t>(N_pad) * D);
        g_osc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_sc_f32), ((N_pad + 7) & ~7) + SC_BLK);
    }
    const __gm__ int32_t *out_p = reinterpret_cast<const __gm__ int32_t *>(w_out_rows_i32);

    int32_t sc_cnt = 0, sc_base = t0;
    for (int32_t i = 0; i < my_n; ++i) {
        const int32_t r = t0 + i;
        if (r < N) {
            const int32_t flat = out_p[r];
            const int32_t win  = flat / w_len;
            const int32_t pos  = flat - win * w_len;
            const int64_t wb   = static_cast<int64_t>(win) * HL * w_len * HD;
            for (int32_t h = 0; h < HL; ++h) {
                DataCopy(u_h16[h * HD], g_ow[wb + (static_cast<int64_t>(h) * w_len + pos) * HD], HD);
            }
        } else if (r < N_tot) {
            const int32_t gr  = r - N;
            const int32_t b   = gr / GS;
            const int32_t gi  = gr - b * GS;
            const int64_t gb  = static_cast<int64_t>(b) * HL * GS * HD;
            for (int32_t h = 0; h < HL; ++h) {
                DataCopy(u_h16[h * HD], g_og[gb + (static_cast<int64_t>(h) * GS + gi) * HD], HD);
            }
        } else {
            Duplicate(u_h16, static_cast<half>(0.0f), D);
        }
        PipeBarrier<PIPE_ALL>();

        if (emit_f16) {
            DataCopy(g_of16[static_cast<int64_t>(r) * D], u_h16, D);
            PipeBarrier<PIPE_ALL>();
        }
        if (emit_i8) {
            Cast(u_xf, u_h16, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Abs(u_abs, u_xf, D);
            PipeBarrier<PIPE_V>();
            ReduceMax(u_sc, u_abs, u_work, D, false);
            PipeBarrier<PIPE_ALL>();
            float sc = u_sc.GetValue(0) / 127.0f;
            if (sc < 1.0e-8f) sc = 1.0e-8f;
            Muls(u_xf, u_xf, 1.0f / sc, D);
            PipeBarrier<PIPE_V>();
            Mins(u_xf, u_xf, 127.0f, D);
            Maxs(u_xf, u_xf, -127.0f, D);
            PipeBarrier<PIPE_V>();
            Cast(u_h16, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_V>();
            Cast(u_i8, u_h16, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_oi8[static_cast<int64_t>(r) * D], u_i8, D);
            PipeBarrier<PIPE_ALL>();
            u_scbuf.SetValue(sc_cnt++, sc);
            if (sc_cnt == SC_BLK) {
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_osc[sc_base], u_scbuf, SC_BLK);
                PipeBarrier<PIPE_ALL>();
                sc_base += SC_BLK;
                sc_cnt = 0;
            }
        }
    }
    if (emit_i8 && sc_cnt > 0) {
        const int32_t aligned = (sc_cnt + 7) & ~7;
        for (int32_t k = sc_cnt; k < aligned; ++k) u_scbuf.SetValue(k, 1.0e-8f);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_osc[sc_base], u_scbuf, aligned);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// D5: h3_dwd_scale_res_f16: x += scale * delta (D = 2048)
// =============================================================================
extern "C" __global__ __aicore__ void h3_dwd_scale_res_f16(
    GM_ADDR x_f16,
    GM_ADDR delta_f16,
    GM_ADDR scale_f16,
    int64_t T64,
    int64_t D64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 4096 || (D & 15) != 0) return;

    const int32_t bid = static_cast<int32_t>(GetBlockIdx()), bnum = static_cast<int32_t>(GetBlockNum());
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x, b_d, b_s, b_xf, b_df, b_sf;
    pipe.InitBuffer(b_x,  D * sizeof(half));
    pipe.InitBuffer(b_d,  D * sizeof(half));
    pipe.InitBuffer(b_s,  D * sizeof(half));
    pipe.InitBuffer(b_xf, D * sizeof(float));
    pipe.InitBuffer(b_df, D * sizeof(float));
    pipe.InitBuffer(b_sf, D * sizeof(float));
    LocalTensor<half>  u_x = b_x.Get<half>(), u_d = b_d.Get<half>(), u_s = b_s.Get<half>();
    LocalTensor<float> u_xf = b_xf.Get<float>(), u_df = b_df.Get<float>(), u_sf = b_sf.Get<float>();

    GlobalTensor<half> g_x, g_d, g_s;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), static_cast<int64_t>(T) * D);
    g_d.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(delta_f16), static_cast<int64_t>(T) * D);
    g_s.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(scale_f16), D);

    DataCopy(u_s, g_s, D);
    PipeBarrier<PIPE_ALL>();
    Cast(u_sf, u_s, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();

    for (int32_t t = bid; t < T; t += bnum) {
        const int64_t off = static_cast<int64_t>(t) * D;
        DataCopy(u_x, g_x[off], D);
        DataCopy(u_d, g_d[off], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_x, RoundMode::CAST_NONE, D);
        Cast(u_df, u_d, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Mul(u_df, u_df, u_sf, D);
        PipeBarrier<PIPE_V>();
        Add(u_xf, u_xf, u_df, D);
        PipeBarrier<PIPE_V>();
        Cast(u_x, u_xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_x[off], u_x, D);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// A1: h3_audio_snakebeta_f16 (BigVGAN 32 kHz Stereo Decoder Activation!)
//   Input:  x_f16 [B, C, L] F16 (NCL layout matching aclnnConvolution!)
//           alpha_f32 [C], inv_beta_f32 [C] (pre-exp'd)
//   Output: y_f16 [B, C, L] F16 = x + inv_beta * sin(alpha * x)^2 (FP32 exact!)
// =============================================================================
extern "C" __global__ __aicore__ void h3_audio_snakebeta_f16(
    GM_ADDR x_f16,
    GM_ADDR alpha_f32,
    GM_ADDR inv_beta_f32,
    GM_ADDR y_f16,
    int64_t B64,
    int64_t C64,
    int64_t L64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t B = static_cast<int32_t>(B64);
    const int32_t C = static_cast<int32_t>(C64);
    const int32_t L = static_cast<int32_t>(L64);
    const int32_t total_bc = B * C;
    if (total_bc <= 0 || L <= 0) return;

    constexpr int32_t TILE = 2048;
    const int32_t bid = static_cast<int32_t>(GetBlockIdx()), bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x16, b_xf, b_ax, b_sn, b_al, b_ib;
    pipe.InitBuffer(b_x16, TILE * sizeof(half));
    pipe.InitBuffer(b_xf,  TILE * sizeof(float));
    pipe.InitBuffer(b_ax,  TILE * sizeof(float));
    pipe.InitBuffer(b_sn,  TILE * sizeof(float));
    pipe.InitBuffer(b_al,  ((C + 7) & ~7) * sizeof(float));
    pipe.InitBuffer(b_ib,  ((C + 7) & ~7) * sizeof(float));
    LocalTensor<half>  u_x16 = b_x16.Get<half>();
    LocalTensor<float> u_xf  = b_xf.Get<float>(), u_ax = b_ax.Get<float>(), u_sn = b_sn.Get<float>();
    LocalTensor<float> u_al  = b_al.Get<float>(), u_ib = b_ib.Get<float>();

    GlobalTensor<half>  g_x, g_y;
    GlobalTensor<float> g_al, g_ib;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), static_cast<int64_t>(total_bc) * L);
    g_y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_f16), static_cast<int64_t>(total_bc) * L);
    g_al.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alpha_f32), (C + 7) & ~7);
    g_ib.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inv_beta_f32), (C + 7) & ~7);

    DataCopy(u_al, g_al, (C + 7) & ~7);
    DataCopy(u_ib, g_ib, (C + 7) & ~7);
    PipeBarrier<PIPE_ALL>();

    for (int32_t bc = bid; bc < total_bc; bc += bnum) {
        const int32_t c = bc % C;
        const float al = u_al.GetValue(c);
        const float ib = u_ib.GetValue(c);
        const int64_t base = static_cast<int64_t>(bc) * L;
        for (int32_t off = 0; off < L; off += TILE) {
            const int32_t n = (off + TILE <= L) ? TILE : (L - off);
            const int32_t n_al = (n + 15) & ~15;
            DataCopy(u_x16, g_x[base + off], n_al);
            PipeBarrier<PIPE_ALL>();
            Cast(u_xf, u_x16, RoundMode::CAST_NONE, n_al);
            PipeBarrier<PIPE_V>();
            Muls(u_ax, u_xf, al, n_al);
            PipeBarrier<PIPE_V>();
            Sin(u_sn, u_ax, n_al);
            PipeBarrier<PIPE_V>();
            Mul(u_sn, u_sn, u_sn, n_al);
            PipeBarrier<PIPE_V>();
            Muls(u_sn, u_sn, ib, n_al);
            PipeBarrier<PIPE_V>();
            Add(u_xf, u_xf, u_sn, n_al);
            PipeBarrier<PIPE_V>();
            Cast(u_x16, u_xf, RoundMode::CAST_RINT, n_al);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_y[base + off], u_x16, n_al);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// A2: h3_audio_edge_pad_f16 (Edge padding along L for Kaiser-sinc BigVGAN!)
//   Input:  x [B*C, L_in] F16 -> Output: y [B*C, pad_l + L_in + pad_r] F16
// =============================================================================
extern "C" __global__ __aicore__ void h3_audio_edge_pad_f16(
    GM_ADDR x_f16,
    GM_ADDR y_f16,
    int64_t BC64,
    int64_t L_in64,
    int64_t pad_l64,
    int64_t pad_r64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t BC    = static_cast<int32_t>(BC64);
    const int32_t L_in  = static_cast<int32_t>(L_in64);
    const int32_t pad_l = static_cast<int32_t>(pad_l64);
    const int32_t pad_r = static_cast<int32_t>(pad_r64);
    const int32_t L_out = L_in + pad_l + pad_r;
    if (BC <= 0 || L_in <= 0) return;

    const int32_t bid = static_cast<int32_t>(GetBlockIdx()), bnum = static_cast<int32_t>(GetBlockNum());
    const __gm__ half *gx = reinterpret_cast<const __gm__ half *>(x_f16);
    __gm__ half       *gy = reinterpret_cast<__gm__ half *>(y_f16);

    for (int32_t bc = bid; bc < BC; bc += bnum) {
        const __gm__ half *sx = gx + static_cast<int64_t>(bc) * L_in;
        __gm__ half       *dy = gy + static_cast<int64_t>(bc) * L_out;
        const half v_first = sx[0];
        const half v_last  = sx[L_in - 1];
        for (int32_t i = 0; i < pad_l; ++i) dy[i] = v_first;
        for (int32_t i = 0; i < L_in; ++i) dy[pad_l + i] = sx[i];
        for (int32_t i = 0; i < pad_r; ++i) dy[pad_l + L_in + i] = v_last;
    }
}

// =============================================================================
// A3: h3_audio_act1d_f16 (FUSED 5-Op BigVGAN Activation1d in 1 UB Pass!)
//   Exact: EdgePad(5,5) -> ConvT1d-Up2x(uf*2, k=12) -> Slice(15,15)
//        -> SnakeBeta FP32 -> EdgePad(5,6) -> Conv1d-Down2x(df, k=12)!
//   100% bit-exact at both edges, ZERO 2x DRAM intermediate, 48-core parallel!
// =============================================================================
extern "C" __global__ __aicore__ void h3_audio_act1d_f16(
    GM_ADDR x_f16,         // [B, C, L] F16
    GM_ADDR alpha_f32,     // [C] F32 (pre-exp'd)
    GM_ADDR inv_beta_f32,  // [C] F32 (1 / (exp(beta) + 1e-9))
    GM_ADDR uf_f32,        // [12] F32 (pre-multiplied by 2.0f!)
    GM_ADDR df_f32,        // [12] F32
    GM_ADDR y_f16,         // [B, C, L] F16
    int64_t B64,
    int64_t C64,
    int64_t L64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t B = static_cast<int32_t>(B64);
    const int32_t C = static_cast<int32_t>(C64);
    const int32_t L = static_cast<int32_t>(L64);
    const int32_t BC = B * C;
    if (BC <= 0 || L <= 0) return;

    constexpr int32_t TILE = 512;
    constexpr int32_t M_CAP = 528; // >= TILE + 7, multiple of 16
    constexpr int32_t X_CAP = 576; // >= TILE + 12 + 32 (for arbitrary GM alignment), multiple of 16
    const int32_t n_tiles = (L + TILE - 1) / TILE;
    const int32_t total_jobs = BC * n_tiles;

    const int32_t bid = static_cast<int32_t>(GetBlockIdx()), bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x16, b_xp, b_ue, b_uo, b_tmp, b_sn, b_out, b_y16, b_idx0, b_idx, b_al, b_ib, b_uf, b_df;
    pipe.InitBuffer(b_x16,  X_CAP * sizeof(half));
    pipe.InitBuffer(b_xp,   X_CAP * sizeof(float));
    pipe.InitBuffer(b_ue,   M_CAP * sizeof(float));
    pipe.InitBuffer(b_uo,   M_CAP * sizeof(float));
    pipe.InitBuffer(b_tmp,  X_CAP * sizeof(float));
    pipe.InitBuffer(b_sn,   M_CAP * sizeof(float));
    pipe.InitBuffer(b_out,  TILE  * sizeof(float));
    pipe.InitBuffer(b_y16,  TILE  * sizeof(half));
    pipe.InitBuffer(b_idx0, M_CAP * sizeof(int32_t));
    pipe.InitBuffer(b_idx,  M_CAP * sizeof(uint32_t));
    pipe.InitBuffer(b_al,   ((C + 7) & ~7) * sizeof(float));
    pipe.InitBuffer(b_ib,   ((C + 7) & ~7) * sizeof(float));
    pipe.InitBuffer(b_uf,   16 * sizeof(float));
    pipe.InitBuffer(b_df,   16 * sizeof(float));

    LocalTensor<half>     u_x16  = b_x16.Get<half>(), u_y16 = b_y16.Get<half>();
    LocalTensor<float>    u_xp   = b_xp.Get<float>(), u_ue  = b_ue.Get<float>(), u_uo = b_uo.Get<float>();
    LocalTensor<float>    u_tmp  = b_tmp.Get<float>(), u_sn = b_sn.Get<float>(), u_out = b_out.Get<float>();
    LocalTensor<int32_t>  u_idx0 = b_idx0.Get<int32_t>();
    LocalTensor<int32_t>  u_idx_i = b_idx.Get<int32_t>();
    LocalTensor<uint32_t> u_idx  = b_idx.Get<uint32_t>();
    LocalTensor<float>    u_al   = b_al.Get<float>(), u_ib  = b_ib.Get<float>();
    LocalTensor<float>    u_uf   = b_uf.Get<float>(), u_df  = b_df.Get<float>();

    for (int32_t i = 0; i < M_CAP; ++i) u_idx0.SetValue(i, i * 4);

    GlobalTensor<half>  g_x, g_y;
    GlobalTensor<float> g_al, g_ib, g_uf, g_df;
    const int64_t tot_el = static_cast<int64_t>(BC) * L;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), tot_el + 32);
    g_y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_f16), tot_el + 32);
    g_al.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alpha_f32), (C + 7) & ~7);
    g_ib.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inv_beta_f32), (C + 7) & ~7);
    g_uf.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uf_f32), 16);
    g_df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(df_f32), 16);

    DataCopy(u_al, g_al, (C + 7) & ~7);
    DataCopy(u_ib, g_ib, (C + 7) & ~7);
    DataCopy(u_uf, g_uf, 16);
    DataCopy(u_df, g_df, 16);
    PipeBarrier<PIPE_ALL>();

    float uf[12], df[12];
    for (int32_t k = 0; k < 12; ++k) { uf[k] = u_uf.GetValue(k); df[k] = u_df.GetValue(k); }

    const __gm__ half *gx_raw = reinterpret_cast<const __gm__ half *>(x_f16);
    __gm__ half       *gy_raw = reinterpret_cast<__gm__ half *>(y_f16);

    for (int32_t job = bid; job < total_jobs; job += bnum) {
        const int32_t bc = job / n_tiles;
        const int32_t ti = job - bc * n_tiles;
        const int32_t c  = bc % C;
        const float al   = u_al.GetValue(c);
        const float ib   = u_ib.GetValue(c);
        const int32_t n0 = ti * TILE;
        const int32_t nr = (n0 + TILE <= L) ? TILE : (L - n0);
        const int32_t M  = nr + 6; // m = n0 - 3 + i for i in 0..M-1
        const int32_t M_al = (M + 15) & ~15;
        const int32_t X_len = nr + 12; // x_idx = n0 - 6 + j for j in 0..X_len-1
        const int64_t ch_base = static_cast<int64_t>(bc) * L;

        // 1. Load x[n0 - 6 .. n0 + nr + 5] with exact edge clamping & 32-byte GM alignment!
        const int32_t raw_lo = (n0 - 6 > 0) ? (n0 - 6) : 0;
        const int32_t raw_hi = (n0 + nr + 6 < L) ? (n0 + nr + 6) : L;
        const int64_t abs_lo = (ch_base + raw_lo) & ~15LL;
        const int64_t abs_hi = ((ch_base + raw_hi) + 15LL) & ~15LL;
        const int32_t span = static_cast<int32_t>(abs_hi - abs_lo);
        const int32_t xl_al = (X_len + 15) & ~15;
        Duplicate(u_xp, 0.0f, X_CAP);
        PipeBarrier<PIPE_V>();
        if (n0 >= 6 && n0 + nr + 6 <= L && span >= 16 && span <= X_CAP && abs_hi <= tot_el + 32) {
            // Fast 100% vectorized interior path for ANY GM alignment!
            DataCopy(u_x16, g_x[abs_lo], span);
            PipeBarrier<PIPE_ALL>();
            Cast(u_tmp, u_x16, RoundMode::CAST_NONE, span);
            PipeBarrier<PIPE_V>();
            const int32_t lead = static_cast<int32_t>((ch_base + (n0 - 6)) - abs_lo);
            if (lead == 0) {
                DataCopy(u_xp, u_tmp, xl_al);
            } else {
                // Vector Gather shift by `lead` floats (1 vector op instead of 524 scalar ops!)
                const int32_t g_n = (X_len <= M_CAP) ? xl_al : M_CAP;
                Adds(u_idx_i, u_idx0, lead * 4, g_n);
                PipeBarrier<PIPE_V>();
                Gather(u_xp, u_tmp, u_idx, 0U, g_n);
                if (X_len > M_CAP) {
                    PipeBarrier<PIPE_ALL>();
                    for (int32_t j = M_CAP; j < X_len; ++j) u_xp.SetValue(j, u_tmp.GetValue(lead + j));
                }
            }
            PipeBarrier<PIPE_ALL>();
        } else if (span >= 16 && span <= X_CAP && abs_hi <= tot_el + 32) {
            DataCopy(u_x16, g_x[abs_lo], span);
            PipeBarrier<PIPE_ALL>();
            Cast(u_tmp, u_x16, RoundMode::CAST_NONE, span);
            PipeBarrier<PIPE_ALL>();
            for (int32_t j = 0; j < X_len; ++j) {
                int32_t xi = n0 - 6 + j;
                if (xi < 0) xi = 0;
                if (xi >= L) xi = L - 1;
                u_xp.SetValue(j, u_tmp.GetValue(static_cast<int32_t>((ch_base + xi) - abs_lo)));
            }
            PipeBarrier<PIPE_ALL>();
        } else {
            const __gm__ half *sx = gx_raw + ch_base;
            for (int32_t j = 0; j < X_len; ++j) {
                int32_t xi = n0 - 6 + j;
                if (xi < 0) xi = 0;
                if (xi >= L) xi = L - 1;
                u_xp.SetValue(j, static_cast<float>(sx[xi]));
            }
            PipeBarrier<PIPE_ALL>();
        }

        // 2. Vectorized Up2x (6 taps each for u_even[i] and u_odd[i]!)
        Duplicate(u_ue, 0.0f, M_al);
        Duplicate(u_uo, 0.0f, M_al);
        PipeBarrier<PIPE_V>();
        for (int32_t k = 0; k < 6; ++k) {
            Adds(u_idx_i, u_idx0, (5 - k) * 4, M_al);
            PipeBarrier<PIPE_V>();
            Gather(u_tmp, u_xp, u_idx, 0U, M_al);
            PipeBarrier<PIPE_V>();
            Axpy(u_ue, u_tmp, uf[2 * k + 1], M_al);

            Adds(u_idx_i, u_idx0, (6 - k) * 4, M_al);
            PipeBarrier<PIPE_V>();
            Gather(u_tmp, u_xp, u_idx, 0U, M_al);
            PipeBarrier<PIPE_V>();
            Axpy(u_uo, u_tmp, uf[2 * k], M_al);
            PipeBarrier<PIPE_V>();
        }

        // 3. Vectorized FP32 SnakeBeta on u_ue and u_uo!
        Muls(u_tmp, u_ue, al, M_al);
        PipeBarrier<PIPE_V>();
        Sin(u_sn, u_tmp, M_al);
        PipeBarrier<PIPE_V>();
        Mul(u_sn, u_sn, u_sn, M_al);
        PipeBarrier<PIPE_V>();
        Axpy(u_ue, u_sn, ib, M_al);

        Muls(u_tmp, u_uo, al, M_al);
        PipeBarrier<PIPE_V>();
        Sin(u_sn, u_tmp, M_al);
        PipeBarrier<PIPE_V>();
        Mul(u_sn, u_sn, u_sn, M_al);
        PipeBarrier<PIPE_V>();
        Axpy(u_uo, u_sn, ib, M_al);
        PipeBarrier<PIPE_ALL>();

        // 4. Exact edge clamp for m < 0 (use s[0] = u_ue at m=0) and m >= L (use s[2L-1] = u_uo at m=L-1)!
        if (n0 < 3) {
            const float s0 = u_ue.GetValue(3 - n0);
            for (int32_t i = 0; i < 3 - n0; ++i) {
                u_ue.SetValue(i, s0);
                u_uo.SetValue(i, s0);
            }
        }
        if (n0 + nr + 3 > L) {
            const int32_t lm1_i = (L - 1) - (n0 - 3);
            const float sl = u_uo.GetValue(lm1_i);
            for (int32_t i = lm1_i + 1; i < M; ++i) {
                u_ue.SetValue(i, sl);
                u_uo.SetValue(i, sl);
            }
        }
        PipeBarrier<PIPE_ALL>();

        // 5. Vectorized Down2x:
        const int32_t nr_al = (nr + 15) & ~15;
        Duplicate(u_out, 0.0f, nr_al);
        PipeBarrier<PIPE_V>();
        for (int32_t j = 0; j < 6; ++j) {
            Adds(u_idx_i, u_idx0, j * 4, nr_al);
            PipeBarrier<PIPE_V>();
            Gather(u_tmp, u_uo, u_idx, 0U, nr_al);
            PipeBarrier<PIPE_V>();
            Axpy(u_out, u_tmp, df[2 * j], nr_al);

            Adds(u_idx_i, u_idx0, (j + 1) * 4, nr_al);
            PipeBarrier<PIPE_V>();
            Gather(u_tmp, u_ue, u_idx, 0U, nr_al);
            PipeBarrier<PIPE_V>();
            Axpy(u_out, u_tmp, df[2 * j + 1], nr_al);
            PipeBarrier<PIPE_V>();
        }
        Cast(u_y16, u_out, RoundMode::CAST_RINT, nr_al);
        PipeBarrier<PIPE_ALL>();
        if (((ch_base + n0) & 15) == 0 && (nr & 15) == 0) {
            DataCopy(g_y[ch_base + n0], u_y16, nr);
        } else {
            DataCopyExtParams ext_p{1, static_cast<uint32_t>(nr * sizeof(half)), 0, 0, 0};
            DataCopyPad(g_y[ch_base + n0], u_y16, ext_p);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

