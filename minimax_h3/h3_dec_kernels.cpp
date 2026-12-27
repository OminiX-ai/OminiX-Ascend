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

    constexpr int32_t CAP = 8192;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_h16, b_d16, b_xf, b_df, b_scv, b_nw, b_i8, b_work, b_sc, b_scbuf;
    pipe.InitBuffer(b_h16,   CAP * sizeof(half));
    pipe.InitBuffer(b_d16,   CAP * sizeof(half));
    pipe.InitBuffer(b_xf,    CAP * sizeof(float));
    pipe.InitBuffer(b_df,    CAP * sizeof(float));
    pipe.InitBuffer(b_scv,   D * sizeof(float));
    pipe.InitBuffer(b_nw,    D * sizeof(float));
    pipe.InitBuffer(b_i8,    CAP * sizeof(int8_t));
    pipe.InitBuffer(b_work,  2048);
    pipe.InitBuffer(b_sc,    64);
    pipe.InitBuffer(b_scbuf, 8 * sizeof(float));

    LocalTensor<half>   u_h16   = b_h16.Get<half>(), u_d16 = b_d16.Get<half>();
    LocalTensor<float>  u_xf    = b_xf.Get<float>(), u_df  = b_df.Get<float>();
    LocalTensor<float>  u_scv   = b_scv.Get<float>(), u_nw = b_nw.Get<float>();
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
        g_osc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_sc_f32), (T + 7) & ~7);
    }

    DataCopy(u_nw, g_nw, D);
    if (do_res) {
        DataCopy(u_d16, g_s, D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_scv, u_d16, RoundMode::CAST_NONE, D);
    }
    PipeBarrier<PIPE_ALL>();

    const int32_t tile = D <= 1024 ? 8 : (D <= 2048 ? 4 : 2);
    for (int32_t i = 0; i < my_n; i += tile) {
        const int32_t start = t0 + i;
        const int32_t rows = my_n - i < tile ? my_n - i : tile;
        const int32_t count = rows * D;
        const int64_t off = int64_t(start) * D;
        DataCopy(u_h16, g_x[off], count);
        if (do_res) DataCopy(u_d16, g_d[off], count);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_h16, RoundMode::CAST_NONE, count);
        if (do_res) {
            Cast(u_df, u_d16, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            for (int32_t j = 0; j < rows; ++j) Mul(u_df[j * D], u_df[j * D], u_scv, D);
            PipeBarrier<PIPE_V>();
            Add(u_xf, u_xf, u_df, count);
            PipeBarrier<PIPE_V>();
            Cast(u_h16, u_xf, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_x[off], u_h16, count);
            Cast(u_xf, u_h16, RoundMode::CAST_NONE, count);
        }
        PipeBarrier<PIPE_V>();
        Mul(u_df, u_xf, u_xf, count);
        PipeBarrier<PIPE_V>();
        // Preserve the original per-row reduction and scalar epsilon add.
        // A grouped reduction changed rare scales in the decoder.
        for (int32_t j = 0; j < rows; ++j) {
            ReduceSum(u_scbuf, u_df[j * D], u_work, D);
            PipeBarrier<PIPE_ALL>();
            u_sc.SetValue(j, u_scbuf.GetValue(0) * inv_d + eps);
        }
        PipeBarrier<PIPE_ALL>();
        Rsqrt(u_sc, u_sc, 8);
        PipeBarrier<PIPE_ALL>();
        for (int32_t j = 0; j < rows; ++j) Muls(u_xf[j * D], u_xf[j * D], u_sc.GetValue(j), D);
        PipeBarrier<PIPE_V>();
        for (int32_t j = 0; j < rows; ++j) Mul(u_xf[j * D], u_xf[j * D], u_nw, D);
        PipeBarrier<PIPE_V>();
        if (emit_f16) {
            Cast(u_h16, u_xf, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_of16[off], u_h16, count);
        }
        if (emit_i8) {
            Abs(u_df, u_xf, count);
            PipeBarrier<PIPE_V>();
            if (D % 512 == 0) {
                WholeReduceMax<float>(u_work, u_df, 64, count / 64, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();
                WholeReduceMax<float>(u_sc, u_work, D / 64, rows, 1, 1, D / 512, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_ALL>();
            } else {
                for (int32_t j = 0; j < rows; ++j) {
                    ReduceMax(u_scbuf, u_df[j * D], u_work, D, false);
                    PipeBarrier<PIPE_ALL>();
                    u_sc.SetValue(j, u_scbuf.GetValue(0));
                }
            }
            for (int32_t j = 0; j < rows; ++j) {
                float sc = u_sc.GetValue(j) / 127.0f;
                if (sc < 1.0e-8f) sc = 1.0e-8f;
                u_scbuf.SetValue(j, sc);
                Muls(u_xf[j * D], u_xf[j * D], 1.0f / sc, D);
            }
            const int32_t nsc = start + rows == T ? rows + ((8 - (T & 7)) & 7) : rows;
            for (int32_t j = rows; j < nsc; ++j) u_scbuf.SetValue(j, 1.0e-8f);
            PipeBarrier<PIPE_V>();
            Mins(u_xf, u_xf, 127.0f, count);
            PipeBarrier<PIPE_V>();
            Maxs(u_xf, u_xf, -127.0f, count);
            PipeBarrier<PIPE_V>();
            Cast(u_h16, u_xf, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
            Cast(u_i8, u_h16, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_oi8[off], u_i8, count);
            DataCopyPad(g_osc[start], u_scbuf, DataCopyExtParams{1, uint32_t(nsc * 4), 0, 0, 0});
        }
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

    // Keep adjacent tokens together so that close to 32 complete heads
    // share each set of normalization and rotation instructions. Q and K
    // stay interleaved through the FP32 work. V bypasses the vector unit.
    constexpr int32_t MAX_H = 32;
    constexpr int32_t QK = 2 * MAX_H * HD;
    const int32_t share = (T_tot + bnum - 1) / bnum;
    const int32_t tile = share < MAX_H / HL ? share : MAX_H / HL;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_in, b_out, b_v, b_x, b_tmp, b_swap, b_idx;
    TBuf<TPosition::VECCALC> b_cos, b_sin, b_rsq, b_bcast;
    pipe.InitBuffer(b_in, QK * sizeof(half));
    pipe.InitBuffer(b_out, QK * sizeof(half));
    pipe.InitBuffer(b_v, MAX_H * HD * sizeof(half));
    pipe.InitBuffer(b_x, QK * sizeof(float));
    pipe.InitBuffer(b_tmp, QK * sizeof(float));
    pipe.InitBuffer(b_swap, QK * sizeof(float));
    pipe.InitBuffer(b_idx, QK * sizeof(int32_t));
    pipe.InitBuffer(b_cos, tile * HD * sizeof(float));
    pipe.InitBuffer(b_sin, tile * HD * sizeof(float));
    pipe.InitBuffer(b_rsq, 2 * MAX_H * sizeof(float));
    pipe.InitBuffer(b_bcast, 2 * MAX_H * 8 * sizeof(float));
    auto in = b_in.Get<half>(), out = b_out.Get<half>(), v = b_v.Get<half>();
    auto x = b_x.Get<float>(), tmp = b_tmp.Get<float>(), swapped = b_swap.Get<float>();
    auto c = b_cos.Get<float>(), s = b_sin.Get<float>();
    auto rsq = b_rsq.Get<float>(), scale = b_bcast.Get<float>();
    auto idx = b_idx.Get<int32_t>(), delta = b_tmp.Get<int32_t>();
    Duplicate(c, 1.0f, tile * HD);
    Duplicate(s, 0.0f, tile * HD);
    Duplicate(delta, int32_t(HROT * 4), HROT);
    Duplicate(delta[HROT], int32_t(-HROT * 4), HROT);
    Duplicate(delta[ROT], int32_t(0), HD - ROT);
    CreateVecIndex(idx, int32_t(0), QK);
    PipeBarrier<PIPE_V>();
    ShiftLeft(idx, idx, int32_t(2), QK);
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams broadcast{1, 1, 1, 8, 8, 0};
    Add(idx, idx, delta, HD, MAX_H * 2, broadcast);
    PipeBarrier<PIPE_ALL>();

    GlobalTensor<half>  g_in, g_qo, g_ko, g_vo;
    GlobalTensor<float> g_cos, g_sin;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qkv_f16), static_cast<int64_t>(T_tot) * qkv_w);
    g_qo.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_out_f16), static_cast<int64_t>(T_tot) * out_w);
    g_ko.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_out_f16), static_cast<int64_t>(T_tot) * out_w);
    g_vo.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_out_f16), static_cast<int64_t>(T_tot) * out_w);
    g_cos.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_f32), static_cast<int64_t>(N_tok) * ROT);
    g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin_f32), static_cast<int64_t>(N_tok) * ROT);

    for (int32_t t = bid * tile; t < T_tot; t += bnum * tile) {
        const int32_t count = T_tot - t < tile ? T_tot - t : tile;
        const int32_t nrot = t >= N_tok ? 0 : (N_tok - t < count ? N_tok - t : count);
        const int32_t heads = count * HL;
        const int32_t pairs = 2 * heads;
        const int64_t base = int64_t(t) * qkv_w;
        DataCopy(in, g_in[base], DataCopyParams{uint16_t(heads), 8, 4, 0});
        DataCopy(v, g_in[base + 2 * HD], DataCopyParams{uint16_t(heads), 4, 8, 0});
        if (nrot) {
            const DataCopyParams trig{uint16_t(nrot), ROT / 8, 0, (HD - ROT) / 8};
            DataCopy(c, g_cos[int64_t(t) * ROT], trig);
            DataCopy(s, g_sin[int64_t(t) * ROT], trig);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(x, in, RoundMode::CAST_NONE, pairs * HD);
        PipeBarrier<PIPE_V>();
        Mul(tmp, x, x, pairs * HD);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(rsq, tmp, HD, pairs, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Muls(rsq, rsq, inv_hd, pairs);
        PipeBarrier<PIPE_V>();
        Adds(rsq, rsq, eps, pairs);
        PipeBarrier<PIPE_V>();
        Rsqrt(rsq, rsq, pairs);
        PipeBarrier<PIPE_V>();
        Brcb(scale, rsq, uint8_t((pairs + 7) / 8), BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        Mul(x, x, scale, HD, pairs, BinaryRepeatParams{1, 1, 0, 8, 8, 1});
        PipeBarrier<PIPE_V>();
        if (nrot) {
            const int32_t n = nrot * 2 * out_w;
            Gather(swapped, x, idx.ReinterpretCast<uint32_t>(), 0U, n);
            Muls(s, s, -1.0f, HROT, nrot, UnaryRepeatParams{1, 1, 8, 8});
            PipeBarrier<PIPE_V>();
            for (int32_t r = 0; r < nrot; ++r) {
                const int32_t i = r * 2 * out_w;
                Mul(x[i], x[i], c[r * HD], HD, 2 * HL, broadcast);
                Mul(swapped[i], swapped[i], s[r * HD], HD, 2 * HL, broadcast);
            }
            PipeBarrier<PIPE_V>();
            Add(x, x, swapped, n);
            PipeBarrier<PIPE_V>();
        }
        const UnaryRepeatParams separate{1, 1, 4, 16};
        Cast(out, x, RoundMode::CAST_RINT, HD, heads, separate);
        Cast(out[heads * HD], x[HD], RoundMode::CAST_RINT, HD, heads, separate);
        PipeBarrier<PIPE_ALL>();
        const int64_t off = int64_t(t) * out_w;
        DataCopy(g_qo[off], out, heads * HD);
        DataCopy(g_ko[off], out[heads * HD], heads * HD);
        DataCopy(g_vo[off], v, heads * HD);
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

    // A single long global window can otherwise occupy just one core.
    // Tile its row list and transpose the gathered rows on the way out.
    const int32_t TILE = HL <= 32 ? 32 : 1;
    const int32_t tiles = (seq_len + TILE - 1) / TILE;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_rows, b_idx;
    pipe.InitBuffer(b_rows, TILE * row_w * sizeof(half));
    pipe.InitBuffer(b_idx, TILE * sizeof(int32_t));
    auto rows = b_rows.Get<half>();
    auto idx = b_idx.Get<int32_t>();
    GlobalTensor<half> g_src, g_dst;
    GlobalTensor<int32_t> g_idx;
    g_src.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(src_nhd_f16), int64_t(T_tot) * row_w);
    g_dst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dst_bnsd_f16), int64_t(n_win) * seq_len * row_w);
    g_idx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rows_i32), int64_t(n_win) * seq_len);
    for (int32_t job = bid; job < n_win * tiles; job += bnum) {
        const int32_t w = job / tiles;
        const int32_t s = (job % tiles) * TILE;
        const int32_t count = seq_len - s < TILE ? seq_len - s : TILE;
        DataCopyPad(idx, g_idx[int64_t(w) * seq_len + s],
                    DataCopyExtParams{1, uint32_t(count * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        for (int32_t j = 0; j < count; ++j)
            DataCopy(rows[j * row_w], g_src[int64_t(idx.GetValue(j)) * row_w], row_w);
        PipeBarrier<PIPE_ALL>();
        const DataCopyParams store{uint16_t(count), HD / 16, uint16_t((row_w - HD) / 16), 0};
        for (int32_t h = 0; h < HL; ++h) {
            const int64_t dst = ((int64_t(w) * HL + h) * seq_len + s) * HD;
            DataCopy(g_dst[dst], rows[h * HD], store);
        }
        PipeBarrier<PIPE_ALL>();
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
    if (N_pad <= 0 || D <= 0 || D > 2048 || (N > 0 && w_len <= 0)) return;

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

    // Group small shards into one vector pass. The 8-row alignment also
    // keeps each core's FP32 scale writes in separate 32-byte blocks.
    constexpr int32_t MAX_ROWS = 32;
    constexpr int32_t CAP = 8192;
    const int32_t tile = D <= 256 ? MAX_ROWS : (D <= 512 ? 16 : (D <= 1024 ? 8 : 4));
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_h16, b_xf, b_abs, b_i8, b_head, b_sc, b_max, b_idx;
    pipe.InitBuffer(b_h16, CAP * sizeof(half));
    pipe.InitBuffer(b_xf, CAP * sizeof(float));
    pipe.InitBuffer(b_abs, CAP * sizeof(float));
    pipe.InitBuffer(b_i8, CAP * sizeof(int8_t));
    pipe.InitBuffer(b_head, (CAP / HD) * sizeof(float));
    pipe.InitBuffer(b_sc, MAX_ROWS * sizeof(float));
    pipe.InitBuffer(b_max, MAX_ROWS * sizeof(float));
    pipe.InitBuffer(b_idx, MAX_ROWS * sizeof(int32_t));
    auto x16 = b_h16.Get<half>();
    auto x = b_xf.Get<float>(), a = b_abs.Get<float>();
    auto y = b_i8.Get<int8_t>();
    auto peaks = b_head.Get<float>(), scales = b_sc.Get<float>(), maxes = b_max.Get<float>();
    auto idx = b_idx.Get<int32_t>();

    GlobalTensor<half> g_ow, g_og, g_of16;
    GlobalTensor<int8_t> g_oi8;
    GlobalTensor<float> g_osc;
    GlobalTensor<int32_t> g_idx;
    g_ow.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o_win_bnsd));
    g_og.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o_glob_bnsd));
    g_idx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(w_out_rows_i32), N);
    if (emit_f16) g_of16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_f16), int64_t(N_pad) * D);
    if (emit_i8) {
        g_oi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_i8), int64_t(N_pad) * D);
        g_osc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_sc_f32), (N_pad + 7) & ~7);
    }
    const DataCopyExtParams cp_win{uint16_t(HL), HD * 2, uint32_t((w_len - 1) * HD * 2), 0, 0};
    const DataCopyExtParams cp_glo{uint16_t(HL), HD * 2, (GS - 1) * HD * 2, 0, 0};
    const DataCopyPadExtParams<half> no_pad{false, 0, 0, 0};
    for (int32_t i = 0; i < my_n; i += tile) {
        const int32_t base = t0 + i;
        const int32_t rows = my_n - i < tile ? my_n - i : tile;
        const int32_t count = rows * D;
        const int64_t off = int64_t(base) * D;
        if (base < N) {
            int32_t valid = N - base < rows ? N - base : rows;
            DataCopyPad(idx, g_idx[base], DataCopyExtParams{1, uint32_t(valid * 4), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
        for (int32_t j = 0; j < rows; ++j) {
            const int32_t r = base + j;
            if (r < N) {
                const int32_t flat = idx.GetValue(j);
                const int64_t start = int64_t(flat / w_len) * HL * w_len + flat % w_len;
                DataCopyPad(x16[j * D], g_ow[start * HD], cp_win, no_pad);
            } else if (r < N_tot) {
                const int32_t gr = r - N;
                const int64_t start = int64_t(gr / GS) * HL * GS + gr % GS;
                DataCopyPad(x16[j * D], g_og[start * HD], cp_glo, no_pad);
            } else {
                Duplicate(x16[j * D], static_cast<half>(0.0f), D);
            }
        }
        PipeBarrier<PIPE_ALL>();
        if (emit_f16) DataCopy(g_of16[off], x16, count);
        if (emit_i8) {
            Cast(x, x16, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            Abs(a, x, count);
            PipeBarrier<PIPE_V>();
            if (HL % 8 == 0) {
                WholeReduceMax<float>(peaks, a, HD, rows * HL, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();
                WholeReduceMax<float>(maxes, peaks, HL, rows, 1, 1, HL / 8, ReduceOrder::ORDER_ONLY_VALUE);
            } else {
                const uint8_t stride = D / 8;
                const BinaryRepeatParams by_head{1, 1, 1, stride, stride, stride};
                for (int32_t h = 1; h < HL; ++h) {
                    Max(a, a, a[h * HD], HD, rows, by_head);
                    PipeBarrier<PIPE_V>();
                }
                WholeReduceMax<float>(maxes, a, HD, rows, 1, 1, stride, ReduceOrder::ORDER_ONLY_VALUE);
            }
            PipeBarrier<PIPE_ALL>();
            // Preserve scalar FP32 division for INT8 ties.
            for (int32_t j = 0; j < rows; ++j) {
                float sc = maxes.GetValue(j) / 127.0f;
                if (sc < 1.0e-8f) sc = 1.0e-8f;
                scales.SetValue(j, sc);
                Muls(x[j * D], x[j * D], 1.0f / sc, D);
            }
            PipeBarrier<PIPE_V>();
            Mins(x, x, 127.0f, count);
            PipeBarrier<PIPE_V>();
            Maxs(x, x, -127.0f, count);
            PipeBarrier<PIPE_V>();
            Cast(x16, x, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
            Cast(y, x16, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_oi8[off], y, count);
            DataCopyPad(g_osc[base], scales, DataCopyExtParams{1, uint32_t(rows * 4), 0, 0, 0});
        }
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
    constexpr int32_t CAP = 12288;
    const int32_t share = (T + bnum - 1) / bnum;
    const int32_t tile = share < CAP / D ? share : CAP / D;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x, b_d, b_s, b_xf, b_df, b_sf;
    pipe.InitBuffer(b_x,  CAP * sizeof(half));
    pipe.InitBuffer(b_d,  CAP * sizeof(half));
    pipe.InitBuffer(b_s,  D * sizeof(half));
    pipe.InitBuffer(b_xf, CAP * sizeof(float));
    pipe.InitBuffer(b_df, CAP * sizeof(float));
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

    for (int32_t t = bid * tile; t < T; t += bnum * tile) {
        const int32_t rows = T - t < tile ? T - t : tile;
        const int32_t count = rows * D;
        const int64_t off = int64_t(t) * D;
        DataCopy(u_x, g_x[off], count);
        DataCopy(u_d, g_d[off], count);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_x, RoundMode::CAST_NONE, count);
        Cast(u_df, u_d, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        for (int32_t j = 0; j < rows; ++j) Mul(u_df[j * D], u_df[j * D], u_sf, D);
        PipeBarrier<PIPE_V>();
        Add(u_xf, u_xf, u_df, count);
        PipeBarrier<PIPE_V>();
        Cast(u_x, u_xf, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_x[off], u_x, count);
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

    constexpr int32_t TILE = 8192;
    constexpr int32_t CHANNELS = 1024;
    const int32_t tiles = (L + TILE - 1) / TILE;
    const int32_t bid = static_cast<int32_t>(GetBlockIdx()), bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x16, b_xf, b_ax, b_sn, b_al, b_ib;
    pipe.InitBuffer(b_x16, TILE * sizeof(half));
    pipe.InitBuffer(b_xf,  TILE * sizeof(float));
    pipe.InitBuffer(b_ax,  TILE * sizeof(float));
    pipe.InitBuffer(b_sn,  TILE * sizeof(float));
    pipe.InitBuffer(b_al,  CHANNELS * sizeof(float));
    pipe.InitBuffer(b_ib,  CHANNELS * sizeof(float));
    LocalTensor<half>  u_x16 = b_x16.Get<half>();
    LocalTensor<float> u_xf  = b_xf.Get<float>(), u_ax = b_ax.Get<float>(), u_sn = b_sn.Get<float>();
    LocalTensor<float> u_al  = b_al.Get<float>(), u_ib = b_ib.Get<float>();

    GlobalTensor<half>  g_x, g_y;
    GlobalTensor<float> g_al, g_ib;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), static_cast<int64_t>(total_bc) * L);
    g_y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_f16), static_cast<int64_t>(total_bc) * L);
    g_al.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alpha_f32), C);
    g_ib.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inv_beta_f32), C);

    int32_t cached = -1;
    for (int32_t job = bid; job < total_bc * tiles; job += bnum) {
        const int32_t bc = job / tiles;
        const int32_t c = bc % C;
        const int32_t block = (c / CHANNELS) * CHANNELS;
        if (cached != block) {
            const int32_t nc = C - block < CHANNELS ? C - block : CHANNELS;
            const DataCopyExtParams cp{1, uint32_t(nc * 4), 0, 0, 0};
            const DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            DataCopyPad(u_al, g_al[block], cp, pad);
            DataCopyPad(u_ib, g_ib[block], cp, pad);
            cached = block;
        }
        const int32_t at = (job % tiles) * TILE;
        const int32_t n = L - at < TILE ? L - at : TILE;
        const int64_t off = int64_t(bc) * L + at;
        const DataCopyExtParams cp{1, uint32_t(n * 2), 0, 0, 0};
        DataCopyPad(u_x16, g_x[off], cp, DataCopyPadExtParams<half>{false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        const float al = u_al.GetValue(c - block);
        const float ib = u_ib.GetValue(c - block);
        const int32_t n_al = (n + 15) & ~15;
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
        DataCopyPad(g_y[off], u_x16, cp);
        PipeBarrier<PIPE_ALL>();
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
    if (pad_l < 0 || pad_r < 0) return;
    constexpr int32_t TILE = 8192;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x, b_pad;
    pipe.InitBuffer(b_x, TILE * sizeof(half));
    pipe.InitBuffer(b_pad, TILE * sizeof(half));
    auto x = b_x.Get<half>(), pad = b_pad.Get<half>();
    GlobalTensor<half> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), int64_t(BC) * L_in);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_f16), int64_t(BC) * L_out);
    auto fill_edge = [&](int64_t offset, int32_t count, half value) __aicore__ {
        if (!count) return;
        Duplicate(pad, value, count < TILE ? count : TILE);
        PipeBarrier<PIPE_ALL>();
        for (int32_t j = 0; j < count; j += TILE) {
            const int32_t n = count - j < TILE ? count - j : TILE;
            DataCopyPad(dst[offset + j], pad, DataCopyExtParams{1, uint32_t(n * 2), 0, 0, 0});
        }
        PipeBarrier<PIPE_ALL>();
    };
    for (int32_t bc = bid; bc < BC; bc += bnum) {
        const int64_t base = int64_t(bc) * L_out;
        for (int32_t i = 0; i < L_in; i += TILE) {
            const int32_t n = L_in - i < TILE ? L_in - i : TILE;
            const DataCopyExtParams cp{1, uint32_t(n * 2), 0, 0, 0};
            DataCopyPad(x, src[int64_t(bc) * L_in + i], cp, DataCopyPadExtParams<half>{false, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(dst[base + pad_l + i], x, cp);
            if (i == 0 && pad_l) fill_edge(base, pad_l, x.GetValue(0));
            if (i + n == L_in && pad_r) fill_edge(base + pad_l + L_in, pad_r, x.GetValue(n - 1));
            PipeBarrier<PIPE_ALL>();
        }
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

    constexpr int32_t TILE = 2048;
    constexpr int32_t M_CAP = TILE + 16;
    constexpr int32_t X_CAP = TILE + 32;
    const int32_t n_tiles = (L + TILE - 1) / TILE;
    const int32_t total_jobs = BC * n_tiles;

    const int32_t bid = static_cast<int32_t>(GetBlockIdx()), bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x16, b_xp, b_ue, b_uo, b_tmp, b_sn, b_out, b_y16, b_idx, b_al, b_ib, b_uf, b_df;
    pipe.InitBuffer(b_x16,  X_CAP * sizeof(half));
    pipe.InitBuffer(b_xp,   X_CAP * sizeof(float));
    pipe.InitBuffer(b_ue,   M_CAP * sizeof(float));
    pipe.InitBuffer(b_uo,   M_CAP * sizeof(float));
    pipe.InitBuffer(b_tmp,  X_CAP * sizeof(float));
    pipe.InitBuffer(b_sn,   M_CAP * sizeof(float));
    pipe.InitBuffer(b_out,  TILE  * sizeof(float));
    pipe.InitBuffer(b_y16,  TILE  * sizeof(half));
    pipe.InitBuffer(b_idx,  M_CAP * sizeof(uint32_t));
    pipe.InitBuffer(b_al,   ((C + 7) & ~7) * sizeof(float));
    pipe.InitBuffer(b_ib,   ((C + 7) & ~7) * sizeof(float));
    pipe.InitBuffer(b_uf,   16 * sizeof(float));
    pipe.InitBuffer(b_df,   16 * sizeof(float));

    LocalTensor<half>     u_x16  = b_x16.Get<half>(), u_y16 = b_y16.Get<half>();
    LocalTensor<float>    u_xp   = b_xp.Get<float>(), u_ue  = b_ue.Get<float>(), u_uo = b_uo.Get<float>();
    LocalTensor<float>    u_tmp  = b_tmp.Get<float>(), u_sn = b_sn.Get<float>(), u_out = b_out.Get<float>();
    LocalTensor<int32_t>  u_idx_i = b_idx.Get<int32_t>();
    LocalTensor<uint32_t> u_idx  = b_idx.Get<uint32_t>();
    LocalTensor<float>    u_al   = b_al.Get<float>(), u_ib  = b_ib.Get<float>();
    LocalTensor<float>    u_uf   = b_uf.Get<float>(), u_df  = b_df.Get<float>();

    CreateVecIndex(u_idx_i, int32_t(0), M_CAP);
    PipeBarrier<PIPE_V>();
    ShiftLeft(u_idx_i, u_idx_i, int32_t(2), M_CAP);

    GlobalTensor<half>  g_x, g_y;
    GlobalTensor<float> g_al, g_ib, g_uf, g_df;
    const int64_t tot_el = static_cast<int64_t>(BC) * L;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), tot_el);
    g_y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_f16), tot_el);
    g_al.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alpha_f32), C);
    g_ib.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inv_beta_f32), C);
    g_uf.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uf_f32), 12);
    g_df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(df_f32), 12);

    DataCopyPad(u_al, g_al, DataCopyExtParams{1, uint32_t(C * 4), 0, 0, 0}, DataCopyPadExtParams<float>{false, 0, 0, 0});
    DataCopyPad(u_ib, g_ib, DataCopyExtParams{1, uint32_t(C * 4), 0, 0, 0}, DataCopyPadExtParams<float>{false, 0, 0, 0});
    DataCopyPad(u_uf, g_uf, DataCopyExtParams{1, uint32_t(12 * 4), 0, 0, 0}, DataCopyPadExtParams<float>{false, 0, 0, 0});
    DataCopyPad(u_df, g_df, DataCopyExtParams{1, uint32_t(12 * 4), 0, 0, 0}, DataCopyPadExtParams<float>{false, 0, 0, 0});
    PipeBarrier<PIPE_ALL>();

    float uf[12], df[12];
    for (int32_t k = 0; k < 12; ++k) { uf[k] = u_uf.GetValue(k); df[k] = u_df.GetValue(k); }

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
        const int64_t ch_base = static_cast<int64_t>(bc) * L;

        // Read exactly the valid halo. Reserve up to six half values on
        // either side for edge replication instead of overreading GM.
        const int32_t left = n0 < 6 ? 6 - n0 : 0;
        const int32_t right = n0 + nr + 6 > L ? n0 + nr + 6 - L : 0;
        const int32_t len = nr + 12 - left - right;
        DataCopyPad(u_x16, g_x[ch_base + n0 - 6 + left],
                    DataCopyExtParams{1, uint32_t(len * 2), 0, 0, 0},
                    DataCopyPadExtParams<half>{true, uint8_t(left), uint8_t(right), 0});
        PipeBarrier<PIPE_ALL>();
        if (left) {
            const half first = u_x16.GetValue(left);
            for (int32_t i = 0; i < left; ++i) u_x16.SetValue(i, first);
        }
        if (right) {
            const half last = u_x16.GetValue(left + len - 1);
            for (int32_t i = 0; i < right; ++i) u_x16.SetValue(left + len + i, last);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(u_xp, u_x16, RoundMode::CAST_NONE, nr + 12);

        // The adjacent upsampling phases share five input shifts. Use
        // the gather byte offset and retain each phase's tap order.
        Duplicate(u_ue, 0.0f, M_al);
        Duplicate(u_uo, 0.0f, M_al);
        PipeBarrier<PIPE_V>();
        for (int32_t shift = 6; shift >= 0; --shift) {
            Gather(u_tmp, u_xp, u_idx, uint32_t(shift * 4), M);
            PipeBarrier<PIPE_V>();
            if (shift != 0) Axpy(u_uo, u_tmp, uf[(6 - shift) * 2], M);
            if (shift != 6) Axpy(u_ue, u_tmp, uf[(5 - shift) * 2 + 1], M);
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

        // 5. Vectorized Down2x
        const int32_t nr_al = (nr + 15) & ~15;
        Duplicate(u_out, 0.0f, nr_al);
        PipeBarrier<PIPE_V>();
        for (int32_t j = 0; j < 6; ++j) {
            Gather(u_tmp, u_uo, u_idx, uint32_t(j * 4), nr);
            PipeBarrier<PIPE_V>();
            Axpy(u_out, u_tmp, df[2 * j], nr);

            Gather(u_tmp, u_ue, u_idx, uint32_t((j + 1) * 4), nr);
            PipeBarrier<PIPE_V>();
            Axpy(u_out, u_tmp, df[2 * j + 1], nr);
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

