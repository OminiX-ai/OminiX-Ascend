// =============================================================================
// Custom Ascend C (dav-c220-vec) 48-Core Fused AIV Kernels for MiniMax-H3 (33B)
//   H1: h3_fused_rmsnorm_adaln_q8_f16  - [GateRes] + RMSNorm(D=5376/2048) * (1+scale) + shift + DynamicQuant INT8
//   H2: h3_fused_gate_res_f16          - Indexed x += gate[tag] * delta (F16)
//   H3: h3_fused_qkv_rope_pack_ulysses - 8-head vec QK-RMSNorm + 3D partial RoPE(96/128) + Ulysses A2A pack (FP16 or INT8+sc)
//   H4: h3_fused_ulysses_unpack_qkv    - Unpack A2A [W,3,SL,HL,128] (FP16 or INT8) -> Q,K,V [S_real,HL,128] F16
//   H5: h3_fused_ulysses_pack_out      - Pack FIAv2 out [S_real,HL,128] -> A2A [W,SL,HL,128] (FP16 or INT8)
//   H6: h3_fused_ulysses_unpack_out_q8 - Unpack A2A [W,SL,HL,128] -> [SL,7168] + DynamicQuant INT8
//   H7: h3_fused_swiglu_q8_f16         - Single-pass SwiGLU (14336 / 8192) + DynamicQuant INT8
//   H8: h3_sol_centroids_f16           - Block mean KC/VC [HL,nb_k,128] & Q_bar [HL,nb_q,128] for Sol-Attn
//   H9: h3_sol_gather_kv_f16           - Vectorized Sol-Attn top-k + omitted-centroid KV & bias gather
//  H10: h3_euler_step_f32              - Rectified-Flow Euler update in F32
// =============================================================================

#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

static __aicore__ inline float vec_rsqrt_s(LocalTensor<float> &u, float x) {
    u.SetValue(0, x);
    PipeBarrier<PIPE_ALL>();
    Rsqrt(u, u, 8);
    PipeBarrier<PIPE_ALL>();
    return u.GetValue(0);
}

// =============================================================================
// H1: h3_fused_rmsnorm_adaln_q8_f16
//   Supports D up to 5376 (must be multiple of 16; e.g., 5376 or 2048).
//   Processes in 2 halves if D > 2688 (H0 = 2688, H1 = 2688 => 10.75 KB each, fits UB!).
//   flags:
//     bit 0 (1): do_gate_res: x_out = x + gate[mod_row] * delta (else x_in only)
//     bit 1 (2): emit_f16:    write modulated output to out_f16
//     bit 2 (4): emit_i8:     write dynamic-quant INT8 to out_i8 + out_sc_f32
//     bit 3 (8): no_adaln:    skip shift/scale (plain RMSNorm for TokenRefiner / DWD)
// =============================================================================
extern "C" __global__ __aicore__ void h3_fused_rmsnorm_adaln_q8_f16(
    GM_ADDR x_f16,          // [T, D] F16 (read, and overwritten if do_gate_res)
    GM_ADDR delta_f16,      // [T, D] F16 (optional)
    GM_ADDR norm_w_f16,     // [D] F16
    GM_ADDR shift_f16,      // [M, D] F16 (indexed by adaln_idx[t])
    GM_ADDR scale_f16,      // [M, D] F16
    GM_ADDR gate_f16,       // [M, D] F16 (optional)
    GM_ADDR adaln_idx_i32,  // [T] int32
    GM_ADDR out_f16,        // [T, D] F16 (optional)
    GM_ADDR out_i8,         // [T, D] INT8 (optional)
    GM_ADDR out_sc_f32,     // [T] F32 (8-aligned padded)
    int64_t T64,
    int64_t D64,
    uint64_t eps_bits,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 5376 || (D & 15) != 0) return;

    union { uint32_t u; float f; } ec;
    ec.u = static_cast<uint32_t>(eps_bits);
    const float eps   = ec.f;
    const float inv_d = 1.0f / static_cast<float>(D);

    const bool do_res   = (flags & 1LL) != 0;
    const bool emit_f16 = (flags & 2LL) != 0;
    const bool emit_i8  = (flags & 4LL) != 0;
    const bool no_adaln = (flags & 8LL) != 0;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    // Contiguous 8-aligned slices -> zero scale DMA false sharing!
    const int32_t chunk = ((T + bnum - 1) / bnum + 7) & ~7;
    const int32_t t0    = bid * chunk;
    if (t0 >= T) return;
    int32_t t1 = t0 + chunk;
    if (t1 > T) t1 = T;
    const int32_t my_n = t1 - t0;

    constexpr int32_t SC_BLK = 64;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_h16, b_d16, b_xf, b_df, b_nw, b_t0, b_i8, b_work, b_sc, b_scbuf;
    // D <= 5376: 5376*4 = 21504 B; total UB = 10.75 + 10.75 + 21.5 + 21.5 + 21.5 + 21.5 + 5.4 + 4 + 0.5 = 117 KB < 192 KB!
    pipe.InitBuffer(b_h16,   D * sizeof(half));
    pipe.InitBuffer(b_d16,   D * sizeof(half));
    pipe.InitBuffer(b_xf,    D * sizeof(float));
    pipe.InitBuffer(b_df,    D * sizeof(float));
    pipe.InitBuffer(b_nw,    D * sizeof(float));
    pipe.InitBuffer(b_t0,    D * sizeof(float));
    pipe.InitBuffer(b_i8,    D * sizeof(int8_t));
    pipe.InitBuffer(b_work,  4096);
    pipe.InitBuffer(b_sc,    64);
    pipe.InitBuffer(b_scbuf, SC_BLK * sizeof(float));

    LocalTensor<half>   u_h16   = b_h16.Get<half>();
    LocalTensor<half>   u_d16   = b_d16.Get<half>();
    LocalTensor<float>  u_xf    = b_xf.Get<float>();
    LocalTensor<float>  u_df    = b_df.Get<float>();
    LocalTensor<float>  u_nw    = b_nw.Get<float>();
    LocalTensor<float>  u_t0    = b_t0.Get<float>();
    LocalTensor<int8_t> u_i8    = b_i8.Get<int8_t>();
    LocalTensor<float>  u_work  = b_work.Get<float>();
    LocalTensor<float>  u_sc    = b_sc.Get<float>();
    LocalTensor<float>  u_scbuf = b_scbuf.Get<float>();

    GlobalTensor<half>   g_x, g_del, g_nw, g_sh, g_sc, g_gt, g_out16;
    GlobalTensor<int8_t> g_outi8;
    GlobalTensor<float>  g_outsc;
    const __gm__ int32_t *idx_ptr = reinterpret_cast<const __gm__ int32_t *>(adaln_idx_i32);

    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), static_cast<int64_t>(T) * D);
    if (do_res) g_del.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(delta_f16), static_cast<int64_t>(T) * D);
    g_nw.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(norm_w_f16), D);
    if (!no_adaln) {
        g_sh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(shift_f16), static_cast<int64_t>(16) * D);
        g_sc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(scale_f16), static_cast<int64_t>(16) * D);
    }
    if (do_res && !no_adaln) g_gt.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gate_f16), static_cast<int64_t>(16) * D);
    if (emit_f16) g_out16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_f16), static_cast<int64_t>(T) * D);
    if (emit_i8) {
        g_outi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_i8), static_cast<int64_t>(T) * D);
        g_outsc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_sc_f32), ((T + 7) & ~7) + SC_BLK);
    }

    // Load norm_w ONCE into UB (F32)!
    DataCopy(u_h16, g_nw, D);
    PipeBarrier<PIPE_ALL>();
    Cast(u_nw, u_h16, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();

    int32_t sc_cnt = 0;
    int32_t sc_base = t0;
    for (int32_t i = 0; i < my_n; ++i) {
        const int32_t t = t0 + i;
        const int64_t row_off = static_cast<int64_t>(t) * D;
        const int32_t mrow = no_adaln ? 0 : idx_ptr[t];
        const int64_t mod_off = static_cast<int64_t>(mrow) * D;

        DataCopy(u_h16, g_x[row_off], D);
        if (do_res) DataCopy(u_d16, g_del[row_off], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_h16, RoundMode::CAST_NONE, D);
        if (do_res) {
            Cast(u_df, u_d16, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_ALL>();
            if (!no_adaln) {
                DataCopy(u_d16, g_gt[mod_off], D);
                PipeBarrier<PIPE_ALL>();
                Cast(u_t0, u_d16, RoundMode::CAST_NONE, D);
                PipeBarrier<PIPE_V>();
                Mul(u_df, u_df, u_t0, D);
                PipeBarrier<PIPE_V>();
            }
            Add(u_xf, u_xf, u_df, D);
            PipeBarrier<PIPE_V>();
            Cast(u_h16, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_x[row_off], u_h16, D);
            PipeBarrier<PIPE_ALL>();
            Cast(u_xf, u_h16, RoundMode::CAST_NONE, D);
        }

        // RMSNorm: inv_rms = rsqrt(mean(x^2) + eps)
        PipeBarrier<PIPE_V>();
        Mul(u_t0, u_xf, u_xf, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_t0, u_work, D);
        PipeBarrier<PIPE_ALL>();
        const float inv_rms = vec_rsqrt_s(u_sc, u_sc.GetValue(0) * inv_d + eps);
        Muls(u_xf, u_xf, inv_rms, D);
        PipeBarrier<PIPE_V>();
        Mul(u_xf, u_xf, u_nw, D);

        if (!no_adaln) {
            DataCopy(u_h16, g_sc[mod_off], D);
            DataCopy(u_d16, g_sh[mod_off], D);
            PipeBarrier<PIPE_ALL>();
            Cast(u_df, u_h16, RoundMode::CAST_NONE, D);
            Cast(u_t0, u_d16, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Adds(u_df, u_df, 1.0f, D);
            PipeBarrier<PIPE_V>();
            Mul(u_xf, u_xf, u_df, D);
            PipeBarrier<PIPE_V>();
            Add(u_xf, u_xf, u_t0, D);
            PipeBarrier<PIPE_V>();
        }

        if (emit_f16) {
            Cast(u_h16, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_out16[row_off], u_h16, D);
            PipeBarrier<PIPE_ALL>();
        }
        if (emit_i8) {
            Abs(u_t0, u_xf, D);
            PipeBarrier<PIPE_V>();
            ReduceMax(u_sc, u_t0, u_work, D, false);
            PipeBarrier<PIPE_ALL>();
            float amax = u_sc.GetValue(0);
            float sc = amax / 127.0f;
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
            DataCopy(g_outi8[row_off], u_i8, D);
            PipeBarrier<PIPE_ALL>();
            u_scbuf.SetValue(sc_cnt++, sc);
            if (sc_cnt == SC_BLK) {
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_outsc[sc_base], u_scbuf, SC_BLK);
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
        DataCopy(g_outsc[sc_base], u_scbuf, aligned);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// H2: h3_fused_gate_res_f16: x[t] += gate[idx[t]] * delta[t]
// =============================================================================
extern "C" __global__ __aicore__ void h3_fused_gate_res_f16(
    GM_ADDR x_f16,
    GM_ADDR delta_f16,
    GM_ADDR gate_f16,
    GM_ADDR adaln_idx_i32,
    int64_t T64,
    int64_t D64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 5376 || (D & 15) != 0) return;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x16, b_d16, b_g16, b_xf, b_df, b_gf;
    pipe.InitBuffer(b_x16, D * sizeof(half));
    pipe.InitBuffer(b_d16, D * sizeof(half));
    pipe.InitBuffer(b_g16, D * sizeof(half));
    pipe.InitBuffer(b_xf,  D * sizeof(float));
    pipe.InitBuffer(b_df,  D * sizeof(float));
    pipe.InitBuffer(b_gf,  D * sizeof(float));

    LocalTensor<half>  u_x16 = b_x16.Get<half>(), u_d16 = b_d16.Get<half>(), u_g16 = b_g16.Get<half>();
    LocalTensor<float> u_xf  = b_xf.Get<float>(), u_df  = b_df.Get<float>(), u_gf  = b_gf.Get<float>();

    GlobalTensor<half> g_x, g_d, g_g;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), static_cast<int64_t>(T) * D);
    g_d.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(delta_f16), static_cast<int64_t>(T) * D);
    g_g.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gate_f16), static_cast<int64_t>(16) * D);
    const __gm__ int32_t *idx_ptr = reinterpret_cast<const __gm__ int32_t *>(adaln_idx_i32);

    for (int32_t t = bid; t < T; t += bnum) {
        const int64_t ro = static_cast<int64_t>(t) * D;
        const int64_t mo = static_cast<int64_t>(idx_ptr[t]) * D;
        DataCopy(u_x16, g_x[ro], D);
        DataCopy(u_d16, g_d[ro], D);
        DataCopy(u_g16, g_g[mo], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_x16, RoundMode::CAST_NONE, D);
        Cast(u_df, u_d16, RoundMode::CAST_NONE, D);
        Cast(u_gf, u_g16, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Mul(u_df, u_df, u_gf, D);
        PipeBarrier<PIPE_V>();
        Add(u_xf, u_xf, u_df, D);
        PipeBarrier<PIPE_V>();
        Cast(u_x16, u_xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_x[ro], u_x16, D);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// H3: h3_fused_qkv_rope_pack_ulysses_f16
//   Input:  qkv_f16 [S_local, 3 * H * 128] (layout: [Q (H*128) | K (H*128) | V (H*128)])
//   Applies 7-head vectorized QK-RMSNorm(128) + split-half partial RoPE(rot_dim=96, passthrough 96..127)
//   and packs directly into Ulysses A2A send buffer [W, 3, S_local, HL, 128] F16!
//   Note: H = W * HL (e.g. W=8, HL=7, H=56).
//   Wait: if W == 1 (single-card), outputs directly to [3, S_local, H, 128] (i.e. Q,K,V contiguous)!
// =============================================================================
// [REPLACED BY V2: h3_fused_qkv_rope_pack_ulysses_f16]


// =============================================================================
// H4: h3_fused_ulysses_unpack_qkv_f16
//   Input:  rx_buf [W, 3, SL, HL, 128] F16
//   Output: q_out, k_out, v_out each [S_real, HL, 128] F16 (zero-copy trim!)
// =============================================================================
extern "C" __global__ __aicore__ void h3_fused_ulysses_unpack_qkv_f16(
    GM_ADDR rx_buf_f16,
    GM_ADDR q_out_f16,
    GM_ADDR k_out_f16,
    GM_ADDR v_out_f16,
    int64_t W64,
    int64_t SL64,
    int64_t S_real64,
    int64_t HL64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t W      = static_cast<int32_t>(W64);
    const int32_t SL     = static_cast<int32_t>(SL64);
    const int32_t S_real = static_cast<int32_t>(S_real64);
    const int32_t HL     = static_cast<int32_t>(HL64);
    const int32_t blk    = HL * 128;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_q, b_k, b_v;
    pipe.InitBuffer(b_q, blk * sizeof(half));
    pipe.InitBuffer(b_k, blk * sizeof(half));
    pipe.InitBuffer(b_v, blk * sizeof(half));
    LocalTensor<half> u_q = b_q.Get<half>(), u_k = b_k.Get<half>(), u_v = b_v.Get<half>();

    GlobalTensor<half> g_rx, g_qo, g_ko, g_vo;
    g_rx.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rx_buf_f16), static_cast<int64_t>(W) * 3 * SL * blk);
    g_qo.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_out_f16), static_cast<int64_t>(S_real) * blk);
    g_ko.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_out_f16), static_cast<int64_t>(S_real) * blk);
    g_vo.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_out_f16), static_cast<int64_t>(S_real) * blk);

    const int64_t p_stride = static_cast<int64_t>(3) * SL * blk;
    const int64_t plane    = static_cast<int64_t>(SL) * blk;

    for (int32_t s = bid; s < S_real; s += bnum) {
        const int32_t p  = s / SL;
        const int32_t ls = s - p * SL;
        const int64_t src = static_cast<int64_t>(p) * p_stride + static_cast<int64_t>(ls) * blk;
        const int64_t dst = static_cast<int64_t>(s) * blk;
        DataCopy(u_q, g_rx[src], blk);
        DataCopy(u_k, g_rx[src + plane], blk);
        DataCopy(u_v, g_rx[src + 2 * plane], blk);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_qo[dst], u_q, blk);
        DataCopy(g_ko[dst], u_k, blk);
        DataCopy(g_vo[dst], u_v, blk);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// H5: h3_fused_ulysses_unpack_out_q8_f16
//   Input:  o_rx_f16 [W, SL, HL, 128] F16 (output of A2A #2 on attn_out [W*SL, HL, 128])
//   Output: out_i8 [SL, W*HL*128] INT8 + out_sc_f32 [SL] F32 (or F16 if emit_f16)
//   Zero transpose copy before W8A8_NZ out_proj!
// =============================================================================
extern "C" __global__ __aicore__ void h3_fused_ulysses_unpack_out_q8_f16(
    GM_ADDR o_rx_f16,
    GM_ADDR out_f16,
    GM_ADDR out_i8,
    GM_ADDR out_sc_f32,
    int64_t W64,
    int64_t SL64,
    int64_t HL64,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t W   = static_cast<int32_t>(W64);
    const int32_t SL  = static_cast<int32_t>(SL64);
    const int32_t HL  = static_cast<int32_t>(HL64);
    const int32_t blk = HL * 128;         // 896
    const int32_t D   = W * blk;          // 7168
    if (SL <= 0 || D <= 0 || D > 7168) return;

    const bool emit_i8  = (flags & 1LL) != 0;
    const bool emit_f16 = (flags & 2LL) != 0;
    const int32_t bid   = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum  = static_cast<int32_t>(GetBlockNum());

    const int32_t chunk = ((SL + bnum - 1) / bnum + 7) & ~7;
    const int32_t t0    = bid * chunk;
    if (t0 >= SL) return;
    int32_t t1 = t0 + chunk;
    if (t1 > SL) t1 = SL;
    const int32_t my_n = t1 - t0;

    constexpr int32_t SC_BLK = 64;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_h16, b_xf, b_abs, b_i8, b_work, b_sc, b_scbuf;
    pipe.InitBuffer(b_h16,   D * sizeof(half));    // 14 KB
    pipe.InitBuffer(b_xf,    D * sizeof(float));   // 28 KB
    pipe.InitBuffer(b_abs,   D * sizeof(float));   // 28 KB
    pipe.InitBuffer(b_i8,    D * sizeof(int8_t));  // 7 KB
    pipe.InitBuffer(b_work,  4096);
    pipe.InitBuffer(b_sc,    64);
    pipe.InitBuffer(b_scbuf, SC_BLK * sizeof(float));

    LocalTensor<half>   u_h16   = b_h16.Get<half>();
    LocalTensor<float>  u_xf    = b_xf.Get<float>();
    LocalTensor<float>  u_abs   = b_abs.Get<float>();
    LocalTensor<int8_t> u_i8    = b_i8.Get<int8_t>();
    LocalTensor<float>  u_work  = b_work.Get<float>();
    LocalTensor<float>  u_sc    = b_sc.Get<float>();
    LocalTensor<float>  u_scbuf = b_scbuf.Get<float>();

    GlobalTensor<half>   g_rx, g_of16;
    GlobalTensor<int8_t> g_oi8;
    GlobalTensor<float>  g_osc;
    g_rx.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o_rx_f16), static_cast<int64_t>(W) * SL * blk);
    if (emit_f16) g_of16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_f16), static_cast<int64_t>(SL) * D);
    if (emit_i8) {
        g_oi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_i8), static_cast<int64_t>(SL) * D);
        g_osc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_sc_f32), ((SL + 7) & ~7) + SC_BLK);
    }

    const int64_t p_stride = static_cast<int64_t>(SL) * blk;
    int32_t sc_cnt = 0, sc_base = t0;
    for (int32_t i = 0; i < my_n; ++i) {
        const int32_t s = t0 + i;
        for (int32_t p = 0; p < W; ++p) {
            DataCopy(u_h16[p * blk], g_rx[static_cast<int64_t>(p) * p_stride + static_cast<int64_t>(s) * blk], blk);
        }
        PipeBarrier<PIPE_ALL>();
        if (emit_f16) {
            DataCopy(g_of16[static_cast<int64_t>(s) * D], u_h16, D);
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
            DataCopy(g_oi8[static_cast<int64_t>(s) * D], u_i8, D);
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
// H6: h3_fused_swiglu_q8_f16 (N = 14336 or 8192, split into 2 halves <= 7168!)
//   Input: gate_up_f16 [T, 2*N] where [0..N-1]=gate, [N..2N-1]=up
// =============================================================================
extern "C" __global__ __aicore__ void h3_fused_swiglu_q8_f16(
    GM_ADDR gate_up_f16,
    GM_ADDR y_f16_out,
    GM_ADDR y_i8_out,
    GM_ADDR y_sc_f32_out,
    int64_t T64,
    int64_t N64,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t N = static_cast<int32_t>(N64);
    if (T <= 0 || N <= 0 || N > 14336 || (N & 31) != 0) return;

    const bool emit_i8  = (flags & 1LL) != 0;
    const bool emit_f16 = (flags & 2LL) != 0;
    const int32_t bid   = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum  = static_cast<int32_t>(GetBlockNum());

    const int32_t chunk = ((T + bnum - 1) / bnum + 7) & ~7;
    const int32_t t0    = bid * chunk;
    if (t0 >= T) return;
    int32_t t1 = t0 + chunk;
    if (t1 > T) t1 = T;
    const int32_t my_n = t1 - t0;

    const int32_t H0 = (N <= 7168) ? N : (N / 2);
    const int32_t H1 = N - H0;
    constexpr int32_t SC_BLK = 64;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_g16, b_u16, b_out0, b_out1, b_tmp, b_i8, b_work, b_sc, b_scbuf;
    // H0=7168: 14+14+28+28+28+7+4 = 123 KB < 192 KB!
    pipe.InitBuffer(b_g16,   H0 * sizeof(half));
    pipe.InitBuffer(b_u16,   H0 * sizeof(half));
    pipe.InitBuffer(b_out0,  H0 * sizeof(float));
    pipe.InitBuffer(b_out1,  (H1 > 0 ? H1 : 64) * sizeof(float));
    pipe.InitBuffer(b_tmp,   H0 * sizeof(float));
    pipe.InitBuffer(b_i8,    H0 * sizeof(int8_t));
    pipe.InitBuffer(b_work,  4096);
    pipe.InitBuffer(b_sc,    64);
    pipe.InitBuffer(b_scbuf, SC_BLK * sizeof(float));

    LocalTensor<half>   u_g16   = b_g16.Get<half>(), u_u16 = b_u16.Get<half>();
    LocalTensor<float>  u_out0  = b_out0.Get<float>(), u_out1 = b_out1.Get<float>(), u_tmp = b_tmp.Get<float>();
    LocalTensor<int8_t> u_i8    = b_i8.Get<int8_t>();
    LocalTensor<float>  u_work  = b_work.Get<float>(), u_sc = b_sc.Get<float>(), u_scbuf = b_scbuf.Get<float>();

    GlobalTensor<half>   g_in, g_yf16;
    GlobalTensor<int8_t> g_yi8;
    GlobalTensor<float>  g_ysc;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gate_up_f16), static_cast<int64_t>(T) * N * 2);
    if (emit_f16) g_yf16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_f16_out), static_cast<int64_t>(T) * N);
    if (emit_i8) {
        g_yi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y_i8_out), static_cast<int64_t>(T) * N);
        g_ysc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_sc_f32_out), ((T + 7) & ~7) + SC_BLK);
    }

    auto compute_half = [&](int64_t g_off, int64_t u_off, int32_t len, LocalTensor<float> &u_dst) __aicore__ -> float {
        DataCopy(u_g16, g_in[g_off], len);
        DataCopy(u_u16, g_in[u_off], len);
        PipeBarrier<PIPE_ALL>();
        Cast(u_dst, u_g16, RoundMode::CAST_NONE, len);
        Cast(u_tmp, u_u16, RoundMode::CAST_NONE, len);
        PipeBarrier<PIPE_V>();
        Muls(u_dst, u_dst, -1.0f, len);
        PipeBarrier<PIPE_V>();
        Exp(u_dst, u_dst, len);
        PipeBarrier<PIPE_V>();
        Adds(u_dst, u_dst, 1.0f, len);
        PipeBarrier<PIPE_V>();
        Div(u_tmp, u_tmp, u_dst, len);
        PipeBarrier<PIPE_V>();
        Cast(u_dst, u_g16, RoundMode::CAST_NONE, len);
        PipeBarrier<PIPE_V>();
        Mul(u_dst, u_dst, u_tmp, len);
        PipeBarrier<PIPE_ALL>();
        if (!emit_i8) return 0.0f;
        Abs(u_tmp, u_dst, len);
        PipeBarrier<PIPE_V>();
        ReduceMax(u_sc, u_tmp, u_work, len, false);
        PipeBarrier<PIPE_ALL>();
        return u_sc.GetValue(0);
    };

    int32_t sc_cnt = 0, sc_base = t0;
    for (int32_t i = 0; i < my_n; ++i) {
        const int32_t t = t0 + i;
        const int64_t bi = static_cast<int64_t>(t) * N * 2;
        const int64_t bo = static_cast<int64_t>(t) * N;
        float m0 = compute_half(bi, bi + N, H0, u_out0);
        float m1 = (H1 > 0) ? compute_half(bi + H0, bi + N + H0, H1, u_out1) : 0.0f;

        if (emit_f16) {
            Cast(u_g16, u_out0, RoundMode::CAST_RINT, H0);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_yf16[bo], u_g16, H0);
            if (H1 > 0) {
                Cast(u_u16, u_out1, RoundMode::CAST_RINT, H1);
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_yf16[bo + H0], u_u16, H1);
            }
            PipeBarrier<PIPE_ALL>();
        }
        if (emit_i8) {
            float amax = (m0 > m1) ? m0 : m1;
            float sc = amax / 127.0f;
            if (sc < 1.0e-8f) sc = 1.0e-8f;
            const float inv_sc = 1.0f / sc;

            Muls(u_out0, u_out0, inv_sc, H0);
            PipeBarrier<PIPE_V>();
            Mins(u_out0, u_out0, 127.0f, H0); Maxs(u_out0, u_out0, -127.0f, H0);
            PipeBarrier<PIPE_V>();
            Cast(u_g16, u_out0, RoundMode::CAST_RINT, H0);
            PipeBarrier<PIPE_V>();
            Cast(u_i8, u_g16, RoundMode::CAST_RINT, H0);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_yi8[bo], u_i8, H0);
            PipeBarrier<PIPE_ALL>();

            if (H1 > 0) {
                Muls(u_out1, u_out1, inv_sc, H1);
                PipeBarrier<PIPE_V>();
                Mins(u_out1, u_out1, 127.0f, H1); Maxs(u_out1, u_out1, -127.0f, H1);
                PipeBarrier<PIPE_V>();
                Cast(u_u16, u_out1, RoundMode::CAST_RINT, H1);
                PipeBarrier<PIPE_V>();
                Cast(u_i8, u_u16, RoundMode::CAST_RINT, H1);
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_yi8[bo + H0], u_i8, H1);
                PipeBarrier<PIPE_ALL>();
            }
            u_scbuf.SetValue(sc_cnt++, sc);
            if (sc_cnt == SC_BLK) {
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_ysc[sc_base], u_scbuf, SC_BLK);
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
        DataCopy(g_ysc[sc_base], u_scbuf, aligned);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// H7: h3_sol_centroids_f16 (For Temporal-Anchored Sol-Attn!)
//   Computes block-averaged centroids from BSND [S, HL, 128] -> BNSD [HL, nb, 128]!
//   Also works for Q_bar starting at token `start_tok` with block size `blk_sz`!
// =============================================================================
extern "C" __global__ __aicore__ void h3_sol_centroids_f16(
    GM_ADDR x_bsnd_f16,  // [S, HL, 128] F16
    GM_ADDR c_bnsd_f16,  // [HL, nb, 128] F16
    int64_t S64,
    int64_t start64,
    int64_t blk_sz64,
    int64_t nb64,
    int64_t HL64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t S      = static_cast<int32_t>(S64);
    const int32_t start  = static_cast<int32_t>(start64);
    const int32_t blk_sz = static_cast<int32_t>(blk_sz64);
    const int32_t nb     = static_cast<int32_t>(nb64);
    const int32_t HL     = static_cast<int32_t>(HL64);
    constexpr int32_t HD = 128;
    const int32_t row_w  = HL * HD;
    if (nb <= 0 || HL <= 0 || HL > 16) return;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_in16, b_acc, b_tmp, b_out16;
    pipe.InitBuffer(b_in16,  row_w * sizeof(half));
    pipe.InitBuffer(b_acc,   row_w * sizeof(float));
    pipe.InitBuffer(b_tmp,   row_w * sizeof(float));
    pipe.InitBuffer(b_out16, row_w * sizeof(half));

    LocalTensor<half>  u_in16  = b_in16.Get<half>(), u_out16 = b_out16.Get<half>();
    LocalTensor<float> u_acc   = b_acc.Get<float>(), u_tmp   = b_tmp.Get<float>();

    GlobalTensor<half> g_x, g_c;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_bsnd_f16), static_cast<int64_t>(S) * row_w);
    g_c.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(c_bnsd_f16), static_cast<int64_t>(HL) * nb * HD);

    for (int32_t b = bid; b < nb; b += bnum) {
        const int32_t t_lo = start + b * blk_sz;
        int32_t t_hi = t_lo + blk_sz;
        if (t_hi > S) t_hi = S;
        const int32_t cnt = (t_hi > t_lo) ? (t_hi - t_lo) : 1;

        Duplicate(u_acc, 0.0f, row_w);
        PipeBarrier<PIPE_V>();
        for (int32_t t = t_lo; t < t_hi; ++t) {
            DataCopy(u_in16, g_x[static_cast<int64_t>(t) * row_w], row_w);
            PipeBarrier<PIPE_ALL>();
            Cast(u_tmp, u_in16, RoundMode::CAST_NONE, row_w);
            PipeBarrier<PIPE_V>();
            Add(u_acc, u_acc, u_tmp, row_w);
            PipeBarrier<PIPE_V>();
        }
        Muls(u_acc, u_acc, 1.0f / static_cast<float>(cnt), row_w);
        PipeBarrier<PIPE_V>();
        Cast(u_out16, u_acc, RoundMode::CAST_RINT, row_w);
        PipeBarrier<PIPE_ALL>();
        for (int32_t h = 0; h < HL; ++h) {
            DataCopy(g_c[(static_cast<int64_t>(h) * nb + b) * HD], u_out16[h * HD], HD);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// H8: h3_sol_gather_kv_f16 (For Temporal-Anchored Sol-Attn!)
//   Per (head h in [0..HL), frame qi in [c0..c0+C)):
//   Gathers top_idx[h, qi, 0..k_top-1] exact blocks (bk=64) from K/V [S, HL, 128]
//   plus omit_idx[h, qi, 0..n_omit-1] centroids from KC/VC [HL, nb_k, 128]
//   into contiguous BNSD [HL*C, 1, K_eff, 128] + pse_shift [HL*C, 1, 1, K_eff] F16!
// =============================================================================
extern "C" __global__ __aicore__ void h3_sol_gather_kv_f16(
    GM_ADDR k_bsnd_f16,     // [S, HL, 128]
    GM_ADDR v_bsnd_f16,     // [S, HL, 128]
    GM_ADDR kc_bnsd_f16,    // [HL, nb_k, 128]
    GM_ADDR vc_bnsd_f16,    // [HL, nb_k, 128]
    GM_ADDR top_idx_i32,    // [HL, C, k_top]
    GM_ADDR omit_idx_i32,   // [HL, C, n_omit]
    GM_ADDR log_lens_f16,   // [nb_k] F16
    GM_ADDR k_out_f16,      // [HL * C, K_eff, 128]
    GM_ADDR v_out_f16,      // [HL * C, K_eff, 128]
    GM_ADDR bias_out_f16,   // [HL * C, K_eff] F16 (additive pse_shift for FIAv2!)
    int64_t S64,
    int64_t HL64,
    int64_t C64,
    int64_t k_top64,
    int64_t n_omit64,
    int64_t bk64,
    int64_t nb_k64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t S      = static_cast<int32_t>(S64);
    const int32_t HL     = static_cast<int32_t>(HL64);
    const int32_t C      = static_cast<int32_t>(C64);
    const int32_t k_top  = static_cast<int32_t>(k_top64);
    const int32_t n_omit = static_cast<int32_t>(n_omit64);
    const int32_t bk     = static_cast<int32_t>(bk64);
    const int32_t nb_k   = static_cast<int32_t>(nb_k64);
    constexpr int32_t HD = 128;
    const int32_t k_ex   = k_top * bk;
    const int32_t k_eff  = k_ex + n_omit;
    const int32_t total_hc = HL * C;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_kv16, b_zero16, b_bias16;
    pipe.InitBuffer(b_kv16,   HD * sizeof(half));
    pipe.InitBuffer(b_zero16, HD * sizeof(half));
    pipe.InitBuffer(b_bias16, ((k_eff + 15) & ~15) * sizeof(half));
    LocalTensor<half> u_kv = b_kv16.Get<half>(), u_z = b_zero16.Get<half>(), u_bias = b_bias16.Get<half>();
    Duplicate(u_z, static_cast<half>(0.0f), HD);

    GlobalTensor<half> g_k, g_v, g_kc, g_vc, g_ko, g_vo, g_bo;
    g_k.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_bsnd_f16), static_cast<int64_t>(S) * HL * HD);
    g_v.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_bsnd_f16), static_cast<int64_t>(S) * HL * HD);
    g_kc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kc_bnsd_f16), static_cast<int64_t>(HL) * nb_k * HD);
    g_vc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vc_bnsd_f16), static_cast<int64_t>(HL) * nb_k * HD);
    g_ko.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_out_f16), static_cast<int64_t>(total_hc) * k_eff * HD);
    g_vo.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_out_f16), static_cast<int64_t>(total_hc) * k_eff * HD);
    g_bo.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bias_out_f16), static_cast<int64_t>(total_hc) * k_eff);

    const __gm__ int32_t *top_p  = reinterpret_cast<const __gm__ int32_t *>(top_idx_i32);
    const __gm__ int32_t *omit_p = reinterpret_cast<const __gm__ int32_t *>(omit_idx_i32);
    const __gm__ half    *ll_p   = reinterpret_cast<const __gm__ half *>(log_lens_f16);

    // Parallelize across (hc, k_pos) or across hc (48 cores vs total_hc = 7*8 = 56!)
    // Better: 1 core per hc when total_hc >= 32, or tile over total_hc * k_top!
    // Each hc writes its own contiguous bias row -> 1 core per hc avoids any race!
    for (int32_t hc = bid; hc < total_hc; hc += bnum) {
        const int32_t h = hc / C;
        const int64_t out_row_base = static_cast<int64_t>(hc) * k_eff;
        const int64_t top_base  = static_cast<int64_t>(hc) * k_top;
        const int64_t omit_base = static_cast<int64_t>(hc) * n_omit;

        // 1. Exact top-k blocks
        for (int32_t bi = 0; bi < k_top; ++bi) {
            const int32_t blk = top_p[top_base + bi];
            for (int32_t off = 0; off < bk; ++off) {
                const int32_t tok = blk * bk + off;
                const int32_t kp  = bi * bk + off;
                const int64_t dst = (out_row_base + kp) * HD;
                if (tok < S) {
                    const int64_t src = (static_cast<int64_t>(tok) * HL + h) * HD;
                    DataCopy(u_kv, g_k[src], HD);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(g_ko[dst], u_kv, HD);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(u_kv, g_v[src], HD);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(g_vo[dst], u_kv, HD);
                    PipeBarrier<PIPE_ALL>();
                    u_bias.SetValue(kp, static_cast<half>(0.0f));
                } else {
                    DataCopy(g_ko[dst], u_z, HD);
                    DataCopy(g_vo[dst], u_z, HD);
                    u_bias.SetValue(kp, static_cast<half>(-1.0e4f));
                }
            }
        }
        // 2. Omitted centroids
        for (int32_t oi = 0; oi < n_omit; ++oi) {
            const int32_t blk = omit_p[omit_base + oi];
            const int32_t kp  = k_ex + oi;
            const int64_t dst = (out_row_base + kp) * HD;
            const int64_t src = (static_cast<int64_t>(h) * nb_k + blk) * HD;
            DataCopy(u_kv, g_kc[src], HD);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_ko[dst], u_kv, HD);
            PipeBarrier<PIPE_ALL>();
            DataCopy(u_kv, g_vc[src], HD);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_vo[dst], u_kv, HD);
            PipeBarrier<PIPE_ALL>();
            u_bias.SetValue(kp, ll_p[blk]);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_bo[out_row_base], u_bias, (k_eff + 15) & ~15);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// H9: h3_euler_step_f32: x = ratio * x + (1 - ratio) * (x + sigma_from_t * v)
// =============================================================================
extern "C" __global__ __aicore__ void h3_euler_step_f32(
    GM_ADDR x_f32,
    GM_ADDR v_f32,
    int64_t N64,
    uint64_t coeff_v_bits) // x_new = x + coeff_v * v where coeff_v = (1 - ratio) * sigma_from_t!
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t N = static_cast<int32_t>(N64);
    if (N <= 0) return;
    union { uint32_t u; float f; } cc;
    cc.u = static_cast<uint32_t>(coeff_v_bits);
    const float cv = cc.f;
    const int32_t bid = static_cast<int32_t>(GetBlockIdx()), bnum = static_cast<int32_t>(GetBlockNum());
    constexpr int32_t TILE = 4096;
    TPipe pipe;
    TBuf<TPosition::VECCALC> bx, bv;
    pipe.InitBuffer(bx, TILE * sizeof(float));
    pipe.InitBuffer(bv, TILE * sizeof(float));
    LocalTensor<float> ux = bx.Get<float>(), uv = bv.Get<float>();
    GlobalTensor<float> gx, gv;
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x_f32), N);
    gv.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v_f32), N);
    const int32_t nt = (N + TILE - 1) / TILE;
    for (int32_t ti = bid; ti < nt; ti += bnum) {
        const int32_t off = ti * TILE;
        int32_t len = N - off; if (len > TILE) len = TILE;
        const int32_t alen = (len + 7) & ~7;
        DataCopy(ux, gx[off], alen); DataCopy(uv, gv[off], alen);
        PipeBarrier<PIPE_ALL>();
        Axpy(ux, uv, cv, alen);
        PipeBarrier<PIPE_ALL>();
        DataCopy(gx[off], ux, alen);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// H3b: h3_fused_qkv_rope_pack_ulysses_i8 (HALF-BANDWIDTH INT8 ULYSSES A2A #1!)
//   Input:  qkv_f16 [SL, 3 * H * 128] F16 (planar [Q, K, V])
//   Output: tx_i8 [W * chunk1_bytes] where per peer p:
//             data  [3, HL, SL, 128] int8_t  (3 * HL * SL * 128 bytes)
//             scale [3, HL, SL]      half    (3 * HL * SL * 2   bytes)
//   Requires SL % 16 == 0 (guaranteed since SL % 64 == 0). 100% 32-byte aligned!
// =============================================================================
// [REPLACED BY V2: h3_fused_qkv_rope_pack_ulysses_i8]


// =============================================================================
// H4b: h3_fused_ulysses_unpack_qkv_i8 -> BNSD [HL, S_real, 128] FP16!
//   Input:  rx_i8 [W * chunk1_bytes] (from HcclAlltoAll of H3b)
//   Output: q_bnsd, k_bnsd, v_bnsd each [HL, S_real, 128] FP16 (contiguous per head!)
// =============================================================================
// [REPLACED BY V2: h3_fused_ulysses_unpack_qkv_i8]


// =============================================================================
// H4c: h3_fused_ulysses_unpack_qkv_bnsd_f16 (FP16 A2A -> BNSD [HL, S_real, 128])
// =============================================================================
extern "C" __global__ __aicore__ void h3_fused_ulysses_unpack_qkv_bnsd_f16(
    GM_ADDR rx_buf_f16,
    GM_ADDR q_bnsd_f16,
    GM_ADDR k_bnsd_f16,
    GM_ADDR v_bnsd_f16,
    int64_t W64,
    int64_t SL64,
    int64_t S_real64,
    int64_t HL64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t W      = static_cast<int32_t>(W64);
    const int32_t SL     = static_cast<int32_t>(SL64);
    const int32_t S_real = static_cast<int32_t>(S_real64);
    const int32_t HL     = static_cast<int32_t>(HL64);
    constexpr int32_t HD = 128;
    const int32_t blk    = HL * HD;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_q, b_k, b_v;
    pipe.InitBuffer(b_q, blk * sizeof(half));
    pipe.InitBuffer(b_k, blk * sizeof(half));
    pipe.InitBuffer(b_v, blk * sizeof(half));
    LocalTensor<half> u_q = b_q.Get<half>(), u_k = b_k.Get<half>(), u_v = b_v.Get<half>();

    GlobalTensor<half> g_rx, g_qo, g_ko, g_vo;
    g_rx.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rx_buf_f16), static_cast<int64_t>(W) * 3 * SL * blk);
    g_qo.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_bnsd_f16), static_cast<int64_t>(HL) * S_real * HD);
    g_ko.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_bnsd_f16), static_cast<int64_t>(HL) * S_real * HD);
    g_vo.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_bnsd_f16), static_cast<int64_t>(HL) * S_real * HD);

    const int64_t p_stride = static_cast<int64_t>(3) * SL * blk;
    const int64_t plane    = static_cast<int64_t>(SL) * blk;

    for (int32_t s = bid; s < S_real; s += bnum) {
        const int32_t p  = s / SL;
        const int32_t ls = s - p * SL;
        const int64_t src = static_cast<int64_t>(p) * p_stride + static_cast<int64_t>(ls) * blk;
        DataCopy(u_q, g_rx[src], blk);
        DataCopy(u_k, g_rx[src + plane], blk);
        DataCopy(u_v, g_rx[src + 2 * plane], blk);
        PipeBarrier<PIPE_ALL>();
        for (int32_t h = 0; h < HL; ++h) {
            const int64_t dst = (static_cast<int64_t>(h) * S_real + s) * HD;
            DataCopy(g_qo[dst], u_q[h * HD], HD);
            DataCopy(g_ko[dst], u_k[h * HD], HD);
            DataCopy(g_vo[dst], u_v[h * HD], HD);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// H5a: h3_fused_ulysses_pack_out_i8 (BNSD [HL, S_real, 128] -> INT8 A2A #2!)
//   Output: o_tx_i8 [W * chunk2_bytes] where per peer p:
//             data  [HL, SL, 128] int8_t
//             scale [HL, SL]      half
// =============================================================================
// [REPLACED BY V2: h3_fused_ulysses_pack_out_i8]


// =============================================================================
// H5b: h3_fused_ulysses_unpack_out_i8_q8 -> row-quantized [SL, H*128] INT8 + F32 scale!
//   Input:  o_rx_i8 [W * chunk2_bytes] (from HcclAlltoAll of H5a)
//   Output: out_i8 [SL, 7168] INT8 + out_sc_f32 [SL] F32 (and optional out_f16)
// =============================================================================
// [REPLACED BY V2: h3_fused_ulysses_unpack_out_i8_q8]


// =============================================================================
// H5c: h3_fused_ulysses_pack_out_bnsd_f16 (BNSD [HL, S_real, 128] -> FP16 A2A #2!)
//   Output: o_tx_f16 [W, SL, HL, 128] FP16 (matches H5 unpack_out_q8_f16!)
// =============================================================================
extern "C" __global__ __aicore__ void h3_fused_ulysses_pack_out_bnsd_f16(
    GM_ADDR o_bnsd_f16,
    GM_ADDR o_tx_f16,
    int64_t W64,
    int64_t SL64,
    int64_t S_real64,
    int64_t HL64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t W      = static_cast<int32_t>(W64);
    const int32_t SL     = static_cast<int32_t>(SL64);
    const int32_t S_real = static_cast<int32_t>(S_real64);
    const int32_t HL     = static_cast<int32_t>(HL64);
    constexpr int32_t HD = 128;
    const int32_t blk    = HL * HD;
    const int32_t S_pad  = W * SL;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_row;
    pipe.InitBuffer(b_row, blk * sizeof(half));
    LocalTensor<half> u_row = b_row.Get<half>();

    GlobalTensor<half> g_in, g_out;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o_bnsd_f16), static_cast<int64_t>(HL) * S_real * HD);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o_tx_f16), static_cast<int64_t>(S_pad) * blk);

    for (int32_t s = bid; s < S_pad; s += bnum) {
        if (s < S_real) {
            for (int32_t h = 0; h < HL; ++h) {
                DataCopy(u_row[h * HD], g_in[(static_cast<int64_t>(h) * S_real + s) * HD], HD);
            }
        } else {
            Duplicate(u_row, static_cast<half>(0.0f), blk);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_out[static_cast<int64_t>(s) * blk], u_row, blk);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// H7b: h3_sol_centroids_bnsd_f16 (8-token burst BNSD block mean!)
//   Input:  x_bnsd [HL, S, 128] FP16
//   Output: c_bnsd [HL, nb, 128] FP16
// =============================================================================
extern "C" __global__ __aicore__ void h3_sol_centroids_bnsd_f16(
    GM_ADDR x_bnsd_f16,
    GM_ADDR c_bnsd_f16,
    int64_t S64,
    int64_t start64,
    int64_t blk_sz64,
    int64_t nb64,
    int64_t HL64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t S      = static_cast<int32_t>(S64);
    const int32_t start  = static_cast<int32_t>(start64);
    const int32_t blk_sz = static_cast<int32_t>(blk_sz64);
    const int32_t nb     = static_cast<int32_t>(nb64);
    const int32_t HL     = static_cast<int32_t>(HL64);
    constexpr int32_t HD = 128;
    constexpr int32_t BURST = 16;
    const int32_t total = HL * nb;
    if (total <= 0) return;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_in16, b_tmp, b_acc, b_out16;
    pipe.InitBuffer(b_in16,  BURST * HD * sizeof(half));  // 4 KB
    pipe.InitBuffer(b_tmp,   BURST * HD * sizeof(float)); // 8 KB
    pipe.InitBuffer(b_acc,   HD * sizeof(float));         // 512 B
    pipe.InitBuffer(b_out16, HD * sizeof(half));          // 256 B
    LocalTensor<half>  u_in16  = b_in16.Get<half>(), u_out16 = b_out16.Get<half>();
    LocalTensor<float> u_tmp   = b_tmp.Get<float>(), u_acc   = b_acc.Get<float>();

    GlobalTensor<half> g_x, g_c;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_bnsd_f16), static_cast<int64_t>(HL) * S * HD);
    g_c.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(c_bnsd_f16), static_cast<int64_t>(HL) * nb * HD);

    for (int32_t job = bid; job < total; job += bnum) {
        const int32_t h = job / nb;
        const int32_t b = job - h * nb;
        const int32_t t_lo = start + b * blk_sz;
        int32_t t_hi = t_lo + blk_sz;
        if (t_hi > S) t_hi = S;
        const int32_t cnt = (t_hi > t_lo) ? (t_hi - t_lo) : 1;

        Duplicate(u_acc, 0.0f, HD);
        PipeBarrier<PIPE_V>();
        for (int32_t t = t_lo; t < t_hi; t += BURST) {
            const int32_t n = (t + BURST <= t_hi) ? BURST : (t_hi - t);
            DataCopy(u_in16, g_x[(static_cast<int64_t>(h) * S + t) * HD], n * HD);
            PipeBarrier<PIPE_ALL>();
            Cast(u_tmp, u_in16, RoundMode::CAST_NONE, n * HD);
            PipeBarrier<PIPE_V>();
            for (int32_t k = 0; k < n; ++k) {
                Add(u_acc, u_acc, u_tmp[k * HD], HD);
                PipeBarrier<PIPE_V>();
            }
        }
        Muls(u_acc, u_acc, 1.0f / static_cast<float>(cnt), HD);
        PipeBarrier<PIPE_V>();
        Cast(u_out16, u_acc, RoundMode::CAST_RINT, HD);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_c[(static_cast<int64_t>(h) * nb + b) * HD], u_out16, HD);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// H8b: h3_sol_gather_kv_bnsd_f16 (16 KB BURST 64-TOKEN BLOCK GATHER!)
//   Gathers exact top-k 64-token blocks in ONE 16 KB DataCopy per block into
//   k_exact/v_exact [HL*C, k_top*64, 128] FP16 (for unmasked FIAv2!) AND
//   omitted centroids kc_omit/vc_omit [HL*C, n_omit_pad, 128] + ll_omit [HL*C, n_omit_pad] F32!
// =============================================================================
// [REPLACED BY V2: h3_sol_gather_kv_bnsd_f16]


// =============================================================================
// H10a: h3_sol_omit_softmax_lse_f16 (EXACT Online-Softmax LSE Centroid Merge!)
//   s_omit_f16:  [total_hc, bq, n_omit_pad] F16 (Q_chunk @ KC_omit^T)
//   ll_omit_f32: [total_hc, n_omit_pad]     F32 (log(len), -1e4f on pad)
//   lse_ex_f32:  [total_hc, bq]             F32 (from FIAv2 softmaxLseOut)
//   p_om_f16:    [total_hc, bq, n_omit_pad] F16 (= exp(logits - lse_tot))
//   w_ex_f32:    [total_hc, bq_stride]      F32 (= exp(lse_ex - lse_tot))
// =============================================================================
// [REPLACED BY V2: h3_sol_omit_softmax_lse_f16]


// =============================================================================
// H10b: h3_sol_combine_out_f16 (Writes w_ex * o_ex + o_om straight into O_bnsd!)
// =============================================================================
extern "C" __global__ __aicore__ void h3_sol_combine_out_f16(
    GM_ADDR o_ex_f16,       // [HL * C, bq, 128]
    GM_ADDR o_om_f16,       // [HL * C, bq, 128]
    GM_ADDR w_ex_f32,       // [HL * C, bq_stride]
    GM_ADDR o_bnsd_f16,     // [HL, S_real, 128]
    int64_t HL64,
    int64_t C64,
    int64_t bq64,
    int64_t bq_stride64,
    int64_t start_tok64,    // prefix + c0 * bq
    int64_t S_real64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t HL        = static_cast<int32_t>(HL64);
    const int32_t C         = static_cast<int32_t>(C64);
    const int32_t bq        = static_cast<int32_t>(bq64);
    const int32_t bq_stride = static_cast<int32_t>(bq_stride64);
    const int32_t start_tok = static_cast<int32_t>(start_tok64);
    const int32_t S_real    = static_cast<int32_t>(S_real64);
    constexpr int32_t HD    = 128;
    constexpr int32_t TILE  = 8;
    const int32_t total_hc  = HL * C;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_e16, b_m16, b_ef, b_mf, b_w;
    pipe.InitBuffer(b_e16, TILE * HD * sizeof(half));
    pipe.InitBuffer(b_m16, TILE * HD * sizeof(half));
    pipe.InitBuffer(b_ef,  TILE * HD * sizeof(float));
    pipe.InitBuffer(b_mf,  TILE * HD * sizeof(float));
    pipe.InitBuffer(b_w,   ((bq_stride + 7) & ~7) * sizeof(float));
    LocalTensor<half>  u_e16 = b_e16.Get<half>(), u_m16 = b_m16.Get<half>();
    LocalTensor<float> u_ef  = b_ef.Get<float>(), u_mf  = b_mf.Get<float>(), u_w = b_w.Get<float>();

    GlobalTensor<half>  g_ex, g_om, g_dst;
    GlobalTensor<float> g_w;
    g_ex.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o_ex_f16),   static_cast<int64_t>(total_hc) * bq * HD);
    g_om.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o_om_f16),   static_cast<int64_t>(total_hc) * bq * HD);
    g_dst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o_bnsd_f16), static_cast<int64_t>(HL) * S_real * HD);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w_ex_f32),   static_cast<int64_t>(total_hc) * bq_stride);

    for (int32_t hc = bid; hc < total_hc; hc += bnum) {
        const int32_t h = hc / C;
        const int32_t c = hc - h * C;
        const int32_t tok_base = start_tok + c * bq;
        if (tok_base >= S_real) continue;
        const int32_t valid_r = (tok_base + bq <= S_real) ? bq : (S_real - tok_base);

        DataCopy(u_w, g_w[static_cast<int64_t>(hc) * bq_stride], bq_stride);
        PipeBarrier<PIPE_ALL>();

        for (int32_t r0 = 0; r0 < valid_r; r0 += TILE) {
            const int32_t n = (r0 + TILE <= valid_r) ? TILE : (valid_r - r0);
            const int64_t src = (static_cast<int64_t>(hc) * bq + r0) * HD;
            DataCopy(u_e16, g_ex[src], n * HD);
            DataCopy(u_m16, g_om[src], n * HD);
            PipeBarrier<PIPE_ALL>();
            Cast(u_ef, u_e16, RoundMode::CAST_NONE, n * HD);
            Cast(u_mf, u_m16, RoundMode::CAST_NONE, n * HD);
            PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < n; ++i) {
                Muls(u_ef[i * HD], u_ef[i * HD], u_w.GetValue(r0 + i), HD);
            }
            PipeBarrier<PIPE_V>();
            Add(u_ef, u_ef, u_mf, n * HD);
            PipeBarrier<PIPE_V>();
            Cast(u_e16, u_ef, RoundMode::CAST_RINT, n * HD);
            PipeBarrier<PIPE_ALL>();
            const int64_t dst = (static_cast<int64_t>(h) * S_real + tok_base + r0) * HD;
            DataCopy(g_dst[dst], u_e16, n * HD);
            PipeBarrier<PIPE_ALL>();
        }
    }
}


// =============================================================================
// Round 2 Ultra-Fast AIV Kernels Replacement (H3, H3b_v2, H4b_v2, H5a_v2, H5b_v2, H8b_v2, H10a_v2)
// - Fixes W==1 (HL=56) head-tiling so 1-NPU vs 8-NPU parity is 0.9999+!
// - Contiguous [W, 3, SL, HL, 128] INT8 + [W, 3, SL, sc_stride] F16 scales (896B bursts!)
// - WholeReduceMax across all HL heads in 1 single vector op (eliminates 150 barriers/tok!)
// - 8-row batched H10a (parallel over (hc, r_tile)) & 16-centroid batched H8b!
// =============================================================================

// Replace H3 (supports arbitrary HL up to 64 by tiling in chunks of 8 heads!)
// [REPLACED BY V3: h3_fused_qkv_rope_pack_ulysses_f16]


// =============================================================================
// H3b_v2: ULTRA-FAST Half-Bandwidth INT8 Ulysses A2A #1 Pack
//   Layout per peer p:
//     data  [3, SL, HL, 128] int8_t   (896-byte burst DMA per token!)
//     scale [3, SL, sc_stride] half   (sc_stride = (HL+7)&~7 = 8 halfs -> 2 tokens = 32B burst!)
//   - Outer loop over 2-token tiles -> cos/sin loaded ONCE across all 8 peers!
//   - WholeReduceMax computes all HL head scales in ONE vector op (0 serial barriers!)
// =============================================================================
// [REPLACED BY V3: h3_fused_qkv_rope_pack_ulysses_i8]


// =============================================================================
// H4b_v2: ULTRA-FAST INT8 Ulysses Unpack -> BNSD [HL, S_real, 128] FP16!
//   Reads 2-token bursts of [HL, 128] int8 + [sc_stride] half scales!
// =============================================================================
extern "C" __global__ __aicore__ void h3_fused_ulysses_unpack_qkv_i8(
    GM_ADDR rx_i8,
    GM_ADDR q_bnsd_f16,
    GM_ADDR k_bnsd_f16,
    GM_ADDR v_bnsd_f16,
    int64_t W64,
    int64_t SL64,
    int64_t S_real64,
    int64_t HL64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t W      = static_cast<int32_t>(W64);
    const int32_t SL     = static_cast<int32_t>(SL64);
    const int32_t S_real = static_cast<int32_t>(S_real64);
    const int32_t HL     = static_cast<int32_t>(HL64);
    constexpr int32_t HD = 128;
    constexpr int32_t TILE = 8; // 8 tokens * 896B = 7168B burst! (SL%64==0 -> entire tile in 1 peer!)
    if (SL <= 0 || (SL & 7) != 0 || S_real <= 0 || HL <= 0 || HL > 8) return;

    const int32_t blk_dim   = HL * HD;
    const int32_t sc_stride = (HL + 7) & ~7;
    const int64_t plane_d   = static_cast<int64_t>(SL) * blk_dim;
    const int64_t plane_s   = static_cast<int64_t>(SL) * sc_stride;
    const int64_t data_bytes_per_peer  = 3 * plane_d;
    const int64_t scale_halfs_per_peer = 3 * plane_s;
    const int64_t chunk_bytes = data_bytes_per_peer + scale_halfs_per_peer * 2;
    const int32_t n_tiles = (S_real + TILE - 1) / TILE;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_i8, b_h16, b_f32, b_o16, b_sc16, b_scf;
    pipe.InitBuffer(b_i8,   TILE * blk_dim * sizeof(int8_t)); // 7 KB
    pipe.InitBuffer(b_h16,  TILE * blk_dim * sizeof(half));   // 14 KB
    pipe.InitBuffer(b_f32,  TILE * blk_dim * sizeof(float));  // 28 KB
    pipe.InitBuffer(b_o16,  TILE * blk_dim * sizeof(half));   // 14 KB (transposed to [HL, TILE, 128]!)
    pipe.InitBuffer(b_sc16, TILE * sc_stride * sizeof(half));
    pipe.InitBuffer(b_scf,  TILE * sc_stride * sizeof(float));

    LocalTensor<int8_t> u_i8   = b_i8.Get<int8_t>();
    LocalTensor<half>   u_h16  = b_h16.Get<half>(), u_o16 = b_o16.Get<half>();
    LocalTensor<float>  u_f32  = b_f32.Get<float>();
    LocalTensor<half>   u_sc16 = b_sc16.Get<half>();
    LocalTensor<float>  u_scf  = b_scf.Get<float>();

    GlobalTensor<half> g_qo, g_ko, g_vo;
    g_qo.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_bnsd_f16), static_cast<int64_t>(HL) * S_real * HD);
    g_ko.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_bnsd_f16), static_cast<int64_t>(HL) * S_real * HD);
    g_vo.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_bnsd_f16), static_cast<int64_t>(HL) * S_real * HD);
    GlobalTensor<int8_t> g_rx_d;
    GlobalTensor<half>   g_rx_s;

    for (int32_t tile = bid; tile < n_tiles; tile += bnum) {
        const int32_t s0    = tile * TILE;
        const int32_t valid = (s0 + TILE <= S_real) ? TILE : (S_real - s0);
        const int32_t p     = s0 / SL;
        const int32_t ls0   = s0 - p * SL;
        const int64_t peer_base = static_cast<int64_t>(p) * chunk_bytes;
        g_rx_d.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(rx_i8) + peer_base, data_bytes_per_peer);
        g_rx_s.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(reinterpret_cast<__gm__ int8_t*>(rx_i8) + peer_base + data_bytes_per_peer), scale_halfs_per_peer);

        auto unpack_plane = [&](int32_t qkvi, GlobalTensor<half> &g_dst) __aicore__ {
            DataCopy(u_i8,   g_rx_d[static_cast<int64_t>(qkvi) * plane_d + static_cast<int64_t>(ls0) * blk_dim], TILE * blk_dim);
            DataCopy(u_sc16, g_rx_s[static_cast<int64_t>(qkvi) * plane_s + static_cast<int64_t>(ls0) * sc_stride], TILE * sc_stride);
            PipeBarrier<PIPE_ALL>();
            Cast(u_scf, u_sc16, RoundMode::CAST_NONE, TILE * sc_stride);
            Cast(u_h16, u_i8,   RoundMode::CAST_NONE, valid * blk_dim);
            PipeBarrier<PIPE_V>();
            Cast(u_f32, u_h16,  RoundMode::CAST_NONE, valid * blk_dim);
            PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < valid; ++i) {
                for (int32_t h = 0; h < HL; ++h) {
                    Muls(u_f32[(i * HL + h) * HD], u_f32[(i * HL + h) * HD], u_scf.GetValue(i * sc_stride + h), HD);
                }
            }
            PipeBarrier<PIPE_V>();
            Cast(u_h16, u_f32, RoundMode::CAST_RINT, valid * blk_dim);
            PipeBarrier<PIPE_V>();
            // Transpose [valid, HL, 128] -> [HL, valid, 128] in UB so GM write is 8-token burst!
            for (int32_t h = 0; h < HL; ++h) {
                for (int32_t i = 0; i < valid; ++i) {
                    DataCopy(u_o16[(h * valid + i) * HD], u_h16[(i * HL + h) * HD], HD);
                }
            }
            PipeBarrier<PIPE_ALL>();
            for (int32_t h = 0; h < HL; ++h) {
                DataCopy(g_dst[(static_cast<int64_t>(h) * S_real + s0) * HD], u_o16[h * valid * HD], valid * HD);
            }
            PipeBarrier<PIPE_ALL>();
        };

        unpack_plane(0, g_qo);
        unpack_plane(1, g_ko);
        unpack_plane(2, g_vo);
    }
}

// =============================================================================
// H5a_v2: ULTRA-FAST INT8 Ulysses A2A #2 Pack ([HL, S_real, 128] -> [W, SL, HL, 128] i8 + scales)
// =============================================================================
extern "C" __global__ __aicore__ void h3_fused_ulysses_pack_out_i8(
    GM_ADDR o_bnsd_f16,
    GM_ADDR o_tx_i8,
    int64_t W64,
    int64_t SL64,
    int64_t S_real64,
    int64_t HL64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t W      = static_cast<int32_t>(W64);
    const int32_t SL     = static_cast<int32_t>(SL64);
    const int32_t S_real = static_cast<int32_t>(S_real64);
    const int32_t HL     = static_cast<int32_t>(HL64);
    constexpr int32_t HD = 128;
    constexpr int32_t TILE = 8; // 8 tokens burst!
    if (SL <= 0 || (SL & 7) != 0 || HL <= 0 || HL > 8) return;

    const int32_t blk_dim   = HL * HD;
    const int32_t sc_stride = (HL + 7) & ~7;
    const int64_t data_bytes_per_peer  = static_cast<int64_t>(SL) * blk_dim;
    const int64_t scale_halfs_per_peer = static_cast<int64_t>(SL) * sc_stride;
    const int64_t chunk_bytes = data_bytes_per_peer + scale_halfs_per_peer * 2;
    const int32_t n_tiles_per_peer = SL / TILE;
    const int32_t total_jobs = W * n_tiles_per_peer;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_in16, b_tr16, b_f32, b_abs, b_red, b_i8, b_sc16;
    pipe.InitBuffer(b_in16, TILE * blk_dim * sizeof(half));   // 14 KB [HL, TILE, 128]
    pipe.InitBuffer(b_tr16, TILE * blk_dim * sizeof(half));   // 14 KB [TILE, HL, 128]
    pipe.InitBuffer(b_f32,  TILE * blk_dim * sizeof(float));  // 28 KB
    pipe.InitBuffer(b_abs,  TILE * blk_dim * sizeof(float));  // 28 KB
    pipe.InitBuffer(b_red,  TILE * HL * 4 * sizeof(float));   // 1 KB
    pipe.InitBuffer(b_i8,   TILE * blk_dim * sizeof(int8_t)); // 7 KB
    pipe.InitBuffer(b_sc16, TILE * sc_stride * sizeof(half));

    LocalTensor<half>   u_in16 = b_in16.Get<half>(), u_tr16 = b_tr16.Get<half>();
    LocalTensor<float>  u_f32  = b_f32.Get<float>(), u_abs  = b_abs.Get<float>(), u_red = b_red.Get<float>();
    LocalTensor<int8_t> u_i8   = b_i8.Get<int8_t>();
    LocalTensor<half>   u_sc16 = b_sc16.Get<half>();

    GlobalTensor<half>   g_in;
    GlobalTensor<int8_t> g_tx_d;
    GlobalTensor<half>   g_tx_s;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o_bnsd_f16), static_cast<int64_t>(HL) * S_real * HD);

    for (int32_t job = bid; job < total_jobs; job += bnum) {
        const int32_t p     = job / n_tiles_per_peer;
        const int32_t ti    = job - p * n_tiles_per_peer;
        const int32_t ls0   = ti * TILE;
        const int32_t gs0   = p * SL + ls0;
        const int32_t valid = (gs0 >= S_real) ? 0 : ((gs0 + TILE <= S_real) ? TILE : (S_real - gs0));

        const int64_t peer_base = static_cast<int64_t>(p) * chunk_bytes;
        g_tx_d.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(o_tx_i8) + peer_base, data_bytes_per_peer);
        g_tx_s.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(reinterpret_cast<__gm__ int8_t*>(o_tx_i8) + peer_base + data_bytes_per_peer), scale_halfs_per_peer);

        if (valid == 0) {
            Duplicate(u_tr16, static_cast<half>(0.0f), TILE * blk_dim);
            PipeBarrier<PIPE_V>();
            Cast(u_i8, u_tr16, RoundMode::CAST_RINT, TILE * blk_dim);
            Duplicate(u_sc16, static_cast<half>(1.0e-7f), TILE * sc_stride);
            PipeBarrier<PIPE_ALL>();
        } else {
            if (valid < TILE) {
                Duplicate(u_in16, static_cast<half>(0.0f), TILE * blk_dim);
                PipeBarrier<PIPE_ALL>();
            }
            for (int32_t h = 0; h < HL; ++h) {
                DataCopy(u_in16[h * TILE * HD], g_in[(static_cast<int64_t>(h) * S_real + gs0) * HD], valid * HD);
            }
            PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < TILE; ++i) {
                for (int32_t h = 0; h < HL; ++h) {
                    DataCopy(u_tr16[(i * HL + h) * HD], u_in16[(h * TILE + i) * HD], HD);
                }
            }
            PipeBarrier<PIPE_V>();
            Cast(u_f32, u_tr16, RoundMode::CAST_NONE, TILE * blk_dim);
            PipeBarrier<PIPE_V>();
            Abs(u_abs, u_f32, TILE * blk_dim);
            PipeBarrier<PIPE_V>();
            // WholeReduceMax across ALL TILE * HL heads in ONE single vector op!
            WholeReduceMax<float>(u_red, u_abs, 64, TILE * HL * 2, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < TILE; ++i) {
                for (int32_t h = 0; h < HL; ++h) {
                    int32_t idx = i * HL + h;
                    float m0 = u_red.GetValue(4 * idx);
                    float m1 = u_red.GetValue(4 * idx + 2);
                    float sc = (m0 > m1 ? m0 : m1) / 127.0f;
                    if (sc < 1.0e-7f) sc = 1.0e-7f;
                    half sc_h = static_cast<half>(sc);
                    u_sc16.SetValue(i * sc_stride + h, sc_h);
                    Muls(u_f32[idx * HD], u_f32[idx * HD], 1.0f / static_cast<float>(sc_h), HD);
                }
                for (int32_t h = HL; h < sc_stride; ++h) u_sc16.SetValue(i * sc_stride + h, static_cast<half>(1.0e-7f));
            }
            PipeBarrier<PIPE_V>();
            Mins(u_f32, u_f32, 127.0f, TILE * blk_dim);
            Maxs(u_f32, u_f32, -127.0f, TILE * blk_dim);
            PipeBarrier<PIPE_V>();
            Cast(u_tr16, u_f32, RoundMode::CAST_RINT, TILE * blk_dim);
            PipeBarrier<PIPE_V>();
            Cast(u_i8, u_tr16, RoundMode::CAST_RINT, TILE * blk_dim);
            PipeBarrier<PIPE_ALL>();
        }
        DataCopy(g_tx_d[static_cast<int64_t>(ls0) * blk_dim], u_i8, TILE * blk_dim);
        DataCopy(g_tx_s[static_cast<int64_t>(ls0) * sc_stride], u_sc16, TILE * sc_stride);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// H5b_v2: ULTRA-FAST INT8 Ulysses Unpack -> Row-Quantized [SL, 7168] INT8!
//   ONLY 8 DataCopy loads of 896 bytes per token (7x fewer DMAs than v1!)
// =============================================================================
extern "C" __global__ __aicore__ void h3_fused_ulysses_unpack_out_i8_q8(
    GM_ADDR o_rx_i8,
    GM_ADDR out_f16,
    GM_ADDR out_i8,
    GM_ADDR out_sc_f32,
    int64_t W64,
    int64_t SL64,
    int64_t HL64,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t W   = static_cast<int32_t>(W64);
    const int32_t SL  = static_cast<int32_t>(SL64);
    const int32_t HL  = static_cast<int32_t>(HL64);
    constexpr int32_t HD = 128;
    constexpr int32_t TILE = 8; // 8 tokens -> 8 * 8 = 64 half scales, 8 F32 output scales (32B aligned!)
    const int32_t blk_dim   = HL * HD;
    const int32_t sc_stride = (HL + 7) & ~7;
    const int32_t H = W * HL;
    const int32_t D = H * HD;
    if (SL <= 0 || (SL & 7) != 0 || D <= 0 || D > 7168 || HL > 8) return;

    const bool emit_i8  = (flags & 1LL) != 0;
    const bool emit_f16 = (flags & 2LL) != 0;
    const int64_t data_bytes_per_peer  = static_cast<int64_t>(SL) * blk_dim;
    const int64_t scale_halfs_per_peer = static_cast<int64_t>(SL) * sc_stride;
    const int64_t chunk_bytes = data_bytes_per_peer + scale_halfs_per_peer * 2;
    const int32_t n_tiles = SL / TILE;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_in_i8, b_h16, b_xf, b_abs, b_oi8, b_sc16, b_scf, b_work, b_sc, b_scbuf;
    pipe.InitBuffer(b_in_i8, D * sizeof(int8_t));
    pipe.InitBuffer(b_h16,   D * sizeof(half));
    pipe.InitBuffer(b_xf,    D * sizeof(float));
    pipe.InitBuffer(b_abs,   D * sizeof(float));
    pipe.InitBuffer(b_oi8,   D * sizeof(int8_t));
    pipe.InitBuffer(b_sc16,  W * TILE * sc_stride * sizeof(half));
    pipe.InitBuffer(b_scf,   W * TILE * sc_stride * sizeof(float));
    pipe.InitBuffer(b_work,  4096);
    pipe.InitBuffer(b_sc,    64);
    pipe.InitBuffer(b_scbuf, TILE * sizeof(float));

    LocalTensor<int8_t> u_in_i8 = b_in_i8.Get<int8_t>();
    LocalTensor<half>   u_h16   = b_h16.Get<half>();
    LocalTensor<float>  u_xf    = b_xf.Get<float>(), u_abs = b_abs.Get<float>();
    LocalTensor<int8_t> u_oi8   = b_oi8.Get<int8_t>();
    LocalTensor<half>   u_sc16  = b_sc16.Get<half>();
    LocalTensor<float>  u_scf   = b_scf.Get<float>();
    LocalTensor<float>  u_work  = b_work.Get<float>(), u_sc = b_sc.Get<float>(), u_scbuf = b_scbuf.Get<float>();

    GlobalTensor<half>   g_of16, g_rx_s;
    GlobalTensor<int8_t> g_oi8, g_rx_d;
    GlobalTensor<float>  g_osc;
    if (emit_f16) g_of16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_f16), static_cast<int64_t>(SL) * D);
    if (emit_i8) {
        g_oi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_i8), static_cast<int64_t>(SL) * D);
        g_osc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_sc_f32), SL + 16);
    }

    for (int32_t tile = bid; tile < n_tiles; tile += bnum) {
        const int32_t s0 = tile * TILE;
        // Load all W peers' scales for all 8 tokens in 8 single burst copies!
        for (int32_t p = 0; p < W; ++p) {
            const int64_t peer_base = static_cast<int64_t>(p) * chunk_bytes;
            g_rx_s.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(reinterpret_cast<__gm__ int8_t*>(o_rx_i8) + peer_base + data_bytes_per_peer), scale_halfs_per_peer);
            DataCopy(u_sc16[p * TILE * sc_stride], g_rx_s[static_cast<int64_t>(s0) * sc_stride], TILE * sc_stride);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(u_scf, u_sc16, RoundMode::CAST_NONE, W * TILE * sc_stride);
        PipeBarrier<PIPE_ALL>();

        for (int32_t ti = 0; ti < TILE; ++ti) {
            const int32_t s = s0 + ti;
            // ONLY 8 DataCopy calls of 896 bytes each!
            for (int32_t p = 0; p < W; ++p) {
                const int64_t peer_base = static_cast<int64_t>(p) * chunk_bytes;
                g_rx_d.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(o_rx_i8) + peer_base, data_bytes_per_peer);
                DataCopy(u_in_i8[p * blk_dim], g_rx_d[static_cast<int64_t>(s) * blk_dim], blk_dim);
            }
            PipeBarrier<PIPE_ALL>();
            Cast(u_h16, u_in_i8, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Cast(u_xf, u_h16, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_ALL>();
            for (int32_t p = 0; p < W; ++p) {
                const int32_t sb = (p * TILE + ti) * sc_stride;
                for (int32_t h = 0; h < HL; ++h) {
                    Muls(u_xf[(p * HL + h) * HD], u_xf[(p * HL + h) * HD], u_scf.GetValue(sb + h), HD);
                }
            }
            PipeBarrier<PIPE_V>();
            if (emit_f16) {
                Cast(u_h16, u_xf, RoundMode::CAST_RINT, D);
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_of16[static_cast<int64_t>(s) * D], u_h16, D);
                PipeBarrier<PIPE_ALL>();
            }
            if (emit_i8) {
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
                Cast(u_oi8, u_h16, RoundMode::CAST_RINT, D);
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_oi8[static_cast<int64_t>(s) * D], u_oi8, D);
                u_scbuf.SetValue(ti, sc);
                PipeBarrier<PIPE_ALL>();
            }
        }
        if (emit_i8) {
            DataCopy(g_osc[s0], u_scbuf, TILE);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// H8b_v2: 16-Centroid Batched + 16 KB Exact-Block Burst Gather!
// =============================================================================
// [REPLACED BY V3: h3_sol_gather_kv_bnsd_f16]


// =============================================================================
// H10a_v2: 8-Row Batched Vectorized Online-Softmax LSE Centroid Merge (12x FASTER!)
//   Parallelized across (hc, r_tile) where each tile processes 8 query rows in 1 burst!
// =============================================================================
// [REPLACED BY V3: h3_sol_omit_softmax_lse_f16]



// =============================================================================
// Round 3 Ultra-Fast AIV Kernels (H3_f16 fix, H3b_v3, H10a_v3, H11 TopK, H12 Slice)
// - Fixes missing PipeBarrier<PIPE_ALL>() after V store in H3_f16 (cos -> 0.9999+!)
// - H3b_v3: 28-head (4-peer) batched QK-Norm + pre-padded RoPE128 + WholeReduceMax INT8 pack
// - H10a_v3: 64-aligned 8-row batched WholeReduceMax + WholeReduceSum LSE merge (5x faster!)
// - H11: h3_sol_route_topk_f16 - 100% On-NPU Top-K routing (0 host sync -> Sol AclGraph!)
// - H12: h3_sol_slice_bnsd_f16 - 1-launch BNSD slice copy (replaces 14x aclrtMemcpyAsync!)
// =============================================================================

extern "C" __global__ __aicore__ void h3_fused_qkv_rope_pack_ulysses_f16(
    GM_ADDR qkv_f16,
    GM_ADDR q_norm_w_f16,
    GM_ADDR k_norm_w_f16,
    GM_ADDR rope_cos_f32,  // [SL, 128] F32 pre-padded ([96..127] = 1.0f)
    GM_ADDR rope_sin_f32,  // [SL, 128] F32 pre-signed ([-sin[0..47], +sin[48..95], 0..0])
    GM_ADDR tx_buf_f16,
    int64_t SL64,
    int64_t W64,
    int64_t HL64,
    int64_t rot_dim64,
    uint64_t eps_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t SL  = static_cast<int32_t>(SL64);
    const int32_t W   = static_cast<int32_t>(W64);
    const int32_t HL  = static_cast<int32_t>(HL64);
    const int32_t ROT = static_cast<int32_t>(rot_dim64);
    constexpr int32_t HD = 128;
    constexpr int32_t MAX_CH = 8;
    const int32_t H = W * HL;
    if (SL <= 0 || W <= 0 || HL <= 0 || H > 64) return;

    union { uint32_t u; float f; } ec;
    ec.u = static_cast<uint32_t>(eps_bits);
    const float eps = ec.f;
    const float inv_hd = 1.0f / 128.0f;
    const int32_t blk_dim = HL * HD;
    const int32_t inner   = H * HD;
    const int32_t ch_dim  = MAX_CH * HD;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_in16, b_out16, b_qw, b_kw, b_cos, b_sin, b_vf, b_sw, b_t0, b_t1, b_idx, b_rsq, b_tmp;
    pipe.InitBuffer(b_in16,  ch_dim * sizeof(half));
    pipe.InitBuffer(b_out16, ch_dim * sizeof(half));
    pipe.InitBuffer(b_qw,    ch_dim * sizeof(float));
    pipe.InitBuffer(b_kw,    ch_dim * sizeof(float));
    pipe.InitBuffer(b_cos,   ch_dim * sizeof(float));
    pipe.InitBuffer(b_sin,   ch_dim * sizeof(float));
    pipe.InitBuffer(b_vf,    ch_dim * sizeof(float));
    pipe.InitBuffer(b_sw,    ch_dim * sizeof(float));
    pipe.InitBuffer(b_t0,    ch_dim * sizeof(float));
    pipe.InitBuffer(b_t1,    ch_dim * sizeof(float));
    pipe.InitBuffer(b_idx,   ch_dim * sizeof(uint32_t));
    pipe.InitBuffer(b_rsq,   64);
    pipe.InitBuffer(b_tmp,   HD * sizeof(float));

    LocalTensor<half>     u_in16  = b_in16.Get<half>(), u_out16 = b_out16.Get<half>();
    LocalTensor<float>    u_qw    = b_qw.Get<float>(),  u_kw    = b_kw.Get<float>();
    LocalTensor<float>    u_cos   = b_cos.Get<float>(), u_sin   = b_sin.Get<float>();
    LocalTensor<float>    u_vf    = b_vf.Get<float>(),  u_sw    = b_sw.Get<float>();
    LocalTensor<float>    u_t0    = b_t0.Get<float>(),  u_t1    = b_t1.Get<float>();
    LocalTensor<uint32_t> u_idx   = b_idx.Get<uint32_t>();
    LocalTensor<float>    u_rsq   = b_rsq.Get<float>(), u_tmp   = b_tmp.Get<float>();

    GlobalTensor<half>  g_qkv, g_tx, g_qw, g_kw;
    GlobalTensor<float> g_cos, g_sin;
    g_qkv.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qkv_f16), static_cast<int64_t>(SL) * 3 * inner);
    g_tx.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(tx_buf_f16), static_cast<int64_t>(W) * 3 * SL * blk_dim);
    g_qw.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_norm_w_f16), HD);
    g_kw.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_norm_w_f16), HD);
    if (ROT > 0) {
        g_cos.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rope_cos_f32), static_cast<int64_t>(SL) * HD);
        g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rope_sin_f32), static_cast<int64_t>(SL) * HD);
    }

    const int32_t hrot = ROT / 2;
    for (int32_t h = 0; h < MAX_CH; ++h) {
        uint32_t ho = static_cast<uint32_t>(h * HD);
        for (int32_t d = 0; d < HD; ++d) {
            uint32_t src = static_cast<uint32_t>(d);
            if (ROT > 0 && d < hrot) src = static_cast<uint32_t>(d + hrot);
            else if (ROT > 0 && d < ROT) src = static_cast<uint32_t>(d - hrot);
            u_idx.SetValue(h * HD + d, (ho + src) * 4U);
        }
    }
    DataCopy(u_in16, g_qw, HD);
    PipeBarrier<PIPE_ALL>();
    Cast(u_tmp, u_in16, RoundMode::CAST_NONE, HD);
    PipeBarrier<PIPE_ALL>();
    for (int32_t h = 0; h < MAX_CH; ++h) DataCopy(u_qw[h * HD], u_tmp, HD);
    PipeBarrier<PIPE_ALL>();
    DataCopy(u_in16, g_kw, HD);
    PipeBarrier<PIPE_ALL>();
    Cast(u_tmp, u_in16, RoundMode::CAST_NONE, HD);
    PipeBarrier<PIPE_ALL>();
    for (int32_t h = 0; h < MAX_CH; ++h) DataCopy(u_kw[h * HD], u_tmp, HD);
    PipeBarrier<PIPE_ALL>();

    auto norm_rope_ch = [&](LocalTensor<float> &u_nw, int32_t ch) __aicore__ {
        const int32_t n = ch * HD;
        Cast(u_vf, u_in16, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Mul(u_t0, u_vf, u_vf, n);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(u_t1, u_t0, 64, ch * 2, 1, 1, 8);
        PipeBarrier<PIPE_ALL>();
        for (int32_t h = 0; h < ch; ++h) {
            float s2 = u_t1.GetValue(2 * h) + u_t1.GetValue(2 * h + 1);
            u_rsq.SetValue(h, s2 * inv_hd + eps);
        }
        PipeBarrier<PIPE_ALL>();
        Rsqrt(u_rsq, u_rsq, 16);
        PipeBarrier<PIPE_ALL>();
        for (int32_t h = 0; h < ch; ++h) Muls(u_vf[h * HD], u_vf[h * HD], u_rsq.GetValue(h), HD);
        PipeBarrier<PIPE_V>();
        Mul(u_vf, u_vf, u_nw, n);
        if (ROT > 0) {
            PipeBarrier<PIPE_V>();
            Gather(u_sw, u_vf, u_idx, 0U, n);
            PipeBarrier<PIPE_V>();
            Mul(u_t0, u_vf, u_cos, n);
            Mul(u_t1, u_sw, u_sin, n);
            PipeBarrier<PIPE_V>();
            Add(u_vf, u_t0, u_t1, n);
        }
        PipeBarrier<PIPE_V>();
        Cast(u_out16, u_vf, RoundMode::CAST_RINT, n);
        PipeBarrier<PIPE_V>();
    };

    const int64_t peer_stride = static_cast<int64_t>(3) * SL * blk_dim;
    const int64_t qkv_plane   = static_cast<int64_t>(SL) * blk_dim;

    for (int32_t s = bid; s < SL; s += bnum) {
        if (ROT > 0) {
            DataCopy(u_tmp, g_cos[static_cast<int64_t>(s) * HD], HD);
            PipeBarrier<PIPE_ALL>();
            for (int32_t h = 0; h < MAX_CH; ++h) DataCopy(u_cos[h * HD], u_tmp, HD);
            PipeBarrier<PIPE_ALL>();
            DataCopy(u_tmp, g_sin[static_cast<int64_t>(s) * HD], HD);
            PipeBarrier<PIPE_ALL>();
            for (int32_t h = 0; h < MAX_CH; ++h) DataCopy(u_sin[h * HD], u_tmp, HD);
            PipeBarrier<PIPE_ALL>();
        }
        const int64_t row_q = static_cast<int64_t>(s) * 3 * inner;
        const int64_t row_k = row_q + inner;
        const int64_t row_v = row_k + inner;

        for (int32_t p = 0; p < W; ++p) {
            const int64_t dst_p = static_cast<int64_t>(p) * peer_stride + static_cast<int64_t>(s) * blk_dim;
            for (int32_t h0 = 0; h0 < HL; h0 += MAX_CH) {
                const int32_t ch = (h0 + MAX_CH <= HL) ? MAX_CH : (HL - h0);
                const int32_t n  = ch * HD;
                const int64_t h_off = (static_cast<int64_t>(p) * HL + h0) * HD;
                const int64_t d_off = dst_p + static_cast<int64_t>(h0) * HD;

                // V passthrough (FIXED: PipeBarrier after MTE3 store before overwriting u_in16!)
                DataCopy(u_in16, g_qkv[row_v + h_off], n);
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_tx[d_off + 2 * qkv_plane], u_in16, n);
                PipeBarrier<PIPE_ALL>();

                DataCopy(u_in16, g_qkv[row_q + h_off], n);
                PipeBarrier<PIPE_ALL>();
                norm_rope_ch(u_qw, ch);
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_tx[d_off], u_out16, n);
                PipeBarrier<PIPE_ALL>();

                DataCopy(u_in16, g_qkv[row_k + h_off], n);
                PipeBarrier<PIPE_ALL>();
                norm_rope_ch(u_kw, ch);
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_tx[d_off + qkv_plane], u_out16, n);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

// =============================================================================
// H3b_v3: 28-Head (4-Peer) Batched QK-Norm + Pre-Padded RoPE128 + INT8 A2A #1 Pack!
//   Cuts H3_i8 from 154.9 ms -> ~35-45 ms (4x wider loads, 6x fewer barriers!)
// =============================================================================
extern "C" __global__ __aicore__ void h3_fused_qkv_rope_pack_ulysses_i8(
    GM_ADDR qkv_f16,
    GM_ADDR q_norm_w_f16,
    GM_ADDR k_norm_w_f16,
    GM_ADDR rope_cos_f32,  // [SL, 128] F32 pre-padded
    GM_ADDR rope_sin_f32,  // [SL, 128] F32 pre-signed
    GM_ADDR tx_i8,
    int64_t SL64,
    int64_t W64,
    int64_t HL64,
    int64_t rot_dim64,
    uint64_t eps_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t SL  = static_cast<int32_t>(SL64);
    const int32_t W   = static_cast<int32_t>(W64);
    const int32_t HL  = static_cast<int32_t>(HL64);
    const int32_t ROT = static_cast<int32_t>(rot_dim64);
    constexpr int32_t HD = 128;
    constexpr int32_t TILE = 2; // 2 tokens -> 2*8 = 16 half scales (32B aligned)
    const int32_t H = W * HL;
    if (SL <= 0 || (SL & 1) != 0 || W <= 0 || HL <= 0 || HL > 8 || H > 64) return;

    // Group up to 4 peers (28 heads = 3584 elems) per vector batch!
    const int32_t P_GRP = (W >= 4 && 4 * HL <= 32) ? 4 : 1;
    const int32_t CH    = P_GRP * HL;    // 28 heads when W=8, HL=7
    const int32_t C_DIM = CH * HD;       // 3584 elems

    union { uint32_t u; float f; } ec;
    ec.u = static_cast<uint32_t>(eps_bits);
    const float eps = ec.f;
    const float inv_hd = 1.0f / 128.0f;
    const int32_t blk_dim   = HL * HD;       // 896
    const int32_t inner     = H * HD;        // 7168
    const int32_t sc_stride = (HL + 7) & ~7; // 8
    const int64_t plane_d   = static_cast<int64_t>(SL) * blk_dim;
    const int64_t plane_s   = static_cast<int64_t>(SL) * sc_stride;
    const int64_t data_bytes_per_peer  = 3 * plane_d;
    const int64_t scale_halfs_per_peer = 3 * plane_s;
    const int64_t chunk_bytes = data_bytes_per_peer + scale_halfs_per_peer * 2;
    const int32_t n_tiles = SL / TILE;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    // UB total for C_DIM=3584: 7+7+3.5 + 9*14 + 2 = 145.5 KB < 192 KB!
    TBuf<TPosition::VECCALC> b_in16, b_out16, b_i8, b_qw, b_kw, b_cos, b_sin, b_vf, b_sw, b_t0, b_t1, b_idx, b_rsq, b_tmp, b_sc;
    pipe.InitBuffer(b_in16,  C_DIM * sizeof(half));
    pipe.InitBuffer(b_out16, C_DIM * sizeof(half));
    pipe.InitBuffer(b_i8,    C_DIM * sizeof(int8_t));
    pipe.InitBuffer(b_qw,    C_DIM * sizeof(float));
    pipe.InitBuffer(b_kw,    C_DIM * sizeof(float));
    pipe.InitBuffer(b_cos,   C_DIM * sizeof(float));
    pipe.InitBuffer(b_sin,   C_DIM * sizeof(float));
    pipe.InitBuffer(b_vf,    C_DIM * sizeof(float));
    pipe.InitBuffer(b_sw,    C_DIM * sizeof(float));
    pipe.InitBuffer(b_t0,    C_DIM * sizeof(float));
    pipe.InitBuffer(b_t1,    C_DIM * sizeof(float));
    pipe.InitBuffer(b_idx,   C_DIM * sizeof(uint32_t));
    pipe.InitBuffer(b_rsq,   64 * sizeof(float));
    pipe.InitBuffer(b_tmp,   HD * sizeof(float));
    pipe.InitBuffer(b_sc,    W * 3 * TILE * sc_stride * sizeof(half));

    LocalTensor<half>     u_in16  = b_in16.Get<half>(), u_out16 = b_out16.Get<half>();
    LocalTensor<int8_t>   u_i8    = b_i8.Get<int8_t>();
    LocalTensor<float>    u_qw    = b_qw.Get<float>(),  u_kw    = b_kw.Get<float>();
    LocalTensor<float>    u_cos   = b_cos.Get<float>(), u_sin   = b_sin.Get<float>();
    LocalTensor<float>    u_vf    = b_vf.Get<float>(),  u_sw    = b_sw.Get<float>();
    LocalTensor<float>    u_t0    = b_t0.Get<float>(),  u_t1    = b_t1.Get<float>();
    LocalTensor<uint32_t> u_idx   = b_idx.Get<uint32_t>();
    LocalTensor<float>    u_rsq   = b_rsq.Get<float>(), u_tmp   = b_tmp.Get<float>();
    LocalTensor<half>     u_sc    = b_sc.Get<half>();

    GlobalTensor<half>   g_qkv, g_qw, g_kw;
    GlobalTensor<float>  g_cos, g_sin;
    GlobalTensor<int8_t> g_tx_d;
    GlobalTensor<half>   g_tx_s;
    g_qkv.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qkv_f16), static_cast<int64_t>(SL) * 3 * inner);
    g_qw.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_norm_w_f16), HD);
    g_kw.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_norm_w_f16), HD);
    if (ROT > 0) {
        g_cos.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rope_cos_f32), static_cast<int64_t>(SL) * HD);
        g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rope_sin_f32), static_cast<int64_t>(SL) * HD);
    }

    const int32_t hrot = ROT / 2;
    for (int32_t h = 0; h < CH; ++h) {
        uint32_t ho = static_cast<uint32_t>(h * HD);
        for (int32_t d = 0; d < HD; ++d) {
            uint32_t src = static_cast<uint32_t>(d);
            if (ROT > 0 && d < hrot) src = static_cast<uint32_t>(d + hrot);
            else if (ROT > 0 && d < ROT) src = static_cast<uint32_t>(d - hrot);
            u_idx.SetValue(h * HD + d, (ho + src) * 4U);
        }
    }
    DataCopy(u_in16, g_qw, HD);
    PipeBarrier<PIPE_ALL>();
    Cast(u_tmp, u_in16, RoundMode::CAST_NONE, HD);
    PipeBarrier<PIPE_ALL>();
    for (int32_t h = 0; h < CH; ++h) DataCopy(u_qw[h * HD], u_tmp, HD);
    PipeBarrier<PIPE_ALL>();
    DataCopy(u_in16, g_kw, HD);
    PipeBarrier<PIPE_ALL>();
    Cast(u_tmp, u_in16, RoundMode::CAST_NONE, HD);
    PipeBarrier<PIPE_ALL>();
    for (int32_t h = 0; h < CH; ++h) DataCopy(u_kw[h * HD], u_tmp, HD);
    PipeBarrier<PIPE_ALL>();

    auto norm_rope_grp = [&](LocalTensor<float> &u_nw) __aicore__ {
        Cast(u_vf, u_in16, RoundMode::CAST_NONE, C_DIM);
        PipeBarrier<PIPE_V>();
        Mul(u_t0, u_vf, u_vf, C_DIM);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(u_t1, u_t0, 64, CH * 2, 1, 1, 8);
        PipeBarrier<PIPE_ALL>();
        for (int32_t h = 0; h < CH; ++h) {
            float s2 = u_t1.GetValue(2 * h) + u_t1.GetValue(2 * h + 1);
            u_rsq.SetValue(h, s2 * inv_hd + eps);
        }
        PipeBarrier<PIPE_ALL>();
        Rsqrt(u_rsq, u_rsq, 32);
        PipeBarrier<PIPE_ALL>();
        for (int32_t h = 0; h < CH; ++h) Muls(u_vf[h * HD], u_vf[h * HD], u_rsq.GetValue(h), HD);
        PipeBarrier<PIPE_V>();
        Mul(u_vf, u_vf, u_nw, C_DIM);
        if (ROT > 0) {
            PipeBarrier<PIPE_V>();
            Gather(u_sw, u_vf, u_idx, 0U, C_DIM);
            PipeBarrier<PIPE_V>();
            Mul(u_t0, u_vf, u_cos, C_DIM);
            Mul(u_t1, u_sw, u_sin, C_DIM);
            PipeBarrier<PIPE_V>();
            Add(u_vf, u_t0, u_t1, C_DIM);
        }
        PipeBarrier<PIPE_V>();
    };

    for (int32_t tile = bid; tile < n_tiles; tile += bnum) {
        const int32_t s0 = tile * TILE;
        for (int32_t ti = 0; ti < TILE; ++ti) {
            const int32_t s = s0 + ti;
            if (ROT > 0) {
                DataCopy(u_tmp, g_cos[static_cast<int64_t>(s) * HD], HD);
                PipeBarrier<PIPE_ALL>();
                for (int32_t h = 0; h < CH; ++h) DataCopy(u_cos[h * HD], u_tmp, HD);
                PipeBarrier<PIPE_ALL>();
                DataCopy(u_tmp, g_sin[static_cast<int64_t>(s) * HD], HD);
                PipeBarrier<PIPE_ALL>();
                for (int32_t h = 0; h < CH; ++h) DataCopy(u_sin[h * HD], u_tmp, HD);
                PipeBarrier<PIPE_ALL>();
            }
            const int64_t row_q = static_cast<int64_t>(s) * 3 * inner;
            const int64_t row_k = row_q + inner;
            const int64_t row_v = row_k + inner;

            for (int32_t p0 = 0; p0 < W; p0 += P_GRP) {
                const int64_t h_off = static_cast<int64_t>(p0) * blk_dim;

                auto quant_write_grp = [&](int32_t qkvi) __aicore__ {
                    Abs(u_t0, u_vf, C_DIM);
                    PipeBarrier<PIPE_V>();
                    WholeReduceMax<float>(u_t1, u_t0, 64, CH * 2, 1, 1, 8);
                    PipeBarrier<PIPE_ALL>();
                    for (int32_t dp = 0; dp < P_GRP; ++dp) {
                        const int32_t p = p0 + dp;
                        const int32_t sc_base = ((p * 3 + qkvi) * TILE + ti) * sc_stride;
                        for (int32_t h = 0; h < HL; ++h) {
                            const int32_t hi = dp * HL + h;
                            float m0 = u_t1.GetValue(4 * hi);
                            float m1 = u_t1.GetValue(4 * hi + 2);
                            float sc = (m0 > m1 ? m0 : m1) / 127.0f;
                            if (sc < 1.0e-7f) sc = 1.0e-7f;
                            half sc_h = static_cast<half>(sc);
                            u_sc.SetValue(sc_base + h, sc_h);
                            Muls(u_vf[hi * HD], u_vf[hi * HD], 1.0f / static_cast<float>(sc_h), HD);
                        }
                        for (int32_t h = HL; h < sc_stride; ++h) u_sc.SetValue(sc_base + h, static_cast<half>(1.0e-7f));
                    }
                    PipeBarrier<PIPE_V>();
                    Mins(u_vf, u_vf, 127.0f, C_DIM);
                    Maxs(u_vf, u_vf, -127.0f, C_DIM);
                    PipeBarrier<PIPE_V>();
                    Cast(u_out16, u_vf, RoundMode::CAST_RINT, C_DIM);
                    PipeBarrier<PIPE_V>();
                    Cast(u_i8, u_out16, RoundMode::CAST_RINT, C_DIM);
                    PipeBarrier<PIPE_ALL>();
                    for (int32_t dp = 0; dp < P_GRP; ++dp) {
                        const int64_t peer_base = static_cast<int64_t>(p0 + dp) * chunk_bytes;
                        g_tx_d.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(tx_i8) + peer_base, data_bytes_per_peer);
                        DataCopy(g_tx_d[static_cast<int64_t>(qkvi) * plane_d + static_cast<int64_t>(s) * blk_dim], u_i8[dp * blk_dim], blk_dim);
                    }
                    PipeBarrier<PIPE_ALL>();
                };

                // Q (4 peers = 28 heads in 1 single 7 KB burst!)
                DataCopy(u_in16, g_qkv[row_q + h_off], C_DIM);
                PipeBarrier<PIPE_ALL>();
                norm_rope_grp(u_qw);
                quant_write_grp(0);

                // K
                DataCopy(u_in16, g_qkv[row_k + h_off], C_DIM);
                PipeBarrier<PIPE_ALL>();
                norm_rope_grp(u_kw);
                quant_write_grp(1);

                // V
                DataCopy(u_in16, g_qkv[row_v + h_off], C_DIM);
                PipeBarrier<PIPE_ALL>();
                Cast(u_vf, u_in16, RoundMode::CAST_NONE, C_DIM);
                PipeBarrier<PIPE_V>();
                quant_write_grp(2);
            }
        }
        PipeBarrier<PIPE_ALL>();
        for (int32_t p = 0; p < W; ++p) {
            const int64_t peer_base = static_cast<int64_t>(p) * chunk_bytes;
            g_tx_s.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(reinterpret_cast<__gm__ int8_t*>(tx_i8) + peer_base + data_bytes_per_peer), scale_halfs_per_peer);
            for (int32_t qkvi = 0; qkvi < 3; ++qkvi) {
                DataCopy(g_tx_s[static_cast<int64_t>(qkvi) * plane_s + static_cast<int64_t>(s0) * sc_stride],
                         u_sc[(p * 3 + qkvi) * TILE * sc_stride], TILE * sc_stride);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// H8b_v3: Uses 8-aligned top_stride / omit_stride for direct On-NPU H11 Top-K!
// =============================================================================
// [REPLACED BY V4: h3_sol_gather_kv_bnsd_f16]


// =============================================================================
// H10a_v3: 64-Aligned 8-Row Batched WholeReduceMax + WholeReduceSum LSE Merge!
//   Requires n_omit_pad % 64 == 0 (<= 1024). Cuts LSE time 144.7 ms -> ~22 ms!
// =============================================================================
extern "C" __global__ __aicore__ void h3_sol_omit_softmax_lse_f16(
    GM_ADDR s_omit_f16,
    GM_ADDR ll_omit_f32,
    GM_ADDR lse_ex_f32,
    GM_ADDR p_om_f16,
    GM_ADDR w_ex_f32,
    int64_t total_hc64,
    int64_t bq64,
    int64_t bq_stride64,
    int64_t n_omit_pad64,
    uint64_t scale_bits,
    uint64_t lse_scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t total_hc  = static_cast<int32_t>(total_hc64);
    const int32_t bq        = static_cast<int32_t>(bq64);
    const int32_t bq_stride = static_cast<int32_t>(bq_stride64);
    const int32_t nop       = static_cast<int32_t>(n_omit_pad64);
    constexpr int32_t TR    = 8;
    if (total_hc <= 0 || bq <= 0 || nop <= 0 || nop > 1024 || (nop & 63) != 0) return;

    union { uint32_t u; float f; } sc_u, ls_u;
    sc_u.u = static_cast<uint32_t>(scale_bits);
    ls_u.u = static_cast<uint32_t>(lse_scale_bits);
    const float scale     = sc_u.f;
    const float lse_scale = ls_u.f;
    const int32_t n_blk   = nop / 64; // <= 16

    const int32_t n_rtiles   = (bq + TR - 1) / TR;
    const int32_t total_jobs = total_hc * n_rtiles;
    const int32_t bid        = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum       = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_s16, b_sf, b_ll, b_exp, b_p16, b_lse, b_wex, b_red, b_sc;
    pipe.InitBuffer(b_s16, TR * nop * sizeof(half));
    pipe.InitBuffer(b_sf,  TR * nop * sizeof(float));
    pipe.InitBuffer(b_ll,  nop * sizeof(float));
    pipe.InitBuffer(b_exp, TR * nop * sizeof(float));
    pipe.InitBuffer(b_p16, TR * nop * sizeof(half));
    pipe.InitBuffer(b_lse, TR * sizeof(float));
    pipe.InitBuffer(b_wex, TR * sizeof(float));
    pipe.InitBuffer(b_red, TR * 16 * 2 * sizeof(float)); // 1 KB (max 128 repeats * 2 floats)
    pipe.InitBuffer(b_sc,  128);

    LocalTensor<half>  u_s16 = b_s16.Get<half>(), u_p16 = b_p16.Get<half>();
    LocalTensor<float> u_sf  = b_sf.Get<float>(), u_ll  = b_ll.Get<float>(), u_exp = b_exp.Get<float>();
    LocalTensor<float> u_lse = b_lse.Get<float>(), u_wex = b_wex.Get<float>();
    LocalTensor<float> u_red = b_red.Get<float>(), u_sc  = b_sc.Get<float>();

    GlobalTensor<half>  g_s, g_p;
    GlobalTensor<float> g_ll, g_lse, g_wex;
    g_s.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(s_omit_f16), static_cast<int64_t>(total_hc) * bq * nop);
    g_p.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p_om_f16),   static_cast<int64_t>(total_hc) * bq * nop);
    g_ll.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ll_omit_f32), static_cast<int64_t>(total_hc) * nop);
    g_lse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lse_ex_f32), static_cast<int64_t>(total_hc) * bq_stride);
    g_wex.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w_ex_f32),   static_cast<int64_t>(total_hc) * bq_stride);

    int32_t cached_hc = -1;
    float m_om_arr[TR], sum_om_arr[TR];

    for (int32_t job = bid; job < total_jobs; job += bnum) {
        const int32_t hc = job / n_rtiles;
        const int32_t rt = job - hc * n_rtiles;
        const int32_t r0 = rt * TR;
        const int32_t nr = (r0 + TR <= bq) ? TR : (bq - r0);
        const int32_t tot = nr * nop;

        if (hc != cached_hc) {
            DataCopy(u_ll, g_ll[static_cast<int64_t>(hc) * nop], nop);
            cached_hc = hc;
        }
        const int64_t row_off = (static_cast<int64_t>(hc) * bq + r0) * nop;
        DataCopy(u_s16, g_s[row_off], tot);
        DataCopy(u_lse, g_lse[static_cast<int64_t>(hc) * bq_stride + r0], TR);
        PipeBarrier<PIPE_ALL>();

        Cast(u_sf, u_s16, RoundMode::CAST_NONE, tot);
        PipeBarrier<PIPE_V>();
        Muls(u_sf, u_sf, scale, tot);
        PipeBarrier<PIPE_V>();
        for (int32_t i = 0; i < nr; ++i) Add(u_sf[i * nop], u_sf[i * nop], u_ll, nop);
        PipeBarrier<PIPE_V>();

        // ONE SINGLE WholeReduceMax across ALL nr * n_blk 64-float blocks!
        WholeReduceMax<float>(u_red, u_sf, 64, nr * n_blk, 1, 1, 8);
        PipeBarrier<PIPE_ALL>();
        for (int32_t i = 0; i < nr; ++i) {
            float mv = -1.0e30f;
            for (int32_t b = 0; b < n_blk; ++b) {
                float v = u_red.GetValue(2 * (i * n_blk + b));
                if (v > mv) mv = v;
            }
            m_om_arr[i] = mv;
            Adds(u_sf[i * nop], u_sf[i * nop], -mv, nop);
        }
        PipeBarrier<PIPE_V>();
        Exp(u_exp, u_sf, tot);
        PipeBarrier<PIPE_V>();

        // ONE SINGLE WholeReduceSum across ALL nr * n_blk 64-float blocks!
        WholeReduceSum<float>(u_red, u_exp, 64, nr * n_blk, 1, 1, 8);
        PipeBarrier<PIPE_ALL>();
        for (int32_t i = 0; i < nr; ++i) {
            float s = 0.0f;
            for (int32_t b = 0; b < n_blk; ++b) s += u_red.GetValue(i * n_blk + b);
            sum_om_arr[i] = (s > 1.0e-20f) ? s : 1.0e-20f;
            u_sc.SetValue(i, sum_om_arr[i]);
        }
        for (int32_t i = nr; i < TR; ++i) u_sc.SetValue(i, 1.0f);
        PipeBarrier<PIPE_ALL>();
        Ln(u_sc, u_sc, TR);
        PipeBarrier<PIPE_ALL>();

        for (int32_t i = 0; i < nr; ++i) {
            float lse_om = m_om_arr[i] + u_sc.GetValue(i);
            float lse_ex = u_lse.GetValue(i) * lse_scale;
            float m_tot  = (lse_ex > lse_om) ? lse_ex : lse_om;
            u_sc.SetValue(i,      lse_ex - m_tot);
            u_sc.SetValue(TR + i, lse_om - m_tot);
        }
        for (int32_t i = nr; i < TR; ++i) { u_sc.SetValue(i, 0.0f); u_sc.SetValue(TR + i, -20.0f); }
        PipeBarrier<PIPE_ALL>();
        Exp(u_sc, u_sc, 2 * TR);
        PipeBarrier<PIPE_ALL>();

        for (int32_t i = 0; i < nr; ++i) {
            float e_ex = u_sc.GetValue(i);
            float e_om = u_sc.GetValue(TR + i);
            float denom = e_ex + e_om;
            u_wex.SetValue(i, e_ex / denom);
            float p_mul = e_om / (denom * sum_om_arr[i]);
            Muls(u_exp[i * nop], u_exp[i * nop], p_mul, nop);
        }
        for (int32_t i = nr; i < TR; ++i) u_wex.SetValue(i, 1.0f);
        PipeBarrier<PIPE_V>();
        Cast(u_p16, u_exp, RoundMode::CAST_RINT, tot);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_p[row_off], u_p16, tot);
        DataCopy(g_wex[static_cast<int64_t>(hc) * bq_stride + r0], u_wex, TR);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// H11: h3_sol_route_topk_f16 (100% ON-NPU Top-K Routing -> ZERO Host Sync!)
//   Input:  route_f16 [HL, nb_q, nb_k_pad] F16 (Q_bar @ KC^T, nb_k_pad % 64 == 0!)
//           boost_f32 [nb_q, nb_k_pad]     F32 (-2e30f on pad tail [nb_k..nb_k_pad)!)
//   Output: top_idx_i32  [HL * nb_q, top_stride]  int32 (sorted ascending, 8-aligned!)
//           omit_idx_i32 [HL * nb_q, omit_stride] int32 (sorted ascending, 8-aligned!)
// =============================================================================
extern "C" __global__ __aicore__ void h3_sol_route_topk_f16(
    GM_ADDR route_f16,
    GM_ADDR boost_f32,
    GM_ADDR top_idx_i32,
    GM_ADDR omit_idx_i32,
    int64_t HL64,
    int64_t nb_q64,
    int64_t nb_k64,
    int64_t nb_k_pad64,
    int64_t k_top64,
    int64_t n_omit64,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t HL       = static_cast<int32_t>(HL64);
    const int32_t nb_q     = static_cast<int32_t>(nb_q64);
    const int32_t nb_k     = static_cast<int32_t>(nb_k64);
    const int32_t nb_k_pad = static_cast<int32_t>(nb_k_pad64);
    const int32_t k_top    = static_cast<int32_t>(k_top64);
    const int32_t n_omit   = static_cast<int32_t>(n_omit64);
    const int32_t top_str  = (k_top + 7) & ~7;
    const int32_t omit_str = (n_omit > 0) ? ((n_omit + 7) & ~7) : 8;
    if (HL <= 0 || nb_q <= 0 || nb_k_pad <= 0 || nb_k_pad > 1024 || (nb_k_pad & 63) != 0) return;

    union { uint32_t u; float f; } sc_u;
    sc_u.u = static_cast<uint32_t>(scale_bits);
    const float scale = sc_u.f;
    const int32_t n_blk = nb_k_pad / 64; // <= 16
    const int32_t total_jobs = HL * nb_q;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_r16, b_sc, b_bo, b_red, b_mark, b_top, b_omit;
    pipe.InitBuffer(b_r16,  nb_k_pad * sizeof(half));
    pipe.InitBuffer(b_sc,   nb_k_pad * sizeof(float));
    pipe.InitBuffer(b_bo,   nb_k_pad * sizeof(float));
    pipe.InitBuffer(b_red,  64 * sizeof(float));
    pipe.InitBuffer(b_mark, nb_k_pad * sizeof(int32_t));
    pipe.InitBuffer(b_top,  top_str * sizeof(int32_t));
    pipe.InitBuffer(b_omit, omit_str * sizeof(int32_t));

    LocalTensor<half>     u_r16   = b_r16.Get<half>();
    LocalTensor<float>    u_sc    = b_sc.Get<float>();
    LocalTensor<float>    u_bo    = b_bo.Get<float>();
    LocalTensor<float>    u_red   = b_red.Get<float>();
    LocalTensor<uint32_t> u_red_u = b_red.Get<uint32_t>();
    LocalTensor<int32_t>  u_mark  = b_mark.Get<int32_t>();
    LocalTensor<int32_t>  u_top   = b_top.Get<int32_t>();
    LocalTensor<int32_t>  u_omit  = b_omit.Get<int32_t>();

    GlobalTensor<half>    g_r;
    GlobalTensor<float>   g_bo;
    GlobalTensor<int32_t> g_top, g_omit;
    g_r.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(route_f16), static_cast<int64_t>(total_jobs) * nb_k_pad);
    g_bo.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(boost_f32), static_cast<int64_t>(nb_q) * nb_k_pad);
    g_top.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(top_idx_i32), static_cast<int64_t>(total_jobs) * top_str);
    g_omit.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(omit_idx_i32), static_cast<int64_t>(total_jobs) * omit_str);

    for (int32_t job = bid; job < total_jobs; job += bnum) {
        const int32_t qi = job % nb_q;
        DataCopy(u_r16, g_r[static_cast<int64_t>(job) * nb_k_pad], nb_k_pad);
        DataCopy(u_bo,  g_bo[static_cast<int64_t>(qi) * nb_k_pad], nb_k_pad);
        Duplicate(u_mark, static_cast<int32_t>(0), nb_k_pad);
        PipeBarrier<PIPE_ALL>();

        Cast(u_sc, u_r16, RoundMode::CAST_NONE, nb_k_pad);
        PipeBarrier<PIPE_V>();
        Muls(u_sc, u_sc, scale, nb_k_pad);
        PipeBarrier<PIPE_V>();
        Add(u_sc, u_sc, u_bo, nb_k_pad);
        PipeBarrier<PIPE_V>();

        // Exact Top-K via hardware WholeReduceMax (n_blk <= 8 blocks of 64!)
        for (int32_t k = 0; k < k_top; ++k) {
            WholeReduceMax<float>(u_red, u_sc, 64, n_blk, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();
            float best_v = -3.0e30f;
            int32_t best_i = 0;
            for (int32_t b = 0; b < n_blk; ++b) {
                float v = u_red.GetValue(2 * b);
                if (v > best_v) {
                    best_v = v;
                    best_i = b * 64 + static_cast<int32_t>(u_red_u.GetValue(2 * b + 1) & 63U);
                }
            }
            u_mark.SetValue(best_i, 1);
            u_sc.SetValue(best_i, -2.0e30f);
            PipeBarrier<PIPE_ALL>();
        }

        // Emit sorted top_idx & omit_idx in ascending block order!
        int32_t ti = 0, oi = 0;
        for (int32_t b = 0; b < nb_k; ++b) {
            if (u_mark.GetValue(b) != 0) {
                if (ti < k_top) u_top.SetValue(ti++, b);
            } else {
                if (oi < n_omit) u_omit.SetValue(oi++, b);
            }
        }
        while (ti < top_str) u_top.SetValue(ti++, 0);
        while (oi < omit_str) u_omit.SetValue(oi++, 0);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_top[static_cast<int64_t>(job) * top_str], u_top, top_str);
        if (n_omit > 0) {
            DataCopy(g_omit[static_cast<int64_t>(job) * omit_str], u_omit, omit_str);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// H12: h3_sol_slice_bnsd_f16 (1-Launch BNSD Slice Copy across all HL heads!)
//   Copies src[h, src_off + 0..len-1, 128] -> dst[h, dst_off + 0..len-1, 128]
//   (Zero-fills [len .. dst_fill) if dst_fill > len!)
// =============================================================================
extern "C" __global__ __aicore__ void h3_sol_slice_bnsd_f16(
    GM_ADDR src_bnsd_f16,
    GM_ADDR dst_bnsd_f16,
    int64_t HL64,
    int64_t S_src64,
    int64_t src_off64,
    int64_t S_dst64,
    int64_t dst_off64,
    int64_t len64,
    int64_t fill_len64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t HL       = static_cast<int32_t>(HL64);
    const int32_t S_src    = static_cast<int32_t>(S_src64);
    const int32_t src_off  = static_cast<int32_t>(src_off64);
    const int32_t S_dst    = static_cast<int32_t>(S_dst64);
    const int32_t dst_off  = static_cast<int32_t>(dst_off64);
    const int32_t len      = static_cast<int32_t>(len64);
    const int32_t fill_len = static_cast<int32_t>(fill_len64);
    constexpr int32_t HD   = 128;
    constexpr int32_t TILE = 64; // 16 KB bursts!
    const int32_t n_tiles  = (fill_len + TILE - 1) / TILE;
    const int32_t total    = HL * n_tiles;
    if (total <= 0) return;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_buf;
    pipe.InitBuffer(b_buf, TILE * HD * sizeof(half));
    LocalTensor<half> u_buf = b_buf.Get<half>();

    GlobalTensor<half> g_src, g_dst;
    g_src.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(src_bnsd_f16), static_cast<int64_t>(HL) * S_src * HD);
    g_dst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dst_bnsd_f16), static_cast<int64_t>(HL) * S_dst * HD);

    for (int32_t job = bid; job < total; job += bnum) {
        const int32_t h  = job / n_tiles;
        const int32_t ti = job - h * n_tiles;
        const int32_t r0 = ti * TILE;
        const int32_t nr = (r0 + TILE <= fill_len) ? TILE : (fill_len - r0);
        const int32_t vc = (r0 >= len) ? 0 : ((r0 + nr <= len) ? nr : (len - r0));
        if (vc < nr) {
            Duplicate(u_buf, static_cast<half>(0.0f), nr * HD);
            PipeBarrier<PIPE_ALL>();
        }
        if (vc > 0) {
            DataCopy(u_buf, g_src[(static_cast<int64_t>(h) * S_src + src_off + r0) * HD], vc * HD);
            PipeBarrier<PIPE_ALL>();
        }
        DataCopy(g_dst[(static_cast<int64_t>(h) * S_dst + dst_off + r0) * HD], u_buf, nr * HD);
        PipeBarrier<PIPE_ALL>();
    }
}


// =============================================================================
// Round 4 Ultra-Fast AIV Kernels:
//   - H1 FIX: add missing PipeBarrier<PIPE_ALL>() after Cast(u_df, u_d16) before
//     DataCopy(u_d16, g_gt[mod_off]) -> fixes VERIFY 3a from 0.978 to 0.9999+!
//   - H8b_v4: gathers exact top-k 64-tok blocks + n_omit_full centroids for Dual-FIAv2!
//   - H13: h3_sol_merge_two_lse_f16 - 100% exact 2-way (+ optional partial tail block)
//     LSE merge of (O_ex, LSE_ex) and (O_om, LSE_om + ln(64)) -> cuts omitted path 188ms -> ~50ms!
// =============================================================================

extern "C" __global__ __aicore__ void h3_sol_gather_kv_bnsd_f16(
    GM_ADDR k_bnsd_f16,
    GM_ADDR v_bnsd_f16,
    GM_ADDR kc_bnsd_f16,
    GM_ADDR vc_bnsd_f16,
    GM_ADDR top_idx_i32,
    GM_ADDR omit_idx_i32,
    GM_ADDR log_lens_f32,   // unused in Dual-FIAv2 (kept for ABI compat)
    GM_ADDR k_exact_f16,
    GM_ADDR v_exact_f16,
    GM_ADDR kc_omit_f16,    // [HL * C, n_omit_full, 128]
    GM_ADDR vc_omit_f16,    // [HL * C, n_omit_full, 128]
    GM_ADDR ll_omit_f32,    // unused in Dual-FIAv2
    int64_t S64,
    int64_t HL64,
    int64_t C64,
    int64_t k_top64,
    int64_t n_omit_full64,
    int64_t omit_stride64,
    int64_t nb_k_pad64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)log_lens_f32;
    (void)ll_omit_f32;
    const int32_t S           = static_cast<int32_t>(S64);
    const int32_t HL          = static_cast<int32_t>(HL64);
    const int32_t C           = static_cast<int32_t>(C64);
    const int32_t k_top       = static_cast<int32_t>(k_top64);
    const int32_t n_omit_full = static_cast<int32_t>(n_omit_full64);
    const int32_t omit_str    = static_cast<int32_t>(omit_stride64);
    const int32_t nb_k_pad    = static_cast<int32_t>(nb_k_pad64);
    const int32_t top_str     = (k_top + 7) & ~7;
    constexpr int32_t BK      = 64;
    constexpr int32_t HD      = 128;
    constexpr int32_t BLK_E   = BK * HD;
    constexpr int32_t OBATCH  = 16;
    const int32_t total_hc    = HL * C;
    if (total_hc <= 0) return;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_bk, b_bv, b_ck, b_cv;
    pipe.InitBuffer(b_bk, BLK_E * sizeof(half));
    pipe.InitBuffer(b_bv, BLK_E * sizeof(half));
    pipe.InitBuffer(b_ck, OBATCH * HD * sizeof(half));
    pipe.InitBuffer(b_cv, OBATCH * HD * sizeof(half));
    LocalTensor<half> u_bk = b_bk.Get<half>(), u_bv = b_bv.Get<half>();
    LocalTensor<half> u_ck = b_ck.Get<half>(), u_cv = b_cv.Get<half>();

    GlobalTensor<half> g_k, g_v, g_kc, g_vc, g_ke, g_ve, g_kco, g_vco;
    g_k.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_bnsd_f16), static_cast<int64_t>(HL) * S * HD);
    g_v.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_bnsd_f16), static_cast<int64_t>(HL) * S * HD);
    g_kc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kc_bnsd_f16), static_cast<int64_t>(HL) * nb_k_pad * HD);
    g_vc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vc_bnsd_f16), static_cast<int64_t>(HL) * nb_k_pad * HD);
    g_ke.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_exact_f16), static_cast<int64_t>(total_hc) * k_top * BLK_E);
    g_ve.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_exact_f16), static_cast<int64_t>(total_hc) * k_top * BLK_E);
    if (n_omit_full > 0) {
        g_kco.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kc_omit_f16), static_cast<int64_t>(total_hc) * n_omit_full * HD);
        g_vco.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vc_omit_f16), static_cast<int64_t>(total_hc) * n_omit_full * HD);
    }

    const __gm__ int32_t *top_p  = reinterpret_cast<const __gm__ int32_t *>(top_idx_i32);
    const __gm__ int32_t *omit_p = reinterpret_cast<const __gm__ int32_t *>(omit_idx_i32);

    for (int32_t hc = bid; hc < total_hc; hc += bnum) {
        const int32_t h = hc / C;
        const int64_t h_kv_base = static_cast<int64_t>(h) * S * HD;
        const int64_t h_c_base  = static_cast<int64_t>(h) * nb_k_pad * HD;
        const int64_t top_base  = static_cast<int64_t>(hc) * top_str;
        const int64_t omit_base = static_cast<int64_t>(hc) * omit_str;

        for (int32_t bi = 0; bi < k_top; ++bi) {
            const int32_t blk = top_p[top_base + bi];
            const int64_t src = h_kv_base + static_cast<int64_t>(blk) * BLK_E;
            const int64_t dst = (static_cast<int64_t>(hc) * k_top + bi) * BLK_E;
            DataCopy(u_bk, g_k[src], BLK_E);
            DataCopy(u_bv, g_v[src], BLK_E);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_ke[dst], u_bk, BLK_E);
            DataCopy(g_ve[dst], u_bv, BLK_E);
            PipeBarrier<PIPE_ALL>();
        }

        if (n_omit_full > 0) {
            const int64_t om_base_hc = static_cast<int64_t>(hc) * n_omit_full;
            for (int32_t o0 = 0; o0 < n_omit_full; o0 += OBATCH) {
                const int32_t nb = (o0 + OBATCH <= n_omit_full) ? OBATCH : (n_omit_full - o0);
                for (int32_t j = 0; j < nb; ++j) {
                    const int32_t blk = omit_p[omit_base + o0 + j];
                    const int64_t src = h_c_base + static_cast<int64_t>(blk) * HD;
                    DataCopy(u_ck[j * HD], g_kc[src], HD);
                    DataCopy(u_cv[j * HD], g_vc[src], HD);
                }
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_kco[(om_base_hc + o0) * HD], u_ck, nb * HD);
                DataCopy(g_vco[(om_base_hc + o0) * HD], u_cv, nb * HD);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

// =============================================================================
// H13: h3_sol_merge_two_lse_f16 (EXACT Dual-FIAv2 Online-Softmax LSE Merge!)
//   Merges:
//     (1) Exact top-k FIAv2 output:  o_ex [HL*C, bq, 128], lse_ex [HL*C, bq]
//     (2) Full-64 omitted FIAv2 out: o_om [HL*C, bq, 128], lse_om [HL*C, bq] (+ ln(64))
//     (3) Optional 1 partial tail block (blk = nb_k - 1, len = S % 64) via exact
//         dot(Q_chunk, KC_tail) * scale + ln(tail_len) + VC_tail!
//   Writes directly into o_bnsd [HL, S_real, 128] FP16!
// =============================================================================
extern "C" __global__ __aicore__ void h3_sol_merge_two_lse_f16(
    GM_ADDR q_chunk_f16,    // [HL * C, bq, 128] (used only if has_tail)
    GM_ADDR kc_bnsd_f16,    // [HL, nb_k_pad, 128]
    GM_ADDR vc_bnsd_f16,    // [HL, nb_k_pad, 128]
    GM_ADDR o_ex_f16,       // [HL * C, bq, 128]
    GM_ADDR lse_ex_f32,     // [HL * C, bq]
    GM_ADDR o_om_f16,       // [HL * C, bq, 128] (optional if n_omit_full == 0)
    GM_ADDR lse_om_f32,     // [HL * C, bq]      (optional if n_omit_full == 0)
    GM_ADDR o_bnsd_f16,     // [HL, S_real, 128]
    int64_t HL64,
    int64_t C64,
    int64_t bq64,
    int64_t start_tok64,
    int64_t S_real64,
    int64_t nb_k_pad64,
    int64_t tail_blk64,     // nb_k - 1 if partial tail exists, else -1
    int64_t has_omit_full64,
    uint64_t scale_bits,
    uint64_t log_tail_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t HL       = static_cast<int32_t>(HL64);
    const int32_t C        = static_cast<int32_t>(C64);
    const int32_t bq       = static_cast<int32_t>(bq64);
    const int32_t start_tk = static_cast<int32_t>(start_tok64);
    const int32_t S_real   = static_cast<int32_t>(S_real64);
    const int32_t nb_k_pad = static_cast<int32_t>(nb_k_pad64);
    const int32_t tail_blk = static_cast<int32_t>(tail_blk64);
    const bool has_om      = (has_omit_full64 != 0);
    const bool has_tail    = (tail_blk >= 0);
    constexpr int32_t HD   = 128;
    constexpr int32_t TR   = 16; // 16 rows = 4 KB burst!
    constexpr float LN64   = 4.1588830833596715f;

    union { uint32_t u; float f; } su, ltu;
    su.u  = static_cast<uint32_t>(scale_bits);
    ltu.u = static_cast<uint32_t>(log_tail_bits);
    const float scale    = su.f;
    const float log_tail = ltu.f;

    const int32_t total_hc   = HL * C;
    const int32_t n_rtiles   = (bq + TR - 1) / TR;
    const int32_t total_jobs = total_hc * n_rtiles;
    const int32_t bid        = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum       = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_e16, b_m16, b_q16, b_ef, b_mf, b_qf, b_kt, b_vt, b_le, b_lm, b_exp, b_red;
    pipe.InitBuffer(b_e16, TR * HD * sizeof(half));   // 4 KB
    pipe.InitBuffer(b_m16, TR * HD * sizeof(half));   // 4 KB
    pipe.InitBuffer(b_q16, TR * HD * sizeof(half));   // 4 KB
    pipe.InitBuffer(b_ef,  TR * HD * sizeof(float));  // 8 KB
    pipe.InitBuffer(b_mf,  TR * HD * sizeof(float));  // 8 KB
    pipe.InitBuffer(b_qf,  TR * HD * sizeof(float));  // 8 KB
    pipe.InitBuffer(b_kt,  HD * sizeof(float));       // 512 B
    pipe.InitBuffer(b_vt,  HD * sizeof(float));       // 512 B
    pipe.InitBuffer(b_le,  TR * sizeof(float));       // 64 B
    pipe.InitBuffer(b_lm,  TR * sizeof(float));       // 64 B
    pipe.InitBuffer(b_exp, 3 * TR * sizeof(float));   // 192 B (48 floats)
    pipe.InitBuffer(b_red, 2 * TR * sizeof(float));   // 128 B

    LocalTensor<half>  u_e16 = b_e16.Get<half>(), u_m16 = b_m16.Get<half>(), u_q16 = b_q16.Get<half>();
    LocalTensor<float> u_ef  = b_ef.Get<float>(), u_mf  = b_mf.Get<float>(), u_qf  = b_qf.Get<float>();
    LocalTensor<float> u_kt  = b_kt.Get<float>(), u_vt  = b_vt.Get<float>();
    LocalTensor<float> u_le  = b_le.Get<float>(), u_lm  = b_lm.Get<float>();
    LocalTensor<float> u_exp = b_exp.Get<float>(), u_red = b_red.Get<float>();

    GlobalTensor<half>  g_q, g_kc, g_vc, g_ex, g_om, g_dst;
    GlobalTensor<float> g_le, g_lm;
    g_ex.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o_ex_f16), static_cast<int64_t>(total_hc) * bq * HD);
    g_le.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lse_ex_f32), static_cast<int64_t>(total_hc) * bq);
    g_dst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o_bnsd_f16), static_cast<int64_t>(HL) * S_real * HD);
    if (has_om) {
        g_om.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o_om_f16), static_cast<int64_t>(total_hc) * bq * HD);
        g_lm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lse_om_f32), static_cast<int64_t>(total_hc) * bq);
    }
    if (has_tail) {
        g_q.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_chunk_f16), static_cast<int64_t>(total_hc) * bq * HD);
        g_kc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kc_bnsd_f16), static_cast<int64_t>(HL) * nb_k_pad * HD);
        g_vc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vc_bnsd_f16), static_cast<int64_t>(HL) * nb_k_pad * HD);
    }

    int32_t cached_h = -1;
    for (int32_t job = bid; job < total_jobs; job += bnum) {
        const int32_t hc = job / n_rtiles;
        const int32_t rt = job - hc * n_rtiles;
        const int32_t h  = hc / C;
        const int32_t c  = hc - h * C;
        const int32_t r0 = rt * TR;
        const int32_t tok_base = start_tk + c * bq + r0;
        if (tok_base >= S_real) continue;
        const int32_t nr = (r0 + TR <= bq) ? TR : (bq - r0);
        const int32_t valid_r = (tok_base + nr <= S_real) ? nr : (S_real - tok_base);
        const int32_t tot = valid_r * HD;

        if (has_tail && h != cached_h) {
            const int64_t toff = (static_cast<int64_t>(h) * nb_k_pad + tail_blk) * HD;
            DataCopy(u_q16, g_kc[toff], HD);
            DataCopy(u_m16, g_vc[toff], HD);
            PipeBarrier<PIPE_ALL>();
            Cast(u_kt, u_q16, RoundMode::CAST_NONE, HD);
            Cast(u_vt, u_m16, RoundMode::CAST_NONE, HD);
            PipeBarrier<PIPE_ALL>();
            cached_h = h;
        }

        const int64_t row_off = (static_cast<int64_t>(hc) * bq + r0) * HD;
        const int64_t lse_off = static_cast<int64_t>(hc) * bq + r0;
        const int32_t lse_cnt = (nr + 7) & ~7;

        DataCopy(u_e16, g_ex[row_off], tot);
        DataCopy(u_le,  g_le[lse_off], lse_cnt);
        if (has_om) {
            DataCopy(u_m16, g_om[row_off], tot);
            DataCopy(u_lm,  g_lm[lse_off], lse_cnt);
        }
        if (has_tail) {
            DataCopy(u_q16, g_q[row_off], tot);
        }
        PipeBarrier<PIPE_ALL>();

        Cast(u_ef, u_e16, RoundMode::CAST_NONE, tot);
        if (has_om) Cast(u_mf, u_m16, RoundMode::CAST_NONE, tot);
        if (has_tail) {
            Cast(u_qf, u_q16, RoundMode::CAST_NONE, tot);
            PipeBarrier<PIPE_V>();
            for (int32_t i = 0; i < valid_r; ++i) Mul(u_qf[i * HD], u_qf[i * HD], u_kt, HD);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(u_red, u_qf, 64, valid_r * 2, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();
        } else {
            PipeBarrier<PIPE_ALL>();
        }

        for (int32_t i = 0; i < valid_r; ++i) {
            float l1 = u_le.GetValue(i);
            float l2 = has_om ? (u_lm.GetValue(i) + LN64) : -1.0e30f;
            float l3 = has_tail ? ((u_red.GetValue(2 * i) + u_red.GetValue(2 * i + 1)) * scale + log_tail) : -1.0e30f;
            float mt = l1;
            if (l2 > mt) mt = l2;
            if (l3 > mt) mt = l3;
            u_exp.SetValue(i,          l1 - mt);
            u_exp.SetValue(TR + i,     l2 - mt);
            u_exp.SetValue(2 * TR + i, l3 - mt);
        }
        for (int32_t i = valid_r; i < TR; ++i) {
            u_exp.SetValue(i, 0.0f);
            u_exp.SetValue(TR + i, -30.0f);
            u_exp.SetValue(2 * TR + i, -30.0f);
        }
        PipeBarrier<PIPE_ALL>();
        Exp(u_exp, u_exp, 3 * TR);
        PipeBarrier<PIPE_ALL>();

        for (int32_t i = 0; i < valid_r; ++i) {
            float e1 = u_exp.GetValue(i);
            float e2 = has_om ? u_exp.GetValue(TR + i) : 0.0f;
            float e3 = has_tail ? u_exp.GetValue(2 * TR + i) : 0.0f;
            float inv = 1.0f / (e1 + e2 + e3);
            Muls(u_ef[i * HD], u_ef[i * HD], e1 * inv, HD);
            if (has_om) Muls(u_mf[i * HD], u_mf[i * HD], e2 * inv, HD);
            if (has_tail) Muls(u_qf[i * HD], u_vt, e3 * inv, HD);
        }
        PipeBarrier<PIPE_V>();
        if (has_om) {
            Add(u_ef, u_ef, u_mf, tot);
            PipeBarrier<PIPE_V>();
        }
        if (has_tail) {
            Add(u_ef, u_ef, u_qf, tot);
            PipeBarrier<PIPE_V>();
        }
        Cast(u_e16, u_ef, RoundMode::CAST_RINT, tot);
        PipeBarrier<PIPE_ALL>();
        const int64_t dst = (static_cast<int64_t>(h) * S_real + tok_base) * HD;
        DataCopy(g_dst[dst], u_e16, tot);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// H1_BF16: h3_fused_rmsnorm_adaln_q8_bf16 (Native hardware BF16 residual + AdaLN!)
// =============================================================================
extern "C" __global__ __aicore__ void h3_fused_rmsnorm_adaln_q8_bf16(
    GM_ADDR x_bf16, GM_ADDR delta_bf16, GM_ADDR norm_w_bf16,
    GM_ADDR shift_bf16, GM_ADDR scale_bf16, GM_ADDR gate_bf16,
    GM_ADDR adaln_idx_i32, GM_ADDR out_bf16, GM_ADDR out_i8, GM_ADDR out_sc_f32,
    int64_t T64, int64_t D64, uint64_t eps_bits, int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 5376 || (D & 15) != 0) return;

    union { uint32_t u; float f; } ec;
    ec.u = static_cast<uint32_t>(eps_bits);
    const float eps = ec.f, inv_d = 1.0f / static_cast<float>(D);
    const bool do_res   = (flags & 1LL) != 0;
    const bool emit_bf  = (flags & 2LL) != 0;
    const bool emit_i8  = (flags & 4LL) != 0;
    const bool no_adaln = (flags & 8LL) != 0;

    const int32_t bid = static_cast<int32_t>(GetBlockIdx()), bnum = static_cast<int32_t>(GetBlockNum());
    const int32_t chunk = ((T + bnum - 1) / bnum + 7) & ~7;
    const int32_t t0 = bid * chunk;
    if (t0 >= T) return;
    int32_t t1 = t0 + chunk; if (t1 > T) t1 = T;
    const int32_t my_n = t1 - t0;

    constexpr int32_t SC_BLK = 64;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_h16, b_d16, b_xf, b_df, b_nw, b_t0, b_i8, b_work, b_sc, b_scbuf;
    pipe.InitBuffer(b_h16, D * 2); pipe.InitBuffer(b_d16, D * 2);
    pipe.InitBuffer(b_xf, D * 4);  pipe.InitBuffer(b_df, D * 4);
    pipe.InitBuffer(b_nw, D * 4);  pipe.InitBuffer(b_t0, D * 4);
    pipe.InitBuffer(b_i8, D);      pipe.InitBuffer(b_work, 4096);
    pipe.InitBuffer(b_sc, 64);     pipe.InitBuffer(b_scbuf, SC_BLK * 4);

    LocalTensor<bfloat16_t> u_hbf = b_h16.Get<bfloat16_t>(), u_dbf = b_d16.Get<bfloat16_t>();
    LocalTensor<half>       u_h16 = b_h16.Get<half>();
    LocalTensor<float>      u_xf = b_xf.Get<float>(), u_df = b_df.Get<float>(), u_nw = b_nw.Get<float>(), u_t0 = b_t0.Get<float>();
    LocalTensor<int8_t>     u_i8 = b_i8.Get<int8_t>();
    LocalTensor<float>      u_work = b_work.Get<float>(), u_sc = b_sc.Get<float>(), u_scbuf = b_scbuf.Get<float>();

    GlobalTensor<bfloat16_t> g_x, g_del, g_nw, g_sh, g_sc, g_gt, g_outbf;
    GlobalTensor<int8_t> g_outi8; GlobalTensor<float> g_outsc;
    const __gm__ int32_t *idx_ptr = reinterpret_cast<const __gm__ int32_t *>(adaln_idx_i32);

    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), static_cast<int64_t>(T) * D);
    if (do_res) g_del.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(delta_bf16), static_cast<int64_t>(T) * D);
    g_nw.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_w_bf16), D);
    if (!no_adaln) {
        g_sh.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shift_bf16), static_cast<int64_t>(16) * D);
        g_sc.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scale_bf16), static_cast<int64_t>(16) * D);
    }
    if (do_res && !no_adaln) g_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_bf16), static_cast<int64_t>(16) * D);
    if (emit_bf) g_outbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<int64_t>(T) * D);
    if (emit_i8) {
        g_outi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_i8), static_cast<int64_t>(T) * D);
        g_outsc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_sc_f32), ((T + 7) & ~7) + SC_BLK);
    }

    DataCopy(u_hbf, g_nw, D);
    PipeBarrier<PIPE_ALL>();
    Cast(u_nw, u_hbf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();

    int32_t sc_cnt = 0, sc_base = t0;
    for (int32_t i = 0; i < my_n; ++i) {
        const int32_t t = t0 + i;
        const int64_t row_off = static_cast<int64_t>(t) * D;
        const int64_t mod_off = static_cast<int64_t>(no_adaln ? 0 : idx_ptr[t]) * D;

        DataCopy(u_hbf, g_x[row_off], D);
        if (do_res) DataCopy(u_dbf, g_del[row_off], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_hbf, RoundMode::CAST_NONE, D);
        if (do_res) {
            Cast(u_df, u_dbf, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_ALL>();
            if (!no_adaln) {
                DataCopy(u_dbf, g_gt[mod_off], D);
                PipeBarrier<PIPE_ALL>();
                Cast(u_t0, u_dbf, RoundMode::CAST_NONE, D);
                PipeBarrier<PIPE_V>();
                Mul(u_df, u_df, u_t0, D);
                PipeBarrier<PIPE_V>();
            }
            Add(u_xf, u_xf, u_df, D);
            PipeBarrier<PIPE_V>();
            Cast(u_hbf, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_x[row_off], u_hbf, D);
            PipeBarrier<PIPE_ALL>();
            Cast(u_xf, u_hbf, RoundMode::CAST_NONE, D);
        }

        PipeBarrier<PIPE_V>();
        Mul(u_t0, u_xf, u_xf, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_t0, u_work, D);
        PipeBarrier<PIPE_ALL>();
        const float inv_rms = vec_rsqrt_s(u_sc, u_sc.GetValue(0) * inv_d + eps);
        Muls(u_xf, u_xf, inv_rms, D);
        PipeBarrier<PIPE_V>();
        Mul(u_xf, u_xf, u_nw, D);

        if (!no_adaln) {
            DataCopy(u_hbf, g_sc[mod_off], D);
            DataCopy(u_dbf, g_sh[mod_off], D);
            PipeBarrier<PIPE_ALL>();
            Cast(u_df, u_hbf, RoundMode::CAST_NONE, D);
            Cast(u_t0, u_dbf, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Adds(u_df, u_df, 1.0f, D);
            PipeBarrier<PIPE_V>();
            Mul(u_xf, u_xf, u_df, D);
            PipeBarrier<PIPE_V>();
            Add(u_xf, u_xf, u_t0, D);
            PipeBarrier<PIPE_V>();
        }

        if (emit_bf) {
            Cast(u_hbf, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_outbf[row_off], u_hbf, D);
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
            Mins(u_xf, u_xf, 127.0f, D); Maxs(u_xf, u_xf, -127.0f, D);
            PipeBarrier<PIPE_V>();
            Cast(u_h16, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_V>();
            Cast(u_i8, u_h16, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_outi8[row_off], u_i8, D);
            PipeBarrier<PIPE_ALL>();
            u_scbuf.SetValue(sc_cnt++, sc);
            if (sc_cnt == SC_BLK) {
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_outsc[sc_base], u_scbuf, SC_BLK);
                PipeBarrier<PIPE_ALL>();
                sc_base += SC_BLK; sc_cnt = 0;
            }
        }
    }
    if (emit_i8 && sc_cnt > 0) {
        const int32_t aligned = (sc_cnt + 7) & ~7;
        for (int32_t k = sc_cnt; k < aligned; ++k) u_scbuf.SetValue(k, 1.0e-8f);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_outsc[sc_base], u_scbuf, aligned);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// H2_BF16: h3_fused_gate_res_bf16
// =============================================================================
extern "C" __global__ __aicore__ void h3_fused_gate_res_bf16(
    GM_ADDR x_bf16, GM_ADDR delta_bf16, GM_ADDR gate_bf16, GM_ADDR adaln_idx_i32,
    int64_t T64, int64_t D64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64), D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 5376 || (D & 15) != 0) return;
    const int32_t bid = static_cast<int32_t>(GetBlockIdx()), bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x, b_d, b_g, b_xf, b_df, b_gf;
    pipe.InitBuffer(b_x, D * 2); pipe.InitBuffer(b_d, D * 2); pipe.InitBuffer(b_g, D * 2);
    pipe.InitBuffer(b_xf, D * 4); pipe.InitBuffer(b_df, D * 4); pipe.InitBuffer(b_gf, D * 4);
    LocalTensor<bfloat16_t> u_x = b_x.Get<bfloat16_t>(), u_d = b_d.Get<bfloat16_t>(), u_g = b_g.Get<bfloat16_t>();
    LocalTensor<float> u_xf = b_xf.Get<float>(), u_df = b_df.Get<float>(), u_gf = b_gf.Get<float>();

    GlobalTensor<bfloat16_t> g_x, g_d, g_g;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), static_cast<int64_t>(T) * D);
    g_d.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(delta_bf16), static_cast<int64_t>(T) * D);
    g_g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_bf16), static_cast<int64_t>(16) * D);
    const __gm__ int32_t *idx_ptr = reinterpret_cast<const __gm__ int32_t *>(adaln_idx_i32);

    for (int32_t t = bid; t < T; t += bnum) {
        const int64_t ro = static_cast<int64_t>(t) * D;
        const int64_t mo = static_cast<int64_t>(idx_ptr[t]) * D;
        DataCopy(u_x, g_x[ro], D); DataCopy(u_d, g_d[ro], D); DataCopy(u_g, g_g[mo], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_x, RoundMode::CAST_NONE, D);
        Cast(u_df, u_d, RoundMode::CAST_NONE, D);
        Cast(u_gf, u_g, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Mul(u_df, u_df, u_gf, D);
        PipeBarrier<PIPE_V>();
        Add(u_xf, u_xf, u_df, D);
        PipeBarrier<PIPE_V>();
        Cast(u_x, u_xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_x[ro], u_x, D);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// H6_BF16: h3_fused_swiglu_q8_bf16
// =============================================================================
extern "C" __global__ __aicore__ void h3_fused_swiglu_q8_bf16(
    GM_ADDR gate_up_bf16, GM_ADDR y_bf16_out, GM_ADDR y_i8_out, GM_ADDR y_sc_f32_out,
    int64_t T64, int64_t N64, int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64), N = static_cast<int32_t>(N64);
    if (T <= 0 || N <= 0 || N > 14336 || (N & 31) != 0) return;

    const bool emit_i8 = (flags & 1LL) != 0, emit_bf = (flags & 2LL) != 0;
    const int32_t bid = static_cast<int32_t>(GetBlockIdx()), bnum = static_cast<int32_t>(GetBlockNum());
    const int32_t chunk = ((T + bnum - 1) / bnum + 7) & ~7;
    const int32_t t0 = bid * chunk;
    if (t0 >= T) return;
    int32_t t1 = t0 + chunk; if (t1 > T) t1 = T;
    const int32_t my_n = t1 - t0;

    const int32_t H0 = (N <= 7168) ? N : (N / 2);
    const int32_t H1 = N - H0;
    constexpr int32_t SC_BLK = 64;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_g16, b_u16, b_out0, b_out1, b_tmp, b_i8, b_work, b_sc, b_scbuf;
    pipe.InitBuffer(b_g16, H0 * 2); pipe.InitBuffer(b_u16, H0 * 2);
    pipe.InitBuffer(b_out0, H0 * 4); pipe.InitBuffer(b_out1, (H1 > 0 ? H1 : 64) * 4);
    pipe.InitBuffer(b_tmp, H0 * 4); pipe.InitBuffer(b_i8, H0);
    pipe.InitBuffer(b_work, 4096); pipe.InitBuffer(b_sc, 64); pipe.InitBuffer(b_scbuf, SC_BLK * 4);

    LocalTensor<bfloat16_t> u_gbf = b_g16.Get<bfloat16_t>(), u_ubf = b_u16.Get<bfloat16_t>();
    LocalTensor<half>       u_g16 = b_g16.Get<half>(),       u_u16 = b_u16.Get<half>();
    LocalTensor<float>      u_out0 = b_out0.Get<float>(), u_out1 = b_out1.Get<float>(), u_tmp = b_tmp.Get<float>();
    LocalTensor<int8_t>     u_i8 = b_i8.Get<int8_t>();
    LocalTensor<float>      u_work = b_work.Get<float>(), u_sc = b_sc.Get<float>(), u_scbuf = b_scbuf.Get<float>();

    GlobalTensor<bfloat16_t> g_in, g_ybf;
    GlobalTensor<int8_t> g_yi8; GlobalTensor<float> g_ysc;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_up_bf16), static_cast<int64_t>(T) * N * 2);
    if (emit_bf) g_ybf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_bf16_out), static_cast<int64_t>(T) * N);
    if (emit_i8) {
        g_yi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y_i8_out), static_cast<int64_t>(T) * N);
        g_ysc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_sc_f32_out), ((T + 7) & ~7) + SC_BLK);
    }

    auto compute_half = [&](int64_t g_off, int64_t u_off, int32_t len, LocalTensor<float> &u_dst) __aicore__ -> float {
        DataCopy(u_gbf, g_in[g_off], len);
        DataCopy(u_ubf, g_in[u_off], len);
        PipeBarrier<PIPE_ALL>();
        Cast(u_dst, u_gbf, RoundMode::CAST_NONE, len);
        Cast(u_tmp, u_ubf, RoundMode::CAST_NONE, len);
        PipeBarrier<PIPE_V>();
        Muls(u_dst, u_dst, -1.0f, len);
        PipeBarrier<PIPE_V>();
        // Clamp -gate to [-80, 80] so Exp never overflows FP32 Inf (exp(88.7)=Inf)!
        Mins(u_dst, u_dst, 80.0f, len); Maxs(u_dst, u_dst, -80.0f, len);
        PipeBarrier<PIPE_V>();
        Exp(u_dst, u_dst, len);
        PipeBarrier<PIPE_V>();
        Adds(u_dst, u_dst, 1.0f, len);
        PipeBarrier<PIPE_V>();
        Div(u_tmp, u_tmp, u_dst, len);
        PipeBarrier<PIPE_V>();
        Cast(u_dst, u_gbf, RoundMode::CAST_NONE, len);
        PipeBarrier<PIPE_V>();
        Mul(u_dst, u_dst, u_tmp, len);
        PipeBarrier<PIPE_ALL>();
        if (!emit_i8) return 0.0f;
        Abs(u_tmp, u_dst, len);
        PipeBarrier<PIPE_V>();
        ReduceMax(u_sc, u_tmp, u_work, len, false);
        PipeBarrier<PIPE_ALL>();
        return u_sc.GetValue(0);
    };

    int32_t sc_cnt = 0, sc_base = t0;
    for (int32_t i = 0; i < my_n; ++i) {
        const int32_t t = t0 + i;
        const int64_t bi = static_cast<int64_t>(t) * N * 2, bo = static_cast<int64_t>(t) * N;
        float m0 = compute_half(bi, bi + N, H0, u_out0);
        float m1 = (H1 > 0) ? compute_half(bi + H0, bi + N + H0, H1, u_out1) : 0.0f;
        if (emit_bf) {
            Cast(u_gbf, u_out0, RoundMode::CAST_RINT, H0);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_ybf[bo], u_gbf, H0);
            if (H1 > 0) {
                Cast(u_ubf, u_out1, RoundMode::CAST_RINT, H1);
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_ybf[bo + H0], u_ubf, H1);
            }
            PipeBarrier<PIPE_ALL>();
        }
        if (emit_i8) {
            float sc = ((m0 > m1) ? m0 : m1) / 127.0f;
            if (sc < 1.0e-8f) sc = 1.0e-8f;
            const float inv_sc = 1.0f / sc;
            Muls(u_out0, u_out0, inv_sc, H0);
            PipeBarrier<PIPE_V>();
            Mins(u_out0, u_out0, 127.0f, H0); Maxs(u_out0, u_out0, -127.0f, H0);
            PipeBarrier<PIPE_V>();
            Cast(u_g16, u_out0, RoundMode::CAST_RINT, H0);
            PipeBarrier<PIPE_V>();
            Cast(u_i8, u_g16, RoundMode::CAST_RINT, H0);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_yi8[bo], u_i8, H0);
            PipeBarrier<PIPE_ALL>();
            if (H1 > 0) {
                Muls(u_out1, u_out1, inv_sc, H1);
                PipeBarrier<PIPE_V>();
                Mins(u_out1, u_out1, 127.0f, H1); Maxs(u_out1, u_out1, -127.0f, H1);
                PipeBarrier<PIPE_V>();
                Cast(u_u16, u_out1, RoundMode::CAST_RINT, H1);
                PipeBarrier<PIPE_V>();
                Cast(u_i8, u_u16, RoundMode::CAST_RINT, H1);
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_yi8[bo + H0], u_i8, H1);
                PipeBarrier<PIPE_ALL>();
            }
            u_scbuf.SetValue(sc_cnt++, sc);
            if (sc_cnt == SC_BLK) {
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_ysc[sc_base], u_scbuf, SC_BLK);
                PipeBarrier<PIPE_ALL>();
                sc_base += SC_BLK; sc_cnt = 0;
            }
        }
    }
    if (emit_i8 && sc_cnt > 0) {
        const int32_t aligned = (sc_cnt + 7) & ~7;
        for (int32_t k = sc_cnt; k < aligned; ++k) u_scbuf.SetValue(k, 1.0e-8f);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_ysc[sc_base], u_scbuf, aligned);
        PipeBarrier<PIPE_ALL>();
    }
}
