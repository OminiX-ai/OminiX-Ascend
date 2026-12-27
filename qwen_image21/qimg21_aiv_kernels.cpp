// =============================================================================
// Custom Ascend C (dav-c220-vec) 48-Core Fused AIV Kernels for Qwen-Image-2.1
//   K1: qimg21_fused_adaln_quant_i8_f16   - Gated Residual Add + LayerNorm(noaffine)*(1+scale) + DynamicQuant INT8
//   K2: qimg21_fused_qk_norm_rope3d_f16   - Q/K RMSNorm(128) + RoPE (adjacent-pair 3D or split-half 1D) + QKV split
//   K3: qimg21_fused_swiglu_quant_i8_f16  - 12288-dim Fused SwiGLU + DynamicQuant INT8 (single-pass HBM)
//   K4: qimg21_fused_vae_rmsnorm_silu_f16 - NCHW channel-RMSNorm(sqrt(C)*gamma) + optional SiLU
//   K5: qimg21_fused_vae_nearest2x_f16    - 2x nearest-exact spatial upsample [C, H, W] -> [C, 2H, 2W]
//   K6: qimg21_fused_vae_dupup_add_f16    - QwenImage21DupUp3D(factor_t=1, factor_s=2) residual shortcut add
//   K7: qimg21_fused_rmsnorm_quant_i8_f16 - [Optional ResAdd] + [Optional RMSNorm(D=4096)] + DynamicQuant INT8 / F16
// =============================================================================

#include "kernel_operator.h"
#include "../qwen_common/ascend_kernels/ulysses_qkv_pack.h"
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
// K1: qimg21_fused_adaln_quant_i8_f16
// =============================================================================
extern "C" __global__ __aicore__ void qimg21_fused_adaln_quant_i8_f16(
    GM_ADDR h_f16,          // [T, D] F16 (in/out if ADD_GATED_RES)
    GM_ADDR delta_f16,      // [T, D] F16 (optional)
    GM_ADDR scale_p1_f32,   // [1 or 2, D] F32 = 1 + scale
    GM_ADDR gate_tanh_f32,  // [1 or 2, D] F32 = tanh(gate) (optional)
    GM_ADDR out_f16,        // [T, D] F16 (optional)
    GM_ADDR out_i8,         // [T, D] INT8 (optional)
    GM_ADDR out_sc_f32,     // [T] F32 (padded to mult of 8!)
    int64_t T64,
    int64_t D64,
    int64_t L_txt64,
    uint64_t eps_bits,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T     = static_cast<int32_t>(T64);
    const int32_t D     = static_cast<int32_t>(D64);
    const int32_t L_txt = static_cast<int32_t>(L_txt64);
    if (T <= 0 || D <= 0 || D > 4096 || (D & 15) != 0) return;

    union { uint32_t u; float f; } ec;
    ec.u = static_cast<uint32_t>(eps_bits);
    const float eps   = ec.f;
    const float inv_d = 1.0f / static_cast<float>(D);

    const bool do_res   = (flags & 1LL) != 0;
    const bool dual_mod = (flags & 2LL) != 0;
    const bool emit_f16 = (flags & 4LL) != 0;
    const bool emit_i8  = (flags & 8LL) != 0;
    const bool res_only = (flags & 16LL) != 0;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    // Each core owns a contiguous, disjoint span, including its scale
    // bytes. Rounding every span up to eight rows strands most small jobs.
    const int32_t base = T / bnum;
    const int32_t rem = T % bnum;
    const int32_t t0 = bid * base + (bid < rem ? bid : rem);
    const int32_t my_n = base + (bid < rem ? 1 : 0);
    if (my_n == 0) return;

    constexpr int32_t SC_BLK = 64; // write scales in 64-float (256B) burst blocks
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_h16, b_delta16, b_gate, b_hf, b_df, b_mod, b_i8, b_work, b_sc, b_scbuf;
    pipe.InitBuffer(b_h16,   D * sizeof(half));    // 8 KB
    pipe.InitBuffer(b_delta16, D * sizeof(half));
    pipe.InitBuffer(b_gate, D * sizeof(float));
    pipe.InitBuffer(b_hf,    D * sizeof(float));   // 16 KB
    pipe.InitBuffer(b_df,    D * sizeof(float));   // 16 KB
    pipe.InitBuffer(b_mod,   D * sizeof(float));   // 16 KB
    pipe.InitBuffer(b_i8,    D * sizeof(int8_t));  // 4 KB
    pipe.InitBuffer(b_work,  4096);                // 4 KB
    pipe.InitBuffer(b_sc,    64);
    pipe.InitBuffer(b_scbuf, (SC_BLK + 8) * sizeof(float));

    LocalTensor<half>   u_h16   = b_h16.Get<half>();
    LocalTensor<half>   u_delta16 = b_delta16.Get<half>();
    LocalTensor<float>  u_gate = b_gate.Get<float>();
    LocalTensor<float>  u_hf    = b_hf.Get<float>();
    LocalTensor<float>  u_df    = b_df.Get<float>();
    LocalTensor<float>  u_mod   = b_mod.Get<float>();
    LocalTensor<int8_t> u_i8    = b_i8.Get<int8_t>();
    LocalTensor<float>  u_work  = b_work.Get<float>();
    LocalTensor<float>  u_sc    = b_sc.Get<float>();
    LocalTensor<float>  u_scbuf = b_scbuf.Get<float>();

    GlobalTensor<half>   g_h, g_delta, g_out16;
    GlobalTensor<float>  g_scale, g_gate, g_outsc;
    GlobalTensor<int8_t> g_outi8;

    g_h.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(h_f16), static_cast<int64_t>(T) * D);
    if (do_res) {
        g_delta.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(delta_f16), static_cast<int64_t>(T) * D);
        g_gate.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gate_tanh_f32), static_cast<int64_t>(dual_mod ? 2 : 1) * D);
    }
    if (!res_only) {
        g_scale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale_p1_f32), static_cast<int64_t>(dual_mod ? 2 : 1) * D);
    }
    if (emit_f16) g_out16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_f16), static_cast<int64_t>(T) * D);
    if (emit_i8) {
        g_outi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_i8), static_cast<int64_t>(T) * D);
        g_outsc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_sc_f32), (T + 7) & ~7);
    }

    // A contiguous span can cross the text/image boundary at most once.
    // Keep both affine vectors resident until that boundary.
    int64_t last_mod = -1;
    int32_t sc_cnt = 0;
    int32_t sc_base = t0;
    for (int32_t i = 0; i < my_n; ++i) {
        const int32_t t = t0 + i;
        const int64_t row_off = static_cast<int64_t>(t) * D;
        const int64_t mod_row = (dual_mod && t < L_txt) ? static_cast<int64_t>(D) : 0LL;

        DataCopy(u_h16, g_h[row_off], D);
        if (do_res) DataCopy(u_delta16, g_delta[row_off], D);
        if (mod_row != last_mod) {
            if (do_res) DataCopy(u_gate, g_gate[mod_row], D);
            if (!res_only) DataCopy(u_mod, g_scale[mod_row], D);
            last_mod = mod_row;
        }
        PipeBarrier<PIPE_ALL>();
        Cast(u_hf, u_h16, RoundMode::CAST_NONE, D);
        if (do_res) Cast(u_df, u_delta16, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        if (do_res) {
            Mul(u_df, u_df, u_gate, D);
            PipeBarrier<PIPE_V>();
            Add(u_hf, u_hf, u_df, D);
            PipeBarrier<PIPE_V>();
            Cast(u_h16, u_hf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_h[row_off], u_h16, D);
            PipeBarrier<PIPE_ALL>();
            if (res_only) continue;
        }

        ReduceSum(u_sc, u_hf, u_work, D);
        PipeBarrier<PIPE_ALL>();
        const float mean = u_sc.GetValue(0) * inv_d;
        Adds(u_df, u_hf, -mean, D);
        PipeBarrier<PIPE_V>();
        Mul(u_hf, u_df, u_df, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_hf, u_work, D);
        PipeBarrier<PIPE_ALL>();
        const float inv_std = vec_rsqrt_s(u_sc, u_sc.GetValue(0) * inv_d + eps);
        Muls(u_df, u_df, inv_std, D);
        PipeBarrier<PIPE_V>();
        Mul(u_df, u_df, u_mod, D);
        PipeBarrier<PIPE_V>();

        if (emit_f16) {
            Cast(u_h16, u_df, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_out16[row_off], u_h16, D);
            PipeBarrier<PIPE_ALL>();
        }
        if (emit_i8) {
            Abs(u_hf, u_df, D);
            PipeBarrier<PIPE_V>();
            ReduceMax(u_sc, u_hf, u_work, D, false);
            PipeBarrier<PIPE_ALL>();
            float amax = u_sc.GetValue(0);
            float sc   = amax / 127.0f;
            if (sc < 1.0e-8f) sc = 1.0e-8f;
            float inv_sc = 1.0f / sc;
            Muls(u_df, u_df, inv_sc, D);
            PipeBarrier<PIPE_V>();
            Mins(u_df, u_df, 127.0f, D);
            Maxs(u_df, u_df, -127.0f, D);
            PipeBarrier<PIPE_V>();
            Cast(u_h16, u_df, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_V>();
            Cast(u_i8, u_h16, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams out{1, static_cast<uint32_t>(D), 0, 0, 0};
            DataCopyPad(g_outi8[row_off], u_i8, out);
            PipeBarrier<PIPE_ALL>();
            u_scbuf.SetValue(sc_cnt++, sc);
            if (sc_cnt == SC_BLK || i + 1 == my_n) {
                // Only the owner of the final row writes format padding.
                if (t + 1 == T) {
                    for (int32_t k = 0; k < ((-T) & 7); ++k)
                        u_scbuf.SetValue(sc_cnt++, 1.0e-8f);
                }
                DataCopyExtParams sc_out{1, static_cast<uint32_t>(sc_cnt * sizeof(float)), 0, 0, 0};
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(g_outsc[sc_base], u_scbuf, sc_out);
                PipeBarrier<PIPE_ALL>();
                sc_base += sc_cnt;
                sc_cnt = 0;
            }
        }
    }
}

// =============================================================================
// K2: qimg21_fused_qk_norm_rope3d_f16 (VECTORIZED 8-HEAD BATCH — 6x FASTER!)
//   Processes 8 heads (1024 floats) per vector pass using WholeReduceSum +
//   single vectorized Rsqrt + 1024-elem Gather/Mul/Add.
//   flags bit 0 == 0: Adjacent-pair complex RoPE (Qwen-Image-2.1 DiT)
//   flags bit 0 == 1: Split-half RoPE (Qwen3-VL Text Encoder)
// =============================================================================
extern "C" __global__ __aicore__ void qimg21_fused_qk_norm_rope3d_f16(
    GM_ADDR qkv_f16,
    GM_ADDR q_norm_w_f32,
    GM_ADDR k_norm_w_f32,
    GM_ADDR rope_cos128,
    GM_ADDR rope_sin128,
    GM_ADDR q_out_f16,
    GM_ADDR k_out_f16,
    GM_ADDR v_out_f16,
    int64_t S64,
    int64_t kv_offset64,
    int64_t n_heads64,
    int64_t n_kv64,
    uint64_t eps_bits,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t S       = static_cast<int32_t>(S64);
    const int32_t kv_off  = static_cast<int32_t>(kv_offset64);
    const int32_t H       = static_cast<int32_t>(n_heads64);
    const int32_t HKV     = static_cast<int32_t>(n_kv64);
    constexpr int32_t HD  = 128;
    constexpr int32_t GH  = 8;          // 8 heads per vectorized batch!
    constexpr int32_t GL  = GH * HD;    // 1024 floats = 4 KB!
    if (S <= 0 || H <= 0 || HKV <= 0 || H > 32 || HKV > 32) return;

    const bool split_half = (flags & 1LL) != 0;
    const int32_t q_dim   = H * HD;
    const int32_t kv_dim  = HKV * HD;
    const int32_t qkv_dim = q_dim + 2 * kv_dim;
    const float inv_hd    = 1.0f / 128.0f;

    union { uint32_t u; float f; } ec;
    ec.u = static_cast<uint32_t>(eps_bits);
    const float eps = ec.f;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_in16, b_out16, b_qw8, b_kw8, b_cos8, b_sin8;
    TBuf<TPosition::VECCALC> b_vf, b_swap, b_t0, b_t1, b_idx8, b_rsq, b_tmp128;

    pipe.InitBuffer(b_in16,   q_dim * sizeof(half));    // 8 KB
    pipe.InitBuffer(b_out16,  q_dim * sizeof(half));    // 8 KB
    pipe.InitBuffer(b_qw8,    GL * sizeof(float));      // 4 KB (8x tiled q_norm_w)
    pipe.InitBuffer(b_kw8,    GL * sizeof(float));      // 4 KB (8x tiled k_norm_w)
    pipe.InitBuffer(b_cos8,   GL * sizeof(float));      // 4 KB (8x tiled cos)
    pipe.InitBuffer(b_sin8,   GL * sizeof(float));      // 4 KB (8x tiled sin)
    pipe.InitBuffer(b_vf,     GL * sizeof(float));      // 4 KB
    pipe.InitBuffer(b_swap,   GL * sizeof(float));      // 4 KB
    pipe.InitBuffer(b_t0,     GL * sizeof(float));      // 4 KB
    pipe.InitBuffer(b_t1,     GL * sizeof(float));      // 4 KB
    pipe.InitBuffer(b_idx8,   GL * sizeof(uint32_t));   // 4 KB
    pipe.InitBuffer(b_rsq,    64);                      // 64 B (8 floats + pad)
    pipe.InitBuffer(b_tmp128, HD * sizeof(float));      // 512 B

    LocalTensor<half>     u_in16   = b_in16.Get<half>();
    LocalTensor<half>     u_out16  = b_out16.Get<half>();
    LocalTensor<float>    u_qw8    = b_qw8.Get<float>();
    LocalTensor<float>    u_kw8    = b_kw8.Get<float>();
    LocalTensor<float>    u_cos8   = b_cos8.Get<float>();
    LocalTensor<float>    u_sin8   = b_sin8.Get<float>();
    LocalTensor<float>    u_vf     = b_vf.Get<float>();
    LocalTensor<float>    u_swap   = b_swap.Get<float>();
    LocalTensor<float>    u_t0     = b_t0.Get<float>();
    LocalTensor<float>    u_t1     = b_t1.Get<float>();
    LocalTensor<uint32_t> u_idx8   = b_idx8.Get<uint32_t>();
    LocalTensor<float>    u_rsq    = b_rsq.Get<float>();
    LocalTensor<float>    u_tmp128 = b_tmp128.Get<float>();

    GlobalTensor<half>  g_qkv, g_qout, g_kout, g_vout;
    GlobalTensor<float> g_qw, g_kw, g_cos, g_sin;
    g_qkv.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qkv_f16), static_cast<int64_t>(S) * qkv_dim);
    g_qout.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_out_f16), static_cast<int64_t>(S) * q_dim);
    g_kout.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_out_f16), static_cast<int64_t>(kv_off + S) * kv_dim);
    g_vout.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_out_f16), static_cast<int64_t>(kv_off + S) * kv_dim);
    g_qw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q_norm_w_f32), HD);
    g_kw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(k_norm_w_f32), HD);
    g_cos.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rope_cos128), static_cast<int64_t>(kv_off + S) * HD);
    g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rope_sin128), static_cast<int64_t>(kv_off + S) * HD);

    // Pre-build 8-head gather swap byte-offset table ONCE!
    for (int32_t h = 0; h < GH; ++h) {
        const uint32_t h_off = static_cast<uint32_t>(h * HD);
        if (!split_half) {
            for (int32_t i = 0; i < HD; ++i) {
                u_idx8.SetValue(h * HD + i, (h_off + static_cast<uint32_t>(i ^ 1)) * 4U);
            }
        } else {
            for (int32_t i = 0; i < HD; ++i) {
                u_idx8.SetValue(h * HD + i, (h_off + static_cast<uint32_t>((i < 64) ? (i + 64) : (i - 64))) * 4U);
            }
        }
    }
    // Load & tile q_norm_w and k_norm_w across 8 heads ONCE!
    DataCopy(u_tmp128, g_qw, HD);
    PipeBarrier<PIPE_ALL>();
    for (int32_t h = 0; h < GH; ++h) {
        DataCopy(u_qw8[h * HD], u_tmp128, HD);
    }
    PipeBarrier<PIPE_ALL>();
    DataCopy(u_tmp128, g_kw, HD);
    PipeBarrier<PIPE_ALL>();
    for (int32_t h = 0; h < GH; ++h) {
        DataCopy(u_kw8[h * HD], u_tmp128, HD);
    }
    PipeBarrier<PIPE_ALL>();

    auto norm_rope_heads_vec = [&](int32_t n_h, LocalTensor<float> &u_nw8) __aicore__ {
        for (int32_t h0 = 0; h0 < n_h; h0 += GH) {
            const int32_t cnt = (h0 + GH <= n_h) ? GH : (n_h - h0);
            const int32_t len = cnt * HD;
            const int32_t off = h0 * HD;

            Cast(u_vf, u_in16[off], RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();
            Mul(u_t0, u_vf, u_vf, len);
            PipeBarrier<PIPE_V>();
            // Single-instruction WholeReduceSum across 64-float blocks (128 floats = 2 blocks per head!)
            // First add hi-64 to lo-64 per head? Simpler: WholeReduceSum with mask=64, repeat=2*cnt, then pair-add!
            // Actually mask=64, repeat=cnt*2, srcRepStride=8 (8*32B = 256B = 64 floats)!
            WholeReduceSum<float>(u_t1, u_t0, 64, cnt * 2, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();
            for (int32_t j = 0; j < cnt; ++j) {
                float s2 = u_t1.GetValue(2 * j) + u_t1.GetValue(2 * j + 1);
                u_rsq.SetValue(j, s2 * inv_hd + eps);
            }
            PipeBarrier<PIPE_ALL>();
            Rsqrt(u_rsq, u_rsq, 8);
            PipeBarrier<PIPE_ALL>();
            for (int32_t j = 0; j < cnt; ++j) {
                const float inv_r = u_rsq.GetValue(j);
                Muls(u_vf[j * HD], u_vf[j * HD], inv_r, HD);
            }
            PipeBarrier<PIPE_V>();
            Mul(u_vf, u_vf, u_nw8, len);
            PipeBarrier<PIPE_V>();
            Gather(u_swap, u_vf, u_idx8, 0U, len);
            PipeBarrier<PIPE_V>();
            Mul(u_t0, u_vf, u_cos8, len);
            Mul(u_t1, u_swap, u_sin8, len);
            PipeBarrier<PIPE_V>();
            Add(u_vf, u_t0, u_t1, len);
            PipeBarrier<PIPE_V>();
            Cast(u_out16[off], u_vf, RoundMode::CAST_RINT, len);
            PipeBarrier<PIPE_V>();
        }
    };

    for (int32_t s = bid; s < S; s += bnum) {
        const int64_t base   = static_cast<int64_t>(s) * qkv_dim;
        const int64_t kv_pos = static_cast<int64_t>(kv_off + s);

        // 1. Copy V directly (overlap with cos/sin load!)
        DataCopy(u_in16, g_qkv[base + q_dim + kv_dim], kv_dim);
        DataCopy(u_tmp128, g_cos[kv_pos * HD], HD);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_vout[kv_pos * kv_dim], u_in16, kv_dim);
        for (int32_t h = 0; h < GH; ++h) DataCopy(u_cos8[h * HD], u_tmp128, HD);
        PipeBarrier<PIPE_ALL>();
        DataCopy(u_tmp128, g_sin[kv_pos * HD], HD);
        DataCopy(u_in16, g_qkv[base], q_dim);
        PipeBarrier<PIPE_ALL>();
        for (int32_t h = 0; h < GH; ++h) DataCopy(u_sin8[h * HD], u_tmp128, HD);
        PipeBarrier<PIPE_ALL>();

        // 2. Q: vectorized 8-head RMSNorm + RoPE -> q_out
        norm_rope_heads_vec(H, u_qw8);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_qout[static_cast<int64_t>(s) * q_dim], u_out16, q_dim);

        // 3. K: vectorized 8-head RMSNorm + RoPE -> k_out
        DataCopy(u_in16, g_qkv[base + q_dim], kv_dim);
        PipeBarrier<PIPE_ALL>();
        norm_rope_heads_vec(HKV, u_kw8);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_kout[kv_pos * kv_dim], u_out16, kv_dim);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// K3: qimg21_fused_swiglu_quant_i8_f16 (inter = 12288, cache-coherent scale DMA!)
// =============================================================================
extern "C" __global__ __aicore__ void qimg21_fused_swiglu_quant_i8_f16(
    GM_ADDR gate_up_f16,
    GM_ADDR y_f16_out,
    GM_ADDR y_i8_out,
    GM_ADDR y_sc_f32_out,
    int64_t T64,
    int64_t inter64,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t N = static_cast<int32_t>(inter64);
    if (T <= 0 || N <= 0 || N > 12288 || (N & 31) != 0) return;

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

    const int32_t H0 = (N <= 6144) ? N : (N / 2);
    const int32_t H1 = N - H0;
    constexpr int32_t SC_BLK = 64;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_g16, b_u16, b_out0, b_out1, b_tmp, b_i8, b_work, b_sc, b_scbuf;
    pipe.InitBuffer(b_g16,   H0 * sizeof(half));
    pipe.InitBuffer(b_u16,   H0 * sizeof(half));
    pipe.InitBuffer(b_out0,  H0 * sizeof(float));
    pipe.InitBuffer(b_out1,  (H1 > 0 ? H1 : 64) * sizeof(float));
    pipe.InitBuffer(b_tmp,   H0 * sizeof(float));
    pipe.InitBuffer(b_i8,    H0 * sizeof(int8_t));
    pipe.InitBuffer(b_work,  4096);
    pipe.InitBuffer(b_sc,    64);
    pipe.InitBuffer(b_scbuf, SC_BLK * sizeof(float));

    LocalTensor<half>   u_g16   = b_g16.Get<half>();
    LocalTensor<half>   u_u16   = b_u16.Get<half>();
    LocalTensor<float>  u_out0  = b_out0.Get<float>();
    LocalTensor<float>  u_out1  = b_out1.Get<float>();
    LocalTensor<float>  u_tmp   = b_tmp.Get<float>();
    LocalTensor<int8_t> u_i8    = b_i8.Get<int8_t>();
    LocalTensor<float>  u_work  = b_work.Get<float>();
    LocalTensor<float>  u_sc    = b_sc.Get<float>();
    LocalTensor<float>  u_scbuf = b_scbuf.Get<float>();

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

    int32_t sc_cnt = 0;
    int32_t sc_base = t0;
    for (int32_t i = 0; i < my_n; ++i) {
        const int32_t t = t0 + i;
        const int64_t base_in  = static_cast<int64_t>(t) * N * 2;
        const int64_t base_out = static_cast<int64_t>(t) * N;

        float m0 = compute_half(base_in, base_in + N, H0, u_out0);
        float m1 = (H1 > 0) ? compute_half(base_in + H0, base_in + N + H0, H1, u_out1) : 0.0f;

        if (emit_f16) {
            Cast(u_g16, u_out0, RoundMode::CAST_RINT, H0);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_yf16[base_out], u_g16, H0);
            if (H1 > 0) {
                Cast(u_u16, u_out1, RoundMode::CAST_RINT, H1);
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_yf16[base_out + H0], u_u16, H1);
            }
            PipeBarrier<PIPE_ALL>();
        }
        if (emit_i8) {
            float amax = (m0 > m1) ? m0 : m1;
            float sc   = amax / 127.0f;
            if (sc < 1.0e-8f) sc = 1.0e-8f;
            float inv_sc = 1.0f / sc;

            Muls(u_out0, u_out0, inv_sc, H0);
            PipeBarrier<PIPE_V>();
            Mins(u_out0, u_out0, 127.0f, H0);
            Maxs(u_out0, u_out0, -127.0f, H0);
            PipeBarrier<PIPE_V>();
            Cast(u_g16, u_out0, RoundMode::CAST_RINT, H0);
            PipeBarrier<PIPE_V>();
            Cast(u_i8, u_g16, RoundMode::CAST_RINT, H0);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_yi8[base_out], u_i8, H0);
            PipeBarrier<PIPE_ALL>();

            if (H1 > 0) {
                Muls(u_out1, u_out1, inv_sc, H1);
                PipeBarrier<PIPE_V>();
                Mins(u_out1, u_out1, 127.0f, H1);
                Maxs(u_out1, u_out1, -127.0f, H1);
                PipeBarrier<PIPE_V>();
                Cast(u_g16, u_out1, RoundMode::CAST_RINT, H1);
                PipeBarrier<PIPE_V>();
                Cast(u_i8, u_g16, RoundMode::CAST_RINT, H1);
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_yi8[base_out + H0], u_i8, H1);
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
// K4: qimg21_fused_vae_rmsnorm_silu_f16
// =============================================================================
extern "C" __global__ __aicore__ void qimg21_fused_vae_rmsnorm_silu_f16(
    GM_ADDR x_f16,
    GM_ADDR gamma_f32,
    GM_ADDR y_f16,
    int64_t C64,
    int64_t HW64,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t C = static_cast<int32_t>(C64);
    const int32_t HW = static_cast<int32_t>(HW64);
    if (C <= 0 || C > 1536 || HW <= 0) return;

    // Batch channels into strided reads and writes. Use shorter spatial
    // tiles for the small early feature maps to keep more cores active.
    const int32_t pixels = HW <= 3072 ? 64 : (HW <= 6144 ? 128 : 256);
    constexpr int32_t CAP = 8192;
    const int32_t batch = CAP / pixels;
    const int32_t tiles = (HW + pixels - 1) / pixels;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_half, b_x, b_sum, b_tmp, b_gamma, b_bcast;
    pipe.InitBuffer(b_half, CAP * sizeof(half));
    pipe.InitBuffer(b_x, CAP * sizeof(float));
    pipe.InitBuffer(b_tmp, CAP * sizeof(float));
    pipe.InitBuffer(b_sum, pixels * sizeof(float));
    pipe.InitBuffer(b_gamma, 1536 * sizeof(float));
    pipe.InitBuffer(b_bcast, batch * 8 * sizeof(float));
    auto h = b_half.Get<half>();
    auto x = b_x.Get<float>(), tmp = b_tmp.Get<float>(), sum = b_sum.Get<float>();
    auto gamma = b_gamma.Get<float>(), bcast = b_bcast.Get<float>();
    GlobalTensor<half> input, output;
    GlobalTensor<float> weights;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), C64 * HW);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_f16), C64 * HW);
    weights.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gamma_f32), C);

    DataCopyExtParams gamma_copy{1, uint32_t(C * sizeof(float)), 0, 0, 0};
    DataCopyPad(gamma, weights, gamma_copy, DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
    PipeBarrier<PIPE_ALL>();
    for (int32_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
        const int32_t pos = tile * pixels;
        const int32_t len = pos + pixels <= HW ? pixels : HW - pos;
        const uint32_t bytes = len * sizeof(half);
        const uint32_t gm_skip = (HW - len) * sizeof(half);
        const uint32_t ub_skip = (pixels - ((len + 15) & ~15)) / 16;
        auto read_batch = [&](int32_t c, int32_t n) __aicore__ {
            DataCopyExtParams cp{uint16_t(n), bytes, gm_skip, ub_skip, 0};
            DataCopyPad(h, input[int64_t(c) * HW + pos], cp,
                        DataCopyPadExtParams<half>{false, 0, 0, half(0)});
            PipeBarrier<PIPE_ALL>();
            Cast(x, h, RoundMode::CAST_NONE, n * pixels);
            PipeBarrier<PIPE_V>();
        };

        Duplicate(sum, 0.0f, pixels);
        PipeBarrier<PIPE_V>();
        for (int32_t c = 0; c < C; c += batch) {
            const int32_t n = c + batch <= C ? batch : C - c;
            read_batch(c, n);
            Mul(tmp, x, x, n * pixels);
            PipeBarrier<PIPE_V>();
            // Preserve the original FP32 summation order across channels.
            for (int32_t i = 0; i < n; ++i) {
                Add(sum, sum, tmp[i * pixels], pixels);
                PipeBarrier<PIPE_V>();
            }
        }
        Maxs(sum, sum, 1.0e-24f, pixels);
        PipeBarrier<PIPE_V>();
        Rsqrt(sum, sum, pixels);
        PipeBarrier<PIPE_V>();

        const uint8_t stride = static_cast<uint8_t>(pixels / 8);
        const BinaryRepeatParams per_pixel{1, 1, 1, stride, stride, 0};
        const BinaryRepeatParams per_channel{1, 1, 0, stride, stride, 1};
        for (int32_t c = 0; c < C; c += batch) {
            const int32_t n = c + batch <= C ? batch : C - c;
            const int32_t count = n * pixels;
            read_batch(c, n);
            Brcb(bcast, gamma[c], uint8_t((n + 7) / 8), BrcbRepeatParams(1, 8));
            for (int32_t j = 0; j < pixels; j += 64)
                Mul(x[j], x[j], sum[j], 64, n, per_pixel);
            PipeBarrier<PIPE_V>();
            for (int32_t j = 0; j < pixels; j += 64)
                Mul(x[j], x[j], bcast, 64, n, per_channel);
            PipeBarrier<PIPE_V>();
            if (flags & 1LL) {
                Muls(tmp, x, -1.0f, count);
                PipeBarrier<PIPE_V>();
                Exp(tmp, tmp, count);
                PipeBarrier<PIPE_V>();
                Adds(tmp, tmp, 1.0f, count);
                PipeBarrier<PIPE_V>();
                Div(x, x, tmp, count);
                PipeBarrier<PIPE_V>();
            }
            Cast(h, x, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams cp{uint16_t(n), bytes, ub_skip, gm_skip, 0};
            DataCopyPad(output[int64_t(c) * HW + pos], h, cp);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// Nearest upsampling duplicates each row vertically and horizontally. For
// DupUp the two output rows may come from consecutive input channels.
// Only the UB row pitch is padded. GM reads/writes cover exactly W or 2*W
// values, including when the latent width is not a multiple of 16.
template<bool Residual>
__aicore__ inline void vae_upsample(GM_ADDR x, GM_ADDR y, int32_t in_c, int32_t out_c,
                                    int32_t H, int32_t W) {
    if (in_c <= 0 || out_c <= 0 || H <= 0 || W <= 0) return;
    const int32_t pitch = (W + 15) & ~15;
    constexpr int32_t CAP = 4096;
    if (pitch > CAP || (in_c != out_c && in_c != 2 * out_c)) return;
    const bool split = in_c == 2 * out_c;
    const int32_t rows = CAP / pitch < H ? CAP / pitch : H;
    const int32_t size = rows * pitch;
    const int32_t tiles = (H + rows - 1) / rows;
    const uint32_t skip = (2 * pitch - ((2 * W + 15) & ~15)) / 16;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_in, b_out, b_idx, b_delta;
    pipe.InitBuffer(b_in, 2 * size * sizeof(half));
    pipe.InitBuffer(b_out, 4 * size * sizeof(half));
    pipe.InitBuffer(b_idx, 4 * size * sizeof(int32_t));
    pipe.InitBuffer(b_delta, 4 * size * sizeof(half));
    auto input = b_in.Get<half>(), up = b_out.Get<half>(), delta = b_delta.Get<half>();
    auto idx = b_idx.Get<int32_t>();
    auto pattern = b_delta.Get<int32_t>();

    // The repeated indices are byte offsets 0,0,2,2,4,4,... for FP16.
    CreateVecIndex(pattern, int32_t(0), 2 * pitch);
    PipeBarrier<PIPE_V>();
    ShiftRight(pattern, pattern, int32_t(1), 2 * pitch);
    PipeBarrier<PIPE_V>();
    ShiftLeft(pattern, pattern, int32_t(1), 2 * pitch);
    PipeBarrier<PIPE_V>();
    for (int32_t r = 0; r < rows; ++r) {
        const int32_t offset = r * pitch * 2;
        Adds(idx[4 * r * pitch], pattern, offset, 2 * pitch);
        Adds(idx[(4 * r + 2) * pitch], pattern, offset + (split ? 2 * size : 0), 2 * pitch);
    }
    PipeBarrier<PIPE_ALL>();

    GlobalTensor<half> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), int64_t(in_c) * H * W);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), int64_t(out_c) * H * W * 4);
    const DataCopyPadExtParams<half> pad{false, 0, 0, half(0)};
    for (int32_t job = GetBlockIdx(); job < out_c * tiles; job += GetBlockNum()) {
        const int32_t oc = job / tiles;
        const int32_t row = (job % tiles) * rows;
        const int32_t n = row + rows <= H ? rows : H - row;
        const int64_t xoff = (int64_t(split ? 2 * oc : oc) * H + row) * W;
        const int64_t yoff = (int64_t(oc) * H + row) * 4 * W;
        DataCopyExtParams load{uint16_t(n), uint32_t(W * 2), 0, 0, 0};
        DataCopyExtParams store{uint16_t(2 * n), uint32_t(W * 4), skip, 0, 0};
        DataCopyPad(input, src[xoff], load, pad);
        if (split) DataCopyPad(input[size], src[xoff + int64_t(H) * W], load, pad);
        if constexpr (Residual) {
            DataCopyExtParams read{uint16_t(2 * n), uint32_t(W * 4), 0, skip, 0};
            DataCopyPad(delta, dst[yoff], read, pad);
        }
        PipeBarrier<PIPE_ALL>();
        Gather(up, input, idx.ReinterpretCast<uint32_t>(), 0u, 4 * n * pitch);
        if constexpr (Residual) {
            PipeBarrier<PIPE_V>();
            Add(up, delta, up, 4 * n * pitch);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(dst[yoff], up, store);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// K5: qimg21_fused_vae_nearest2x_f16
// =============================================================================
extern "C" __global__ __aicore__ void qimg21_fused_vae_nearest2x_f16(
    GM_ADDR x_f16,
    GM_ADDR y_f16,
    int64_t C64,
    int64_t H64,
    int64_t W64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    vae_upsample<false>(x_f16, y_f16, C64, C64, H64, W64);
}

// =============================================================================
// K6: qimg21_fused_vae_dupup_add_f16
// =============================================================================
extern "C" __global__ __aicore__ void qimg21_fused_vae_dupup_add_f16(
    GM_ADDR x_in_f16,
    GM_ADDR y_io_f16,
    int64_t in_c64,
    int64_t out_c64,
    int64_t H64,
    int64_t W64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    vae_upsample<true>(x_in_f16, y_io_f16, in_c64, out_c64, H64, W64);
}

// =============================================================================
// K7: qimg21_fused_rmsnorm_quant_i8_f16 (D <= 4096)
//   flags:
//     bit 0 (1): ADD_RESIDUAL: res_f16[t] += x_f16[t] in-place, then use updated res_f16
//     bit 1 (2): DO_RMSNORM:   apply RMSNorm * gamma_f32 (pass gamma+1 for ZeroCenterRMSNorm!)
//     bit 2 (4): EMIT_F16:     write out_f16
//     bit 3 (8): EMIT_I8:      write out_i8 + out_sc_f32 (cache-coherent 8-aligned!)
// =============================================================================
extern "C" __global__ __aicore__ void qimg21_fused_rmsnorm_quant_i8_f16(
    GM_ADDR x_f16,
    GM_ADDR res_f16,
    GM_ADDR gamma_f32,
    GM_ADDR out_f16,
    GM_ADDR out_i8,
    GM_ADDR out_sc_f32,
    int64_t T64,
    int64_t D64,
    uint64_t eps_bits,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 4096 || (D & 15) != 0) return;

    union { uint32_t u; float f; } ec;
    ec.u = static_cast<uint32_t>(eps_bits);
    const float eps   = ec.f;
    const float inv_d = 1.0f / static_cast<float>(D);

    const bool do_res   = (flags & 1LL) != 0;
    const bool do_norm  = (flags & 2LL) != 0;
    const bool emit_f16 = (flags & 4LL) != 0;
    const bool emit_i8  = (flags & 8LL) != 0;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    const int32_t chunk = ((T + bnum - 1) / bnum + 7) & ~7;
    const int32_t t0    = bid * chunk;
    if (t0 >= T) return;
    int32_t t1 = t0 + chunk;
    if (t1 > T) t1 = T;
    const int32_t my_n = t1 - t0;

    constexpr int32_t SC_BLK = 64;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x16, b_xf, b_rf, b_gam, b_i8, b_work, b_sc, b_scbuf;
    pipe.InitBuffer(b_x16,   D * sizeof(half));
    pipe.InitBuffer(b_xf,    D * sizeof(float));
    pipe.InitBuffer(b_rf,    D * sizeof(float));
    pipe.InitBuffer(b_gam,   D * sizeof(float));
    pipe.InitBuffer(b_i8,    D * sizeof(int8_t));
    pipe.InitBuffer(b_work,  4096);
    pipe.InitBuffer(b_sc,    64);
    pipe.InitBuffer(b_scbuf, SC_BLK * sizeof(float));

    LocalTensor<half>   u_x16   = b_x16.Get<half>();
    LocalTensor<float>  u_xf    = b_xf.Get<float>();
    LocalTensor<float>  u_rf    = b_rf.Get<float>();
    LocalTensor<float>  u_gam   = b_gam.Get<float>();
    LocalTensor<int8_t> u_i8    = b_i8.Get<int8_t>();
    LocalTensor<float>  u_work  = b_work.Get<float>();
    LocalTensor<float>  u_sc    = b_sc.Get<float>();
    LocalTensor<float>  u_scbuf = b_scbuf.Get<float>();

    GlobalTensor<half>   g_x, g_res, g_out16;
    GlobalTensor<float>  g_gam, g_outsc;
    GlobalTensor<int8_t> g_outi8;

    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), static_cast<int64_t>(T) * D);
    if (do_res)   g_res.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(res_f16), static_cast<int64_t>(T) * D);
    if (do_norm)  g_gam.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gamma_f32), D);
    if (emit_f16) g_out16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_f16), static_cast<int64_t>(T) * D);
    if (emit_i8) {
        g_outi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_i8), static_cast<int64_t>(T) * D);
        g_outsc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_sc_f32), ((T + 7) & ~7) + SC_BLK);
    }

    if (do_norm) {
        DataCopy(u_gam, g_gam[0], D);
        PipeBarrier<PIPE_ALL>();
    }

    int32_t sc_cnt = 0;
    int32_t sc_base = t0;
    for (int32_t i = 0; i < my_n; ++i) {
        const int32_t t = t0 + i;
        const int64_t row_off = static_cast<int64_t>(t) * D;

        DataCopy(u_x16, g_x[row_off], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_x16, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        if (do_res) {
            DataCopy(u_x16, g_res[row_off], D);
            PipeBarrier<PIPE_ALL>();
            Cast(u_rf, u_x16, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Add(u_xf, u_xf, u_rf, D);
            PipeBarrier<PIPE_V>();
            Cast(u_x16, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_res[row_off], u_x16, D);
            PipeBarrier<PIPE_ALL>();
        }

        if (do_norm) {
            Mul(u_rf, u_xf, u_xf, D);
            PipeBarrier<PIPE_V>();
            ReduceSum(u_sc, u_rf, u_work, D);
            PipeBarrier<PIPE_ALL>();
            float inv_r = vec_rsqrt_s(u_sc, u_sc.GetValue(0) * inv_d + eps);
            Muls(u_xf, u_xf, inv_r, D);
            PipeBarrier<PIPE_V>();
            Mul(u_xf, u_xf, u_gam, D);
            PipeBarrier<PIPE_V>();
        }

        if (emit_f16) {
            Cast(u_x16, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_out16[row_off], u_x16, D);
            PipeBarrier<PIPE_ALL>();
        }
        if (emit_i8) {
            Abs(u_rf, u_xf, D);
            PipeBarrier<PIPE_V>();
            ReduceMax(u_sc, u_rf, u_work, D, false);
            PipeBarrier<PIPE_ALL>();
            float amax = u_sc.GetValue(0);
            float sc   = amax / 127.0f;
            if (sc < 1.0e-8f) sc = 1.0e-8f;
            float inv_sc = 1.0f / sc;
            Muls(u_xf, u_xf, inv_sc, D);
            PipeBarrier<PIPE_V>();
            Mins(u_xf, u_xf, 127.0f, D);
            Maxs(u_xf, u_xf, -127.0f, D);
            PipeBarrier<PIPE_V>();
            Cast(u_x16, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_V>();
            Cast(u_i8, u_x16, RoundMode::CAST_RINT, D);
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
// K8: qimg21_euler_step_f16
//   lat_f32[i] += dt * (float)pred_f16[i];
//   lat_f16[i]  = (half)lat_f32[i];
// =============================================================================
extern "C" __global__ __aicore__ void qimg21_euler_step_f16(
    GM_ADDR lat_f32,
    GM_ADDR pred_f16,
    GM_ADDR lat_f16_out,
    int64_t N64,
    uint64_t dt_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t N = static_cast<int32_t>(N64);
    if (N <= 0) return;

    union { uint32_t u; float f; } dc;
    dc.u = static_cast<uint32_t>(dt_bits);
    const float dt = dc.f;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());
    constexpr int32_t TILE = 4096;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_lf, b_pf, b_h16;
    pipe.InitBuffer(b_lf,  TILE * sizeof(float));
    pipe.InitBuffer(b_pf,  TILE * sizeof(float));
    pipe.InitBuffer(b_h16, TILE * sizeof(half));

    LocalTensor<float> u_lf  = b_lf.Get<float>();
    LocalTensor<float> u_pf  = b_pf.Get<float>();
    LocalTensor<half>  u_h16 = b_h16.Get<half>();

    GlobalTensor<float> g_lf;
    GlobalTensor<half>  g_p16, g_l16;
    g_lf.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lat_f32), N);
    g_p16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(pred_f16), N);
    g_l16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(lat_f16_out), N);

    const int32_t n_tiles = (N + TILE - 1) / TILE;
    for (int32_t ti = bid; ti < n_tiles; ti += bnum) {
        const int32_t off = ti * TILE;
        int32_t len = N - off;
        if (len > TILE) len = TILE;
        const int32_t alen = (len + 15) & ~15;
        DataCopy(u_lf,  g_lf[off],  alen);
        DataCopy(u_h16, g_p16[off], alen);
        PipeBarrier<PIPE_ALL>();
        Cast(u_pf, u_h16, RoundMode::CAST_NONE, alen);
        PipeBarrier<PIPE_V>();
        Axpy(u_lf, u_pf, dt, alen);
        PipeBarrier<PIPE_V>();
        Cast(u_h16, u_lf, RoundMode::CAST_RINT, alen);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_lf[off],  u_lf,  alen);
        DataCopy(g_l16[off], u_h16, alen);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// K9: Fused Q/K RMSNorm, adjacent-pair RoPE and INT8 Ulysses pack.
// =============================================================================
extern "C" __global__ __aicore__ void qimg21_qkv_rope_pack_ulysses_i8(
    GM_ADDR qkv_f16,
    GM_ADDR q_norm_w_f32,
    GM_ADDR k_norm_w_f32,
    GM_ADDR rope_cos128,
    GM_ADDR rope_sin128,
    GM_ADDR tx_i8,
    int64_t SL64,
    int64_t rope_off64,
    int64_t S_rope_max64,
    int64_t W64,
    int64_t HL64,
    uint64_t eps_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ominix_sp::pack_qkv_i8<true>(qkv_f16, q_norm_w_f32, k_norm_w_f32,
        rope_cos128, rope_sin128, tx_i8, SL64, W64, HL64, 128, rope_off64, S_rope_max64, eps_bits);
}

// =============================================================================
// K10: qimg21_ulysses_unpack_qkv_i8 -> BNSD Q [HL, S_cur, 128] & K/V [HL, S_kv_tot, 128] @ kv_off!
// =============================================================================
extern "C" __global__ __aicore__ void qimg21_ulysses_unpack_qkv_i8(
    GM_ADDR rx_i8,
    GM_ADDR q_bnsd_f16,
    GM_ADDR k_bnsd_f16,
    GM_ADDR v_bnsd_f16,
    int64_t W64,
    int64_t SL64,
    int64_t S_cur64,
    int64_t kv_off64,
    int64_t S_kv_tot64,
    int64_t HL64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t W        = static_cast<int32_t>(W64);
    const int32_t SL       = static_cast<int32_t>(SL64);
    const int32_t S_cur    = static_cast<int32_t>(S_cur64);
    const int32_t kv_off   = static_cast<int32_t>(kv_off64);
    const int32_t S_kv_tot = static_cast<int32_t>(S_kv_tot64);
    const int32_t HL       = static_cast<int32_t>(HL64);
    constexpr int32_t HD   = 128;
    const int32_t TILE     = (HL <= 8) ? 8 : 4; // TILE * HL <= 64!
    if (SL <= 0 || (SL & 7) != 0 || S_cur <= 0 || HL <= 0 || HL > 16) return;

    const int32_t blk_dim   = HL * HD;
    const int32_t sc_stride = (HL + 7) & ~7;
    const int64_t plane_d   = static_cast<int64_t>(SL) * blk_dim;
    const int64_t plane_s   = static_cast<int64_t>(SL) * sc_stride;
    const int64_t data_bytes_per_peer  = 3 * plane_d;
    const int64_t scale_halfs_per_peer = 3 * plane_s;
    const int64_t chunk_bytes = data_bytes_per_peer + scale_halfs_per_peer * 2;
    const int32_t n_tiles = (S_cur + TILE - 1) / TILE;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_i8, b_h16, b_f32, b_o16, b_sc16, b_scf;
    pipe.InitBuffer(b_i8,   TILE * blk_dim * sizeof(int8_t));
    pipe.InitBuffer(b_h16,  TILE * blk_dim * sizeof(half));
    pipe.InitBuffer(b_f32,  TILE * blk_dim * sizeof(float));
    pipe.InitBuffer(b_o16,  TILE * blk_dim * sizeof(half));
    pipe.InitBuffer(b_sc16, TILE * sc_stride * sizeof(half));
    pipe.InitBuffer(b_scf,  TILE * sc_stride * sizeof(float));

    LocalTensor<int8_t> u_i8   = b_i8.Get<int8_t>();
    LocalTensor<half>   u_h16  = b_h16.Get<half>(), u_o16 = b_o16.Get<half>();
    LocalTensor<float>  u_f32  = b_f32.Get<float>();
    LocalTensor<half>   u_sc16 = b_sc16.Get<half>();
    LocalTensor<float>  u_scf  = b_scf.Get<float>();

    GlobalTensor<half> g_qo, g_ko, g_vo;
    g_qo.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_bnsd_f16), static_cast<int64_t>(HL) * S_cur * HD);
    g_ko.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_bnsd_f16), static_cast<int64_t>(HL) * S_kv_tot * HD);
    g_vo.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_bnsd_f16), static_cast<int64_t>(HL) * S_kv_tot * HD);
    GlobalTensor<int8_t> g_rx_d;
    GlobalTensor<half>   g_rx_s;

    for (int32_t tile = bid; tile < n_tiles; tile += bnum) {
        const int32_t s0    = tile * TILE;
        const int32_t valid = (s0 + TILE <= S_cur) ? TILE : (S_cur - s0);
        const int32_t p     = s0 / SL;
        const int32_t ls0   = s0 - p * SL;
        const int64_t peer_base = static_cast<int64_t>(p) * chunk_bytes;
        g_rx_d.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(rx_i8) + peer_base, data_bytes_per_peer);
        g_rx_s.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(reinterpret_cast<__gm__ int8_t*>(rx_i8) + peer_base + data_bytes_per_peer), scale_halfs_per_peer);

        auto unpack_plane = [&](int32_t qkvi, GlobalTensor<half> &g_dst, int32_t dst_stride, int32_t dst_off) __aicore__ {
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
            PipeBarrier<PIPE_ALL>();
            for (int32_t h = 0; h < HL; ++h) {
                for (int32_t i = 0; i < valid; ++i) {
                    DataCopy(u_o16[(h * valid + i) * HD], u_h16[(i * HL + h) * HD], HD);
                }
            }
            PipeBarrier<PIPE_ALL>();
            for (int32_t h = 0; h < HL; ++h) {
                DataCopy(g_dst[(static_cast<int64_t>(h) * dst_stride + dst_off + s0) * HD], u_o16[h * valid * HD], valid * HD);
            }
            PipeBarrier<PIPE_ALL>();
        };

        unpack_plane(0, g_qo, S_cur,    0);
        unpack_plane(1, g_ko, S_kv_tot, kv_off);
        unpack_plane(2, g_vo, S_kv_tot, kv_off);
    }
}

// =============================================================================
// K11: qimg21_ulysses_pack_out_i8 (BNSD [HL, S_cur, 128] -> [W, SL, HL, 128] i8 + scales)
// =============================================================================
extern "C" __global__ __aicore__ void qimg21_ulysses_pack_out_i8(
    GM_ADDR o_bnsd_f16,
    GM_ADDR o_tx_i8,
    int64_t W64,
    int64_t SL64,
    int64_t S_cur64,
    int64_t HL64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t W     = static_cast<int32_t>(W64);
    const int32_t SL    = static_cast<int32_t>(SL64);
    const int32_t S_cur = static_cast<int32_t>(S_cur64);
    const int32_t HL    = static_cast<int32_t>(HL64);
    constexpr int32_t HD = 128;
    const int32_t TILE   = (HL <= 8) ? 8 : 4;
    if (SL <= 0 || (SL & 7) != 0 || HL <= 0 || HL > 16) return;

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
    pipe.InitBuffer(b_in16, TILE * blk_dim * sizeof(half));
    pipe.InitBuffer(b_tr16, TILE * blk_dim * sizeof(half));
    pipe.InitBuffer(b_f32,  TILE * blk_dim * sizeof(float));
    pipe.InitBuffer(b_abs,  TILE * blk_dim * sizeof(float));
    pipe.InitBuffer(b_red,  TILE * HL * 4 * sizeof(float));
    pipe.InitBuffer(b_i8,   TILE * blk_dim * sizeof(int8_t));
    pipe.InitBuffer(b_sc16, TILE * sc_stride * sizeof(half));

    LocalTensor<half>   u_in16 = b_in16.Get<half>(), u_tr16 = b_tr16.Get<half>();
    LocalTensor<float>  u_f32  = b_f32.Get<float>(), u_abs  = b_abs.Get<float>(), u_red = b_red.Get<float>();
    LocalTensor<int8_t> u_i8   = b_i8.Get<int8_t>();
    LocalTensor<half>   u_sc16 = b_sc16.Get<half>();

    GlobalTensor<half>   g_in, g_tx_s;
    GlobalTensor<int8_t> g_tx_d;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o_bnsd_f16), static_cast<int64_t>(HL) * S_cur * HD);

    for (int32_t job = bid; job < total_jobs; job += bnum) {
        const int32_t p     = job / n_tiles_per_peer;
        const int32_t ti    = job - p * n_tiles_per_peer;
        const int32_t ls0   = ti * TILE;
        const int32_t gs0   = p * SL + ls0;
        const int32_t valid = (gs0 >= S_cur) ? 0 : ((gs0 + TILE <= S_cur) ? TILE : (S_cur - gs0));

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
                DataCopy(u_in16[h * TILE * HD], g_in[(static_cast<int64_t>(h) * S_cur + gs0) * HD], valid * HD);
            }
            PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < TILE; ++i) {
                for (int32_t h = 0; h < HL; ++h) {
                    DataCopy(u_tr16[(i * HL + h) * HD], u_in16[(h * TILE + i) * HD], HD);
                }
            }
            PipeBarrier<PIPE_ALL>();
            Cast(u_f32, u_tr16, RoundMode::CAST_NONE, TILE * blk_dim);
            PipeBarrier<PIPE_V>();
            Abs(u_abs, u_f32, TILE * blk_dim);
            PipeBarrier<PIPE_V>();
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
// K12: qimg21_ulysses_unpack_out_i8_q8 -> Fused Row-Quantized [SL, 4096] INT8!
// =============================================================================
extern "C" __global__ __aicore__ void qimg21_ulysses_unpack_out_i8_q8(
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
    const int32_t W  = static_cast<int32_t>(W64);
    const int32_t SL = static_cast<int32_t>(SL64);
    const int32_t HL = static_cast<int32_t>(HL64);
    constexpr int32_t HD   = 128;
    constexpr int32_t TILE = 8;
    const int32_t blk_dim   = HL * HD;
    const int32_t sc_stride = (HL + 7) & ~7;
    const int32_t D = W * HL * HD;
    if (SL <= 0 || (SL & 7) != 0 || D != 4096 || HL <= 0 || HL > 16) return;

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

#include "../qwen_common/ascend_kernels/weight_quant.h"
extern "C" __global__ __aicore__ void qimg21_weight_quant_bf16_i8(
    GM_ADDR src, GM_ADDR dst, GM_ADDR scales, int64_t rows, int64_t cols, int64_t stride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    qwen_weight::quantize<bfloat16_t, true>(src, dst, scales, rows, cols, stride);
}
