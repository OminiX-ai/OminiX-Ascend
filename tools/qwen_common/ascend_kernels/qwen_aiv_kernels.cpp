// =============================================================================
// qwen_aiv_kernels.cpp — Standalone Ascend C (dav-c220-vec / Ascend 910B1/B2/B4)
//                        fused AIV kernels for Qwen3-ASR & Qwen3-TTS.
//
// Compiled via CANN 9.3:
//   ccec --cce-aicore-only --cce-aicore-arch=dav-c220-vec -O2 -x cce -std=c++17
//   ld.lld -m aicorelinux -Ttext=0 ... -static -o qwen_aiv_kernels.elf
//
// Loaded via aclrtBinaryLoadFromData(ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE) +
// aclrtBinaryGetFunction + aclrtLaunchKernelWithHostArgs (100% AclGraph-safe).
//
// Kernels:
//   1. qwen_fused_add_rmsnorm_quant_i8_f16   — Residual Add + RMSNorm(F32 gamma) + Dynamic INT8 Quant
//   2. qwen_fused_qk_norm_rope_kv_write_f16  — Q/K per-head RMSNorm + NEOX RoPE + direct K/V cache write (device-side pos/slot!)
//   3. qwen_fused_swiglu_quant_i8_f16        — Fused Gate+Up SwiGLU + Dynamic INT8 Quant (inter <= 6144 in 1 UB pass)
//   4. qwen_fused_dynamic_quant_f16_i8       — General per-row F16 -> (INT8, F32 scale)
//   5. qwen_fused_argmax_embed_f16           — Zero-sync ASR ArgMax(V=151936) + next-token embed + device pos/slot++
//   6. qwen_fused_cp_sample_embed_accum_f16  — Zero-sync TTS CP group sample (greedy/top-k) + embed + Talker accum
//   7. qwen_fused_bias_gelu_f16              — Native AudioEncoder bias + GELU in-place
//   8. qwen_fused_cp_attn_block_i8           — All-in-one CP attention sublayer (QK-Norm + RoPE + KV write + exact F32 GQA S<=32 + DynQuant I8)
//   9. qwen_fused_flash_decode_gqa_f16       — Multi-core online-softmax FlashDecode GQA (B=1..16, S=1..4096, device pos_i32, zero mask!)
//  10. qwen_fused_tts_next_emb_f16           — Zero-host TTS g0 lookup + CP accum + trailing text sum on NPU
// =============================================================================

#include "kernel_operator.h"

using namespace AscendC;

namespace {

__aicore__ inline float vec_sqrt_scalar(LocalTensor<float>& tmp, float x) {
    tmp.SetValue(0, x);
    PipeBarrier<PIPE_ALL>();
    Sqrt(tmp, tmp, 8);
    PipeBarrier<PIPE_ALL>();
    return tmp.GetValue(0);
}

__aicore__ inline float vec_exp_scalar(LocalTensor<float>& tmp, float x) {
    tmp.SetValue(0, x);
    PipeBarrier<PIPE_ALL>();
    Exp(tmp, tmp, 8);
    PipeBarrier<PIPE_ALL>();
    return tmp.GetValue(0);
}

__aicore__ inline float vec_ln_scalar(LocalTensor<float>& tmp, float x) {
    tmp.SetValue(0, x);
    PipeBarrier<PIPE_ALL>();
    Ln(tmp, tmp, 8);
    PipeBarrier<PIPE_ALL>();
    return tmp.GetValue(0);
}

// Deterministic SplitMix64 -> uniform float in (1e-7, 1 - 1e-7)
__aicore__ inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__aicore__ inline float u64_to_unit_float(uint64_t z) {
    // 24-bit mantissa uniform in (0, 1)
    uint32_t m = static_cast<uint32_t>((z >> 40) & 0xFFFFFFu);
    float u = (static_cast<float>(m) + 0.5f) * (1.0f / 16777216.0f);
    if (u < 1e-7f) u = 1e-7f;
    if (u > 1.0f - 1e-7f) u = 1.0f - 1e-7f;
    return u;
}

// Exact symmetric per-row dynamic INT8 quant in UB (matches aclnnDynamicQuant):
//   Input: u_xf [D] F32 (already rounded to F16 values if desired)
//   Outputs: u_i8 [D] INT8, returns scale = amax / 127.0f
__aicore__ inline float dynamic_quant_ub(
    LocalTensor<float>& u_xf,
    LocalTensor<float>& u_tmp,
    LocalTensor<half>& u_f16,
    LocalTensor<int8_t>& u_i8,
    LocalTensor<float>& u_work,
    LocalTensor<float>& u_sc,
    int32_t D)
{
    Abs(u_tmp, u_xf, D);
    PipeBarrier<PIPE_V>();
    ReduceMax(u_sc, u_tmp, u_work, D, false);
    PipeBarrier<PIPE_ALL>();
    float amax = u_sc.GetValue(0);
    float sc = amax / 127.0f;
    float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    Muls(u_tmp, u_xf, inv_sc, D);
    PipeBarrier<PIPE_V>();
    Maxs(u_tmp, u_tmp, -127.0f, D);
    PipeBarrier<PIPE_V>();
    Mins(u_tmp, u_tmp, 127.0f, D);
    PipeBarrier<PIPE_V>();

    // Round F32 -> I32 -> F32 -> F16 -> I8 to avoid F16 truncation bias
    LocalTensor<int32_t> u_i32 = u_xf.ReinterpretCast<int32_t>();
    Cast(u_i32, u_tmp, RoundMode::CAST_RINT, D);
    PipeBarrier<PIPE_V>();
    Cast(u_tmp, u_i32, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();
    Cast(u_f16, u_tmp, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();
    Cast(u_i8, u_f16, RoundMode::CAST_RINT, D);
    PipeBarrier<PIPE_ALL>();

    return sc;
}

} // namespace

// =============================================================================
// Kernel 1: qwen_fused_add_rmsnorm_quant_i8_f16
// Supports D <= 2048 (D=2048 Talker/ASR, D=1024 CP).
// flags:
//   bit 0 (1): has_residual — update residual_f16 += x_f16 in-place first
//   bit 1 (2): emit_i8      — emit dynamic INT8 (y_i8_out, y_sc_f32_out)
//   bit 2 (4): emit_f16     — emit normed F16 (y_f16_out)
// =============================================================================
extern "C" __global__ __aicore__ void qwen_fused_add_rmsnorm_quant_i8_f16(
    GM_ADDR x_f16,
    GM_ADDR residual_f16,
    GM_ADDR gamma_f32,
    GM_ADDR y_f16_out,
    GM_ADDR y_i8_out,
    GM_ADDR y_sc_f32_out,
    int64_t T64,
    int64_t D64,
    uint64_t eps_bits,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 2048) {
        return;
    }
    union { uint32_t u; float f; } eps_cvt;
    eps_cvt.u = static_cast<uint32_t>(eps_bits);
    const float eps = eps_cvt.f;
    const float inv_d = 1.0f / static_cast<float>(D);

    const bool has_res  = (flags & 1) != 0;
    const bool emit_i8  = (flags & 2) != 0;
    const bool emit_f16 = (flags & 4) != 0;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    constexpr int32_t MAX_D = 2048;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_gamma, buf_x, buf_res, buf_xf, buf_rf, buf_tmp, buf_i8, buf_work, buf_sc;
    pipe.InitBuffer(buf_gamma, MAX_D * sizeof(float));   // 8 KB
    pipe.InitBuffer(buf_x,     MAX_D * sizeof(half));    // 4 KB
    pipe.InitBuffer(buf_res,   MAX_D * sizeof(half));    // 4 KB
    pipe.InitBuffer(buf_xf,    MAX_D * sizeof(float));   // 8 KB
    pipe.InitBuffer(buf_rf,    MAX_D * sizeof(float));   // 8 KB
    pipe.InitBuffer(buf_tmp,   MAX_D * sizeof(float));   // 8 KB
    pipe.InitBuffer(buf_i8,    MAX_D * sizeof(int8_t));  // 2 KB
    pipe.InitBuffer(buf_work,  1024);                    // 1 KB
    pipe.InitBuffer(buf_sc,    32);                      // Total ~43 KB

    LocalTensor<float>  u_gamma = buf_gamma.Get<float>();
    LocalTensor<half>   u_x     = buf_x.Get<half>();
    LocalTensor<half>   u_res   = buf_res.Get<half>();
    LocalTensor<float>  u_xf    = buf_xf.Get<float>();
    LocalTensor<float>  u_rf    = buf_rf.Get<float>();
    LocalTensor<float>  u_tmp   = buf_tmp.Get<float>();
    LocalTensor<int8_t> u_i8    = buf_i8.Get<int8_t>();
    LocalTensor<float>  u_work  = buf_work.Get<float>();
    LocalTensor<float>  u_sc    = buf_sc.Get<float>();

    GlobalTensor<half>   g_x, g_res, g_yf16;
    GlobalTensor<float>  g_gamma, g_ysc;
    GlobalTensor<int8_t> g_yi8;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), (int64_t)T * D);
    g_gamma.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gamma_f32), D);
    if (has_res) {
        g_res.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(residual_f16), (int64_t)T * D);
    }
    if (emit_f16) {
        g_yf16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_f16_out), (int64_t)T * D);
    }
    if (emit_i8) {
        g_yi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y_i8_out), (int64_t)T * D);
        g_ysc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_sc_f32_out), T);
    }

    // Load F32 gamma once per AIV core
    DataCopy(u_gamma, g_gamma, D);
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams sc_out{1, 4, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        const int64_t row_off = (int64_t)r * D;
        DataCopy(u_x, g_x[row_off], D);
        if (has_res) {
            DataCopy(u_res, g_res[row_off], D);
        }
        PipeBarrier<PIPE_ALL>();

        Cast(u_xf, u_x, RoundMode::CAST_NONE, D);
        if (has_res) {
            Cast(u_rf, u_res, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Add(u_rf, u_rf, u_xf, D);
            PipeBarrier<PIPE_V>();
            Cast(u_res, u_rf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_res[row_off], u_res, D);
            // Match Add -> RmsNorm F16 intermediate rounding
            Cast(u_rf, u_res, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
        } else {
            PipeBarrier<PIPE_V>();
            Adds(u_rf, u_xf, 0.0f, D);
            PipeBarrier<PIPE_V>();
        }

        // Exact RMSNorm with F32 gamma
        Mul(u_tmp, u_rf, u_rf, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_tmp, u_work, D);
        PipeBarrier<PIPE_ALL>();
        float denom = vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * inv_d + eps);
        float inv_rms = 1.0f / denom;

        Muls(u_rf, u_rf, inv_rms, D);
        PipeBarrier<PIPE_V>();
        Mul(u_rf, u_rf, u_gamma, D);
        PipeBarrier<PIPE_V>();
        Cast(u_x, u_rf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();

        if (emit_f16) {
            DataCopy(g_yf16[row_off], u_x, D);
        }
        if (emit_i8) {
            Cast(u_rf, u_x, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            float sc = dynamic_quant_ub(u_rf, u_tmp, u_x, u_i8, u_work, u_sc, D);
            u_sc.SetValue(0, sc);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_yi8[row_off], u_i8, D);
            DataCopyPad(g_ysc[r], u_sc, sc_out);
            PipeBarrier<PIPE_ALL>();
        } else if (emit_f16) {
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// Kernel 2: qwen_fused_qk_norm_rope_kv_write_f16
// Replaces: QKV split + q_norm + k_norm + RoPE(Q) + RoPE(K) + V D2D memcpy
// Supports GQA (16Q/8KV, head_dim=128) for both Talker/ASR and CP.
// Reads pos_i32_dev[t] and slot_i32_dev[t] on-device -> position-independent aclGraph!
// =============================================================================
extern "C" __global__ __aicore__ void qwen_fused_qk_norm_rope_kv_write_f16(
    GM_ADDR qkv_f16,        // [T, q_dim + 2*kv_dim] F16
    GM_ADDR q_norm_w_f32,   // [head_dim] F32
    GM_ADDR k_norm_w_f32,   // [head_dim] F32
    GM_ADDR rope_cos_f16,   // [MAX_SEQ, head_dim] F16 (half-duplicated NEOX cos)
    GM_ADDR rope_sin_f16,   // [MAX_SEQ, head_dim] F16 (half-duplicated NEOX sin)
    GM_ADDR pos_i32_dev,    // [T] I32 RoPE position per token
    GM_ADDR slot_i32_dev,   // [T] I32 flat KV cache slot index per token
    GM_ADDR q_out_f16,      // [T, q_dim] F16
    GM_ADDR k_cache_f16,    // [total_slots, kv_dim] F16
    GM_ADDR v_cache_f16,    // [total_slots, kv_dim] F16
    int64_t T64,
    int64_t n_heads64,
    int64_t n_kv64,
    int64_t head_dim64,
    uint64_t eps_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T        = static_cast<int32_t>(T64);
    const int32_t n_heads  = static_cast<int32_t>(n_heads64);
    const int32_t n_kv     = static_cast<int32_t>(n_kv64);
    const int32_t head_dim = static_cast<int32_t>(head_dim64);
    if (T <= 0 || head_dim <= 0 || head_dim > 256 || (head_dim & 1) != 0) {
        return;
    }
    const int32_t half_dim = head_dim / 2;
    const int32_t q_dim    = n_heads * head_dim;
    const int32_t kv_dim   = n_kv * head_dim;
    const int32_t qkv_dim  = q_dim + 2 * kv_dim;
    const int32_t heads_per_tok = n_heads + n_kv;
    const int32_t total_items   = T * heads_per_tok;

    union { uint32_t u; float f; } eps_cvt;
    eps_cvt.u = static_cast<uint32_t>(eps_bits);
    const float eps = eps_cvt.f;
    const float inv_hd = 1.0f / static_cast<float>(head_dim);

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    constexpr int32_t MAX_HD = 256;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_qw, buf_kw, buf_h16, buf_v16, buf_hf, buf_swap, buf_tmp;
    TBuf<TPosition::VECCALC> buf_cos16, buf_sin16, buf_cosf, buf_sinf, buf_work, buf_sc, buf_meta;
    pipe.InitBuffer(buf_qw,    MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_kw,    MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_h16,   MAX_HD * sizeof(half));
    pipe.InitBuffer(buf_v16,   MAX_HD * sizeof(half));
    pipe.InitBuffer(buf_hf,    MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_swap,  MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_tmp,   MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_cos16, MAX_HD * sizeof(half));
    pipe.InitBuffer(buf_sin16, MAX_HD * sizeof(half));
    pipe.InitBuffer(buf_cosf,  MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_sinf,  MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_work,  512);
    pipe.InitBuffer(buf_sc,    32);
    pipe.InitBuffer(buf_meta,  64); // [0]=pos, [8]=slot (32B aligned)

    LocalTensor<float>   u_qw    = buf_qw.Get<float>();
    LocalTensor<float>   u_kw    = buf_kw.Get<float>();
    LocalTensor<half>    u_h16   = buf_h16.Get<half>();
    LocalTensor<half>    u_v16   = buf_v16.Get<half>();
    LocalTensor<float>   u_hf    = buf_hf.Get<float>();
    LocalTensor<float>   u_swap  = buf_swap.Get<float>();
    LocalTensor<float>   u_tmp   = buf_tmp.Get<float>();
    LocalTensor<half>    u_cos16 = buf_cos16.Get<half>();
    LocalTensor<half>    u_sin16 = buf_sin16.Get<half>();
    LocalTensor<float>   u_cosf  = buf_cosf.Get<float>();
    LocalTensor<float>   u_sinf  = buf_sinf.Get<float>();
    LocalTensor<float>   u_work  = buf_work.Get<float>();
    LocalTensor<float>   u_sc    = buf_sc.Get<float>();
    LocalTensor<int32_t> u_meta  = buf_meta.Get<int32_t>();

    GlobalTensor<half>    g_qkv, g_cos, g_sin, g_qout, g_kcache, g_vcache;
    GlobalTensor<float>   g_qw, g_kw;
    GlobalTensor<int32_t> g_pos, g_slot;
    g_qkv.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qkv_f16), (int64_t)T * qkv_dim);
    g_qw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q_norm_w_f32), head_dim);
    g_kw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(k_norm_w_f32), head_dim);
    g_cos.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rope_cos_f16));
    g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rope_sin_f16));
    g_pos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_i32_dev), T);
    g_slot.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_i32_dev), T);
    g_qout.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_out_f16), (int64_t)T * q_dim);
    g_kcache.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_cache_f16));
    g_vcache.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_cache_f16));

    // Load Q/K RMSNorm weights once per AIV core
    DataCopy(u_qw, g_qw, head_dim);
    DataCopy(u_kw, g_kw, head_dim);
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams i32_in{1, 4, 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_zero_i32{false, 0, 0, 0};

    int32_t cached_pos = -1;

    for (int32_t item = blk_idx; item < total_items; item += blk_dim) {
        const int32_t t = item / heads_per_tok;
        const int32_t h = item - t * heads_per_tok;

        DataCopyPad(u_meta[0], g_pos[t],  i32_in, pad_zero_i32);
        DataCopyPad(u_meta[8], g_slot[t], i32_in, pad_zero_i32);
        PipeBarrier<PIPE_ALL>();
        const int32_t pos  = u_meta.GetValue(0);
        const int32_t slot = u_meta.GetValue(8);
        if (pos < 0 || slot < 0) {
            continue;
        }

        if (pos != cached_pos) {
            DataCopy(u_cos16, g_cos[(int64_t)pos * head_dim], head_dim);
            DataCopy(u_sin16, g_sin[(int64_t)pos * head_dim], head_dim);
            PipeBarrier<PIPE_ALL>();
            Cast(u_cosf, u_cos16, RoundMode::CAST_NONE, head_dim);
            Cast(u_sinf, u_sin16, RoundMode::CAST_NONE, head_dim);
            PipeBarrier<PIPE_V>();
            cached_pos = pos;
        }

        const int64_t tok_base = (int64_t)t * qkv_dim;
        if (h < n_heads) {
            // Q head: RMSNorm + NEOX RoPE -> q_out_f16[t, h]
            DataCopy(u_h16, g_qkv[tok_base + (int64_t)h * head_dim], head_dim);
            PipeBarrier<PIPE_ALL>();

            Cast(u_hf, u_h16, RoundMode::CAST_NONE, head_dim);
            PipeBarrier<PIPE_V>();
            Mul(u_tmp, u_hf, u_hf, head_dim);
            PipeBarrier<PIPE_V>();
            ReduceSum(u_sc, u_tmp, u_work, head_dim);
            PipeBarrier<PIPE_ALL>();
            float inv_rms = 1.0f / vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * inv_hd + eps);
            Muls(u_hf, u_hf, inv_rms, head_dim);
            PipeBarrier<PIPE_V>();
            Mul(u_hf, u_hf, u_qw, head_dim);
            PipeBarrier<PIPE_V>();
            // Round to F16 between QK-norm and RoPE to match unfused F16 path
            Cast(u_h16, u_hf, RoundMode::CAST_RINT, head_dim);
            PipeBarrier<PIPE_V>();
            Cast(u_hf, u_h16, RoundMode::CAST_NONE, head_dim);
            PipeBarrier<PIPE_V>();

            // Vectorized NEOX half-rotation: swap = [-x_hi, +x_lo]
            Muls(u_swap[0],        u_hf[half_dim], -1.0f, half_dim);
            Adds(u_swap[half_dim], u_hf[0],         0.0f, half_dim);
            PipeBarrier<PIPE_V>();
            Mul(u_tmp,  u_hf,   u_cosf, head_dim);
            Mul(u_swap, u_swap, u_sinf, head_dim);
            PipeBarrier<PIPE_V>();
            Add(u_hf, u_tmp, u_swap, head_dim);
            PipeBarrier<PIPE_V>();
            Cast(u_h16, u_hf, RoundMode::CAST_RINT, head_dim);
            PipeBarrier<PIPE_ALL>();

            DataCopy(g_qout[(int64_t)t * q_dim + (int64_t)h * head_dim], u_h16, head_dim);
            PipeBarrier<PIPE_ALL>();
        } else {
            // K + V head pair: RMSNorm(K) + NEOX RoPE -> k_cache[slot, kh]; V -> v_cache[slot, kh]
            const int32_t kh = h - n_heads;
            const int64_t k_in_off = tok_base + q_dim + (int64_t)kh * head_dim;
            const int64_t v_in_off = tok_base + q_dim + kv_dim + (int64_t)kh * head_dim;
            DataCopy(u_h16, g_qkv[k_in_off], head_dim);
            DataCopy(u_v16, g_qkv[v_in_off], head_dim);
            PipeBarrier<PIPE_ALL>();

            // Write V directly to cache while computing K norm+RoPE
            const int64_t kv_out_off = (int64_t)slot * kv_dim + (int64_t)kh * head_dim;
            DataCopy(g_vcache[kv_out_off], u_v16, head_dim);

            Cast(u_hf, u_h16, RoundMode::CAST_NONE, head_dim);
            PipeBarrier<PIPE_V>();
            Mul(u_tmp, u_hf, u_hf, head_dim);
            PipeBarrier<PIPE_V>();
            ReduceSum(u_sc, u_tmp, u_work, head_dim);
            PipeBarrier<PIPE_ALL>();
            float inv_rms = 1.0f / vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * inv_hd + eps);
            Muls(u_hf, u_hf, inv_rms, head_dim);
            PipeBarrier<PIPE_V>();
            Mul(u_hf, u_hf, u_kw, head_dim);
            PipeBarrier<PIPE_V>();
            Cast(u_h16, u_hf, RoundMode::CAST_RINT, head_dim);
            PipeBarrier<PIPE_V>();
            Cast(u_hf, u_h16, RoundMode::CAST_NONE, head_dim);
            PipeBarrier<PIPE_V>();

            Muls(u_swap[0],        u_hf[half_dim], -1.0f, half_dim);
            Adds(u_swap[half_dim], u_hf[0],         0.0f, half_dim);
            PipeBarrier<PIPE_V>();
            Mul(u_tmp,  u_hf,   u_cosf, head_dim);
            Mul(u_swap, u_swap, u_sinf, head_dim);
            PipeBarrier<PIPE_V>();
            Add(u_hf, u_tmp, u_swap, head_dim);
            PipeBarrier<PIPE_V>();
            Cast(u_h16, u_hf, RoundMode::CAST_RINT, head_dim);
            PipeBarrier<PIPE_ALL>();

            DataCopy(g_kcache[kv_out_off], u_h16, head_dim);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// Kernel 3: qwen_fused_swiglu_quant_i8_f16
// Single UB pass over inter <= 6144 (Talker/ASR=6144, CP=3072):
//   y = F16(silu(gate) * up)
//   optional dynamic INT8 quant (y_i8_out, y_sc_f32_out)
// flags: bit 0 = emit_i8, bit 1 = emit_f16
// =============================================================================
extern "C" __global__ __aicore__ void qwen_fused_swiglu_quant_i8_f16(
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
    if (T <= 0 || N <= 0 || N > 6144) {
        return;
    }
    const int32_t N2 = N * 2;
    const bool emit_i8  = (flags & 1) != 0;
    const bool emit_f16 = (flags & 2) != 0;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    constexpr int32_t MAX_N = 6144;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_g16, buf_u16, buf_gf, buf_uf, buf_tmp, buf_i8, buf_work, buf_sc;
    pipe.InitBuffer(buf_g16,  MAX_N * sizeof(half));   // 12 KB
    pipe.InitBuffer(buf_u16,  MAX_N * sizeof(half));   // 12 KB
    pipe.InitBuffer(buf_gf,   MAX_N * sizeof(float));  // 24 KB
    pipe.InitBuffer(buf_uf,   MAX_N * sizeof(float));  // 24 KB
    pipe.InitBuffer(buf_tmp,  MAX_N * sizeof(float));  // 24 KB
    pipe.InitBuffer(buf_i8,   MAX_N * sizeof(int8_t)); //  6 KB
    pipe.InitBuffer(buf_work, 2048);                   //  2 KB
    pipe.InitBuffer(buf_sc,   32);                     // Total ~104 KB < 192 KB UB!

    LocalTensor<half>   u_g16  = buf_g16.Get<half>();
    LocalTensor<half>   u_u16  = buf_u16.Get<half>();
    LocalTensor<float>  u_gf   = buf_gf.Get<float>();
    LocalTensor<float>  u_uf   = buf_uf.Get<float>();
    LocalTensor<float>  u_tmp  = buf_tmp.Get<float>();
    LocalTensor<int8_t> u_i8   = buf_i8.Get<int8_t>();
    LocalTensor<float>  u_work = buf_work.Get<float>();
    LocalTensor<float>  u_sc   = buf_sc.Get<float>();

    GlobalTensor<half>   g_in, g_yf16;
    GlobalTensor<int8_t> g_yi8;
    GlobalTensor<float>  g_ysc;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gate_up_f16), (int64_t)T * N2);
    if (emit_f16) {
        g_yf16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_f16_out), (int64_t)T * N);
    }
    if (emit_i8) {
        g_yi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y_i8_out), (int64_t)T * N);
        g_ysc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_sc_f32_out), T);
    }

    DataCopyExtParams sc_out{1, 4, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        const int64_t in_off  = (int64_t)r * N2;
        const int64_t out_off = (int64_t)r * N;
        DataCopy(u_g16, g_in[in_off], N);
        DataCopy(u_u16, g_in[in_off + N], N);
        PipeBarrier<PIPE_ALL>();

        Cast(u_gf, u_g16, RoundMode::CAST_NONE, N);
        Cast(u_uf, u_u16, RoundMode::CAST_NONE, N);
        PipeBarrier<PIPE_V>();

        // silu(gate) = gate / (1 + exp(-max(gate, -80.0)))
        Maxs(u_tmp, u_gf, -80.0f, N);
        PipeBarrier<PIPE_V>();
        Muls(u_tmp, u_tmp, -1.0f, N);
        PipeBarrier<PIPE_V>();
        Exp(u_tmp, u_tmp, N);
        PipeBarrier<PIPE_V>();
        Adds(u_tmp, u_tmp, 1.0f, N);
        PipeBarrier<PIPE_V>();
        Div(u_tmp, u_gf, u_tmp, N);
        PipeBarrier<PIPE_V>();
        Mul(u_gf, u_tmp, u_uf, N);
        PipeBarrier<PIPE_V>();

        Cast(u_g16, u_gf, RoundMode::CAST_RINT, N);
        PipeBarrier<PIPE_ALL>();

        if (emit_f16) {
            DataCopy(g_yf16[out_off], u_g16, N);
        }
        if (emit_i8) {
            Cast(u_gf, u_g16, RoundMode::CAST_NONE, N);
            PipeBarrier<PIPE_V>();
            float sc = dynamic_quant_ub(u_gf, u_tmp, u_u16, u_i8, u_work, u_sc, N);
            u_sc.SetValue(0, sc);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_yi8[out_off], u_i8, N);
            DataCopyPad(g_ysc[r], u_sc, sc_out);
            PipeBarrier<PIPE_ALL>();
        } else if (emit_f16) {
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// Kernel 4: qwen_fused_dynamic_quant_f16_i8
// General per-row F16 -> (INT8, F32 scale) for D <= 6144.
// =============================================================================
extern "C" __global__ __aicore__ void qwen_fused_dynamic_quant_f16_i8(
    GM_ADDR x_f16,
    GM_ADDR y_i8_out,
    GM_ADDR y_sc_f32_out,
    int64_t T64,
    int64_t D64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 6144) {
        return;
    }

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    constexpr int32_t MAX_D = 6144;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_x16, buf_xf, buf_tmp, buf_i8, buf_work, buf_sc;
    pipe.InitBuffer(buf_x16,  MAX_D * sizeof(half));   // 12 KB
    pipe.InitBuffer(buf_xf,   MAX_D * sizeof(float));  // 24 KB
    pipe.InitBuffer(buf_tmp,  MAX_D * sizeof(float));  // 24 KB
    pipe.InitBuffer(buf_i8,   MAX_D * sizeof(int8_t)); //  6 KB
    pipe.InitBuffer(buf_work, 2048);                   //  2 KB
    pipe.InitBuffer(buf_sc,   32);                     // ~68 KB

    LocalTensor<half>   u_x16  = buf_x16.Get<half>();
    LocalTensor<float>  u_xf   = buf_xf.Get<float>();
    LocalTensor<float>  u_tmp  = buf_tmp.Get<float>();
    LocalTensor<int8_t> u_i8   = buf_i8.Get<int8_t>();
    LocalTensor<float>  u_work = buf_work.Get<float>();
    LocalTensor<float>  u_sc   = buf_sc.Get<float>();

    GlobalTensor<half>   g_x;
    GlobalTensor<int8_t> g_yi8;
    GlobalTensor<float>  g_ysc;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), (int64_t)T * D);
    g_yi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y_i8_out), (int64_t)T * D);
    g_ysc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_sc_f32_out), T);

    DataCopyExtParams sc_out{1, 4, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        const int64_t off = (int64_t)r * D;
        DataCopy(u_x16, g_x[off], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_x16, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        float sc = dynamic_quant_ub(u_xf, u_tmp, u_x16, u_i8, u_work, u_sc, D);
        u_sc.SetValue(0, sc);
        PipeBarrier<PIPE_ALL>();

        DataCopy(g_yi8[off], u_i8, D);
        DataCopyPad(g_ysc[r], u_sc, sc_out);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 5: qwen_fused_argmax_embed_f16
// Zero-sync Qwen3-ASR decode tail:
//   - ArgMax over logits_f16[b, 0..V-1] (V = 151936) in 4096-elem UB tiles
//   - Writes tok_id_i32_out[b] (4 bytes)
//   - Copies tok_embd_f16[tok, 0..D-1] -> next_emb_f16[b, 0..D-1] on NPU
//   - Optionally increments pos_i32_dev[b] and slot_i32_dev[b] by +1 on NPU
// flags: bit 0 = write_next_emb, bit 1 = inc_pos_slot
// =============================================================================
extern "C" __global__ __aicore__ void qwen_fused_argmax_embed_f16(
    GM_ADDR logits_f16,
    GM_ADDR tok_embd_f16,
    GM_ADDR tok_id_i32_out,
    GM_ADDR next_emb_f16,
    GM_ADDR pos_i32_dev,
    GM_ADDR slot_i32_dev,
    int64_t B64,
    int64_t V64,
    int64_t D64,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t B = static_cast<int32_t>(B64);
    const int32_t V = static_cast<int32_t>(V64);
    const int32_t D = static_cast<int32_t>(D64);
    if (B <= 0 || V <= 0 || D <= 0 || D > 2048) {
        return;
    }
    const bool write_emb = (flags & 1) != 0;
    const bool inc_pos   = (flags & 2) != 0;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    constexpr int32_t CHUNK = 4096;
    constexpr int32_t MAX_D = 2048;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_h16, buf_f32, buf_work, buf_red, buf_emb, buf_i32;
    pipe.InitBuffer(buf_h16,  CHUNK * sizeof(half));   // 8 KB
    pipe.InitBuffer(buf_f32,  CHUNK * sizeof(float));  // 16 KB
    pipe.InitBuffer(buf_work, 2048);                   // 2 KB
    pipe.InitBuffer(buf_red,  32);
    pipe.InitBuffer(buf_emb,  MAX_D * sizeof(half));   // 4 KB
    pipe.InitBuffer(buf_i32,  96);                     // [0]=tok, [8]=pos, [16]=slot

    LocalTensor<half>     u_h16     = buf_h16.Get<half>();
    LocalTensor<float>    u_f32     = buf_f32.Get<float>();
    LocalTensor<float>    u_work    = buf_work.Get<float>();
    LocalTensor<float>    u_red     = buf_red.Get<float>();
    LocalTensor<uint32_t> u_red_u32 = buf_red.Get<uint32_t>();
    LocalTensor<half>     u_emb     = buf_emb.Get<half>();
    LocalTensor<int32_t>  u_i32     = buf_i32.Get<int32_t>();

    GlobalTensor<half>    g_logits, g_embd, g_next;
    GlobalTensor<int32_t> g_tok, g_pos, g_slot;
    g_logits.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(logits_f16), (int64_t)B * V);
    g_tok.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_id_i32_out), B);
    if (write_emb) {
        g_embd.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(tok_embd_f16), (int64_t)V * D);
        g_next.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(next_emb_f16), (int64_t)B * D);
    }
    if (inc_pos) {
        g_pos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_i32_dev), B);
        g_slot.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_i32_dev), B);
    }

    DataCopyExtParams i32_io{1, 4, 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_zero_i32{false, 0, 0, 0};

    for (int32_t b = blk_idx; b < B; b += blk_dim) {
        float best_val = -3.4e38f;
        int32_t best_idx = 0;
        const int64_t row_base = (int64_t)b * V;

        for (int32_t off = 0; off < V; off += CHUNK) {
            int32_t n = V - off;
            if (n > CHUNK) n = CHUNK;
            // Align copy count up to 16 halfs (32B) if needed; V=151936 is already multiple of 128
            DataCopy(u_h16, g_logits[row_base + off], n);
            PipeBarrier<PIPE_ALL>();
            Cast(u_f32, u_h16, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            ReduceMax(u_red, u_f32, u_work, n, true);
            PipeBarrier<PIPE_ALL>();
            float cv = u_red.GetValue(0);
            int32_t ci = static_cast<int32_t>(u_red_u32.GetValue(1)) + off;
            if (cv > best_val) {
                best_val = cv;
                best_idx = ci;
            }
        }

        u_i32.SetValue(0, best_idx);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_tok[b], u_i32[0], i32_io);

        if (write_emb) {
            DataCopy(u_emb, g_embd[(int64_t)best_idx * D], D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_next[(int64_t)b * D], u_emb, D);
        }
        if (inc_pos) {
            DataCopyPad(u_i32[8],  g_pos[b],  i32_io, pad_zero_i32);
            DataCopyPad(u_i32[16], g_slot[b], i32_io, pad_zero_i32);
            PipeBarrier<PIPE_ALL>();
            u_i32.SetValue(8,  u_i32.GetValue(8)  + 1);
            u_i32.SetValue(16, u_i32.GetValue(16) + 1);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(g_pos[b],  u_i32[8],  i32_io);
            DataCopyPad(g_slot[b], u_i32[16], i32_io);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 6: qwen_fused_cp_sample_embed_accum_f16
// Zero-sync Qwen3-TTS Code Predictor step (runs inside ONE 15-group aclGraph!):
//   - Greedy ArgMax (flags bit 0 == 0 or top_k == 1) OR exact Top-K categorical
//     sampling (top_k <= 64, deterministic SplitMix64 from *step_seed_u64_dev)
//   - Writes group_tokens_i32[group_idx]
//   - Copies codec_emb_f16[sampled] -> cp_next_in_f16 (if flags bit 1)
//   - Accumulates talker_accum_f16 += codec_emb_f16[sampled] in F32 (if flags bit 2)
// Single-block kernel (numBlocks = 1).
// =============================================================================
extern "C" __global__ __aicore__ void qwen_fused_cp_sample_embed_accum_f16(
    GM_ADDR logits_f16,
    GM_ADDR codec_emb_f16,
    GM_ADDR group_tokens_i32,
    GM_ADDR cp_next_in_f16,
    GM_ADDR talker_accum_f16,
    GM_ADDR step_seed_u64_dev,
    int64_t group_idx64,
    int64_t vocab64,
    int64_t talker_dim64,
    int64_t top_k64,
    uint64_t inv_temp_bits,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t B = static_cast<int32_t>((flags >> 16) & 0xFFFFLL);
    if (B <= 0) B = 1;
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (blk_idx >= B) {
        return;
    }
    const int32_t g_idx = static_cast<int32_t>(group_idx64);
    const int32_t V     = static_cast<int32_t>(vocab64);
    const int32_t D     = static_cast<int32_t>(talker_dim64);
    int32_t top_k       = static_cast<int32_t>(top_k64);
    if (V <= 0 || V > 4096 || D <= 0 || D > 2048) {
        return;
    }

    union { uint32_t u; float f; } it_cvt;
    it_cvt.u = static_cast<uint32_t>(inv_temp_bits);
    const float inv_temp = it_cvt.f;

    const bool do_sample    = (flags & 1) != 0 && (top_k != 1) && (inv_temp > 0.0f);
    const bool write_cp_nxt = (flags & 2) != 0;
    const bool accum_talker = (flags & 4) != 0;
    const bool reset_accum  = (flags & 8) != 0;

    constexpr int32_t MAX_V = 4096;
    constexpr int32_t MAX_D = 2048;
    constexpr int32_t MAX_K = 64;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_l16, buf_lf, buf_work, buf_red, buf_sc;
    TBuf<TPosition::VECCALC> buf_emb16, buf_acc16, buf_embf, buf_accf;
    TBuf<TPosition::VECCALC> buf_tok, buf_seed, buf_kval, buf_kidx;
    pipe.InitBuffer(buf_l16,   MAX_V * sizeof(half));     // 8 KB
    pipe.InitBuffer(buf_lf,    MAX_V * sizeof(float));    // 16 KB
    pipe.InitBuffer(buf_work,  2048);                     // 2 KB
    pipe.InitBuffer(buf_red,   32);
    pipe.InitBuffer(buf_sc,    32);
    pipe.InitBuffer(buf_emb16, MAX_D * sizeof(half));     // 4 KB
    pipe.InitBuffer(buf_acc16, MAX_D * sizeof(half));     // 4 KB
    pipe.InitBuffer(buf_embf,  MAX_D * sizeof(float));    // 8 KB
    pipe.InitBuffer(buf_accf,  MAX_D * sizeof(float));    // 8 KB
    pipe.InitBuffer(buf_tok,   32);
    pipe.InitBuffer(buf_seed,  32);
    pipe.InitBuffer(buf_kval,  MAX_K * sizeof(float));    // 256 B
    pipe.InitBuffer(buf_kidx,  MAX_K * sizeof(int32_t));  // 256 B (Total ~51 KB)

    LocalTensor<half>     u_l16     = buf_l16.Get<half>();
    LocalTensor<float>    u_lf      = buf_lf.Get<float>();
    LocalTensor<float>    u_work    = buf_work.Get<float>();
    LocalTensor<float>    u_red     = buf_red.Get<float>();
    LocalTensor<uint32_t> u_red_u32 = buf_red.Get<uint32_t>();
    LocalTensor<float>    u_sc      = buf_sc.Get<float>();
    LocalTensor<half>     u_emb16   = buf_emb16.Get<half>();
    LocalTensor<half>     u_acc16   = buf_acc16.Get<half>();
    LocalTensor<float>    u_embf    = buf_embf.Get<float>();
    LocalTensor<float>    u_accf    = buf_accf.Get<float>();
    LocalTensor<int32_t>  u_tok     = buf_tok.Get<int32_t>();
    LocalTensor<uint64_t> u_seed    = buf_seed.Get<uint64_t>();
    LocalTensor<float>    u_kval    = buf_kval.Get<float>();
    LocalTensor<int32_t>  u_kidx    = buf_kidx.Get<int32_t>();

    GlobalTensor<half>     g_logits, g_emb, g_cp_nxt, g_acc;
    GlobalTensor<int32_t>  g_toks;
    GlobalTensor<uint64_t> g_seed;
    g_logits.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(logits_f16), (int64_t)B * V);
    g_emb.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(codec_emb_f16), (int64_t)V * D);
    g_toks.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(group_tokens_i32), (int64_t)B * 16);
    if (write_cp_nxt) {
        g_cp_nxt.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(cp_next_in_f16), (int64_t)B * D);
    }
    if (accum_talker) {
        g_acc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(talker_accum_f16), (int64_t)B * D);
    }
    if (do_sample) {
        g_seed.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(step_seed_u64_dev), B);
    }

    DataCopyExtParams u64_in{1, 8, 0, 0, 0};
    DataCopyPadExtParams<uint64_t> pad_zero_u64{false, 0, 0, 0};
    DataCopyExtParams i32_out{1, 4, 0, 0, 0};

    for (int32_t b = blk_idx; b < B; b += blk_dim) {
        const int64_t log_off = (int64_t)b * V;
        const int64_t emb_off = (int64_t)b * D;

        DataCopy(u_l16, g_logits[log_off], V);
        PipeBarrier<PIPE_ALL>();
        Cast(u_lf, u_l16, RoundMode::CAST_NONE, V);
        PipeBarrier<PIPE_V>();

        int32_t sampled = 0;

        if (!do_sample) {
            ReduceMax(u_red, u_lf, u_work, V, true);
            PipeBarrier<PIPE_ALL>();
            sampled = static_cast<int32_t>(u_red_u32.GetValue(1));
        } else {
            DataCopyPad(u_seed, g_seed[b], u64_in, pad_zero_u64);
            PipeBarrier<PIPE_ALL>();
            uint64_t seed = u_seed.GetValue(0) ^ (static_cast<uint64_t>(g_idx + 1) * 0x9E3779B97F4A7C15ULL);

            Muls(u_lf, u_lf, inv_temp, V);
            PipeBarrier<PIPE_V>();

            int32_t eff_k = top_k;
            if (eff_k <= 0 || eff_k > MAX_K) eff_k = MAX_K;
            if (eff_k > V) eff_k = V;

            for (int32_t k = 0; k < eff_k; ++k) {
                ReduceMax(u_red, u_lf, u_work, V, true);
                PipeBarrier<PIPE_ALL>();
                float v = u_red.GetValue(0);
                int32_t idx = static_cast<int32_t>(u_red_u32.GetValue(1));
                if (idx < 0 || idx >= V) idx = 0;
                u_kval.SetValue(k, v);
                u_kidx.SetValue(k, idx);
                u_lf.SetValue(idx, -3.4e38f);
                PipeBarrier<PIPE_ALL>();
            }

            float max_v = u_kval.GetValue(0);
            float sum_p = 0.0f;
            for (int32_t k = 0; k < eff_k; ++k) {
                float diff = u_kval.GetValue(k) - max_v;
                if (diff < -80.0f) diff = -80.0f;
                float p = vec_exp_scalar(u_sc, diff);
                u_kval.SetValue(k, p);
                sum_p += p;
            }
            float r = u64_to_unit_float(splitmix64(seed)) * sum_p;
            float cdf = 0.0f;
            sampled = u_kidx.GetValue(eff_k - 1);
            for (int32_t k = 0; k < eff_k; ++k) {
                cdf += u_kval.GetValue(k);
                if (r <= cdf) {
                    sampled = u_kidx.GetValue(k);
                    break;
                }
            }
        }

        if (sampled < 0 || sampled >= V) {
            sampled = 0;
        }

        // 1. Write sampled group token ID
        u_tok.SetValue(0, sampled);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_toks[(int64_t)b * 16 + g_idx], u_tok[0], i32_out);

        // 2. Load codec_emb[sampled, 0..D-1] once and feed both CP next step + Talker next-frame accum
        if (write_cp_nxt || accum_talker) {
            DataCopy(u_emb16, g_emb[(int64_t)sampled * D], D);
            if (accum_talker && !reset_accum) {
                DataCopy(u_acc16, g_acc[emb_off], D);
            }
            PipeBarrier<PIPE_ALL>();

            if (write_cp_nxt) {
                DataCopy(g_cp_nxt[emb_off], u_emb16, D);
            }
            if (accum_talker) {
                if (reset_accum) {
                    DataCopy(g_acc[emb_off], u_emb16, D);
                } else {
                    Cast(u_embf, u_emb16, RoundMode::CAST_NONE, D);
                    Cast(u_accf, u_acc16, RoundMode::CAST_NONE, D);
                    PipeBarrier<PIPE_V>();
                    Add(u_accf, u_accf, u_embf, D);
                    PipeBarrier<PIPE_V>();
                    Cast(u_acc16, u_accf, RoundMode::CAST_RINT, D);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(g_acc[emb_off], u_acc16, D);
                }
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// Kernel 7: qwen_fused_bias_gelu_f16
// In-place x[r, c] = GELU(x[r, c] + bias[c]) for Native CANN 9.3 AudioEncoder.
// flags:
//   bit 0 (1): add_bias
//   bit 1 (2): apply_gelu_tanh (fast tanh approx)
//   bit 2 (4): apply_gelu_erf  (Abramowitz-Stegun 7.1.26 erf approx, max err < 1.5e-7)
// =============================================================================
extern "C" __global__ __aicore__ void qwen_fused_bias_gelu_f16(
    GM_ADDR x_f16,
    GM_ADDR bias_f16,
    int64_t rows64,
    int64_t cols64,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t rows = static_cast<int32_t>(rows64);
    const int32_t cols = static_cast<int32_t>(cols64);
    if (rows <= 0 || cols <= 0) {
        return;
    }
    const bool add_bias  = (flags & 1) != 0;
    const bool gelu_tanh = (flags & 2) != 0;
    const bool gelu_erf  = (flags & 4) != 0;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    constexpr int32_t CHUNK = 2048;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_x16, buf_b16, buf_xf, buf_bf, buf_t1, buf_t2, buf_t3;
    pipe.InitBuffer(buf_x16, CHUNK * sizeof(half));
    pipe.InitBuffer(buf_b16, CHUNK * sizeof(half));
    pipe.InitBuffer(buf_xf,  CHUNK * sizeof(float));
    pipe.InitBuffer(buf_bf,  CHUNK * sizeof(float));
    pipe.InitBuffer(buf_t1,  CHUNK * sizeof(float));
    pipe.InitBuffer(buf_t2,  CHUNK * sizeof(float));
    pipe.InitBuffer(buf_t3,  CHUNK * sizeof(float));

    LocalTensor<half>  u_x16 = buf_x16.Get<half>();
    LocalTensor<half>  u_b16 = buf_b16.Get<half>();
    LocalTensor<float> u_xf  = buf_xf.Get<float>();
    LocalTensor<float> u_bf  = buf_bf.Get<float>();
    LocalTensor<float> u_t1  = buf_t1.Get<float>();
    LocalTensor<float> u_t2  = buf_t2.Get<float>();
    LocalTensor<float> u_t3  = buf_t3.Get<float>();

    GlobalTensor<half> g_x, g_b;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), (int64_t)rows * cols);
    if (add_bias) {
        g_b.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bias_f16), cols);
    }

    for (int32_t r = blk_idx; r < rows; r += blk_dim) {
        const int64_t row_off = (int64_t)r * cols;
        for (int32_t c = 0; c < cols; c += CHUNK) {
            int32_t n = cols - c;
            if (n > CHUNK) n = CHUNK;

            DataCopy(u_x16, g_x[row_off + c], n);
            if (add_bias) {
                DataCopy(u_b16, g_b[c], n);
            }
            PipeBarrier<PIPE_ALL>();

            Cast(u_xf, u_x16, RoundMode::CAST_NONE, n);
            if (add_bias) {
                Cast(u_bf, u_b16, RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
                Add(u_xf, u_xf, u_bf, n);
            }
            PipeBarrier<PIPE_V>();

            if (gelu_tanh) {
                // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
                // tanh(z) = 1 - 2 / (exp(2z) + 1)
                Mul(u_t1, u_xf, u_xf, n);
                PipeBarrier<PIPE_V>();
                Mul(u_t1, u_t1, u_xf, n);
                PipeBarrier<PIPE_V>();
                Muls(u_t1, u_t1, 0.044715f, n);
                PipeBarrier<PIPE_V>();
                Add(u_t1, u_t1, u_xf, n);
                PipeBarrier<PIPE_V>();
                Muls(u_t1, u_t1, 1.5957691216f, n); // 2 * sqrt(2/pi)
                PipeBarrier<PIPE_V>();
                // sigmoid(2z) = 1 / (1 + exp(-2z)), so 0.5*(1+tanh(z)) = sigmoid(2z)
                Maxs(u_t1, u_t1, -80.0f, n);
                PipeBarrier<PIPE_V>();
                Muls(u_t1, u_t1, -1.0f, n);
                PipeBarrier<PIPE_V>();
                Exp(u_t1, u_t1, n);
                PipeBarrier<PIPE_V>();
                Adds(u_t1, u_t1, 1.0f, n);
                PipeBarrier<PIPE_V>();
                Div(u_xf, u_xf, u_t1, n);
                PipeBarrier<PIPE_V>();
            } else if (gelu_erf) {
                // Exact GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
                // Abramowitz-Stegun 7.1.26 on z = |x| / sqrt(2):
                //   t = 1 / (1 + p*z), p = 0.3275911
                //   erfc(z) = t*(a1 + t*(a2 + t*(a3 + t*(a4 + t*a5)))) * exp(-z^2)
                //   if x >= 0: 0.5 * x * (2 - erfc(z))
                //   if x <  0: 0.5 * x * erfc(z)
                // Vectorized via sign-preserving formula:
                //   erf(x/sqrt(2)) = sign(x) * (1 - erfc(z))
                //   using z_signed = x * 0.70710678f
                Abs(u_t1, u_xf, n);
                PipeBarrier<PIPE_V>();
                Muls(u_t1, u_t1, 0.7071067811865475f, n); // z = |x| / sqrt(2)
                PipeBarrier<PIPE_V>();
                // t = 1 / (1 + 0.3275911 * z)
                Muls(u_t2, u_t1, 0.3275911f, n);
                PipeBarrier<PIPE_V>();
                Adds(u_t2, u_t2, 1.0f, n);
                PipeBarrier<PIPE_V>();
                Duplicate(u_bf, 1.0f, n);
                PipeBarrier<PIPE_V>();
                Div(u_t2, u_bf, u_t2, n); // u_t2 = t
                PipeBarrier<PIPE_V>();

                // Horner poly: ((((a5*t + a4)*t + a3)*t + a2)*t + a1)*t
                Muls(u_t3, u_t2, 1.061405429f, n);
                PipeBarrier<PIPE_V>();
                Adds(u_t3, u_t3, -1.453152027f, n);
                PipeBarrier<PIPE_V>();
                Mul(u_t3, u_t3, u_t2, n);
                PipeBarrier<PIPE_V>();
                Adds(u_t3, u_t3, 1.421413741f, n);
                PipeBarrier<PIPE_V>();
                Mul(u_t3, u_t3, u_t2, n);
                PipeBarrier<PIPE_V>();
                Adds(u_t3, u_t3, -0.284496736f, n);
                PipeBarrier<PIPE_V>();
                Mul(u_t3, u_t3, u_t2, n);
                PipeBarrier<PIPE_V>();
                Adds(u_t3, u_t3, 0.254829592f, n);
                PipeBarrier<PIPE_V>();
                Mul(u_t3, u_t3, u_t2, n); // poly(t)
                PipeBarrier<PIPE_V>();

                // exp(-min(z^2, 80))
                Mul(u_t1, u_t1, u_t1, n);
                PipeBarrier<PIPE_V>();
                Mins(u_t1, u_t1, 80.0f, n);
                PipeBarrier<PIPE_V>();
                Muls(u_t1, u_t1, -1.0f, n);
                PipeBarrier<PIPE_V>();
                Exp(u_t1, u_t1, n);
                PipeBarrier<PIPE_V>();
                Mul(u_t3, u_t3, u_t1, n); // u_t3 = erfc(|x|/sqrt(2)) in (0, 1]
                PipeBarrier<PIPE_V>();

                // GELU(x) = 0.5 * (x + |x| * (1 - erfc(z)))
                // Check: x >= 0 -> 0.5*(x + x*(1-erfc)) = 0.5*x*(2-erfc) = 0.5*x*(1+erf)
                //        x <  0 -> 0.5*(x + (-x)*(1-erfc)) = 0.5*x*erfc = 0.5*x*(1-erf(|x|/sqrt(2)))
                // ZERO BRANCHES! EXACT IDENTITY FOR ALL REAL x!
                Sub(u_t1, u_bf, u_t3, n); // 1 - erfc(z)
                Abs(u_t2, u_xf, n);       // |x|
                PipeBarrier<PIPE_V>();
                Mul(u_t1, u_t2, u_t1, n); // |x| * (1 - erfc(z))
                PipeBarrier<PIPE_V>();
                Add(u_xf, u_xf, u_t1, n); // x + |x|*(1 - erfc(z))
                PipeBarrier<PIPE_V>();
                Muls(u_xf, u_xf, 0.5f, n);
                PipeBarrier<PIPE_V>();
            }

            Cast(u_x16, u_xf, RoundMode::CAST_RINT, n);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_x[row_off + c], u_x16, n);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// Kernel 8: qwen_fused_cp_attn_block_i8
// All-in-one Code Predictor attention sublayer for T=1, S <= 32, HD <= 128,
// q_dim <= 2048:
//   1. Per-head Q/K RMSNorm (F32 gamma) + NEOX RoPE + direct K/V cache write
//   2. Exact F32 GQA attention over k_cache[0..pos], v_cache[0..pos] (S = pos+1)
//   3. In-UB per-row dynamic INT8 quantization -> (attn_i8_out, attn_sc_f32_out)
// Replaces 3 separate ops (QKNormRoPEKV + FIAv2 + DynQuant) with 1 AIV launch!
// =============================================================================
extern "C" __global__ __aicore__ void qwen_fused_cp_attn_block_i8(
    GM_ADDR qkv_f16,
    GM_ADDR q_norm_w_f32,
    GM_ADDR k_norm_w_f32,
    GM_ADDR rope_cos_f16,
    GM_ADDR rope_sin_f16,
    GM_ADDR pos_i32_dev,
    GM_ADDR k_cache_f16,
    GM_ADDR v_cache_f16,
    GM_ADDR attn_i8_out,
    GM_ADDR attn_sc_f32_out,
    int64_t n_heads64,
    int64_t n_kv64,
    int64_t head_dim64,
    uint64_t eps_bits,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) {
        return;
    }

    const int32_t n_heads  = static_cast<int32_t>(n_heads64);
    const int32_t n_kv     = static_cast<int32_t>(n_kv64);
    const int32_t head_dim = static_cast<int32_t>(head_dim64);
    const int32_t q_dim    = n_heads * head_dim;
    const int32_t kv_dim   = n_kv * head_dim;
    const int32_t half_dim = head_dim / 2;
    const int32_t group    = n_heads / n_kv;
    if (n_heads <= 0 || n_kv <= 0 || head_dim <= 0 || head_dim > 128 || q_dim > 2048) {
        return;
    }

    union { uint32_t u; float f; } eps_c, sc_c;
    eps_c.u = static_cast<uint32_t>(eps_bits);
    sc_c.u  = static_cast<uint32_t>(scale_bits);
    const float eps      = eps_c.f;
    const float fa_scale = sc_c.f;
    const float inv_hd   = 1.0f / static_cast<float>(head_dim);

    constexpr int32_t MAX_HD = 128;
    constexpr int32_t MAX_S  = 32;
    constexpr int32_t MAX_Q  = 2048;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_qw, buf_kw, buf_cos16, buf_sin16, buf_cosf, buf_sinf;
    TBuf<TPosition::VECCALC> buf_h16, buf_v16, buf_hf, buf_swap, buf_tmp, buf_kf, buf_vf, buf_acc;
    TBuf<TPosition::VECCALC> buf_khist, buf_vhist, buf_scores, buf_work, buf_sc, buf_meta;
    TBuf<TPosition::VECCALC> buf_outf, buf_out_tmp, buf_out16, buf_outi8;

    pipe.InitBuffer(buf_qw,      MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_kw,      MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_cos16,   MAX_HD * sizeof(half));
    pipe.InitBuffer(buf_sin16,   MAX_HD * sizeof(half));
    pipe.InitBuffer(buf_cosf,    MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_sinf,    MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_h16,     MAX_HD * sizeof(half));
    pipe.InitBuffer(buf_v16,     MAX_HD * sizeof(half));
    pipe.InitBuffer(buf_hf,      MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_swap,    MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_tmp,     MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_kf,      MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_vf,      MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_acc,     MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_khist,   MAX_S * MAX_HD * sizeof(half));
    pipe.InitBuffer(buf_vhist,   MAX_S * MAX_HD * sizeof(half));
    pipe.InitBuffer(buf_scores,  MAX_S * sizeof(float));
    pipe.InitBuffer(buf_work,    2048);
    pipe.InitBuffer(buf_sc,      32);
    pipe.InitBuffer(buf_meta,    32);
    pipe.InitBuffer(buf_outf,    MAX_Q * sizeof(float));
    pipe.InitBuffer(buf_out_tmp, MAX_Q * sizeof(float));
    pipe.InitBuffer(buf_out16,   MAX_Q * sizeof(half));
    pipe.InitBuffer(buf_outi8,   MAX_Q * sizeof(int8_t));

    LocalTensor<float>   u_qw      = buf_qw.Get<float>();
    LocalTensor<float>   u_kw      = buf_kw.Get<float>();
    LocalTensor<half>    u_cos16   = buf_cos16.Get<half>();
    LocalTensor<half>    u_sin16   = buf_sin16.Get<half>();
    LocalTensor<float>   u_cosf    = buf_cosf.Get<float>();
    LocalTensor<float>   u_sinf    = buf_sinf.Get<float>();
    LocalTensor<half>    u_h16     = buf_h16.Get<half>();
    LocalTensor<half>    u_v16     = buf_v16.Get<half>();
    LocalTensor<float>   u_hf      = buf_hf.Get<float>();
    LocalTensor<float>   u_swap    = buf_swap.Get<float>();
    LocalTensor<float>   u_tmp     = buf_tmp.Get<float>();
    LocalTensor<float>   u_kf      = buf_kf.Get<float>();
    LocalTensor<float>   u_vf      = buf_vf.Get<float>();
    LocalTensor<float>   u_acc     = buf_acc.Get<float>();
    LocalTensor<half>    u_khist   = buf_khist.Get<half>();
    LocalTensor<half>    u_vhist   = buf_vhist.Get<half>();
    LocalTensor<float>   u_scores  = buf_scores.Get<float>();
    LocalTensor<float>   u_work    = buf_work.Get<float>();
    LocalTensor<float>   u_sc      = buf_sc.Get<float>();
    LocalTensor<int32_t> u_meta    = buf_meta.Get<int32_t>();
    LocalTensor<float>   u_outf    = buf_outf.Get<float>();
    LocalTensor<float>   u_out_tmp = buf_out_tmp.Get<float>();
    LocalTensor<half>    u_out16   = buf_out16.Get<half>();
    LocalTensor<int8_t>  u_outi8   = buf_outi8.Get<int8_t>();

    GlobalTensor<half>    g_qkv, g_cos, g_sin, g_kcache, g_vcache;
    GlobalTensor<float>   g_qw, g_kw, g_sc_out;
    GlobalTensor<int32_t> g_pos;
    GlobalTensor<int8_t>  g_i8_out;
    g_qkv.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qkv_f16), q_dim + 2 * kv_dim);
    g_qw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q_norm_w_f32), head_dim);
    g_kw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(k_norm_w_f32), head_dim);
    g_cos.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rope_cos_f16));
    g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rope_sin_f16));
    g_pos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_i32_dev), 1);
    g_kcache.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_cache_f16));
    g_vcache.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_cache_f16));
    g_i8_out.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(attn_i8_out), q_dim);
    g_sc_out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(attn_sc_f32_out), 1);

    DataCopyExtParams i32_io{1, 4, 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_zero_i32{false, 0, 0, 0};
    DataCopyPad(u_meta[0], g_pos[0], i32_io, pad_zero_i32);
    DataCopy(u_qw, g_qw, head_dim);
    DataCopy(u_kw, g_kw, head_dim);
    PipeBarrier<PIPE_ALL>();

    const int32_t pos = u_meta.GetValue(0);
    const int32_t seq_len = pos + 1;
    if (pos < 0 || seq_len > MAX_S) {
        return;
    }

    DataCopy(u_cos16, g_cos[(int64_t)pos * head_dim], head_dim);
    DataCopy(u_sin16, g_sin[(int64_t)pos * head_dim], head_dim);
    PipeBarrier<PIPE_ALL>();
    Cast(u_cosf, u_cos16, RoundMode::CAST_NONE, head_dim);
    Cast(u_sinf, u_sin16, RoundMode::CAST_NONE, head_dim);
    PipeBarrier<PIPE_V>();

    for (int32_t kh = 0; kh < n_kv; ++kh) {
        // 1. Load new K/V head from qkv_f16 + prior KV history [0..pos-1]
        const int64_t k_in_off = q_dim + (int64_t)kh * head_dim;
        const int64_t v_in_off = q_dim + kv_dim + (int64_t)kh * head_dim;
        DataCopy(u_h16, g_qkv[k_in_off], head_dim);
        DataCopy(u_v16, g_qkv[v_in_off], head_dim);
        for (int32_t s = 0; s < pos; ++s) {
            const int64_t kv_off = (int64_t)s * kv_dim + (int64_t)kh * head_dim;
            DataCopy(u_khist[s * head_dim], g_kcache[kv_off], head_dim);
            DataCopy(u_vhist[s * head_dim], g_vcache[kv_off], head_dim);
        }
        PipeBarrier<PIPE_ALL>();

        // Write V_new to v_cache[pos, kh] & place in u_vhist[pos]
        const int64_t kv_new_off = (int64_t)pos * kv_dim + (int64_t)kh * head_dim;
        DataCopy(g_vcache[kv_new_off], u_v16, head_dim);
        Cast(u_vf, u_v16, RoundMode::CAST_NONE, head_dim);
        PipeBarrier<PIPE_V>();
        Cast(u_vhist[pos * head_dim], u_vf, RoundMode::CAST_NONE, head_dim);

        // RMSNorm(K_new) + NEOX RoPE -> write k_cache[pos, kh] & u_khist[pos]
        Cast(u_hf, u_h16, RoundMode::CAST_NONE, head_dim);
        PipeBarrier<PIPE_V>();
        Mul(u_tmp, u_hf, u_hf, head_dim);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_tmp, u_work, head_dim);
        PipeBarrier<PIPE_ALL>();
        float inv_rms_k = 1.0f / vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * inv_hd + eps);
        Muls(u_hf, u_hf, inv_rms_k, head_dim);
        PipeBarrier<PIPE_V>();
        Mul(u_hf, u_hf, u_kw, head_dim);
        PipeBarrier<PIPE_V>();
        Cast(u_h16, u_hf, RoundMode::CAST_RINT, head_dim);
        PipeBarrier<PIPE_V>();
        Cast(u_hf, u_h16, RoundMode::CAST_NONE, head_dim);
        PipeBarrier<PIPE_V>();

        Muls(u_swap[0],        u_hf[half_dim], -1.0f, half_dim);
        Adds(u_swap[half_dim], u_hf[0],         0.0f, half_dim);
        PipeBarrier<PIPE_V>();
        Mul(u_tmp,  u_hf,   u_cosf, head_dim);
        Mul(u_swap, u_swap, u_sinf, head_dim);
        PipeBarrier<PIPE_V>();
        Add(u_hf, u_tmp, u_swap, head_dim);
        PipeBarrier<PIPE_V>();
        Cast(u_h16, u_hf, RoundMode::CAST_RINT, head_dim);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_kcache[kv_new_off], u_h16, head_dim);
        Cast(u_kf, u_h16, RoundMode::CAST_NONE, head_dim);
        PipeBarrier<PIPE_V>();
        Cast(u_khist[pos * head_dim], u_kf, RoundMode::CAST_NONE, head_dim);
        PipeBarrier<PIPE_ALL>();

        // 2. For each Q head in this GQA group: QK-Norm + RoPE + exact F32 attention
        for (int32_t g = 0; g < group; ++g) {
            const int32_t h = kh * group + g;
            DataCopy(u_h16, g_qkv[(int64_t)h * head_dim], head_dim);
            PipeBarrier<PIPE_ALL>();

            Cast(u_hf, u_h16, RoundMode::CAST_NONE, head_dim);
            PipeBarrier<PIPE_V>();
            Mul(u_tmp, u_hf, u_hf, head_dim);
            PipeBarrier<PIPE_V>();
            ReduceSum(u_sc, u_tmp, u_work, head_dim);
            PipeBarrier<PIPE_ALL>();
            float inv_rms_q = 1.0f / vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * inv_hd + eps);
            Muls(u_hf, u_hf, inv_rms_q, head_dim);
            PipeBarrier<PIPE_V>();
            Mul(u_hf, u_hf, u_qw, head_dim);
            PipeBarrier<PIPE_V>();
            Cast(u_h16, u_hf, RoundMode::CAST_RINT, head_dim);
            PipeBarrier<PIPE_V>();
            Cast(u_hf, u_h16, RoundMode::CAST_NONE, head_dim);
            PipeBarrier<PIPE_V>();

            Muls(u_swap[0],        u_hf[half_dim], -1.0f, half_dim);
            Adds(u_swap[half_dim], u_hf[0],         0.0f, half_dim);
            PipeBarrier<PIPE_V>();
            Mul(u_tmp,  u_hf,   u_cosf, head_dim);
            Mul(u_swap, u_swap, u_sinf, head_dim);
            PipeBarrier<PIPE_V>();
            Add(u_hf, u_tmp, u_swap, head_dim);
            PipeBarrier<PIPE_V>();
            Cast(u_h16, u_hf, RoundMode::CAST_RINT, head_dim);
            PipeBarrier<PIPE_V>();
            Cast(u_hf, u_h16, RoundMode::CAST_NONE, head_dim);
            PipeBarrier<PIPE_V>();

            // QK^T * scale over s = 0..pos
            float max_s = -3.4e38f;
            for (int32_t s = 0; s < seq_len; ++s) {
                Cast(u_kf, u_khist[s * head_dim], RoundMode::CAST_NONE, head_dim);
                PipeBarrier<PIPE_V>();
                Mul(u_tmp, u_hf, u_kf, head_dim);
                PipeBarrier<PIPE_V>();
                ReduceSum(u_sc, u_tmp, u_work, head_dim);
                PipeBarrier<PIPE_ALL>();
                float sc_val = u_sc.GetValue(0) * fa_scale;
                u_scores.SetValue(s, sc_val);
                if (sc_val > max_s) max_s = sc_val;
            }
            for (int32_t s = seq_len; s < MAX_S; ++s) {
                u_scores.SetValue(s, -1.0e30f);
            }
            PipeBarrier<PIPE_ALL>();
            Adds(u_scores, u_scores, -max_s, MAX_S);
            PipeBarrier<PIPE_V>();
            Exp(u_scores, u_scores, MAX_S);
            PipeBarrier<PIPE_ALL>();

            float sum_exp = 0.0f;
            for (int32_t s = 0; s < seq_len; ++s) {
                sum_exp += u_scores.GetValue(s);
            }
            float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

            // Weighted sum of V
            Duplicate(u_acc, 0.0f, head_dim);
            PipeBarrier<PIPE_V>();
            for (int32_t s = 0; s < seq_len; ++s) {
                float p = u_scores.GetValue(s) * inv_sum;
                Cast(u_vf, u_vhist[s * head_dim], RoundMode::CAST_NONE, head_dim);
                PipeBarrier<PIPE_V>();
                Muls(u_tmp, u_vf, p, head_dim);
                PipeBarrier<PIPE_V>();
                Add(u_acc, u_acc, u_tmp, head_dim);
                PipeBarrier<PIPE_V>();
            }
            // Match F16 attention output rounding before in-UB dynamic quant
            Cast(u_h16, u_acc, RoundMode::CAST_RINT, head_dim);
            PipeBarrier<PIPE_V>();
            Cast(u_outf[h * head_dim], u_h16, RoundMode::CAST_NONE, head_dim);
            PipeBarrier<PIPE_V>();
        }
    }

    // 3. Per-row dynamic INT8 quantization of [q_dim] right in UB!
    float sc_out = dynamic_quant_ub(u_outf, u_out_tmp, u_out16, u_outi8, u_work, u_sc, q_dim);
    u_sc.SetValue(0, sc_out);
    PipeBarrier<PIPE_ALL>();
    DataCopy(g_i8_out[0], u_outi8, q_dim);
    DataCopyPad(g_sc_out[0], u_sc, i32_io);
    PipeBarrier<PIPE_ALL>();
}

// =============================================================================
// Kernel 9: qwen_fused_flash_decode_gqa_f16
// Multi-core online-softmax FlashDecode GQA for 28L Talker (B=1..16, S=1..4096):
//   - Reads per-batch pos = pos_i32_dev[b] directly on NPU (attends 0..pos[b])
//   - ZERO padding, ZERO pseShift mask upload, ONE single aclGraph for ALL S!
//   - Parallel across (b, h) up to 48 AIV cores (16 cores for B=1, 48 for B>=3).
// =============================================================================
extern "C" __global__ __aicore__ void qwen_fused_flash_decode_gqa_f16(
    GM_ADDR q_f16,
    GM_ADDR k_cache_f16,
    GM_ADDR v_cache_f16,
    GM_ADDR pos_i32_dev,
    GM_ADDR out_f16,
    int64_t B64,
    int64_t n_heads64,
    int64_t n_kv64,
    int64_t head_dim64,
    int64_t kv_stride_slots64,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t B        = static_cast<int32_t>(B64);
    const int32_t n_heads  = static_cast<int32_t>(n_heads64);
    const int32_t n_kv     = static_cast<int32_t>(n_kv64);
    const int32_t head_dim = static_cast<int32_t>(head_dim64);
    const int64_t kv_stride = kv_stride_slots64;
    if (B <= 0 || n_heads <= 0 || n_kv <= 0 || head_dim <= 0 || head_dim > 128) {
        return;
    }

    const int32_t q_dim  = n_heads * head_dim;
    const int32_t kv_dim = n_kv * head_dim;
    const int32_t group  = n_heads / n_kv;
    const int32_t total_items = B * n_heads;

    union { uint32_t u; float f; } sc_c;
    sc_c.u = static_cast<uint32_t>(scale_bits);
    const float fa_scale = sc_c.f;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    constexpr int32_t MAX_HD = 128;
    constexpr int32_t TILE_S = 16;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_q16, buf_qf, buf_kt, buf_vt, buf_kf, buf_vf;
    TBuf<TPosition::VECCALC> buf_tmp, buf_acc, buf_scores, buf_work, buf_sc, buf_meta;
    pipe.InitBuffer(buf_q16,    MAX_HD * sizeof(half));
    pipe.InitBuffer(buf_qf,     MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_kt,     TILE_S * MAX_HD * sizeof(half));
    pipe.InitBuffer(buf_vt,     TILE_S * MAX_HD * sizeof(half));
    pipe.InitBuffer(buf_kf,     MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_vf,     MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_tmp,    MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_acc,    MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_scores, TILE_S * sizeof(float));
    pipe.InitBuffer(buf_work,   512);
    pipe.InitBuffer(buf_sc,     32);
    pipe.InitBuffer(buf_meta,   32);

    LocalTensor<half>    u_q16    = buf_q16.Get<half>();
    LocalTensor<float>   u_qf     = buf_qf.Get<float>();
    LocalTensor<half>    u_kt     = buf_kt.Get<half>();
    LocalTensor<half>    u_vt     = buf_vt.Get<half>();
    LocalTensor<float>   u_kf     = buf_kf.Get<float>();
    LocalTensor<float>   u_vf     = buf_vf.Get<float>();
    LocalTensor<float>   u_tmp    = buf_tmp.Get<float>();
    LocalTensor<float>   u_acc    = buf_acc.Get<float>();
    LocalTensor<float>   u_scores = buf_scores.Get<float>();
    LocalTensor<float>   u_work   = buf_work.Get<float>();
    LocalTensor<float>   u_sc     = buf_sc.Get<float>();
    LocalTensor<int32_t> u_meta   = buf_meta.Get<int32_t>();

    GlobalTensor<half>    g_q, g_k, g_v, g_out;
    GlobalTensor<int32_t> g_pos;
    g_q.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_f16), (int64_t)B * q_dim);
    g_k.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_cache_f16));
    g_v.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_cache_f16));
    g_pos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_i32_dev), B);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_f16), (int64_t)B * q_dim);

    DataCopyExtParams i32_in{1, 4, 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_zero_i32{false, 0, 0, 0};

    for (int32_t item = blk_idx; item < total_items; item += blk_dim) {
        const int32_t b  = item / n_heads;
        const int32_t h  = item - b * n_heads;
        const int32_t kh = h / group;

        DataCopyPad(u_meta[0], g_pos[b], i32_in, pad_zero_i32);
        DataCopy(u_q16, g_q[(int64_t)b * q_dim + (int64_t)h * head_dim], head_dim);
        PipeBarrier<PIPE_ALL>();

        const int32_t pos = u_meta.GetValue(0);
        const int32_t seq_len = pos + 1;
        if (seq_len <= 0) {
            continue;
        }

        Cast(u_qf, u_q16, RoundMode::CAST_NONE, head_dim);
        Duplicate(u_acc, 0.0f, head_dim);
        PipeBarrier<PIPE_V>();

        float m_i = -3.4e38f;
        float l_i = 0.0f;
        const int64_t kv_batch_base = (int64_t)b * kv_stride * kv_dim + (int64_t)kh * head_dim;

        for (int32_t t0 = 0; t0 < seq_len; t0 += TILE_S) {
            int32_t cnt = seq_len - t0;
            if (cnt > TILE_S) cnt = TILE_S;

            for (int32_t j = 0; j < cnt; ++j) {
                const int64_t off = kv_batch_base + (int64_t)(t0 + j) * kv_dim;
                DataCopy(u_kt[j * head_dim], g_k[off], head_dim);
                DataCopy(u_vt[j * head_dim], g_v[off], head_dim);
            }
            PipeBarrier<PIPE_ALL>();

            float tile_max = -3.4e38f;
            for (int32_t j = 0; j < cnt; ++j) {
                Cast(u_kf, u_kt[j * head_dim], RoundMode::CAST_NONE, head_dim);
                PipeBarrier<PIPE_V>();
                Mul(u_tmp, u_qf, u_kf, head_dim);
                PipeBarrier<PIPE_V>();
                ReduceSum(u_sc, u_tmp, u_work, head_dim);
                PipeBarrier<PIPE_ALL>();
                float s_val = u_sc.GetValue(0) * fa_scale;
                u_scores.SetValue(j, s_val);
                if (s_val > tile_max) tile_max = s_val;
            }
            for (int32_t j = cnt; j < TILE_S; ++j) {
                u_scores.SetValue(j, -1.0e30f);
            }
            PipeBarrier<PIPE_ALL>();

            float new_max = (tile_max > m_i) ? tile_max : m_i;
            if (t0 > 0) {
                float alpha = vec_exp_scalar(u_sc, m_i - new_max);
                Muls(u_acc, u_acc, alpha, head_dim);
                PipeBarrier<PIPE_V>();
                l_i *= alpha;
            }
            m_i = new_max;

            Adds(u_scores, u_scores, -new_max, TILE_S);
            PipeBarrier<PIPE_V>();
            Exp(u_scores, u_scores, TILE_S);
            PipeBarrier<PIPE_ALL>();

            for (int32_t j = 0; j < cnt; ++j) {
                float p = u_scores.GetValue(j);
                l_i += p;
                Cast(u_vf, u_vt[j * head_dim], RoundMode::CAST_NONE, head_dim);
                PipeBarrier<PIPE_V>();
                Muls(u_tmp, u_vf, p, head_dim);
                PipeBarrier<PIPE_V>();
                Add(u_acc, u_acc, u_tmp, head_dim);
                PipeBarrier<PIPE_V>();
            }
        }

        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        Muls(u_acc, u_acc, inv_l, head_dim);
        PipeBarrier<PIPE_V>();
        Cast(u_q16, u_acc, RoundMode::CAST_RINT, head_dim);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_out[(int64_t)b * q_dim + (int64_t)h * head_dim], u_q16, head_dim);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 10: qwen_fused_tts_next_emb_f16
// Zero-host TTS g0 embedding lookup + CP accum + trailing text sum on NPU.
// flags:
//   bit 0 (1): write_g0_emb      (g0_emb_out_f16 = codec_emb_table[g0])
//   bit 1 (2): write_next_talker (next_talker_out_f16 = g0_emb [+ cp_accum] [+ trailing])
//   bit 2 (4): add_cp_accum      (include cp_accum_f16)
//   bit 3 (8): add_trailing      (include trailing_text_f16)
//   bit 4 (16): use_dev_g0       (read g0 from *g0_id_i32_dev instead of g0_id64)
// =============================================================================
extern "C" __global__ __aicore__ void qwen_fused_tts_next_emb_f16(
    GM_ADDR g0_id_i32_dev,
    GM_ADDR codec_emb_table_f16,
    GM_ADDR cp_accum_f16,
    GM_ADDR trailing_text_f16,
    GM_ADDR g0_emb_out_f16,
    GM_ADDR next_talker_out_f16,
    int64_t D64,
    int64_t g0_id64,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) {
        return;
    }
    const int32_t D = static_cast<int32_t>(D64);
    if (D <= 0 || D > 2048) {
        return;
    }

    const bool write_g0   = (flags & 1)  != 0;
    const bool write_next = (flags & 2)  != 0;
    const bool add_cp     = (flags & 4)  != 0;
    const bool add_trail  = (flags & 8)  != 0;
    const bool use_dev_g0 = (flags & 16) != 0;

    constexpr int32_t MAX_D = 2048;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_e16, buf_a16, buf_t16, buf_ef, buf_af, buf_tf, buf_meta;
    pipe.InitBuffer(buf_e16,  MAX_D * sizeof(half));
    pipe.InitBuffer(buf_a16,  MAX_D * sizeof(half));
    pipe.InitBuffer(buf_t16,  MAX_D * sizeof(half));
    pipe.InitBuffer(buf_ef,   MAX_D * sizeof(float));
    pipe.InitBuffer(buf_af,   MAX_D * sizeof(float));
    pipe.InitBuffer(buf_tf,   MAX_D * sizeof(float));
    pipe.InitBuffer(buf_meta, 32);

    LocalTensor<half>    u_e16  = buf_e16.Get<half>();
    LocalTensor<half>    u_a16  = buf_a16.Get<half>();
    LocalTensor<half>    u_t16  = buf_t16.Get<half>();
    LocalTensor<float>   u_ef   = buf_ef.Get<float>();
    LocalTensor<float>   u_af   = buf_af.Get<float>();
    LocalTensor<float>   u_tf   = buf_tf.Get<float>();
    LocalTensor<int32_t> u_meta = buf_meta.Get<int32_t>();

    int32_t g0 = static_cast<int32_t>(g0_id64);
    if (use_dev_g0) {
        GlobalTensor<int32_t> g_id;
        g_id.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(g0_id_i32_dev), 1);
        DataCopyExtParams i32_in{1, 4, 0, 0, 0};
        DataCopyPadExtParams<int32_t> pad_zero{false, 0, 0, 0};
        DataCopyPad(u_meta[0], g_id[0], i32_in, pad_zero);
        PipeBarrier<PIPE_ALL>();
        g0 = u_meta.GetValue(0);
    }

    GlobalTensor<half> g_tab;
    g_tab.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(codec_emb_table_f16));
    DataCopy(u_e16, g_tab[(int64_t)g0 * D], D);
    if (write_next && add_cp) {
        GlobalTensor<half> g_acc;
        g_acc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(cp_accum_f16), D);
        DataCopy(u_a16, g_acc[0], D);
    }
    if (write_next && add_trail) {
        GlobalTensor<half> g_tr;
        g_tr.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(trailing_text_f16), D);
        DataCopy(u_t16, g_tr[0], D);
    }
    PipeBarrier<PIPE_ALL>();

    if (write_g0) {
        GlobalTensor<half> g_g0_out;
        g_g0_out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(g0_emb_out_f16), D);
        DataCopy(g_g0_out[0], u_e16, D);
    }
    if (write_next) {
        Cast(u_ef, u_e16, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        if (add_cp) {
            Cast(u_af, u_a16, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Add(u_ef, u_ef, u_af, D);
            PipeBarrier<PIPE_V>();
        }
        if (add_trail) {
            Cast(u_tf, u_t16, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Add(u_ef, u_ef, u_tf, D);
            PipeBarrier<PIPE_V>();
        }
        Cast(u_e16, u_ef, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        GlobalTensor<half> g_next;
        g_next.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(next_talker_out_f16), D);
        DataCopy(g_next[0], u_e16, D);
    }
    PipeBarrier<PIPE_ALL>();
}
