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

    union { uint32_t u; float f; } eps_cvt;
    eps_cvt.u = static_cast<uint32_t>(eps_bits);
    const float eps = eps_cvt.f;
    const float inv_hd = 1.0f / static_cast<float>(head_dim);

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    // Fast vectorized per-token path for head_dim == 128 && q_dim <= 4096 && kv_dim <= 2048
    // Processes ALL n_heads Q heads + ALL n_kv K/V heads per token in 1 contiguous 8KB DMA!
    if (head_dim == 128 && n_heads <= 32 && n_kv <= 16) {
        constexpr int32_t HD = 128;
        constexpr int32_t MAX_QD = 4096;
        constexpr int32_t MAX_KVD = 2048;
        constexpr int32_t MAX_QKV = MAX_QD + 2 * MAX_KVD;

        TPipe pipe;
        TBuf<TPosition::VECCALC> buf_qw, buf_kw, buf_cos16, buf_sin16, buf_cosf, buf_sinf;
        TBuf<TPosition::VECCALC> buf_qkv16, buf_xf, buf_swap, buf_tmp, buf_out16;
        TBuf<TPosition::VECCALC> buf_sums, buf_meta;
        pipe.InitBuffer(buf_qw,    HD * sizeof(float));
        pipe.InitBuffer(buf_kw,    HD * sizeof(float));
        pipe.InitBuffer(buf_cos16, HD * sizeof(half));
        pipe.InitBuffer(buf_sin16, HD * sizeof(half));
        pipe.InitBuffer(buf_cosf,  HD * sizeof(float));
        pipe.InitBuffer(buf_sinf,  HD * sizeof(float));
        pipe.InitBuffer(buf_qkv16, MAX_QKV * sizeof(half));   // 16 KB
        pipe.InitBuffer(buf_xf,    MAX_QD * sizeof(float));   // 16 KB
        pipe.InitBuffer(buf_swap,  MAX_QD * sizeof(float));   // 16 KB
        pipe.InitBuffer(buf_tmp,   MAX_QD * sizeof(float));   // 16 KB
        pipe.InitBuffer(buf_out16, MAX_QD * sizeof(half));    // 8 KB
        pipe.InitBuffer(buf_sums,  64 * sizeof(float));       // 256 B
        pipe.InitBuffer(buf_meta,  64);                       // 64 B

        LocalTensor<float>   u_qw    = buf_qw.Get<float>();
        LocalTensor<float>   u_kw    = buf_kw.Get<float>();
        LocalTensor<half>    u_cos16 = buf_cos16.Get<half>();
        LocalTensor<half>    u_sin16 = buf_sin16.Get<half>();
        LocalTensor<float>   u_cosf  = buf_cosf.Get<float>();
        LocalTensor<float>   u_sinf  = buf_sinf.Get<float>();
        LocalTensor<half>    u_qkv16 = buf_qkv16.Get<half>();
        LocalTensor<float>   u_xf    = buf_xf.Get<float>();
        LocalTensor<float>   u_swap  = buf_swap.Get<float>();
        LocalTensor<float>   u_tmp   = buf_tmp.Get<float>();
        LocalTensor<half>    u_out16 = buf_out16.Get<half>();
        LocalTensor<float>   u_sums  = buf_sums.Get<float>();
        LocalTensor<int32_t> u_meta  = buf_meta.Get<int32_t>();

        GlobalTensor<half>    g_qkv, g_cos, g_sin, g_qout, g_kcache, g_vcache;
        GlobalTensor<float>   g_qw, g_kw;
        GlobalTensor<int32_t> g_pos, g_slot;
        g_qkv.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qkv_f16), (int64_t)T * qkv_dim);
        g_qw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q_norm_w_f32), HD);
        g_kw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(k_norm_w_f32), HD);
        g_cos.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rope_cos_f16));
        g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rope_sin_f16));
        g_pos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_i32_dev), T);
        g_slot.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_i32_dev), T);
        g_qout.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_out_f16), (int64_t)T * q_dim);
        g_kcache.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_cache_f16));
        g_vcache.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_cache_f16));

        DataCopy(u_qw, g_qw, HD);
        DataCopy(u_kw, g_kw, HD);
        PipeBarrier<PIPE_ALL>();

        DataCopyExtParams i32_in{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> pad_zero_i32{false, 0, 0, 0};

        // Repeat params for [nh, 128] float (128 floats = 16 datablocks of 32B)
        BinaryRepeatParams bcast128(1, 1, 1, 16, 16, 0);
        BinaryRepeatParams fold128(1, 1, 1, 16, 16, 16);
        UnaryRepeatParams  u128(1, 1, 16, 16);

        auto process_heads = [&](LocalTensor<half> src16, LocalTensor<float> w_norm,
                                 int32_t nh) __aicore__ {
            const int32_t tot = nh * HD;
            Cast(u_xf, src16, RoundMode::CAST_NONE, tot);
            PipeBarrier<PIPE_V>();
            Mul(u_tmp, u_xf, u_xf, tot);
            PipeBarrier<PIPE_V>();
            Add(u_tmp[0], u_tmp[0], u_tmp[64], 64, static_cast<uint8_t>(nh), fold128);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(u_sums, u_tmp, 64, static_cast<uint8_t>(nh), 1, 1, 16);
            PipeBarrier<PIPE_V>();
            Muls(u_sums, u_sums, inv_hd, nh);
            PipeBarrier<PIPE_V>();
            Adds(u_sums, u_sums, eps, nh);
            PipeBarrier<PIPE_V>();
            Sqrt(u_sums, u_sums, nh);
            PipeBarrier<PIPE_ALL>();
            for (int32_t h = 0; h < nh; ++h) {
                float inv_r = 1.0f / u_sums.GetValue(h);
                Muls(u_xf[h * HD], u_xf[h * HD], inv_r, HD);
            }
            PipeBarrier<PIPE_V>();
            Mul(u_xf[0],  u_xf[0],  w_norm[0],  64, static_cast<uint8_t>(nh), bcast128);
            Mul(u_xf[64], u_xf[64], w_norm[64], 64, static_cast<uint8_t>(nh), bcast128);
            PipeBarrier<PIPE_V>();
            Cast(u_out16, u_xf, RoundMode::CAST_RINT, tot);
            PipeBarrier<PIPE_V>();
            Cast(u_xf, u_out16, RoundMode::CAST_NONE, tot);
            PipeBarrier<PIPE_V>();

            // NEOX RoPE across all nh heads at once!
            Muls(u_swap[0],  u_xf[64], -1.0f, 64, static_cast<uint8_t>(nh), u128);
            Adds(u_swap[64], u_xf[0],   0.0f, 64, static_cast<uint8_t>(nh), u128);
            PipeBarrier<PIPE_V>();
            Mul(u_tmp[0],   u_xf[0],   u_cosf[0],  64, static_cast<uint8_t>(nh), bcast128);
            Mul(u_tmp[64],  u_xf[64],  u_cosf[64], 64, static_cast<uint8_t>(nh), bcast128);
            Mul(u_swap[0],  u_swap[0], u_sinf[0],  64, static_cast<uint8_t>(nh), bcast128);
            Mul(u_swap[64], u_swap[64],u_sinf[64], 64, static_cast<uint8_t>(nh), bcast128);
            PipeBarrier<PIPE_V>();
            Add(u_xf, u_tmp, u_swap, tot);
            PipeBarrier<PIPE_V>();
            Cast(u_out16, u_xf, RoundMode::CAST_RINT, tot);
            PipeBarrier<PIPE_ALL>();
        };

        int32_t cached_pos = -1;
        for (int32_t t = blk_idx; t < T; t += blk_dim) {
            DataCopyPad(u_meta[0], g_pos[t],  i32_in, pad_zero_i32);
            DataCopyPad(u_meta[8], g_slot[t], i32_in, pad_zero_i32);
            PipeBarrier<PIPE_ALL>();
            const int32_t pos  = u_meta.GetValue(0);
            const int32_t slot = u_meta.GetValue(8);
            if (pos < 0 || slot < 0) continue;

            // Load entire token QKV [qkv_dim] in 1 contiguous DMA (+ cos/sin if pos changed)
            DataCopy(u_qkv16, g_qkv[(int64_t)t * qkv_dim], qkv_dim);
            if (pos != cached_pos) {
                DataCopy(u_cos16, g_cos[(int64_t)pos * HD], HD);
                DataCopy(u_sin16, g_sin[(int64_t)pos * HD], HD);
                PipeBarrier<PIPE_ALL>();
                Cast(u_cosf, u_cos16, RoundMode::CAST_NONE, HD);
                Cast(u_sinf, u_sin16, RoundMode::CAST_NONE, HD);
                PipeBarrier<PIPE_V>();
                cached_pos = pos;
            } else {
                PipeBarrier<PIPE_ALL>();
            }

            // Write V [kv_dim] immediately in 1 contiguous DMA (overlaps with Q compute!)
            DataCopy(g_vcache[(int64_t)slot * kv_dim], u_qkv16[q_dim + kv_dim], kv_dim);

            // Process ALL n_heads Q heads -> 1 contiguous write to q_out[t]
            process_heads(u_qkv16[0], u_qw, n_heads);
            DataCopy(g_qout[(int64_t)t * q_dim], u_out16, q_dim);
            PipeBarrier<PIPE_ALL>();

            // Process ALL n_kv K heads -> 1 contiguous write to k_cache[slot]
            process_heads(u_qkv16[q_dim], u_kw, n_kv);
            DataCopy(g_kcache[(int64_t)slot * kv_dim], u_out16, kv_dim);
            PipeBarrier<PIPE_ALL>();
        }
        return;
    }

    // Fallback scalar-head path for head_dim != 128
    const int32_t heads_per_tok = n_heads + n_kv;
    const int32_t total_items   = T * heads_per_tok;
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
    pipe.InitBuffer(buf_meta,  64);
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
    DataCopy(u_qw, g_qw, head_dim);
    DataCopy(u_kw, g_kw, head_dim);
    PipeBarrier<PIPE_ALL>();
    DataCopyExtParams i32_in{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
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
        if (pos < 0 || slot < 0) continue;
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
            DataCopy(u_h16, g_qkv[tok_base + (int64_t)h * head_dim], head_dim);
            PipeBarrier<PIPE_ALL>();
            Cast(u_hf, u_h16, RoundMode::CAST_NONE, head_dim); PipeBarrier<PIPE_V>();
            Mul(u_tmp, u_hf, u_hf, head_dim); PipeBarrier<PIPE_V>();
            ReduceSum(u_sc, u_tmp, u_work, head_dim); PipeBarrier<PIPE_ALL>();
            float inv_rms = 1.0f / vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * inv_hd + eps);
            Muls(u_hf, u_hf, inv_rms, head_dim); PipeBarrier<PIPE_V>();
            Mul(u_hf, u_hf, u_qw, head_dim); PipeBarrier<PIPE_V>();
            Cast(u_h16, u_hf, RoundMode::CAST_RINT, head_dim); PipeBarrier<PIPE_V>();
            Cast(u_hf, u_h16, RoundMode::CAST_NONE, head_dim); PipeBarrier<PIPE_V>();
            Muls(u_swap[0], u_hf[half_dim], -1.0f, half_dim);
            Adds(u_swap[half_dim], u_hf[0], 0.0f, half_dim); PipeBarrier<PIPE_V>();
            Mul(u_tmp, u_hf, u_cosf, head_dim); Mul(u_swap, u_swap, u_sinf, head_dim); PipeBarrier<PIPE_V>();
            Add(u_hf, u_tmp, u_swap, head_dim); PipeBarrier<PIPE_V>();
            Cast(u_h16, u_hf, RoundMode::CAST_RINT, head_dim); PipeBarrier<PIPE_ALL>();
            DataCopy(g_qout[(int64_t)t * q_dim + (int64_t)h * head_dim], u_h16, head_dim);
            PipeBarrier<PIPE_ALL>();
        } else {
            const int32_t kh = h - n_heads;
            DataCopy(u_h16, g_qkv[tok_base + q_dim + (int64_t)kh * head_dim], head_dim);
            DataCopy(u_v16, g_qkv[tok_base + q_dim + kv_dim + (int64_t)kh * head_dim], head_dim);
            PipeBarrier<PIPE_ALL>();
            const int64_t kv_out_off = (int64_t)slot * kv_dim + (int64_t)kh * head_dim;
            DataCopy(g_vcache[kv_out_off], u_v16, head_dim);
            Cast(u_hf, u_h16, RoundMode::CAST_NONE, head_dim); PipeBarrier<PIPE_V>();
            Mul(u_tmp, u_hf, u_hf, head_dim); PipeBarrier<PIPE_V>();
            ReduceSum(u_sc, u_tmp, u_work, head_dim); PipeBarrier<PIPE_ALL>();
            float inv_rms = 1.0f / vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * inv_hd + eps);
            Muls(u_hf, u_hf, inv_rms, head_dim); PipeBarrier<PIPE_V>();
            Mul(u_hf, u_hf, u_kw, head_dim); PipeBarrier<PIPE_V>();
            Cast(u_h16, u_hf, RoundMode::CAST_RINT, head_dim); PipeBarrier<PIPE_V>();
            Cast(u_hf, u_h16, RoundMode::CAST_NONE, head_dim); PipeBarrier<PIPE_V>();
            Muls(u_swap[0], u_hf[half_dim], -1.0f, half_dim);
            Adds(u_swap[half_dim], u_hf[0], 0.0f, half_dim); PipeBarrier<PIPE_V>();
            Mul(u_tmp, u_hf, u_cosf, head_dim); Mul(u_swap, u_swap, u_sinf, head_dim); PipeBarrier<PIPE_V>();
            Add(u_hf, u_tmp, u_swap, head_dim); PipeBarrier<PIPE_V>();
            Cast(u_h16, u_hf, RoundMode::CAST_RINT, head_dim); PipeBarrier<PIPE_ALL>();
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
            for (int32_t k = eff_k; k < MAX_K; ++k) {
                u_kval.SetValue(k, max_v - 80.0f);
            }
            PipeBarrier<PIPE_ALL>();
            Adds(u_kval, u_kval, -max_v, MAX_K);
            PipeBarrier<PIPE_V>();
            Maxs(u_kval, u_kval, -80.0f, MAX_K);
            PipeBarrier<PIPE_V>();
            Exp(u_kval, u_kval, MAX_K);
            PipeBarrier<PIPE_ALL>();
            float sum_p = 0.0f;
            for (int32_t k = 0; k < eff_k; ++k) {
                sum_p += u_kval.GetValue(k);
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
    if (B <= 0 || n_heads <= 0 || n_kv <= 0 || n_heads % n_kv != 0 ||
        head_dim <= 0 || head_dim > 128 || (head_dim & 15) != 0) {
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
    pipe.InitBuffer(buf_kf,     TILE_S * MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_vf,     TILE_S * MAX_HD * sizeof(float));
    pipe.InitBuffer(buf_tmp,    TILE_S * MAX_HD * sizeof(float));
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
        if (seq_len <= 0 || seq_len > kv_stride) {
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

            const int64_t off = kv_batch_base + static_cast<int64_t>(t0) * kv_dim;
            const DataCopyParams tile{static_cast<uint16_t>(cnt), static_cast<uint16_t>(head_dim / 16),
                                      static_cast<uint16_t>((kv_dim - head_dim) / 16), 0};
            DataCopy(u_kt, g_k[off], tile);
            DataCopy(u_vt, g_v[off], tile);
            PipeBarrier<PIPE_ALL>();

            Cast(u_kf, u_kt, RoundMode::CAST_NONE, cnt * head_dim);
            Cast(u_vf, u_vt, RoundMode::CAST_NONE, cnt * head_dim);
            Duplicate(u_scores, -1.0e30f, TILE_S);
            PipeBarrier<PIPE_V>();
            if (head_dim == 128 || head_dim == 64) {
                const uint8_t stride = static_cast<uint8_t>(head_dim / 8);
                const BinaryRepeatParams per_head(1, 1, 1, stride, stride, 0);
                Mul(u_tmp, u_kf, u_qf, 64, cnt, per_head);
                if (head_dim == 128) Mul(u_tmp[64], u_kf[64], u_qf[64], 64, cnt, per_head);
                PipeBarrier<PIPE_V>();
                if (head_dim == 128) {
                    // ReduceSum(128) reduces two 64-lane vectors first.
                    // Folding the lanes before reducing changes FP16 ties.
                    WholeReduceSum(u_work, u_tmp, 64, cnt, 1, 1, stride);
                    WholeReduceSum(u_work[TILE_S], u_tmp[64], 64, cnt, 1, 1, stride);
                    PipeBarrier<PIPE_V>();
                    Add(u_scores, u_work, u_work[TILE_S], cnt);
                } else {
                    WholeReduceSum(u_scores, u_tmp, 64, cnt, 1, 1, stride);
                }
                PipeBarrier<PIPE_V>();
            } else {
                for (int32_t j = 0; j < cnt; ++j) {
                    Mul(u_tmp, u_qf, u_kf[j * head_dim], head_dim);
                    PipeBarrier<PIPE_V>();
                    ReduceSum(u_sc, u_tmp, u_work, head_dim);
                    PipeBarrier<PIPE_ALL>();
                    u_scores.SetValue(j, u_sc.GetValue(0));
                }
                PipeBarrier<PIPE_ALL>();
            }
            Muls(u_scores, u_scores, fa_scale, cnt);
            PipeBarrier<PIPE_V>();
            ReduceMax(u_sc, u_scores, u_work, TILE_S, false);
            PipeBarrier<PIPE_ALL>();
            const float tile_max = u_sc.GetValue(0);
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

            // The scalar sum and the vector accumulator must keep the
            // original left-to-right addition order, including partial tiles.
            for (int32_t j = 0; j < cnt; ++j) {
                float p = u_scores.GetValue(j);
                l_i += p;
                Muls(u_tmp[j * head_dim], u_vf[j * head_dim], p, head_dim);
            }
            PipeBarrier<PIPE_V>();
            for (int32_t j = 0; j < cnt; ++j) {
                Add(u_acc, u_acc, u_tmp[j * head_dim], head_dim);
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

// =============================================================================
// Kernel 11: qwen_fused_norm_gemv_i8_f16
// Fold the halves of each 2048-wide row in a single weight tile.
// For larger K use ordered 1024-element partial products.
// =============================================================================
extern "C" __global__ __aicore__ void qwen_fused_norm_gemv_i8_f16(
    GM_ADDR x_f16,
    GM_ADDR residual_f16,
    GM_ADDR res_out_f16,
    GM_ADDR gamma_f32,
    GM_ADDR norm_out_f16,
    GM_ADDR w_i8,
    GM_ADDR w_scale_f32,
    GM_ADDR y_out,
    int64_t N64,
    int64_t K64,
    uint64_t eps_bits,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t N = static_cast<int32_t>(N64);
    const int32_t K = static_cast<int32_t>(K64);
    if (N <= 0 || K <= 0 || K > 6144 || (K & 1023) != 0 || (N & 15) != 0) {
        return;
    }

    union { uint32_t u; float f; } eps_c;
    eps_c.u = static_cast<uint32_t>(eps_bits);
    const float eps = eps_c.f;

    const bool has_res   = (flags & (1LL << 0)) != 0;
    const bool do_norm   = (flags & (1LL << 1)) != 0;
    const bool do_swiglu = (flags & (1LL << 2)) != 0;
    const bool do_argmax = (flags & (1LL << 3)) != 0;
    const bool emit_norm = (flags & (1LL << 4)) != 0;
    const bool out_f32   = (flags & (1LL << 5)) != 0;

    if ((do_swiglu && (do_argmax || out_f32)) || (K > 2048 && (has_res || do_norm))) return;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    constexpr int32_t RT = 16;
    constexpr int32_t KT = 1024;
    constexpr int32_t MAX_PRELOAD = 256;
    const bool wide = K == 2048;
    const int32_t width = wide ? K : KT;
    const int32_t k_chunks = wide ? 1 : K / KT;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> qW;
    TBuf<TPosition::VECCALC> bufX16, bufWf16, bufAcc, bufProd;
    TBuf<TPosition::VECCALC> bufRed, bufAccF32;
    TBuf<TPosition::VECCALC> bufScale, bufScaleUp, bufOutBuf, bufWork, bufSc;

    // At K=2048 both weight tiles and their FP16 conversion use 128 KiB.
    // The half-width accumulator and the normalization buffers fit alongside
    // them in the 192 KiB unified buffer. Reuse the large tiles in phase 1.
    pipe.InitBuffer(qW,        2, RT * width * sizeof(int8_t));
    pipe.InitBuffer(bufX16,    K * sizeof(half));
    pipe.InitBuffer(bufWf16,   RT * width * sizeof(half));
    pipe.InitBuffer(bufAcc,    RT * KT * sizeof(half));
    pipe.InitBuffer(bufProd,   K <= 2048 ? K * sizeof(float) : RT * KT * sizeof(half));
    pipe.InitBuffer(bufRed,    2 * MAX_PRELOAD * sizeof(half));
    pipe.InitBuffer(bufAccF32, 2 * MAX_PRELOAD * sizeof(float));
    pipe.InitBuffer(bufScale,   MAX_PRELOAD * sizeof(float));
    pipe.InitBuffer(bufScaleUp, MAX_PRELOAD * sizeof(float));
    pipe.InitBuffer(bufOutBuf,  MAX_PRELOAD * sizeof(float));
    pipe.InitBuffer(bufWork,   2048);
    pipe.InitBuffer(bufSc,     64);

    LocalTensor<half>     xLoc      = bufX16.Get<half>();
    LocalTensor<half>     wf16      = bufWf16.Get<half>();
    LocalTensor<half>     acc       = bufAcc.Get<half>();
    LocalTensor<half>     prod      = bufProd.Get<half>();
    LocalTensor<half>     red       = bufRed.Get<half>();
    LocalTensor<float>    accF32    = bufAccF32.Get<float>();
    LocalTensor<float>    scaleAll  = bufScale.Get<float>();
    LocalTensor<float>    scaleUp   = bufScaleUp.Get<float>();
    LocalTensor<half>     outBuf16  = bufOutBuf.Get<half>();
    LocalTensor<float>    u_work    = bufWork.Get<float>();
    LocalTensor<float>    u_sc      = bufSc.Get<float>();
    LocalTensor<uint32_t> u_sc_u32  = bufSc.Get<uint32_t>();

    const int32_t rows_per_core = ((N + bnum - 1) / bnum + 15) & ~15;
    const int32_t row_start = bid * rows_per_core;
    if (row_start >= N) {
        if (do_argmax) {
            GlobalTensor<uint32_t> gArg;
            gArg.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(y_out), (int64_t)bnum * 8);
            u_sc.SetValue(0, -3.4e38f);
            u_sc_u32.SetValue(1, 0u);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gArg[bid * 8], u_sc_u32, 8);
            PipeBarrier<PIPE_ALL>();
        }
        return;
    }
    int32_t row_end = row_start + rows_per_core;
    if (row_end > N) row_end = N;
    const int32_t my_rows = row_end - row_start;
    const int32_t r_tiles = my_rows / RT;
    const bool preload_all = (my_rows <= MAX_PRELOAD);

    // -------------------------------------------------------------------------
    // Phase 1. Optional residual addition and RMSNorm followed by scaling.
    // -------------------------------------------------------------------------
    GlobalTensor<half> gX;
    gX.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), K);
    DataCopy(xLoc, gX, K);

    GlobalTensor<int8_t> gW;
    GlobalTensor<float>  gS;
    const int64_t total_w_rows = do_swiglu ? (static_cast<int64_t>(N) * 2) : static_cast<int64_t>(N);
    gW.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(w_i8), total_w_rows * K);
    gS.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w_scale_f32), total_w_rows);

    const int32_t halves = do_swiglu ? 2 : 1;
    const int32_t total_tiles = r_tiles * halves * k_chunks;

    auto enqueue_tile = [&](int32_t t_idx) __aicore__ {
        const int32_t kc   = k_chunks == 1 ? 0 : t_idx % k_chunks;
        const int32_t rem  = k_chunks == 1 ? t_idx : t_idx / k_chunks;
        const int32_t hidx = do_swiglu ? (rem & 1) : 0;
        const int32_t rt   = do_swiglu ? (rem >> 1) : rem;
        const int32_t r0   = rt * RT;
        int64_t base_row = static_cast<int64_t>(hidx) * N + row_start + r0;

        LocalTensor<int8_t> wIn = qW.AllocTensor<int8_t>();
        if (k_chunks == 1) {
            DataCopy(wIn, gW[base_row * K], RT * width);
        } else {
            DataCopyParams cp;
            cp.blockCount = static_cast<uint16_t>(RT);
            cp.blockLen   = static_cast<uint16_t>(KT / 32);
            cp.srcStride  = static_cast<uint16_t>((K - KT) / 32);
            cp.dstStride  = 0;
            DataCopy(wIn, gW[base_row * K + kc * KT], cp);
        }
        qW.EnQue(wIn);
    };

    // Small projections can stage their entire per-core scale slice.
    if (preload_all) {
        DataCopy(scaleAll, gS[row_start], my_rows);
        if (do_swiglu) {
            DataCopy(scaleUp, gS[static_cast<int64_t>(N) + row_start], my_rows);
        }
    }
    // Read all normalization inputs together. This range is disjoint
    // from the first 2048 floats used for the sum of squares.
    LocalTensor<half> u_r16 = bufAcc.Get<half>()[8192];
    LocalTensor<float> u_xf = bufWf16.Get<float>();
    LocalTensor<float> u_tmp = bufAcc.Get<float>();
    LocalTensor<float> u_rf = bufProd.Get<float>();
    if (has_res) {
        GlobalTensor<half> gRes;
        gRes.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(residual_f16), K);
        DataCopy(u_r16, gRes, K);
    }
    if (do_norm) {
        GlobalTensor<float> gGam;
        gGam.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gamma_f32), K);
        DataCopy(u_rf, gGam, K);
    }
    PipeBarrier<PIPE_ALL>();
    enqueue_tile(0);
    if (has_res) {
        Add(xLoc, xLoc, u_r16, K);
        PipeBarrier<PIPE_V>();
        if (bid == 0 && res_out_f16 != nullptr) {
            GlobalTensor<half> gResOut;
            gResOut.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(res_out_f16), K);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gResOut, xLoc, K);
            PipeBarrier<PIPE_ALL>();
        }
    }
    Cast(u_xf, xLoc, RoundMode::CAST_NONE, K);
    PipeBarrier<PIPE_V>();
    if (do_norm) {
        Mul(u_tmp, u_xf, u_xf, K);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_tmp, u_work, K);
        PipeBarrier<PIPE_V>();
        Muls(u_sc, u_sc, 1.0f / static_cast<float>(K), 1);
        PipeBarrier<PIPE_V>();
        Adds(u_sc, u_sc, eps, 1);
        PipeBarrier<PIPE_V>();
        Sqrt(u_sc, u_sc, 1);
        PipeBarrier<PIPE_ALL>();
        float inv_rms = 1.0f / u_sc.GetValue(0);
        Muls(u_xf, u_xf, inv_rms, K);
        PipeBarrier<PIPE_V>();
        Mul(u_xf, u_xf, u_rf, K);
        PipeBarrier<PIPE_V>();
        Cast(xLoc, u_xf, RoundMode::CAST_RINT, K);
        PipeBarrier<PIPE_ALL>();
        if (emit_norm && bid == 0 && norm_out_f16 != nullptr) {
            GlobalTensor<half> gNormOut;
            gNormOut.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(norm_out_f16), K);
            DataCopy(gNormOut, xLoc, K);
            PipeBarrier<PIPE_ALL>();
        }
        Cast(u_xf, xLoc, RoundMode::CAST_NONE, K);
        PipeBarrier<PIPE_V>();
    }

    // With absolute weights <= 127 and K <= 6144, scaling to 1/16
    // keeps the magnitude of the dot product below 65504.
    Abs(u_tmp, u_xf, K);
    PipeBarrier<PIPE_V>();
    ReduceMax(u_sc, u_tmp, u_work, K, false);
    PipeBarrier<PIPE_ALL>();
    const float amax = u_sc.GetValue(0);
    const float x_mult = (amax > 0.0f) ? (amax * 16.0f) : 1.0f;
    const float inv_x  = (amax > 0.0f) ? (1.0f / x_mult) : 0.0f;
    Muls(u_xf, u_xf, inv_x, K);
    PipeBarrier<PIPE_V>();
    Cast(xLoc, u_xf, RoundMode::CAST_NONE, K);
    if (preload_all) {
        // Adjust all scales once for this input.
        Muls(scaleAll, scaleAll, x_mult, my_rows);
        if (do_swiglu) {
            Muls(scaleUp, scaleUp, x_mult, my_rows);
        }
    }
    PipeBarrier<PIPE_ALL>();

    // -------------------------------------------------------------------------
    // Phase 2. Overlap the next weight transfer with the current product.
    // -------------------------------------------------------------------------
    GlobalTensor<half>     gY16;
    GlobalTensor<float>    gY32;
    GlobalTensor<uint32_t> gArg;
    if (do_argmax) {
        gArg.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(y_out), (int64_t)bnum * 8);
    } else if (out_f32) {
        gY32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_out), N);
    } else {
        gY16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_out), N);
    }

    BinaryRepeatParams mulP(1, 1, 1, 64, 64, 0);
    BinaryRepeatParams foldP(1, 1, 1, 64, 64, 64);

    float best_val = -3.4e38f;
    int32_t best_idx = 0;
    // Stage the scalar FP16 dot products. Convert and apply scales to a
    // whole output chunk, preserving the original FP16 reduction tree.
    for (int32_t t = 0; t < total_tiles; ++t) {
        const int32_t kc   = k_chunks == 1 ? 0 : t % k_chunks;
        const int32_t rem  = k_chunks == 1 ? t : t / k_chunks;
        const int32_t hidx = do_swiglu ? (rem & 1) : 0;
        const int32_t rt   = do_swiglu ? (rem >> 1) : rem;
        const int32_t r0   = rt * RT;
        int32_t k_off = kc * KT;

        const int32_t s_off = r0 % MAX_PRELOAD;
        if (!preload_all && s_off == 0 && kc == 0 && hidx == 0) {
            int32_t count = my_rows - r0;
            if (count > MAX_PRELOAD) count = MAX_PRELOAD;
            PipeBarrier<PIPE_ALL>();
            DataCopy(scaleAll, gS[row_start + r0], count);
            if (do_swiglu) DataCopy(scaleUp, gS[static_cast<int64_t>(N) + row_start + r0], count);
            PipeBarrier<PIPE_ALL>();
            Muls(scaleAll, scaleAll, x_mult, count);
            if (do_swiglu) Muls(scaleUp, scaleUp, x_mult, count);
        }

        if (t + 1 < total_tiles) {
            enqueue_tile(t + 1);
        }

        LocalTensor<int8_t> wDeq = qW.DeQue<int8_t>();
        Cast(wf16, wDeq, RoundMode::CAST_NONE, RT * width);
        qW.FreeTensor(wDeq);
        PipeBarrier<PIPE_V>();

        if (wide) {
            // Keep the FP16 reduction tree used by the two 1024-wide tiles.
            BinaryRepeatParams wideMul(1, 1, 1, 128, 128, 0);
            BinaryRepeatParams wideAdd(1, 1, 1, 64, 128, 128);
#pragma unroll
            for (int32_t c = 0; c < 16; ++c) {
                Mul(wf16[c * 128], wf16[c * 128], xLoc[c * 128], 128, RT, wideMul);
            }
            PipeBarrier<PIPE_V>();
#pragma unroll
            for (int32_t c = 0; c < 8; ++c) {
                Add(acc[c * 128], wf16[c * 128], wf16[(c + 8) * 128], 128, RT, wideAdd);
            }
        } else if (kc == 0) {
#pragma unroll
            for (int32_t c = 0; c < 8; ++c) {
                Mul(acc[c * 128], wf16[c * 128], xLoc[k_off + c * 128], 128, RT, mulP);
            }
        } else {
#pragma unroll
            for (int32_t c = 0; c < 8; ++c) {
                Mul(prod[c * 128], wf16[c * 128], xLoc[k_off + c * 128], 128, RT, mulP);
            }
            PipeBarrier<PIPE_V>();
            Add(acc, acc, prod, RT * KT);
        }

        if (kc == k_chunks - 1) {
            PipeBarrier<PIPE_V>();
#pragma unroll
            for (int32_t c = 0; c < 4; ++c) {
                Add(acc[c * 128], acc[c * 128], acc[(c + 4) * 128], 128, RT, foldP);
            }
            PipeBarrier<PIPE_V>();
#pragma unroll
            for (int32_t c = 0; c < 2; ++c) {
                Add(acc[c * 128], acc[c * 128], acc[(c + 2) * 128], 128, RT, foldP);
            }
            PipeBarrier<PIPE_V>();
            Add(acc[0], acc[0], acc[128], 128, RT, foldP);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(red[hidx * MAX_PRELOAD + s_off], acc, 128, RT, 1, 1, 64);
            if (hidx + 1 != halves || (s_off + RT != MAX_PRELOAD && r0 + RT != my_rows)) continue;

            const int32_t count = s_off + RT;
            const int32_t begin = row_start + r0 - s_off;
            PipeBarrier<PIPE_V>();
            Cast(accF32, red, RoundMode::CAST_NONE, count);
            if (do_swiglu) {
                Cast(accF32[MAX_PRELOAD], red[MAX_PRELOAD], RoundMode::CAST_NONE, count);
            }
            PipeBarrier<PIPE_V>();
            Mul(accF32, accF32, scaleAll, count);
            if (do_swiglu) {
                Mul(scaleUp, accF32[MAX_PRELOAD], scaleUp, count);
                PipeBarrier<PIPE_V>();
                // The original gate copy adds positive zero.
                Adds(accF32, accF32, 0.0f, count);
                PipeBarrier<PIPE_V>();
                Muls(u_tmp, accF32, -1.0f, count);
                PipeBarrier<PIPE_V>();
                Exp(u_tmp, u_tmp, count);
                PipeBarrier<PIPE_V>();
                Adds(u_tmp, u_tmp, 1.0f, count);
                PipeBarrier<PIPE_V>();
                Div(u_tmp, accF32, u_tmp, count);
                PipeBarrier<PIPE_V>();
                Mul(accF32, u_tmp, scaleUp, count);
            }
            PipeBarrier<PIPE_V>();

            if (do_argmax) {
                ReduceMax(u_sc, accF32, u_work, count, true);
                PipeBarrier<PIPE_ALL>();
                const float value = u_sc.GetValue(0);
                if (value > best_val) {
                    best_val = value;
                    best_idx = begin + static_cast<int32_t>(u_sc_u32.GetValue(1));
                }
            } else if (out_f32) {
                if (preload_all) Adds(accF32, accF32, 0.0f, count);
                PipeBarrier<PIPE_ALL>();
                DataCopy(gY32[begin], accF32, count);
            } else {
                Cast(outBuf16, accF32, RoundMode::CAST_RINT, count);
                PipeBarrier<PIPE_ALL>();
                DataCopy(gY16[begin], outBuf16, count);
            }
        }
    }

    if (do_argmax) {
        u_sc.SetValue(0, best_val);
        u_sc_u32.SetValue(1, static_cast<uint32_t>(best_idx));
        PipeBarrier<PIPE_ALL>();
        DataCopy(gArg[bid * 8], u_sc_u32, 8);
    }
    PipeBarrier<PIPE_ALL>();
}

// =============================================================================
#include "cp_gemv.h"

// =============================================================================
// Kernel 12. QK normalization, RoPE, KV writes and flash decoding.
// For the code predictor, 16 history rows plus the current row always
// fit into one tile. All other shapes use the general decoder.
// =============================================================================
template <bool Short>
__aicore__ inline void qwen_flash_impl(
    GM_ADDR qkv_f16,
    GM_ADDR q_norm_w_f32,
    GM_ADDR k_norm_w_f32,
    GM_ADDR rope_cos_f16,
    GM_ADDR rope_sin_f16,
    GM_ADDR pos_i32_dev,
    GM_ADDR k_cache_f16,
    GM_ADDR v_cache_f16,
    GM_ADDR attn_out_f16,
    int64_t B64,
    int64_t n_heads64,
    int64_t n_kv64,
    int64_t head_dim64,
    int64_t kv_stride_slots,
    uint64_t eps_bits,
    uint64_t scale_bits)
{
    if constexpr (Short) {
        if (B64 != 1 || n_heads64 != 16 || n_kv64 != 8 || head_dim64 != 128 || kv_stride_slots != 17) return;
    }
    const int32_t B        = Short ? 1 : static_cast<int32_t>(B64);
    const int32_t n_heads  = Short ? 16 : static_cast<int32_t>(n_heads64);
    const int32_t n_kv     = Short ? 8 : static_cast<int32_t>(n_kv64);
    const int32_t head_dim = Short ? 128 : static_cast<int32_t>(head_dim64);
    if (B <= 0 || n_heads <= 0 || n_kv <= 0 || n_heads % n_kv != 0 || head_dim != 128) {
        return;
    }

    const int32_t q_dim    = n_heads * head_dim;
    const int32_t kv_dim   = n_kv * head_dim;
    const int32_t qkv_dim  = q_dim + 2 * kv_dim;
    const int32_t half_dim = head_dim / 2;
    const int32_t group    = n_heads / n_kv;
    const float inv_hd     = 1.0f / 128.0f;

    union { uint32_t u; float f; } eps_c, sc_c;
    eps_c.u = static_cast<uint32_t>(eps_bits);
    sc_c.u  = static_cast<uint32_t>(scale_bits);
    const float eps      = eps_c.f;
    const float fa_scale = sc_c.f;

    const bool has_q_norm = (q_norm_w_f32 != nullptr);
    const bool has_k_norm = (k_norm_w_f32 != nullptr);

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    constexpr int32_t HD     = 128;
    constexpr int32_t TILE_S = 32;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_qw, buf_kw, buf_cos16, buf_sin16, buf_cosf, buf_sinf;
    TBuf<TPosition::VECCALC> buf_q16, buf_k16, buf_v16, buf_qf, buf_qf1, buf_kcurf, buf_vcurf;
    TBuf<TPosition::VECCALC> buf_swap, buf_tmp, buf_acc, buf_acc1;
    TBuf<TPosition::VECCALC> buf_kt16, buf_vt16, buf_ktf, buf_vtf, buf_prod, buf_scores, buf_probs;
    TBuf<TPosition::VECCALC> buf_work, buf_sc, buf_meta;

    pipe.InitBuffer(buf_qw,     HD * sizeof(float));
    pipe.InitBuffer(buf_kw,     HD * sizeof(float));
    pipe.InitBuffer(buf_cos16,  HD * sizeof(half));
    pipe.InitBuffer(buf_sin16,  HD * sizeof(half));
    pipe.InitBuffer(buf_cosf,   HD * sizeof(float));
    pipe.InitBuffer(buf_sinf,   HD * sizeof(float));
    pipe.InitBuffer(buf_q16,    HD * sizeof(half));
    pipe.InitBuffer(buf_k16,    HD * sizeof(half));
    pipe.InitBuffer(buf_v16,    HD * sizeof(half));
    pipe.InitBuffer(buf_qf,     HD * sizeof(float));
    pipe.InitBuffer(buf_qf1,    HD * sizeof(float));
    pipe.InitBuffer(buf_kcurf,  HD * sizeof(float));
    pipe.InitBuffer(buf_vcurf,  HD * sizeof(float));
    pipe.InitBuffer(buf_swap,   HD * sizeof(float));
    pipe.InitBuffer(buf_tmp,    HD * sizeof(float));
    pipe.InitBuffer(buf_acc,    HD * sizeof(float));
    pipe.InitBuffer(buf_acc1,   HD * sizeof(float));
    pipe.InitBuffer(buf_kt16,   TILE_S * HD * sizeof(half));   // 8 KB
    pipe.InitBuffer(buf_vt16,   TILE_S * HD * sizeof(half));   // 8 KB
    pipe.InitBuffer(buf_ktf,    TILE_S * HD * sizeof(float));  // 16 KB
    pipe.InitBuffer(buf_vtf,    TILE_S * HD * sizeof(float));  // 16 KB
    pipe.InitBuffer(buf_prod,   TILE_S * HD * sizeof(float));  // 16 KB
    pipe.InitBuffer(buf_probs, TILE_S * 8 * sizeof(float));
    pipe.InitBuffer(buf_scores, TILE_S * sizeof(float));       // 128 B
    pipe.InitBuffer(buf_work,   2048);
    pipe.InitBuffer(buf_sc,     32);
    pipe.InitBuffer(buf_meta, ((B + 7) / 8) * 32);

    LocalTensor<float>   u_qw     = buf_qw.Get<float>();
    LocalTensor<float>   u_kw     = buf_kw.Get<float>();
    LocalTensor<half>    u_cos16  = buf_cos16.Get<half>();
    LocalTensor<half>    u_sin16  = buf_sin16.Get<half>();
    LocalTensor<float>   u_cosf   = buf_cosf.Get<float>();
    LocalTensor<float>   u_sinf   = buf_sinf.Get<float>();
    LocalTensor<half>    u_q16    = buf_q16.Get<half>();
    LocalTensor<half>    u_k16    = buf_k16.Get<half>();
    LocalTensor<half>    u_v16    = buf_v16.Get<half>();
    LocalTensor<float>   u_qf     = buf_qf.Get<float>();
    LocalTensor<float>   u_qf1    = buf_qf1.Get<float>();
    LocalTensor<float>   u_kcurf  = buf_kcurf.Get<float>();
    LocalTensor<float>   u_vcurf  = buf_vcurf.Get<float>();
    LocalTensor<float>   u_swap   = buf_swap.Get<float>();
    LocalTensor<float>   u_tmp    = buf_tmp.Get<float>();
    LocalTensor<float>   u_acc    = buf_acc.Get<float>();
    LocalTensor<float>   u_acc1   = buf_acc1.Get<float>();
    LocalTensor<half>    u_kt16   = buf_kt16.Get<half>();
    LocalTensor<half>    u_vt16   = buf_vt16.Get<half>();
    LocalTensor<float>   u_ktf    = buf_ktf.Get<float>();
    LocalTensor<float>   u_vtf    = buf_vtf.Get<float>();
    LocalTensor<float>   u_prod   = buf_prod.Get<float>();
    LocalTensor<float>   u_scores = buf_scores.Get<float>();
    LocalTensor<float>   u_work   = buf_work.Get<float>();
    LocalTensor<float>   u_sc     = buf_sc.Get<float>();
    LocalTensor<int32_t> u_meta   = buf_meta.Get<int32_t>();

    GlobalTensor<half>    g_qkv, g_cos, g_sin, g_kc, g_vc, g_out;
    GlobalTensor<float>   g_qw, g_kw;
    GlobalTensor<int32_t> g_pos;
    g_qkv.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qkv_f16), (int64_t)B * qkv_dim);
    g_cos.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rope_cos_f16), (int64_t)8192 * HD);
    g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rope_sin_f16), (int64_t)8192 * HD);
    g_pos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_i32_dev), B);
    g_kc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_cache_f16), (int64_t)B * kv_stride_slots * kv_dim);
    g_vc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_cache_f16), (int64_t)B * kv_stride_slots * kv_dim);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(attn_out_f16), (int64_t)B * q_dim);
    if (has_q_norm) {
        g_qw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q_norm_w_f32), HD);
        DataCopy(u_qw, g_qw, HD);
    }
    if (has_k_norm) {
        g_kw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(k_norm_w_f32), HD);
        DataCopy(u_kw, g_kw, HD);
    }
    DataCopyExtParams pos_copy{1, static_cast<uint32_t>(B * sizeof(int32_t)), 0, 0, 0};
    DataCopyPad(u_meta, g_pos, pos_copy, DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    PipeBarrier<PIPE_ALL>();

    BinaryRepeatParams mulQ(1, 1, 1, 16, 16, 0);
    BinaryRepeatParams foldQ(1, 1, 1, 16, 16, 16);

    auto norm_rope_vec = [&](LocalTensor<float> &v, LocalTensor<half> &v16,
                             LocalTensor<float> &w, bool do_norm) __aicore__ {
        if (do_norm) {
            Mul(u_tmp, v, v, HD);
            PipeBarrier<PIPE_V>();
            ReduceSum(u_sc, u_tmp, u_work, HD);
            PipeBarrier<PIPE_V>();
            Muls(u_sc, u_sc, inv_hd, 1);
            PipeBarrier<PIPE_V>();
            Adds(u_sc, u_sc, eps, 1);
            PipeBarrier<PIPE_V>();
            Sqrt(u_sc, u_sc, 1);
            PipeBarrier<PIPE_ALL>();
            float inv_r = 1.0f / u_sc.GetValue(0);
            Muls(v, v, inv_r, HD);
            PipeBarrier<PIPE_V>();
            Mul(v, v, w, HD);
            PipeBarrier<PIPE_V>();
            Cast(v16, v, RoundMode::CAST_RINT, HD);
            PipeBarrier<PIPE_V>();
            Cast(v, v16, RoundMode::CAST_NONE, HD);
            PipeBarrier<PIPE_V>();
        }
        Muls(u_swap[0],        v[half_dim], -1.0f, half_dim);
        Adds(u_swap[half_dim], v[0],         0.0f, half_dim);
        PipeBarrier<PIPE_V>();
        Mul(u_tmp,  v,      u_cosf, HD);
        Mul(u_swap, u_swap, u_sinf, HD);
        PipeBarrier<PIPE_V>();
        Add(v, u_tmp, u_swap, HD);
        PipeBarrier<PIPE_V>();
        Cast(v16, v, RoundMode::CAST_RINT, HD);
        PipeBarrier<PIPE_V>();
    };

    LocalTensor<float> u_probs = buf_probs.Get<float>();
    // Broadcast each probability into a 32-byte block. Each repeat consumes
    // a different row of V and reuses that block across the head dimension.
    const BinaryRepeatParams per_row(1, 1, 0, 16, 16, 1);
    auto accum_tile = [&](LocalTensor<float> &q_vec, LocalTensor<float> &acc_vec,
                          int32_t tlen, float &m_prev, float &l_prev) __aicore__ {
        Duplicate(u_scores, -1.0e20f, TILE_S);
        Mul(u_prod[0],  u_ktf[0],  q_vec[0],  64, tlen, mulQ);
        Mul(u_prod[64], u_ktf[64], q_vec[64], 64, tlen, mulQ);
        PipeBarrier<PIPE_V>();
        Add(u_prod[0], u_prod[0], u_prod[64], 64, tlen, foldQ);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(u_scores, u_prod, 64, tlen, 1, 1, 16);
        PipeBarrier<PIPE_V>();
        Muls(u_scores, u_scores, fa_scale, TILE_S);
        PipeBarrier<PIPE_V>();
        ReduceMax(u_sc, u_scores, u_work, TILE_S, false);
        PipeBarrier<PIPE_ALL>();
        float tile_max = u_sc.GetValue(0);
        float new_m = (tile_max > m_prev) ? tile_max : m_prev;
        float alpha = (l_prev > 0.0f) ? vec_exp_scalar(u_sc, m_prev - new_m) : 0.0f;

        Adds(u_scores, u_scores, -new_m, TILE_S);
        PipeBarrier<PIPE_V>();
        Exp(u_scores, u_scores, TILE_S);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_scores, u_work, TILE_S);
        PipeBarrier<PIPE_ALL>();
        float tile_l = u_sc.GetValue(0);

        if (l_prev > 0.0f) {
            Muls(acc_vec, acc_vec, alpha, HD);
            l_prev = l_prev * alpha + tile_l;
        } else {
            l_prev = tile_l;
        }

        Brcb(u_probs, u_scores, static_cast<uint8_t>((tlen + 7) / 8), BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        Mul(u_prod, u_vtf, u_probs, 64, tlen, per_row);
        Mul(u_prod[64], u_vtf[64], u_probs, 64, tlen, per_row);
        PipeBarrier<PIPE_V>();

        // 5-step log2 vector tree reduction of u_prod[0..tlen-1] -> u_prod[0]
        int32_t rem = tlen;
        if (rem > 16) {
            Add(u_prod[0], u_prod[0], u_prod[16 * HD], (rem - 16) * HD);
            PipeBarrier<PIPE_V>();
            rem = 16;
        }
        if (rem > 8) {
            Add(u_prod[0], u_prod[0], u_prod[8 * HD], (rem - 8) * HD);
            PipeBarrier<PIPE_V>();
            rem = 8;
        }
        if (rem > 4) {
            Add(u_prod[0], u_prod[0], u_prod[4 * HD], (rem - 4) * HD);
            PipeBarrier<PIPE_V>();
            rem = 4;
        }
        if (rem > 2) {
            Add(u_prod[0], u_prod[0], u_prod[2 * HD], (rem - 2) * HD);
            PipeBarrier<PIPE_V>();
            rem = 2;
        }
        if (rem > 1) {
            Add(u_prod[0], u_prod[0], u_prod[1 * HD], HD);
            PipeBarrier<PIPE_V>();
        }
        Add(acc_vec, acc_vec, u_prod[0], HD);
        PipeBarrier<PIPE_V>();
        m_prev = new_m;
    };

    auto finalize_head = [&](LocalTensor<float> &q_vec, LocalTensor<float> &acc_vec,
                             int32_t pos, float m_prev, float l_prev,
                             int64_t out_off) __aicore__ {
        Mul(u_tmp, q_vec, u_kcurf, HD);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_tmp, u_work, HD);
        PipeBarrier<PIPE_ALL>();
        float cur_s = u_sc.GetValue(0) * fa_scale;
        if (pos == 0) {
            Adds(acc_vec, u_vcurf, 0.0f, HD);
            PipeBarrier<PIPE_V>();
        } else {
            float new_m = (cur_s > m_prev) ? cur_s : m_prev;
            u_sc.SetValue(0, m_prev - new_m);
            u_sc.SetValue(1, cur_s - new_m);
            PipeBarrier<PIPE_ALL>();
            Exp(u_sc, u_sc, 2);
            PipeBarrier<PIPE_ALL>();
            const float alpha = u_sc.GetValue(0);
            const float p_cur = u_sc.GetValue(1);
            Muls(acc_vec, acc_vec, alpha, HD);
            Muls(u_tmp, u_vcurf, p_cur, HD);
            PipeBarrier<PIPE_V>();
            Add(acc_vec, acc_vec, u_tmp, HD);
            PipeBarrier<PIPE_V>();
            float inv_l = 1.0f / (l_prev * alpha + p_cur);
            Muls(acc_vec, acc_vec, inv_l, HD);
            PipeBarrier<PIPE_V>();
        }
        Cast(u_q16, acc_vec, RoundMode::CAST_RINT, HD);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_out[out_off], u_q16, HD);
        PipeBarrier<PIPE_ALL>();
    };

    // Share KV loads when the per-head version would require multiple waves.
    const bool use_gqa2_pair = !Short && (B * n_heads > bnum && group == 2);
    if (use_gqa2_pair) {
        const int32_t total_kv_items = B * n_kv;
        for (int32_t item = bid; item < total_kv_items; item += bnum) {
            const int32_t b  = item / n_kv;
            const int32_t kh = item % n_kv;
            const int32_t h0 = kh * 2;
            const int32_t h1 = h0 + 1;
            const int32_t pos = u_meta.GetValue(b);
            if (pos < 0 || pos >= kv_stride_slots || (Short && pos > 16)) continue;

            const int64_t qkv_base  = (int64_t)b * qkv_dim;
            const int64_t slot_base = (int64_t)b * kv_stride_slots;

            // Load cos/sin, K, V, and Q0 first
            DataCopy(u_cos16, g_cos[(int64_t)pos * HD], HD);
            DataCopy(u_sin16, g_sin[(int64_t)pos * HD], HD);
            DataCopy(u_q16,   g_qkv[qkv_base + (int64_t)h0 * HD], HD);
            DataCopy(u_k16,   g_qkv[qkv_base + q_dim + (int64_t)kh * HD], HD);
            DataCopy(u_v16,   g_qkv[qkv_base + q_dim + kv_dim + (int64_t)kh * HD], HD);
            PipeBarrier<PIPE_ALL>();

            Cast(u_cosf,  u_cos16, RoundMode::CAST_NONE, HD);
            Cast(u_sinf,  u_sin16, RoundMode::CAST_NONE, HD);
            Cast(u_qf,    u_q16,   RoundMode::CAST_NONE, HD);
            Cast(u_kcurf, u_k16,   RoundMode::CAST_NONE, HD);
            Cast(u_vcurf, u_v16,   RoundMode::CAST_NONE, HD);
            PipeBarrier<PIPE_V>();

            if (pos == 0) {
                norm_rope_vec(u_kcurf, u_k16, u_kw, has_k_norm);
                PipeBarrier<PIPE_ALL>();
                int64_t kv_off = slot_base * kv_dim + (int64_t)kh * HD;
                DataCopy(g_kc[kv_off], u_k16, HD);
                DataCopy(g_vc[kv_off], u_v16, HD);
                DataCopy(g_out[(int64_t)b * q_dim + (int64_t)h0 * HD], u_v16, HD);
                DataCopy(g_out[(int64_t)b * q_dim + (int64_t)h1 * HD], u_v16, HD);
                PipeBarrier<PIPE_ALL>();
                continue;
            }

            // Load Q1 while computing Q0 norm+rope
            norm_rope_vec(u_qf, u_q16, u_qw, has_q_norm);
            Cast(u_qf, u_q16, RoundMode::CAST_NONE, HD);
            PipeBarrier<PIPE_ALL>();
            DataCopy(u_q16, g_qkv[qkv_base + (int64_t)h1 * HD], HD);
            PipeBarrier<PIPE_ALL>();
            Cast(u_qf1, u_q16, RoundMode::CAST_NONE, HD);
            PipeBarrier<PIPE_V>();
            norm_rope_vec(u_qf1, u_q16, u_qw, has_q_norm);
            Cast(u_qf1, u_q16, RoundMode::CAST_NONE, HD);
            PipeBarrier<PIPE_V>();

            // K norm+rope + single write to KV cache!
            norm_rope_vec(u_kcurf, u_k16, u_kw, has_k_norm);
            PipeBarrier<PIPE_ALL>();
            {
                int64_t kv_off = (slot_base + pos) * kv_dim + (int64_t)kh * HD;
                DataCopy(g_kc[kv_off], u_k16, HD);
                DataCopy(g_vc[kv_off], u_v16, HD);
            }
            Cast(u_kcurf, u_k16, RoundMode::CAST_NONE, HD);
            PipeBarrier<PIPE_V>();

            float m0 = -3.4e38f, l0 = 0.0f;
            float m1 = -3.4e38f, l1 = 0.0f;
            Duplicate(u_acc,  0.0f, HD);
            Duplicate(u_acc1, 0.0f, HD);
            PipeBarrier<PIPE_V>();

            for (int32_t s0 = 0; s0 < pos; s0 += TILE_S) {
                int32_t tlen = pos - s0;
                if (tlen > TILE_S) tlen = TILE_S;
                DataCopyParams cp;
                cp.blockCount = static_cast<uint16_t>(tlen);
                cp.blockLen   = static_cast<uint16_t>(HD / 16);
                cp.srcStride  = static_cast<uint16_t>((kv_dim - HD) / 16);
                cp.dstStride  = 0;
                int64_t base_kv = (slot_base + s0) * kv_dim + (int64_t)kh * HD;
                DataCopy(u_kt16, g_kc[base_kv], cp);
                DataCopy(u_vt16, g_vc[base_kv], cp);
                PipeBarrier<PIPE_ALL>();
                Cast(u_ktf, u_kt16, RoundMode::CAST_NONE, tlen * HD);
                Cast(u_vtf, u_vt16, RoundMode::CAST_NONE, tlen * HD);
                PipeBarrier<PIPE_V>();

                accum_tile(u_qf,  u_acc,  tlen, m0, l0);
                accum_tile(u_qf1, u_acc1, tlen, m1, l1);
            }
            finalize_head(u_qf,  u_acc,  pos, m0, l0, (int64_t)b * q_dim + (int64_t)h0 * HD);
            finalize_head(u_qf1, u_acc1, pos, m1, l1, (int64_t)b * q_dim + (int64_t)h1 * HD);
        }
        return;
    }

    // Per-head path (B == 1 or non-GQA-2): 16 cores active for B=1
    const int32_t total_items = B * n_heads;
    for (int32_t item = bid; item < total_items; item += bnum) {
        const int32_t b  = item / n_heads;
        const int32_t h  = item % n_heads;
        const int32_t kh = h / group;
        const bool is_kv_writer = ((h % group) == 0);

        const int32_t pos = u_meta.GetValue(b);
        if (pos < 0 || pos >= kv_stride_slots || (Short && pos > 16)) continue;

        const int64_t qkv_base  = (int64_t)b * qkv_dim;
        const int64_t slot_base = (int64_t)b * kv_stride_slots;

        DataCopy(u_cos16, g_cos[(int64_t)pos * HD], HD);
        DataCopy(u_sin16, g_sin[(int64_t)pos * HD], HD);
        DataCopy(u_q16,   g_qkv[qkv_base + (int64_t)h * HD], HD);
        DataCopy(u_k16,   g_qkv[qkv_base + q_dim + (int64_t)kh * HD], HD);
        DataCopy(u_v16,   g_qkv[qkv_base + q_dim + kv_dim + (int64_t)kh * HD], HD);
        PipeBarrier<PIPE_ALL>();

        Cast(u_cosf,  u_cos16, RoundMode::CAST_NONE, HD);
        Cast(u_sinf,  u_sin16, RoundMode::CAST_NONE, HD);
        Cast(u_qf,    u_q16,   RoundMode::CAST_NONE, HD);
        Cast(u_kcurf, u_k16,   RoundMode::CAST_NONE, HD);
        Cast(u_vcurf, u_v16,   RoundMode::CAST_NONE, HD);
        PipeBarrier<PIPE_V>();

        if (pos == 0) {
            if (is_kv_writer) {
                norm_rope_vec(u_kcurf, u_k16, u_kw, has_k_norm);
                PipeBarrier<PIPE_ALL>();
                int64_t kv_off = slot_base * kv_dim + (int64_t)kh * HD;
                DataCopy(g_kc[kv_off], u_k16, HD);
                DataCopy(g_vc[kv_off], u_v16, HD);
            }
            DataCopy(g_out[(int64_t)b * q_dim + (int64_t)h * HD], u_v16, HD);
            PipeBarrier<PIPE_ALL>();
            continue;
        }

        norm_rope_vec(u_qf, u_q16, u_qw, has_q_norm);
        Cast(u_qf, u_q16, RoundMode::CAST_NONE, HD);
        PipeBarrier<PIPE_V>();

        norm_rope_vec(u_kcurf, u_k16, u_kw, has_k_norm);
        PipeBarrier<PIPE_ALL>();
        if (is_kv_writer) {
            int64_t kv_off = (slot_base + pos) * kv_dim + (int64_t)kh * HD;
            DataCopy(g_kc[kv_off], u_k16, HD);
            DataCopy(g_vc[kv_off], u_v16, HD);
        }
        Cast(u_kcurf, u_k16, RoundMode::CAST_NONE, HD);
        PipeBarrier<PIPE_V>();

        float m_prev = -3.4e38f;
        float l_prev = 0.0f;
        Duplicate(u_acc, 0.0f, HD);
        PipeBarrier<PIPE_V>();

        for (int32_t s0 = 0; s0 < pos; s0 += TILE_S) {
            int32_t tlen = Short ? pos : pos - s0;
            if (tlen > (Short ? 16 : TILE_S)) tlen = (Short ? 16 : TILE_S);
            DataCopyParams cp;
            cp.blockCount = static_cast<uint16_t>(tlen);
            cp.blockLen   = static_cast<uint16_t>(HD / 16);
            cp.srcStride  = static_cast<uint16_t>((kv_dim - HD) / 16);
            cp.dstStride  = 0;
            int64_t base_kv = (slot_base + s0) * kv_dim + (int64_t)kh * HD;
            DataCopy(u_kt16, g_kc[base_kv], cp);
            DataCopy(u_vt16, g_vc[base_kv], cp);
            PipeBarrier<PIPE_ALL>();
            Cast(u_ktf, u_kt16, RoundMode::CAST_NONE, tlen * HD);
            Cast(u_vtf, u_vt16, RoundMode::CAST_NONE, tlen * HD);
            PipeBarrier<PIPE_V>();

            accum_tile(u_qf, u_acc, tlen, m_prev, l_prev);
            if constexpr (Short) break;
        }
        finalize_head(u_qf, u_acc, pos, m_prev, l_prev, (int64_t)b * q_dim + (int64_t)h * HD);
    }
}

extern "C" __global__ __aicore__ void qwen_fused_qk_rope_flashdecode_f16(
    GM_ADDR qkv_f16,
    GM_ADDR q_norm_w_f32,
    GM_ADDR k_norm_w_f32,
    GM_ADDR rope_cos_f16,
    GM_ADDR rope_sin_f16,
    GM_ADDR pos_i32_dev,
    GM_ADDR k_cache_f16,
    GM_ADDR v_cache_f16,
    GM_ADDR attn_out_f16,
    int64_t B64,
    int64_t n_heads64,
    int64_t n_kv64,
    int64_t head_dim64,
    int64_t kv_stride_slots,
    uint64_t eps_bits,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    qwen_flash_impl<false>(
        qkv_f16, q_norm_w_f32, k_norm_w_f32, rope_cos_f16, rope_sin_f16,
        pos_i32_dev, k_cache_f16, v_cache_f16, attn_out_f16, B64,
        n_heads64, n_kv64, head_dim64, kv_stride_slots, eps_bits,
        scale_bits);
}

extern "C" __global__ __aicore__ void qwen_fused_qk_rope_flashdecode_f16_cp(
    GM_ADDR qkv_f16,
    GM_ADDR q_norm_w_f32,
    GM_ADDR k_norm_w_f32,
    GM_ADDR rope_cos_f16,
    GM_ADDR rope_sin_f16,
    GM_ADDR pos_i32_dev,
    GM_ADDR k_cache_f16,
    GM_ADDR v_cache_f16,
    GM_ADDR attn_out_f16,
    int64_t B64,
    int64_t n_heads64,
    int64_t n_kv64,
    int64_t head_dim64,
    int64_t kv_stride_slots,
    uint64_t eps_bits,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    qwen_flash_impl<true>(
        qkv_f16, q_norm_w_f32, k_norm_w_f32, rope_cos_f16, rope_sin_f16,
        pos_i32_dev, k_cache_f16, v_cache_f16, attn_out_f16, B64,
        n_heads64, n_kv64, head_dim64, kv_stride_slots, eps_bits,
        scale_bits);
}

// Kernel 13: qwen_fused_argmax48_embed_f16
// Finalizes 48-core partial ArgMax from Kernel 11 (GEMV_FLAG_ARGMAX), writes
// tok_id_i32_out[0], copies tok_embd_f16[best_idx, D] -> next_emb_f16[D],
// and increments pos_i32_dev[0] and slot_i32_dev[0]! (~3 us total!)
// =============================================================================
extern "C" __global__ __aicore__ void qwen_fused_argmax48_embed_f16(
    GM_ADDR partial_argmax_u32,  // [num_parts * 8] uint32: [p*8+0]=val_f32_bits, [p*8+1]=idx_i32
    GM_ADDR tok_embd_f16,
    GM_ADDR tok_id_i32_out,
    GM_ADDR next_emb_f16,
    GM_ADDR pos_i32_dev,
    GM_ADDR slot_i32_dev,
    int64_t num_parts64,
    int64_t D64,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) return;

    const int32_t np = static_cast<int32_t>(num_parts64);
    const int32_t D  = static_cast<int32_t>(D64);
    const bool write_emb = (flags & 1) != 0;
    const bool inc_pos   = (flags & 2) != 0;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_parts, buf_emb, buf_i32;
    pipe.InitBuffer(buf_parts, 48 * 8 * sizeof(uint32_t)); // 1536 B
    pipe.InitBuffer(buf_emb,   2048 * sizeof(half));       // 4 KB
    pipe.InitBuffer(buf_i32,   96);

    LocalTensor<uint32_t> u_p32  = buf_parts.Get<uint32_t>();
    LocalTensor<float>    u_pf32 = buf_parts.Get<float>();
    LocalTensor<half>     u_emb  = buf_emb.Get<half>();
    LocalTensor<int32_t>  u_i32  = buf_i32.Get<int32_t>();

    GlobalTensor<uint32_t> g_parts;
    GlobalTensor<int32_t>  g_tok, g_pos, g_slot;
    g_parts.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(partial_argmax_u32), np * 8);
    g_tok.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_id_i32_out), 1);

    DataCopy(u_p32, g_parts, np * 8);
    PipeBarrier<PIPE_ALL>();

    float best_val = -3.4e38f;
    int32_t best_idx = 0;
    for (int32_t p = 0; p < np; ++p) {
        float v = u_pf32.GetValue(p * 8);
        int32_t idx = static_cast<int32_t>(u_p32.GetValue(p * 8 + 1));
        if (v > best_val) {
            best_val = v;
            best_idx = idx;
        }
    }

    DataCopyExtParams i32_io{1, 4, 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_zero_i32{false, 0, 0, 0};

    u_i32.SetValue(0, best_idx);
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(g_tok[0], u_i32[0], i32_io);

    if (write_emb) {
        GlobalTensor<half> g_embd, g_next;
        g_embd.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(tok_embd_f16));
        g_next.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(next_emb_f16), D);
        DataCopy(u_emb, g_embd[(int64_t)best_idx * D], D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_next[0], u_emb, D);
    }
    if (inc_pos) {
        g_pos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_i32_dev), 1);
        g_slot.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_i32_dev), 1);
        DataCopyPad(u_i32[8],  g_pos[0],  i32_io, pad_zero_i32);
        DataCopyPad(u_i32[16], g_slot[0], i32_io, pad_zero_i32);
        PipeBarrier<PIPE_ALL>();
        u_i32.SetValue(8,  u_i32.GetValue(8)  + 1);
        u_i32.SetValue(16, u_i32.GetValue(16) + 1);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_pos[0],  u_i32[8],  i32_io);
        DataCopyPad(g_slot[0], u_i32[16], i32_io);
    }
    PipeBarrier<PIPE_ALL>();
}

// =============================================================================
// Kernel 14: qwen_fused_cp_sample_proj_accum_f16
// Like Kernel 6, but writes PRECOMPUTED proj(codec_emb[sampled])+proj_bias [D_cp]
// directly into cp_next_res_f16 [B, D_cp] (eliminating 14 CP proj matmuls +
// proj_bias adds + DynamicQuants per frame!), while accumulating raw
// codec_emb[sampled] [D_talker] into talker_accum_f16 [B, D_talker]!
// =============================================================================
extern "C" __global__ __aicore__ void qwen_fused_cp_sample_proj_accum_f16(
    GM_ADDR logits_f16,
    GM_ADDR codec_emb_f16,       // [V, D_talker] F16
    GM_ADDR proj_codec_emb_f16,  // [V, D_cp] F16 (precomputed proj(emb) + proj_bias!)
    GM_ADDR step_seed_u64_dev,
    GM_ADDR group_tokens_i32,
    GM_ADDR cp_next_res_f16,     // [B, D_cp] F16
    GM_ADDR talker_accum_f16,    // [B, D_talker] F16
    int64_t V64,
    int64_t D_talker64,
    int64_t D_cp64,
    int64_t group_idx64,
    int64_t top_k64,
    uint64_t inv_temp_bits,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t V        = static_cast<int32_t>(V64);
    const int32_t D_t      = static_cast<int32_t>(D_talker64);
    const int32_t D_cp     = static_cast<int32_t>(D_cp64);
    const int32_t g_idx    = static_cast<int32_t>(group_idx64);
    const int32_t top_k    = static_cast<int32_t>(top_k64);
    const int32_t B_raw    = static_cast<int32_t>((flags >> 16) & 0xFFFFLL);
    const int32_t B        = (B_raw > 0) ? B_raw : 1;
    if (V <= 0 || V > 4096 || D_t <= 0 || D_t > 2048 || D_cp <= 0 || D_cp > 2048) return;

    union { uint32_t u; float f; } it_c;
    it_c.u = static_cast<uint32_t>(inv_temp_bits);
    const float inv_temp = it_c.f;

    const bool do_sample    = (flags & 1) != 0;
    const bool write_cp_nxt = (flags & 2) != 0;
    const bool accum_talker = (flags & 4) != 0;
    const bool reset_accum  = (flags & 8) != 0;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    constexpr int32_t MAX_V = 4096;
    constexpr int32_t MAX_D = 2048;
    constexpr int32_t MAX_K = 64;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_l16, buf_lf, buf_work, buf_red, buf_emb16, buf_acc16, buf_proj16, buf_embf, buf_accf;
    TBuf<TPosition::VECCALC> buf_tok, buf_seed, buf_kval, buf_kidx;
    pipe.InitBuffer(buf_l16,    MAX_V * sizeof(half));
    pipe.InitBuffer(buf_lf,     MAX_V * sizeof(float));
    pipe.InitBuffer(buf_work,   2048);
    pipe.InitBuffer(buf_red,    32);
    pipe.InitBuffer(buf_emb16,  MAX_D * sizeof(half));
    pipe.InitBuffer(buf_acc16,  MAX_D * sizeof(half));
    pipe.InitBuffer(buf_proj16, MAX_D * sizeof(half));
    pipe.InitBuffer(buf_embf,   MAX_D * sizeof(float));
    pipe.InitBuffer(buf_accf,   MAX_D * sizeof(float));
    pipe.InitBuffer(buf_tok,    32);
    pipe.InitBuffer(buf_seed,   32);
    pipe.InitBuffer(buf_kval,   MAX_K * sizeof(float));
    pipe.InitBuffer(buf_kidx,   MAX_K * sizeof(int32_t));

    LocalTensor<half>     u_l16     = buf_l16.Get<half>();
    LocalTensor<float>    u_lf      = buf_lf.Get<float>();
    LocalTensor<float>    u_work    = buf_work.Get<float>();
    LocalTensor<float>    u_red     = buf_red.Get<float>();
    LocalTensor<uint32_t> u_red_u32 = buf_red.Get<uint32_t>();
    LocalTensor<half>     u_emb16   = buf_emb16.Get<half>();
    LocalTensor<half>     u_acc16   = buf_acc16.Get<half>();
    LocalTensor<half>     u_proj16  = buf_proj16.Get<half>();
    LocalTensor<float>    u_embf    = buf_embf.Get<float>();
    LocalTensor<float>    u_accf    = buf_accf.Get<float>();
    LocalTensor<int32_t>  u_tok     = buf_tok.Get<int32_t>();
    LocalTensor<uint64_t> u_seed    = buf_seed.Get<uint64_t>();
    LocalTensor<float>    u_kval    = buf_kval.Get<float>();
    LocalTensor<int32_t>  u_kidx    = buf_kidx.Get<int32_t>();

    GlobalTensor<half>     g_logits, g_emb, g_proj_emb, g_cp_nxt, g_acc;
    GlobalTensor<int32_t>  g_toks;
    GlobalTensor<uint64_t> g_seed;
    g_logits.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(logits_f16), (int64_t)B * V);
    g_emb.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(codec_emb_f16), (int64_t)V * D_t);
    g_toks.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(group_tokens_i32), (int64_t)B * 16);
    if (write_cp_nxt) {
        g_proj_emb.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(proj_codec_emb_f16), (int64_t)V * D_cp);
        g_cp_nxt.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(cp_next_res_f16), (int64_t)B * D_cp);
    }
    if (accum_talker) {
        g_acc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(talker_accum_f16), (int64_t)B * D_t);
    }
    if (do_sample) {
        g_seed.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(step_seed_u64_dev), B);
    }

    DataCopyExtParams u64_in{1, 8, 0, 0, 0};
    DataCopyPadExtParams<uint64_t> pad_zero_u64{false, 0, 0, 0};
    DataCopyExtParams i32_out{1, 4, 0, 0, 0};

    for (int32_t b = blk_idx; b < B; b += blk_dim) {
        const int64_t log_off = (int64_t)b * V;
        const int64_t emb_off = (int64_t)b * D_t;
        const int64_t cp_off  = (int64_t)b * D_cp;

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

            // Ultra-fast vectorized Binary-Search Top-K (~7 us instead of ~100 us!)
            // Uses u_embf / u_accf (2048 floats each = unused during sampling!) as temp scratch!
            ReduceMax(u_red, u_lf, u_work, V, true);
            PipeBarrier<PIPE_ALL>();
            float max_v = u_red.GetValue(0);
            int32_t top1_idx = static_cast<int32_t>(u_red_u32.GetValue(1));

            // Binary search for tau in [max_v - 18.0f, max_v] such that count(u_lf >= tau) == eff_k
            float hi = max_v;
            float lo = max_v - 18.0f;
            // Quick check: if <= eff_k items have logit >= max_v - 18.0 (exp(-18) < 1.5e-8!), skip search!
            Adds(u_embf, u_lf, -lo, V);
            PipeBarrier<PIPE_V>();
            Maxs(u_embf, u_embf, 0.0f, V);
            PipeBarrier<PIPE_V>();
            Muls(u_embf, u_embf, 1.0e18f, V);
            PipeBarrier<PIPE_V>();
            Mins(u_embf, u_embf, 1.0f, V);
            PipeBarrier<PIPE_V>();
            ReduceSum(u_red, u_embf, u_work, V);
            PipeBarrier<PIPE_ALL>();
            float cnt_lo = u_red.GetValue(0);

            float tau = lo;
            if (cnt_lo > static_cast<float>(eff_k)) {
                for (int32_t iter = 0; iter < 7; ++iter) {
                    float mid = 0.5f * (lo + hi);
                    Adds(u_embf, u_lf, -mid, V);
                    PipeBarrier<PIPE_V>();
                    Maxs(u_embf, u_embf, 0.0f, V);
                    PipeBarrier<PIPE_V>();
                    Muls(u_embf, u_embf, 1.0e18f, V);
                    PipeBarrier<PIPE_V>();
                    Mins(u_embf, u_embf, 1.0f, V);
                    PipeBarrier<PIPE_V>();
                    ReduceSum(u_red, u_embf, u_work, V);
                    PipeBarrier<PIPE_ALL>();
                    if (u_red.GetValue(0) > static_cast<float>(eff_k)) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                tau = lo;
            }
            // Compute masked probabilities: p = exp(u_lf - max_v) * (u_lf >= tau ? 1 : 0)
            Adds(u_embf, u_lf, -tau, V);
            PipeBarrier<PIPE_V>();
            Maxs(u_embf, u_embf, 0.0f, V);
            PipeBarrier<PIPE_V>();
            Muls(u_embf, u_embf, 1.0e18f, V);
            PipeBarrier<PIPE_V>();
            Mins(u_embf, u_embf, 1.0f, V);
            PipeBarrier<PIPE_V>();

            Adds(u_accf, u_lf, -max_v, V);
            PipeBarrier<PIPE_V>();
            Maxs(u_accf, u_accf, -80.0f, V);
            PipeBarrier<PIPE_V>();
            Exp(u_accf, u_accf, V);
            PipeBarrier<PIPE_V>();
            Mul(u_accf, u_accf, u_embf, V);
            PipeBarrier<PIPE_V>();

            // Fast 2-level CDF scan: WholeReduceSum 64 -> V/64 (=32) block sums in 1 instruction!
            int32_t nblk = (V + 63) / 64;
            WholeReduceSum(u_kval, u_accf, 64, nblk, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();
            float sum_p = 0.0f;
            for (int32_t bi = 0; bi < nblk; ++bi) sum_p += u_kval.GetValue(bi);

            if (sum_p <= 0.0f) {
                sampled = top1_idx;
            } else {
                float r = u64_to_unit_float(splitmix64(seed)) * sum_p;
                float cdf = 0.0f;
                int32_t chosen_blk = nblk - 1;
                for (int32_t bi = 0; bi < nblk; ++bi) {
                    float bv = u_kval.GetValue(bi);
                    if (cdf + bv >= r) { chosen_blk = bi; break; }
                    cdf += bv;
                }
                int32_t s_start = chosen_blk * 64;
                int32_t s_end   = s_start + 64;
                if (s_end > V) s_end = V;
                sampled = top1_idx;
                for (int32_t vi = s_start; vi < s_end; ++vi) {
                    float pv = u_accf.GetValue(vi);
                    if (pv > 0.0f) {
                        sampled = vi;
                        cdf += pv;
                        if (cdf >= r) break;
                    }
                }
            }
        }
        if (sampled < 0 || sampled >= V) sampled = 0;

        u_tok.SetValue(0, sampled);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_toks[(int64_t)b * 16 + g_idx], u_tok[0], i32_out);

        if (write_cp_nxt) {
            DataCopy(u_proj16, g_proj_emb[(int64_t)sampled * D_cp], D_cp);
        }
        if (accum_talker) {
            DataCopy(u_emb16, g_emb[(int64_t)sampled * D_t], D_t);
            if (!reset_accum) {
                DataCopy(u_acc16, g_acc[emb_off], D_t);
            }
        }
        PipeBarrier<PIPE_ALL>();

        if (write_cp_nxt) {
            DataCopy(g_cp_nxt[cp_off], u_proj16, D_cp);
        }
        if (accum_talker) {
            if (reset_accum) {
                DataCopy(g_acc[emb_off], u_emb16, D_t);
            } else {
                Cast(u_embf, u_emb16, RoundMode::CAST_NONE, D_t);
                Cast(u_accf, u_acc16, RoundMode::CAST_NONE, D_t);
                PipeBarrier<PIPE_V>();
                Add(u_accf, u_accf, u_embf, D_t);
                PipeBarrier<PIPE_V>();
                Cast(u_acc16, u_accf, RoundMode::CAST_RINT, D_t);
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_acc[emb_off], u_acc16, D_t);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 15: qwen_fused_snake_beta_f32
// 48-Core Fused SnakeBeta activation for Qwen3-TTS Neural Vocoder!
// Layout: x [C, T] F32 (or NCHW [1, C, 1, T]), precomputed a[C]=exp(alpha), inv_b[C]=1/(exp(beta)+1e-9).
// y[c, t] = x[c, t] + sin^2(a[c] * x[c, t]) * inv_b[c]
// =============================================================================
extern "C" __global__ __aicore__ void qwen_fused_snake_beta_f32(
    GM_ADDR x_f32,
    GM_ADDR a_f32,
    GM_ADDR inv_b_f32,
    GM_ADDR y_f32,
    int64_t C64,
    int64_t T64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t C = static_cast<int32_t>(C64);
    const int32_t T = static_cast<int32_t>(T64);
    if (C <= 0 || T <= 0) return;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    constexpr int32_t CHUNK = 8192;
    constexpr int32_t CHANNELS = 32;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_x, buf_t, buf_s, buf_y, buf_ab;
    pipe.InitBuffer(buf_x,  CHUNK * sizeof(float));
    pipe.InitBuffer(buf_t,  CHUNK * sizeof(float));
    pipe.InitBuffer(buf_s,  CHUNK * sizeof(float));
    pipe.InitBuffer(buf_y,  CHUNK * sizeof(float));
    pipe.InitBuffer(buf_ab, 2 * CHANNELS * sizeof(float));

    LocalTensor<float> u_x  = buf_x.Get<float>();
    LocalTensor<float> u_t  = buf_t.Get<float>();
    LocalTensor<float> u_s  = buf_s.Get<float>();
    LocalTensor<float> u_y  = buf_y.Get<float>();
    LocalTensor<float> u_ab = buf_ab.Get<float>();

    GlobalTensor<float> g_x, g_a, g_ib, g_y;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x_f32), (int64_t)C * T);
    g_a.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a_f32), C);
    g_ib.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inv_b_f32), C);
    g_y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_f32), (int64_t)C * T);

    DataCopyPadExtParams<float> pad_f32{false, 0, 0, 0};
    // Keep the original period-pi reduction and Horner evaluation.
    constexpr float kInvPi = 0.3183098861837907f;
    constexpr float kPi    = 3.1415926535897932f;
    const int32_t first = static_cast<int32_t>((int64_t)bid * C / bnum);
    const int32_t end = static_cast<int32_t>((int64_t)(bid + 1) * C / bnum);

    // Adjacent short channels share the polynomial work and transfers.
    // Unaligned or long rows use independent chunks to keep GM tails exact.
    const int32_t group = ((T & 7) == 0 && T < CHUNK) ? CHUNK / T : 1;
    for (int32_t block = first; block < end; block += CHANNELS) {
        const int32_t count = (end - block < CHANNELS) ? end - block : CHANNELS;
        const DataCopyExtParams coeffs{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
        DataCopyPad(u_ab, g_a[block], coeffs, pad_f32);
        DataCopyPad(u_ab[CHANNELS], g_ib[block], coeffs, pad_f32);
        PipeBarrier<PIPE_ALL>();
        for (int32_t c = 0; c < count; c += group) {
            const int32_t rows = count - c < group ? count - c : group;
            const int64_t row_off = static_cast<int64_t>(block + c) * T;
            const int32_t len = rows * T;
            for (int32_t off = 0; off < len; off += CHUNK) {
                const int32_t n = len - off < CHUNK ? len - off : CHUNK;
                const int32_t n_al = (n + 7) & ~7;
                const int32_t width = rows == 1 ? n_al : T;
                if ((n & 7) == 0 && (row_off & 7) == 0) {
                    DataCopy(u_x, g_x[row_off + off], n);
                } else {
                    DataCopyExtParams io_n{1, static_cast<uint32_t>(n * 4), 0, 0, 0};
                    DataCopyPad(u_x, g_x[row_off + off], io_n, pad_f32);
                }
                PipeBarrier<PIPE_ALL>();

                // z = a * x, u = z / pi - rint(z / pi) in [-0.5, 0.5]
                for (int32_t r = 0; r < rows; ++r) {
                    Muls(u_t[r * width], u_x[r * width], u_ab.GetValue(c + r) * kInvPi, width);
                }
                PipeBarrier<PIPE_V>();
                LocalTensor<int32_t> u_ki = u_s.ReinterpretCast<int32_t>();
                Cast(u_ki, u_t, RoundMode::CAST_RINT, n_al);
                PipeBarrier<PIPE_V>();
                Cast(u_y, u_ki, RoundMode::CAST_NONE, n_al);
                PipeBarrier<PIPE_V>();
                Sub(u_t, u_t, u_y, n_al);       // u in [-0.5, 0.5]
                PipeBarrier<PIPE_V>();
                Muls(u_t, u_t, kPi, n_al);      // v in [-pi/2, pi/2]
                PipeBarrier<PIPE_V>();
                Mul(u_s, u_t, u_t, n_al);       // v2 = v^2
                PipeBarrier<PIPE_V>();

                // Horner polynomial for sin(v)/v: 1 + v2*(-1/6 + v2*(1/120 + v2*(-1/5040 + v2/362880)))
                Muls(u_y, u_s, 2.75573192e-6f, n_al);
                PipeBarrier<PIPE_V>();
                Adds(u_y, u_y, -1.98412698e-4f, n_al);
                PipeBarrier<PIPE_V>();
                Mul(u_y, u_y, u_s, n_al);
                PipeBarrier<PIPE_V>();
                Adds(u_y, u_y, 8.33333333e-3f, n_al);
                PipeBarrier<PIPE_V>();
                Mul(u_y, u_y, u_s, n_al);
                PipeBarrier<PIPE_V>();
                Adds(u_y, u_y, -1.66666667e-1f, n_al);
                PipeBarrier<PIPE_V>();
                Mul(u_y, u_y, u_s, n_al);
                PipeBarrier<PIPE_V>();
                Adds(u_y, u_y, 1.0f, n_al);
                PipeBarrier<PIPE_V>();
                Mul(u_t, u_t, u_y, n_al);       // sin(v)
                PipeBarrier<PIPE_V>();
                Mul(u_t, u_t, u_t, n_al);       // sin^2(v)
                PipeBarrier<PIPE_V>();
                for (int32_t r = 0; r < rows; ++r) {
                    Muls(u_t[r * width], u_t[r * width], u_ab.GetValue(CHANNELS + c + r), width);
                }
                PipeBarrier<PIPE_V>();
                Add(u_y, u_x, u_t, n_al);       // x + sin^2 * inv_b
                PipeBarrier<PIPE_ALL>();

                if ((n & 7) == 0 && (row_off & 7) == 0) {
                    DataCopy(g_y[row_off + off], u_y, n);
                } else {
                    DataCopyExtParams io_n{1, static_cast<uint32_t>(n * 4), 0, 0, 0};
                    DataCopyPad(g_y[row_off + off], u_y, io_n);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
}


// =============================================================================
// Kernel 16: qwen_fused_norm_gemm_b_i8_f16
// Batched (B = 1..16) 48-Core Zero-Stall Overflow-Proof Fold-Add INT8 GEMM!
// Streams W_i8 [N, K] from HBM ONCE across all B batch rows -> beats Cube
// aclnnQuantMatmulWeightNz by 2x-4x on B=2..16 CP & Talker decode!
// Supports flags:
//   bit 0: ADD_RESIDUAL (res_in + x -> res_out, separate buffers, race-free!)
//   bit 1: RMSNORM (K <= 2048)
//   bit 2: SWIGLU (w_i8 has [2*N, K], rows 0..N-1=gate, N..2*N-1=up)
//   bit 4: EMIT_NORM (core 0 writes post-norm F16 [B, K] to norm_out_f16)
//   bit 5: OUT_F32 (write F32 [B, N] to y_out instead of F16 [B, N])
// =============================================================================
extern "C" __global__ __aicore__ void qwen_fused_norm_gemm_b_i8_f16(
    GM_ADDR x_f16,         // [B, K] F16
    GM_ADDR residual_f16,  // [B, K] F16 (optional)
    GM_ADDR res_out_f16,   // [B, K] F16 (optional, separate from residual_f16)
    GM_ADDR gamma_f32,     // [K] F32 (optional)
    GM_ADDR norm_out_f16,  // [B, K] F16 (optional)
    GM_ADDR w_i8,          // [N, K] (or [2*N, K] if SWIGLU) row-major INT8
    GM_ADDR w_scale_f32,   // [N] (or [2*N]) F32 (padded to mult of 16)
    GM_ADDR y_out,         // [B, N] F16 or F32
    int64_t B64,
    int64_t N64,
    int64_t K64,
    uint64_t eps_bits,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t B = static_cast<int32_t>(B64);
    const int32_t N = static_cast<int32_t>(N64);
    const int32_t K = static_cast<int32_t>(K64);
    if (B <= 0 || B > 16 || N <= 0 || K <= 0 || K > 6144 || (K & 1023) != 0 || (N & 15) != 0) {
        return;
    }

    union { uint32_t u; float f; } eps_c;
    eps_c.u = static_cast<uint32_t>(eps_bits);
    const float eps = eps_c.f;

    const bool has_res   = (flags & (1LL << 0)) != 0;
    const bool do_norm   = (flags & (1LL << 1)) != 0;
    const bool do_swiglu = (flags & (1LL << 2)) != 0;
    const bool emit_norm = (flags & (1LL << 4)) != 0;
    const bool out_f32   = (flags & (1LL << 5)) != 0;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    constexpr int32_t RT = 16;
    constexpr int32_t KT = 1024;
    constexpr int32_t MAX_B = 16;
    constexpr int32_t MAX_PRELOAD = 256;
    // A residual or normalized input must stay resident. Reloading raw X
    // after preprocessing discards both operations in the B=13..16, K=2048 path.
    constexpr int32_t MAX_X_UB = MAX_B * 2048;
    if ((K > 2048 && (has_res || do_norm)) || (do_swiglu && out_f32)) return;
    const int32_t k_chunks = K / KT;
    const bool x_in_ub = (B * K <= MAX_X_UB);
    // Two product tiles fit beside 16K resident halves. The streamed
    // path only needs B * KT halves, even at the largest batch size.
    const bool pair = (B % 2 == 0) && (B * K <= MAX_X_UB / 2 || !x_in_ub);
    const int32_t block = pair ? 2 : 1;
    // The first 8192 halves hold FP32 temporaries during normalization.
    // Pack residuals into the rest of the product buffer when they fit.
    const bool load_res = has_res && B * K <= RT * KT * block - 8192;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> qW;
    TBuf<TPosition::VECCALC> bufX16, bufWf16, bufProd, bufGam;
    TBuf<TPosition::VECCALC> bufAccAll, bufGateAll, bufOut, bufRed, bufTmpF32, bufRowScale;
    TBuf<TPosition::VECCALC> bufScale, bufScaleUp, bufWork, bufSc, bufXMult, bufInvX;

    pipe.InitBuffer(qW,         2, RT * KT * sizeof(int8_t));      // 32 KB
    pipe.InitBuffer(bufX16,     (MAX_X_UB / block) * sizeof(half));
    pipe.InitBuffer(bufWf16,    RT * KT * sizeof(half));           // 32 KB (Phase 1: u_xf [K] F32)
    pipe.InitBuffer(bufProd,    RT * KT * block * sizeof(half));
    pipe.InitBuffer(bufGam,     2048 * sizeof(float));             //  8 KB (Phase 1: gamma [K] F32)
    pipe.InitBuffer(bufAccAll,  MAX_B * RT * sizeof(float));       //  1 KB
    pipe.InitBuffer(bufGateAll, MAX_B * RT * sizeof(float));       //  1 KB
    pipe.InitBuffer(bufOut,     MAX_B * RT * sizeof(float));       //  1 KB
    pipe.InitBuffer(bufRed,     MAX_B * RT * sizeof(half));
    pipe.InitBuffer(bufTmpF32,  MAX_B * RT * sizeof(float));
    pipe.InitBuffer(bufRowScale, MAX_B * 8 * sizeof(float));
    pipe.InitBuffer(bufScale,   MAX_PRELOAD * sizeof(float));      //  1 KB
    pipe.InitBuffer(bufScaleUp, MAX_PRELOAD * sizeof(float));      //  1 KB
    pipe.InitBuffer(bufWork,    2048);                             //  2 KB
    pipe.InitBuffer(bufSc,      64);                               // 64 B
    pipe.InitBuffer(bufXMult,   MAX_B * sizeof(float));            // 64 B
    pipe.InitBuffer(bufInvX,    MAX_B * sizeof(float));            // 64 B

    LocalTensor<half>  xLoc       = bufX16.Get<half>();
    LocalTensor<half>  wf16       = bufWf16.Get<half>();
    LocalTensor<half>  prod       = bufProd.Get<half>();
    LocalTensor<float> u_gam      = bufGam.Get<float>();
    LocalTensor<float> accAll     = bufAccAll.Get<float>();
    LocalTensor<float> gateAll    = bufGateAll.Get<float>();
    LocalTensor<half>  outF16     = bufOut.Get<half>();
    LocalTensor<half>  red        = bufRed.Get<half>();
    LocalTensor<float> tmpF32     = bufTmpF32.Get<float>();
    LocalTensor<float> scaleAll   = bufScale.Get<float>();
    LocalTensor<float> scaleUp    = bufScaleUp.Get<float>();
    LocalTensor<float> u_work     = bufWork.Get<float>();
    LocalTensor<float> u_sc       = bufSc.Get<float>();
    LocalTensor<half>  u_sc16     = bufSc.Get<half>();
    LocalTensor<half>  u_wk16     = bufWork.Get<half>();
    LocalTensor<float> u_xmult    = bufXMult.Get<float>();
    LocalTensor<float> u_invx     = bufInvX.Get<float>();

    const int32_t rows_per_core = ((N + bnum - 1) / bnum + 15) & ~15;
    const int32_t row_start = bid * rows_per_core;
    if (row_start >= N) return;
    int32_t row_end = row_start + rows_per_core;
    if (row_end > N) row_end = N;
    const int32_t my_rows = row_end - row_start;
    const int32_t r_tiles = (my_rows + RT - 1) / RT;
    const bool preload_all = (my_rows <= MAX_PRELOAD);

    GlobalTensor<half>   gX, gRes, gResOut, gNormOut, gY16;
    GlobalTensor<float>  gGam, gS, gY32;
    GlobalTensor<int8_t> gW;
    const int64_t total_w_rows = do_swiglu ? (static_cast<int64_t>(N) * 2) : static_cast<int64_t>(N);
    gX.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), (int64_t)B * K);
    gW.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(w_i8), total_w_rows * K);
    gS.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w_scale_f32), total_w_rows);
    if (has_res) {
        gRes.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(residual_f16), (int64_t)B * K);
        if (res_out_f16 != nullptr) gResOut.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(res_out_f16), (int64_t)B * K);
    }
    if (do_norm) {
        gGam.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gamma_f32), K);
        if (emit_norm && norm_out_f16 != nullptr) gNormOut.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(norm_out_f16), (int64_t)B * K);
    }
    if (out_f32) gY32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_out), (int64_t)B * N);
    else         gY16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_out),  (int64_t)B * N);

    const int32_t halves = do_swiglu ? 2 : 1;
    const int32_t total_tiles = r_tiles * halves * k_chunks;

    auto enqueue_tile = [&](int32_t t_idx) __aicore__ {
        int32_t kc   = t_idx % k_chunks;
        int32_t rem  = t_idx / k_chunks;
        int32_t hidx = rem % halves;
        int32_t rt   = rem / halves;
        int32_t r0   = rt * RT;
        int32_t r_cnt = (r0 + RT <= my_rows) ? RT : (my_rows - r0);
        int64_t base_row = static_cast<int64_t>(hidx) * N + row_start + r0;

        LocalTensor<int8_t> wIn = qW.AllocTensor<int8_t>();
        if (k_chunks == 1) {
            DataCopy(wIn, gW[base_row * K], r_cnt * KT);
        } else {
            DataCopyParams cp;
            cp.blockCount = static_cast<uint16_t>(r_cnt);
            cp.blockLen   = static_cast<uint16_t>(KT / 32);
            cp.srcStride  = static_cast<uint16_t>((K - KT) / 32);
            cp.dstStride  = 0;
            DataCopy(wIn, gW[base_row * K + kc * KT], cp);
        }
        qW.EnQue(wIn);
    };

    // Preload scales, gamma, and weight tile #0 in parallel!
    if (preload_all) {
        DataCopy(scaleAll, gS[row_start], my_rows);
        if (do_swiglu) DataCopy(scaleUp, gS[static_cast<int64_t>(N) + row_start], my_rows);
    }
    if (load_res) {
        DataCopy(bufProd.Get<half>()[8192], gRes, B * K);
    }
    if (do_norm && K <= 2048) {
        DataCopy(u_gam, gGam, K);
    }
    if (x_in_ub) {
        DataCopy(xLoc, gX, B * K);
    }
    enqueue_tile(0);
    PipeBarrier<PIPE_ALL>();

    // Phase 1: Per-batch-row Residual Add + RMSNorm + Dynamic Scaling
    LocalTensor<float> u_xf  = bufWf16.Get<float>();
    LocalTensor<float> u_tmp = bufProd.Get<float>();
    LocalTensor<half>  u_r16 = bufProd.Get<half>()[8192];
    LocalTensor<half>  u_row = xLoc; // when !x_in_ub, use xLoc[0..K-1] as row scratch

    for (int32_t b = 0; b < B; ++b) {
        LocalTensor<half> xb = x_in_ub ? xLoc[b * K] : u_row;
        if (!x_in_ub) {
            DataCopy(xb, gX[(int64_t)b * K], K);
            PipeBarrier<PIPE_ALL>();
        }
        float amax = 0.0f;
        if (!has_res && !do_norm) {
            LocalTensor<half> u_abs16 = bufProd.Get<half>();
            Abs(u_abs16, xb, K);
            PipeBarrier<PIPE_V>();
            ReduceMax(u_sc16, u_abs16, u_wk16, K, false);
            PipeBarrier<PIPE_ALL>();
            amax = static_cast<float>(u_sc16.GetValue(0));
            const float xm = (amax > 0.0f) ? (amax * 16.0f) : 1.0f;
            const float ix = (amax > 0.0f) ? (1.0f / xm) : 0.0f;
            u_xmult.SetValue(b, xm);
            u_invx.SetValue(b, ix);
            if (x_in_ub) {
                Muls(xb, xb, static_cast<half>(ix), K);
                PipeBarrier<PIPE_V>();
            }
        } else {
            Cast(u_xf, xb, RoundMode::CAST_NONE, K);
            PipeBarrier<PIPE_V>();
            if (has_res && K <= 2048) {
                if (!load_res) {
                    DataCopy(u_r16, gRes[(int64_t)b * K], K);
                    PipeBarrier<PIPE_ALL>();
                }
                Cast(u_tmp, u_r16[load_res ? b * K : 0], RoundMode::CAST_NONE, K);
                PipeBarrier<PIPE_V>();
                Add(u_xf, u_xf, u_tmp, K);
                PipeBarrier<PIPE_V>();
                Cast(xb, u_xf, RoundMode::CAST_RINT, K);
                PipeBarrier<PIPE_ALL>();
                if (bid == 0 && res_out_f16 != nullptr) {
                    DataCopy(gResOut[(int64_t)b * K], xb, K);
                    PipeBarrier<PIPE_ALL>();
                }
                Cast(u_xf, xb, RoundMode::CAST_NONE, K);
                PipeBarrier<PIPE_V>();
            }
            if (do_norm && K <= 2048) {
                Mul(u_tmp, u_xf, u_xf, K);
                PipeBarrier<PIPE_V>();
                ReduceSum(u_sc, u_tmp, u_work, K);
                PipeBarrier<PIPE_ALL>();
                float inv_rms = 1.0f / vec_sqrt_scalar(u_sc, u_sc.GetValue(0) / static_cast<float>(K) + eps);
                Muls(u_xf, u_xf, inv_rms, K);
                PipeBarrier<PIPE_V>();
                Mul(u_xf, u_xf, u_gam, K);
                PipeBarrier<PIPE_V>();
                Cast(xb, u_xf, RoundMode::CAST_RINT, K);
                PipeBarrier<PIPE_ALL>();
                if (emit_norm && bid == 0 && norm_out_f16 != nullptr) {
                    DataCopy(gNormOut[(int64_t)b * K], xb, K);
                    PipeBarrier<PIPE_ALL>();
                }
                Cast(u_xf, xb, RoundMode::CAST_NONE, K);
                PipeBarrier<PIPE_V>();
            }
            Abs(u_tmp, u_xf, K);
            PipeBarrier<PIPE_V>();
            ReduceMax(u_sc, u_tmp, u_work, K, false);
            PipeBarrier<PIPE_ALL>();
            amax = u_sc.GetValue(0);
            const float xm = (amax > 0.0f) ? (amax * 16.0f) : 1.0f;
            const float ix = (amax > 0.0f) ? (1.0f / xm) : 0.0f;
            u_xmult.SetValue(b, xm);
            u_invx.SetValue(b, ix);
            if (x_in_ub) {
                Muls(u_xf, u_xf, ix, K);
                PipeBarrier<PIPE_V>();
                Cast(xb, u_xf, RoundMode::CAST_NONE, K);
                PipeBarrier<PIPE_V>();
            }
        }
    }
    PipeBarrier<PIPE_ALL>();

    // Phase 2: Batched 48-Core Double-Buffered Fold-Add INT8 GEMM (W read ONCE for all B rows!)
    LocalTensor<float> row_scale = bufRowScale.Get<float>();
    Brcb(row_scale, u_xmult, static_cast<uint8_t>((B + 7) / 8), BrcbRepeatParams(1, 8));
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams by_column(1, 1, 1, RT / 8, RT / 8, 0);
    const BinaryRepeatParams by_row(1, 1, 0, RT / 8, RT / 8, 1);

    BinaryRepeatParams mulP(1, 1, 1, 64, 64, 0);
    BinaryRepeatParams foldP(1, 1, 1, 64, 64, 64);

    int32_t loaded_s_chunk = -1;
    int32_t loaded_x_kc = -1;

    for (int32_t t = 0; t < total_tiles; ++t) {
        int32_t kc   = t % k_chunks;
        int32_t rem  = t / k_chunks;
        int32_t hidx = rem % halves;
        int32_t rt   = rem / halves;
        int32_t r0   = rt * RT;
        int32_t r_cnt = (r0 + RT <= my_rows) ? RT : (my_rows - r0);
        int32_t k_off = kc * KT;

        if (!preload_all && kc == 0 && hidx == 0) {
            int32_t s_chunk = r0 / MAX_PRELOAD;
            if (s_chunk != loaded_s_chunk) {
                int32_t s_base = s_chunk * MAX_PRELOAD;
                int32_t s_cnt  = my_rows - s_base;
                if (s_cnt > MAX_PRELOAD) s_cnt = MAX_PRELOAD;
                DataCopy(scaleAll, gS[row_start + s_base], s_cnt);
                if (do_swiglu) DataCopy(scaleUp, gS[static_cast<int64_t>(N) + row_start + s_base], s_cnt);
                PipeBarrier<PIPE_ALL>();
                loaded_s_chunk = s_chunk;
            }
        }

        if (!x_in_ub && kc != loaded_x_kc) {
            // Load [B, KT] slice from L2/GM and scale each row by inv_x[b]
            DataCopyParams xcp;
            xcp.blockCount = static_cast<uint16_t>(B);
            xcp.blockLen   = static_cast<uint16_t>(KT / 16);
            xcp.srcStride  = static_cast<uint16_t>((K - KT) / 16);
            xcp.dstStride  = 0;
            // The previous tile may still be reading the last batch rows.
            // Wait for vector reads before reusing xLoc as an MTE2 destination.
            PipeBarrier<PIPE_ALL>();
            DataCopy(xLoc, gX[k_off], xcp);
            PipeBarrier<PIPE_ALL>();
            for (int32_t b = 0; b < B; ++b) {
                half ix16 = static_cast<half>(u_invx.GetValue(b));
                Muls(xLoc[b * KT], xLoc[b * KT], ix16, KT);
            }
            PipeBarrier<PIPE_V>();
            loaded_x_kc = kc;
        }

        if (t + 1 < total_tiles) {
            enqueue_tile(t + 1);
        }

        LocalTensor<int8_t> wDeq = qW.DeQue<int8_t>();
        Cast(wf16, wDeq, RoundMode::CAST_NONE, r_cnt * KT);
        qW.FreeTensor(wDeq);
        PipeBarrier<PIPE_V>();

        for (int32_t b = 0; b < B; b += block) {
            for (int32_t j = 0; j < block; ++j) {
                int32_t x_base = x_in_ub ? ((b + j) * K + k_off) : ((b + j) * KT);
                #pragma unroll
                for (int32_t c = 0; c < 8; ++c) {
                    Mul(prod[j * RT * KT + c * 128], wf16[c * 128], xLoc[x_base + c * 128], 128, r_cnt, mulP);
                }
            }
            const int32_t rows = r_cnt * block;
            PipeBarrier<PIPE_V>();
            #pragma unroll
            for (int32_t c = 0; c < 4; ++c) {
                Add(prod[c * 128], prod[c * 128], prod[(c + 4) * 128], 128, rows, foldP);
            }
            PipeBarrier<PIPE_V>();
            #pragma unroll
            for (int32_t c = 0; c < 2; ++c) {
                Add(prod[c * 128], prod[c * 128], prod[(c + 2) * 128], 128, rows, foldP);
            }
            PipeBarrier<PIPE_V>();
            Add(prod[0], prod[0], prod[128], 128, rows, foldP);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(red[b * RT], prod, 128, rows, 1, 1, 64);
            PipeBarrier<PIPE_V>();
        }
        if (kc == 0) {
            Cast(accAll, red, RoundMode::CAST_NONE, B * RT);
        } else {
            Cast(tmpF32, red, RoundMode::CAST_NONE, B * RT);
            PipeBarrier<PIPE_V>();
            Add(accAll, accAll, tmpF32, B * RT);
        }
        PipeBarrier<PIPE_V>();

        if (kc == k_chunks - 1) {
            const int32_t s_off = preload_all ? r0 : (r0 - loaded_s_chunk * MAX_PRELOAD);
            LocalTensor<float> scales = hidx == 0 ? scaleAll[s_off] : scaleUp[s_off];
            Mul(accAll, accAll, scales, RT, B, by_column);
            PipeBarrier<PIPE_V>();
            Mul(accAll, accAll, row_scale, RT, B, by_row);
            PipeBarrier<PIPE_V>();
            if (do_swiglu) {
                if (hidx == 0) {
                    Adds(gateAll, accAll, 0.0f, B * RT);
                    PipeBarrier<PIPE_V>();
                } else {
                    Muls(tmpF32, gateAll, -1.0f, B * RT);
                    PipeBarrier<PIPE_V>();
                    Exp(tmpF32, tmpF32, B * RT);
                    PipeBarrier<PIPE_V>();
                    Adds(tmpF32, tmpF32, 1.0f, B * RT);
                    PipeBarrier<PIPE_V>();
                    Div(tmpF32, gateAll, tmpF32, B * RT);
                    PipeBarrier<PIPE_V>();
                    Mul(tmpF32, tmpF32, accAll, B * RT);
                    PipeBarrier<PIPE_V>();
                    Cast(outF16, tmpF32, RoundMode::CAST_RINT, B * RT);
                    PipeBarrier<PIPE_ALL>();
                    DataCopyParams ycp;
                    ycp.blockCount = static_cast<uint16_t>(B);
                    ycp.blockLen   = 1; // 16 halfs = 32B
                    ycp.srcStride  = 0;
                    ycp.dstStride  = static_cast<uint16_t>((N - RT) / 16);
                    DataCopy(gY16[row_start + r0], outF16, ycp);
                    PipeBarrier<PIPE_ALL>();
                }
            } else if (out_f32) {
                PipeBarrier<PIPE_ALL>();
                DataCopyParams ycp;
                ycp.blockCount = static_cast<uint16_t>(B);
                ycp.blockLen   = 2; // 16 floats = 64B
                ycp.srcStride  = 0;
                ycp.dstStride  = static_cast<uint16_t>((N - RT) / 8);
                DataCopy(gY32[row_start + r0], accAll, ycp);
                PipeBarrier<PIPE_ALL>();
            } else {
                Cast(outF16, accAll, RoundMode::CAST_RINT, B * RT);
                PipeBarrier<PIPE_ALL>();
                DataCopyParams ycp;
                ycp.blockCount = static_cast<uint16_t>(B);
                ycp.blockLen   = 1; // 16 halfs = 32B
                ycp.srcStride  = 0;
                ycp.dstStride  = static_cast<uint16_t>((N - RT) / 16);
                DataCopy(gY16[row_start + r0], outF16, ycp);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
}


// ============================================================================
// Kernel 17 (v3): qwen_fused_norm_gemv_i4_f16
// Blazing-fast 48-Core Double-Buffered 4-Row uint16_t-Packed FOLD-ADD W4 GEMV!
//
// Uses K11's Fold-Add (8->4->2->1 + 16-repeat WholeReduceSum ONLY ONCE per row-tile)
// with 4-row uint16_t nibble packing (8 KB/tile = HALF of K11's 16 KB!) and
// per-row F32 scales + single scalar x_bias = 8 * sum(x_scaled) subtraction!
// =============================================================================
extern "C" __global__ __aicore__ void qwen_fused_norm_gemv_i4_f16(
    GM_ADDR x_f16,
    GM_ADDR residual_f16,
    GM_ADDR res_out_f16,
    GM_ADDR gamma_f32,
    GM_ADDR norm_out_f16,
    GM_ADDR w_i4_u8,
    GM_ADDR w_scale_f32,
    GM_ADDR y_out,
    int64_t N64,
    int64_t K64,
    uint64_t eps_bits,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t N = static_cast<int32_t>(N64);
    const int32_t K = static_cast<int32_t>(K64);
    if (N <= 0 || K <= 0 || (K & 1023) != 0 || K > 6144 || (N & 15) != 0) {
        return;
    }

    union { uint32_t u; float f; } eps_c;
    eps_c.u = static_cast<uint32_t>(eps_bits);
    const float eps = eps_c.f;

    const bool has_res   = (flags & 1) != 0;
    const bool do_norm   = (flags & 2) != 0;
    const bool do_swiglu = (flags & 4) != 0;
    const bool do_argmax = (flags & 8) != 0;
    const bool emit_norm = (flags & 16) != 0;
    const bool out_f32   = (flags & 32) != 0;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    constexpr int32_t RT = 16;
    constexpr int32_t KT = 1024;
    constexpr int32_t PACK_ELEMS  = 4 * KT;  // 4096 uint16 = 8 KB
    constexpr int32_t MAX_PRELOAD = 1024;

    const int32_t n_tiles_total = N / RT;
    const int32_t k_chunks      = K / KT;

    const int32_t total_rtiles = (N + RT - 1) / RT;
    const int32_t base_rt = total_rtiles / bnum;
    const int32_t rem_rt  = total_rtiles - base_rt * bnum;
    const int32_t my_rt   = base_rt + (bid < rem_rt ? 1 : 0);
    const int32_t rt_off  = bid * base_rt + (bid < rem_rt ? bid : rem_rt);
    const int32_t row_start = rt_off * RT;
    const int32_t rows_per_core = my_rt * RT;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> qW;
    TBuf<TPosition::VECCALC> bufX, bufWf16, bufAcc, bufProd;
    TBuf<TPosition::VECCALC> bufMaskF, bufTmp16, bufTmp16b, bufNib, bufNib2;
    TBuf<TPosition::VECCALC> bufRed, bufAccF32, bufGateF32, bufTmpF32;
    TBuf<TPosition::VECCALC> bufScaleAll, bufScaleUp, bufWork, bufSc, bufOut;

    pipe.InitBuffer(qW, 2, PACK_ELEMS * sizeof(uint16_t));       // 16 KB
    pipe.InitBuffer(bufX,        6144 * sizeof(half));           // 12 KB
    pipe.InitBuffer(bufWf16,     RT * KT * sizeof(half));        // 32 KB
    pipe.InitBuffer(bufAcc,      RT * KT * sizeof(half));        // 32 KB
    pipe.InitBuffer(bufProd,     RT * KT * sizeof(half));        // 32 KB
    pipe.InitBuffer(bufMaskF,    PACK_ELEMS * sizeof(uint16_t)); // 8 KB
    pipe.InitBuffer(bufTmp16,    PACK_ELEMS * sizeof(uint16_t)); // 8 KB
    pipe.InitBuffer(bufTmp16b,   PACK_ELEMS * sizeof(uint16_t)); // 8 KB
    pipe.InitBuffer(bufNib,      PACK_ELEMS * sizeof(uint16_t)); // 8 KB
    pipe.InitBuffer(bufNib2,     PACK_ELEMS * sizeof(uint16_t)); // 8 KB
    pipe.InitBuffer(bufRed,      RT * sizeof(half));             // 32 B
    pipe.InitBuffer(bufAccF32,   RT * sizeof(float));            // 64 B
    pipe.InitBuffer(bufGateF32,  RT * sizeof(float));            // 64 B
    pipe.InitBuffer(bufTmpF32,   RT * sizeof(float));            // 64 B
    pipe.InitBuffer(bufScaleAll, MAX_PRELOAD * sizeof(float));   // 8 KB
    pipe.InitBuffer(bufScaleUp,  MAX_PRELOAD * sizeof(float));   // 8 KB
    pipe.InitBuffer(bufWork,     2048);                          // 2 KB
    pipe.InitBuffer(bufSc,       32);                            // 32 B
    pipe.InitBuffer(bufOut,      MAX_PRELOAD * sizeof(float));   // 8 KB
    // Total UB = 16+12+96+40+26 = ~190 KB! (Check fits 192 KB; use 1024 for MAX_PRELOAD -> ~174 KB!)

    LocalTensor<half>     xLoc     = bufX.Get<half>();
    LocalTensor<half>     wf16     = bufWf16.Get<half>();
    LocalTensor<half>     acc      = bufAcc.Get<half>();
    LocalTensor<half>     prod     = bufProd.Get<half>();
    LocalTensor<uint16_t> u_maskF  = bufMaskF.Get<uint16_t>();
    LocalTensor<uint16_t> u_tmp16  = bufTmp16.Get<uint16_t>();
    LocalTensor<uint16_t> u_tmp16b = bufTmp16b.Get<uint16_t>();
    LocalTensor<uint16_t> u_nib    = bufNib.Get<uint16_t>();
    LocalTensor<uint16_t> u_nib2   = bufNib2.Get<uint16_t>();
    LocalTensor<half>     red      = bufRed.Get<half>();
    LocalTensor<float>    accF32   = bufAccF32.Get<float>();
    LocalTensor<float>    gateF32  = bufGateF32.Get<float>();
    LocalTensor<float>    tmpF32   = bufTmpF32.Get<float>();
    LocalTensor<float>    scaleAll = bufScaleAll.Get<float>();
    LocalTensor<float>    scaleUp  = bufScaleUp.Get<float>();
    LocalTensor<float>    u_work   = bufWork.Get<float>();
    LocalTensor<float>    u_sc     = bufSc.Get<float>();
    LocalTensor<uint32_t> u_sc_u32 = bufSc.Get<uint32_t>();
    LocalTensor<half>     outBuf16 = bufOut.Get<half>();
    LocalTensor<float>    outBuf32 = bufOut.Get<float>();

    if (row_start >= N) {
        if (do_argmax) {
            GlobalTensor<uint32_t> gArg;
            gArg.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(y_out), (int64_t)bnum * 8);
            u_sc.SetValue(0, -3.4e38f);
            u_sc_u32.SetValue(1, 0u);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gArg[bid * 8], u_sc_u32, 8);
            PipeBarrier<PIPE_ALL>();
        }
        return;
    }

    int32_t row_end = row_start + rows_per_core;
    if (row_end > N) row_end = N;
    const int32_t my_rows     = row_end - row_start;
    const int32_t r_tiles     = my_rows / RT;
    const int32_t rt_base     = row_start / RT;
    const bool    preload_all = (my_rows <= MAX_PRELOAD);

    GlobalTensor<half>     gX;
    GlobalTensor<uint16_t> gW;
    GlobalTensor<float>    gS;
    gX.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), K);
    const int64_t halves = do_swiglu ? 2 : 1;
    const int64_t total_g_tiles = halves * n_tiles_total * k_chunks;
    const int64_t total_w_rows  = halves * N;
    gW.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(w_i4_u8), total_g_tiles * PACK_ELEMS);
    gS.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w_scale_f32), total_w_rows);

    auto enqueue_tile = [&](int32_t t_idx) __aicore__ {
        int32_t kc   = t_idx % k_chunks;
        int32_t rem  = t_idx / k_chunks;
        int32_t hidx = rem % static_cast<int32_t>(halves);
        int32_t rt   = rem / static_cast<int32_t>(halves);
        int64_t g_rt = static_cast<int64_t>(hidx) * n_tiles_total + rt_base + rt;
        int64_t tid  = g_rt * k_chunks + kc;
        LocalTensor<uint16_t> wIn = qW.AllocTensor<uint16_t>();
        DataCopy(wIn, gW[tid * PACK_ELEMS], PACK_ELEMS);
        qW.EnQue(wIn);
    };

    DataCopy(xLoc, gX, K);
    Duplicate(u_maskF, static_cast<uint16_t>(0x000Fu), PACK_ELEMS);
    if (preload_all) {
        DataCopy(scaleAll, gS[row_start], my_rows);
        if (do_swiglu) {
            DataCopy(scaleUp, gS[static_cast<int64_t>(N) + row_start], my_rows);
        }
    }
    PipeBarrier<PIPE_ALL>();
    enqueue_tile(0);

    LocalTensor<float> u_xf  = bufWf16.Get<float>();
    LocalTensor<float> u_tmp = bufAcc.Get<float>();
    LocalTensor<float> u_rf  = bufProd.Get<float>();

    Cast(u_xf, xLoc, RoundMode::CAST_NONE, K);
    PipeBarrier<PIPE_V>();

    if (has_res && K <= 2048) {
        GlobalTensor<half> gRes;
        gRes.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(residual_f16), K);
        LocalTensor<half> u_r16 = bufAcc.Get<half>()[8192];
        DataCopy(u_r16, gRes, K);
        PipeBarrier<PIPE_ALL>();
        Cast(u_rf, u_r16, RoundMode::CAST_NONE, K);
        PipeBarrier<PIPE_V>();
        Add(u_xf, u_xf, u_rf, K);
        PipeBarrier<PIPE_V>();
        Cast(xLoc, u_xf, RoundMode::CAST_RINT, K);
        PipeBarrier<PIPE_ALL>();
        if (bid == 0 && res_out_f16 != nullptr) {
            GlobalTensor<half> gResOut;
            gResOut.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(res_out_f16), K);
            DataCopy(gResOut, xLoc, K);
            PipeBarrier<PIPE_ALL>();
        }
        Cast(u_xf, xLoc, RoundMode::CAST_NONE, K);
        PipeBarrier<PIPE_V>();
    }

    if (do_norm && K <= 2048) {
        GlobalTensor<float> gGam;
        gGam.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gamma_f32), K);
        DataCopy(u_rf, gGam, K);
        Mul(u_tmp, u_xf, u_xf, K);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_tmp, u_work, K);
        PipeBarrier<PIPE_ALL>();
        float inv_rms = 1.0f / vec_sqrt_scalar(u_sc, u_sc.GetValue(0) / static_cast<float>(K) + eps);
        Muls(u_xf, u_xf, inv_rms, K);
        PipeBarrier<PIPE_V>();
        Mul(u_xf, u_xf, u_rf, K);
        PipeBarrier<PIPE_V>();
        Cast(xLoc, u_xf, RoundMode::CAST_RINT, K);
        PipeBarrier<PIPE_ALL>();
        if (emit_norm && bid == 0 && norm_out_f16 != nullptr) {
            GlobalTensor<half> gNormOut;
            gNormOut.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(norm_out_f16), K);
            DataCopy(gNormOut, xLoc, K);
            PipeBarrier<PIPE_ALL>();
        }
        Cast(u_xf, xLoc, RoundMode::CAST_NONE, K);
        PipeBarrier<PIPE_V>();
    }

    // Overflow-proof scaling: max(|x_scaled|) <= 1/2 -> |sum_{k=0}^{6143} u*x| <= 6144*15*0.5 = 46080 < 65504!
    Abs(u_tmp, u_xf, K);
    PipeBarrier<PIPE_V>();
    ReduceMax(u_sc, u_tmp, u_work, K, false);
    PipeBarrier<PIPE_ALL>();
    const float amax   = u_sc.GetValue(0);
    const float x_mult = (amax > 0.0f) ? (amax * 2.0f) : 1.0f;
    const float inv_x  = (amax > 0.0f) ? (1.0f / x_mult) : 0.0f;
    Muls(u_xf, u_xf, inv_x, K);
    PipeBarrier<PIPE_V>();
    Cast(xLoc, u_xf, RoundMode::CAST_NONE, K);
    PipeBarrier<PIPE_V>();
    // Compute single scalar neg_x_bias = -8.0f * sum(xLoc[0..K-1]) ONCE!
    Cast(u_tmp, xLoc, RoundMode::CAST_NONE, K);
    PipeBarrier<PIPE_V>();
    ReduceSum(u_sc, u_tmp, u_work, K);
    if (preload_all) {
        Muls(scaleAll, scaleAll, x_mult, my_rows);
        if (do_swiglu) {
            Muls(scaleUp, scaleUp, x_mult, my_rows);
        }
    }
    PipeBarrier<PIPE_ALL>();
    const float neg_x_bias = -8.0f * u_sc.GetValue(0);

    // Phase 2: ZERO-STALL 48-Core Double-Buffered 4-Row Bitwise Unpack + K11 Fold-Add!
    GlobalTensor<half>     gY16;
    GlobalTensor<float>    gY32;
    GlobalTensor<uint32_t> gArg;
    if (do_argmax) {
        gArg.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(y_out), (int64_t)bnum * 8);
    } else if (out_f32) {
        gY32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_out), N);
    } else {
        gY16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_out), N);
    }

    BinaryRepeatParams mulP(1, 1, 1, 64, 64, 0);
    BinaryRepeatParams foldP(1, 1, 1, 64, 64, 64);

    float best_val = -3.4e38f;
    int32_t best_idx = 0;
    int32_t loaded_s_chunk = -1;
    const int32_t total_tiles = r_tiles * static_cast<int32_t>(halves) * k_chunks;

    for (int32_t t = 0; t < total_tiles; ++t) {
        int32_t kc   = t % k_chunks;
        int32_t rem  = t / k_chunks;
        int32_t hidx = rem % static_cast<int32_t>(halves);
        int32_t rt   = rem / static_cast<int32_t>(halves);
        int32_t r0   = rt * RT;
        int32_t k_off = kc * KT;

        if (!preload_all && kc == 0 && hidx == 0) {
            int32_t s_chunk = r0 / MAX_PRELOAD;
            if (s_chunk != loaded_s_chunk) {
                int32_t s_base = s_chunk * MAX_PRELOAD;
                int32_t s_cnt  = my_rows - s_base;
                if (s_cnt > MAX_PRELOAD) s_cnt = MAX_PRELOAD;
                DataCopy(scaleAll, gS[row_start + s_base], s_cnt);
                PipeBarrier<PIPE_ALL>();
                Muls(scaleAll, scaleAll, x_mult, s_cnt);
                loaded_s_chunk = s_chunk;
            }
        }

        if (t + 1 < total_tiles) {
            enqueue_tile(t + 1);
        }

        LocalTensor<uint16_t> wDeq = qW.DeQue<uint16_t>();
        And(u_nib, wDeq, u_maskF, PACK_ELEMS);
        ShiftRight(u_tmp16,  wDeq, static_cast<uint16_t>(4),  PACK_ELEMS);
        ShiftRight(u_tmp16b, wDeq, static_cast<uint16_t>(8),  PACK_ELEMS);
        ShiftRight(u_nib2,   wDeq, static_cast<uint16_t>(12), PACK_ELEMS);
        PipeBarrier<PIPE_V>();
        qW.FreeTensor(wDeq);
        Cast(wf16[0],              u_nib.ReinterpretCast<int16_t>(),  RoundMode::CAST_NONE, PACK_ELEMS);
        Cast(wf16[3 * PACK_ELEMS], u_nib2.ReinterpretCast<int16_t>(), RoundMode::CAST_NONE, PACK_ELEMS);
        And(u_nib,  u_tmp16,  u_maskF, PACK_ELEMS);
        And(u_nib2, u_tmp16b, u_maskF, PACK_ELEMS);
        PipeBarrier<PIPE_V>();
        Cast(wf16[PACK_ELEMS],     u_nib.ReinterpretCast<int16_t>(),  RoundMode::CAST_NONE, PACK_ELEMS);
        Cast(wf16[2 * PACK_ELEMS], u_nib2.ReinterpretCast<int16_t>(), RoundMode::CAST_NONE, PACK_ELEMS);
        PipeBarrier<PIPE_V>();

        if (kc == 0) {
            for (int32_t c = 0; c < 8; ++c) {
                Mul(acc[c * 128], wf16[c * 128], xLoc[k_off + c * 128], 128, RT, mulP);
            }
        } else {
            for (int32_t c = 0; c < 8; ++c) {
                Mul(prod[c * 128], wf16[c * 128], xLoc[k_off + c * 128], 128, RT, mulP);
            }
            PipeBarrier<PIPE_V>();
            Add(acc, acc, prod, RT * KT);
        }

        if (kc == k_chunks - 1) {
            PipeBarrier<PIPE_V>();
            for (int32_t c = 0; c < 4; ++c) {
                Add(acc[c * 128], acc[c * 128], acc[(c + 4) * 128], 128, RT, foldP);
            }
            PipeBarrier<PIPE_V>();
            for (int32_t c = 0; c < 2; ++c) {
                Add(acc[c * 128], acc[c * 128], acc[(c + 2) * 128], 128, RT, foldP);
            }
            PipeBarrier<PIPE_V>();
            Add(acc[0], acc[0], acc[128], 128, RT, foldP);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(red, acc, 128, RT, 1, 1, 64);
            PipeBarrier<PIPE_V>();
            Cast(accF32, red, RoundMode::CAST_NONE, RT);
            PipeBarrier<PIPE_V>();
            Adds(accF32, accF32, neg_x_bias, RT);
            PipeBarrier<PIPE_V>();

            int32_t s_off = preload_all ? r0 : (r0 - loaded_s_chunk * MAX_PRELOAD);
            if (hidx == 0) {
                Mul(accF32, accF32, scaleAll[s_off], RT);
            } else {
                Mul(accF32, accF32, scaleUp[s_off], RT);
            }
            PipeBarrier<PIPE_V>();

            if (do_swiglu) {
                if (hidx == 0) {
                    Adds(gateF32, accF32, 0.0f, RT);
                    PipeBarrier<PIPE_V>();
                } else {
                    Muls(tmpF32, gateF32, -1.0f, RT);
                    PipeBarrier<PIPE_V>();
                    Exp(tmpF32, tmpF32, RT);
                    PipeBarrier<PIPE_V>();
                    Adds(tmpF32, tmpF32, 1.0f, RT);
                    PipeBarrier<PIPE_V>();
                    Div(tmpF32, gateF32, tmpF32, RT);
                    PipeBarrier<PIPE_V>();
                    Mul(tmpF32, tmpF32, accF32, RT);
                    PipeBarrier<PIPE_V>();
                    Cast(outBuf16[r0], tmpF32, RoundMode::CAST_RINT, RT);
                }
            } else if (do_argmax) {
                ReduceMax(u_sc, accF32, u_work, RT, true);
                PipeBarrier<PIPE_ALL>();
                float v = u_sc.GetValue(0);
                int32_t local_i = static_cast<int32_t>(u_sc_u32.GetValue(1));
                if (v > best_val) {
                    best_val = v;
                    best_idx = row_start + r0 + local_i;
                }
            } else if (out_f32) {
                if (preload_all) {
                    Adds(outBuf32[r0], accF32, 0.0f, RT);
                } else {
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(gY32[row_start + r0], accF32, RT);
                    PipeBarrier<PIPE_ALL>();
                }
            } else {
                if (preload_all) {
                    Cast(outBuf16[r0], accF32, RoundMode::CAST_RINT, RT);
                } else {
                    LocalTensor<half> y16 = bufOut.Get<half>();
                    Cast(y16, accF32, RoundMode::CAST_RINT, RT);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(gY16[row_start + r0], y16, RT);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }

    if (do_argmax) {
        u_sc.SetValue(0, best_val);
        u_sc_u32.SetValue(1, static_cast<uint32_t>(best_idx));
        PipeBarrier<PIPE_ALL>();
        DataCopy(gArg[bid * 8], u_sc_u32, 8);
        PipeBarrier<PIPE_ALL>();
    } else if (preload_all) {
        PipeBarrier<PIPE_ALL>();
        if (out_f32) {
            DataCopy(gY32[row_start], outBuf32, my_rows);
        } else {
            DataCopy(gY16[row_start], outBuf16, my_rows);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 18: qwen_fused_enc_pack_pos_f16
// On-device AudioEncoder conv_out gather + sinusoidal pos_emb add + zero-pad
// Eliminates D2H (3.4MB) + CPU pack (4ms) + H2D (3.6MB) round-trip!
// =============================================================================
extern "C" __global__ __aicore__ void qwen_fused_enc_pack_pos_f16(
    GM_ADDR conv_out_f16,  // [N_conv, D] F16
    GM_ADDR pos_emb_f32,   // [max_pos, D] F32
    GM_ADDR map_i32,       // [T * 2] int32: (src_row, pos_idx); src_row < 0 => zero row
    GM_ADDR out_f16,       // [T, D] F16
    int64_t T64,
    int64_t D64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 2048 || (D & 15) != 0) return;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    // Group neighbouring frames of each clip. The final run may be a
    // partial chunk, a repeated position, or all padding. Respect arbitrary
    // source and position mappings instead of assuming a fixed chunk size.
    constexpr int32_t MAX_ROWS = 8;
    constexpr int32_t MAP_ROWS = 64;
    const int32_t first = static_cast<int32_t>(static_cast<int64_t>(bid) * T / bnum);
    const int32_t end = static_cast<int32_t>(static_cast<int64_t>(bid + 1) * T / bnum);
    if (first == end) return;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_src16, b_srcf, b_posf, b_map;
    pipe.InitBuffer(b_src16, MAX_ROWS * D * sizeof(half));
    pipe.InitBuffer(b_srcf,  MAX_ROWS * D * sizeof(float));
    pipe.InitBuffer(b_posf,  MAX_ROWS * D * sizeof(float));
    pipe.InitBuffer(b_map,   MAP_ROWS * 2 * sizeof(int32_t));

    LocalTensor<half>    u_src16 = b_src16.Get<half>();
    LocalTensor<float>   u_srcf  = b_srcf.Get<float>();
    LocalTensor<float>   u_posf  = b_posf.Get<float>();
    LocalTensor<int32_t> u_map   = b_map.Get<int32_t>();

    GlobalTensor<half>    g_conv, g_out;
    GlobalTensor<float>   g_pos;
    GlobalTensor<int32_t> g_map;
    g_conv.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(conv_out_f16));
    g_pos.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pos_emb_f32));
    g_map.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(map_i32), static_cast<int64_t>(T) * 2);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_f16), static_cast<int64_t>(T) * D);

    for (int32_t base = first; base < end; base += MAP_ROWS) {
        const int32_t rows = (end - base < MAP_ROWS) ? end - base : MAP_ROWS;
        const DataCopyExtParams copy{1, static_cast<uint32_t>(rows * 2 * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(u_map, g_map[static_cast<int64_t>(base) * 2], copy,
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        for (int32_t t = 0; t < rows;) {
            const int32_t src = u_map.GetValue(2 * t);
            const int32_t pos = u_map.GetValue(2 * t + 1);
            int32_t count = 1;
            while (count < MAX_ROWS && t + count < rows) {
                const int32_t next = u_map.GetValue(2 * (t + count));
                if (src < 0) {
                    if (next >= 0) break;
                } else if (next != src + count || u_map.GetValue(2 * (t + count) + 1) != pos + count) {
                    break;
                }
                ++count;
            }
            const int32_t elems = count * D;
            if (src < 0) {
                Duplicate(u_src16, static_cast<half>(0.0f), elems);
            } else {
                DataCopy(u_src16, g_conv[static_cast<int64_t>(src) * D], elems);
                DataCopy(u_posf, g_pos[static_cast<int64_t>(pos) * D], elems);
                PipeBarrier<PIPE_ALL>();
                Cast(u_srcf, u_src16, RoundMode::CAST_NONE, elems);
                PipeBarrier<PIPE_V>();
                Add(u_srcf, u_srcf, u_posf, elems);
                PipeBarrier<PIPE_V>();
                Cast(u_src16, u_srcf, RoundMode::CAST_RINT, elems);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_out[static_cast<int64_t>(base + t) * D], u_src16, elems);
            PipeBarrier<PIPE_ALL>();
            t += count;
        }
    }
}

#include "weight_quant.h"
extern "C" __global__ __aicore__ void qwen_weight_quant_f16_i8(
    GM_ADDR src, GM_ADDR dst, GM_ADDR scales, int64_t rows, int64_t cols, int64_t stride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    qwen_weight::quantize<half, false>(src, dst, scales, rows, cols, stride);
}

extern "C" __global__ __aicore__ void qwen_weight_quant_f32_i8(
    GM_ADDR src, GM_ADDR dst, GM_ADDR scales, int64_t rows, int64_t cols, int64_t stride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    qwen_weight::quantize<float, false, true>(src, dst, scales, rows, cols, stride);
}
