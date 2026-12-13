// =============================================================================
// glm53_aiv_kernels.cpp — Standalone Ascend C (dav-c220-vec / Ascend 910B1)
//                         fused AIV kernels for GLM-5.3 (GlmMoeDsaForCausalLM).
//
// Compiled by build.rs via:
//   ccec --cce-aicore-only --cce-aicore-arch=dav-c220-vec -O2 -x cce -std=c++17
//   ld.lld -m aicorelinux -Ttext=0 ... -static
// Embedded into the pure-Rust binary via include_bytes! and loaded via
// aclrtBinaryLoadFromData(ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE) +
// aclrtLaunchKernelWithHostArgs (100% AclGraph-capturable, ZERO Python).
// =============================================================================

#include "kernel_operator.h"

using namespace AscendC;

namespace {

__aicore__ inline uint16_t f32_to_bf16_rne(float v) {
    union {
        float f;
        uint32_t u;
    } cvt;
    cvt.f = v;
    uint32_t u = cvt.u;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

__aicore__ inline float bf16_to_f32_bits(uint16_t b) {
    union {
        uint32_t u;
        float f;
    } cvt;
    cvt.u = static_cast<uint32_t>(b) << 16;
    return cvt.f;
}

__aicore__ inline float vec_sqrt_scalar(LocalTensor<float>& tmp, float x) {
    tmp.SetValue(0, x);
    PipeBarrier<PIPE_ALL>();
    Sqrt(tmp, tmp, 8);
    PipeBarrier<PIPE_ALL>();
    return tmp.GetValue(0);
}

// Vectorized GLM-5.3 Sigmoid + e_score_correction_bias + Top-K router in UB:
//   scores = sigmoid(logits_f32) = 1 / (1 + exp(-logits_f32))
//   choice = scores + bias_f32
//   topK = argtopk(choice, K)
//   w = scores[topK] / (sum + 1e-20) * scale
__aicore__ inline void compute_glm_router_row_ub(
    LocalTensor<float>& logits_f32,
    LocalTensor<float>& bias_f32,
    LocalTensor<float>& tmp,
    LocalTensor<float>& scores,
    LocalTensor<float>& choice,
    LocalTensor<float>& red_dst,
    LocalTensor<float>& red_work,
    LocalTensor<int32_t>& out_ids,
    LocalTensor<float>& out_w,
    int32_t E,
    int32_t K,
    float scale)
{
    // Clamp logits to [-80, 80] before exp(-x) to avoid inf/NaN
    Maxs(tmp, logits_f32, -80.0f, E);
    PipeBarrier<PIPE_V>();
    Mins(tmp, tmp, 80.0f, E);
    PipeBarrier<PIPE_V>();
    Muls(tmp, tmp, -1.0f, E);
    PipeBarrier<PIPE_V>();
    Exp(tmp, tmp, E);
    PipeBarrier<PIPE_V>();
    Adds(tmp, tmp, 1.0f, E);
    PipeBarrier<PIPE_V>();
    Duplicate(scores, 1.0f, E);
    PipeBarrier<PIPE_V>();
    Div(scores, scores, tmp, E);
    PipeBarrier<PIPE_V>();
    Add(choice, scores, bias_f32, E);
    PipeBarrier<PIPE_V>();

    LocalTensor<uint32_t> red_u32 = red_dst.ReinterpretCast<uint32_t>();
    float sum = 0.0f;
    for (int32_t j = 0; j < K; ++j) {
        ReduceMax(red_dst, choice, red_work, E, true);
        PipeBarrier<PIPE_ALL>();
        int32_t best_idx = static_cast<int32_t>(red_u32.GetValue(1));
        if (best_idx < 0 || best_idx >= E) {
            best_idx = 0;
        }
        out_ids.SetValue(j, best_idx);
        float sv = scores.GetValue(best_idx);
        out_w.SetValue(j, sv);
        sum += sv;
        choice.SetValue(best_idx, -3.4e38f);
        PipeBarrier<PIPE_ALL>();
    }

    float inv = scale / (sum + 1e-20f);
    for (int32_t j = 0; j < K; ++j) {
        out_w.SetValue(j, out_w.GetValue(j) * inv);
    }
}

// Helper: exact interleaved RoPE matching HF GlmMoeDsa apply_rotary_pos_emb_interleave:
//   input x[0..64] -> pairs (x[2j], x[2j+1]) for j=0..32
//   output[j]      = x[2j]*cos[j] - x[2j+1]*sin[j]
//   output[32 + j] = x[2j+1]*cos[j] + x[2j]*sin[j]
__aicore__ inline void apply_interleave_rope64_ub(
    LocalTensor<float>& in64,
    LocalTensor<float>& out64,
    LocalTensor<float>& cos32,
    LocalTensor<float>& sin32,
    LocalTensor<float>& e32,
    LocalTensor<float>& o32,
    LocalTensor<float>& t1,
    LocalTensor<float>& t2)
{
    // Mandatory PIPE_ALL barrier: caller writes `in64` on PIPE_V (Cast) and we read it on PIPE_S (GetValue)!
    PipeBarrier<PIPE_ALL>();
    for (int32_t j = 0; j < 32; ++j) {
        e32.SetValue(j, in64.GetValue(2 * j));
        o32.SetValue(j, in64.GetValue(2 * j + 1));
    }
    PipeBarrier<PIPE_ALL>();
    // First half: e*cos - o*sin
    Mul(t1, e32, cos32, 32);
    Mul(t2, o32, sin32, 32);
    PipeBarrier<PIPE_V>();
    Sub(out64, t1, t2, 32);
    // Second half: o*cos + e*sin
    Mul(t1, o32, cos32, 32);
    Mul(t2, e32, sin32, 32);
    PipeBarrier<PIPE_V>();
    Add(out64[32], t1, t2, 32);
    PipeBarrier<PIPE_V>();
}

} // namespace

// =============================================================================
// Kernel 1: glm53_fused_rms_norm_bf16_i8
// Single-pass UB-resident RMSNorm (D <= 6144) outputting y_bf16 and optional
// per-token dynamic INT8 quantized (y_i8, y_sc).
// =============================================================================
extern "C" __global__ __aicore__ void glm53_fused_rms_norm_bf16_i8(
    GM_ADDR x_bf16,
    GM_ADDR gamma_bf16,
    GM_ADDR y_bf16_out,
    GM_ADDR y_i8_out,
    GM_ADDR y_sc_out,
    int64_t T64,
    int64_t D64,
    int64_t do_quant64,
    uint64_t eps_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    const bool do_quant = (do_quant64 != 0);
    union { uint32_t u; float f; } eps_cvt;
    eps_cvt.u = static_cast<uint32_t>(eps_bits);
    const float eps = eps_cvt.f;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0 || D <= 0 || D > 6144 || (D % 32) != 0) {
        return;
    }

    const float inv_d = 1.0f / static_cast<float>(D);
    constexpr int32_t MAX_D = 6144;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_xbf, buf_gbf, buf_xf, buf_gf, buf_tmp, buf_f16, buf_i8, buf_work, buf_sc;
    pipe.InitBuffer(buf_xbf, MAX_D * sizeof(bfloat16_t));  // 12 KB
    pipe.InitBuffer(buf_gbf, MAX_D * sizeof(bfloat16_t));  // 12 KB
    pipe.InitBuffer(buf_xf, MAX_D * sizeof(float));        // 24 KB
    pipe.InitBuffer(buf_gf, MAX_D * sizeof(float));        // 24 KB
    pipe.InitBuffer(buf_tmp, MAX_D * sizeof(float));       // 24 KB (aliased as int32_t)
    pipe.InitBuffer(buf_f16, MAX_D * sizeof(half));        // 12 KB
    pipe.InitBuffer(buf_i8, MAX_D * sizeof(int8_t));       // 6 KB
    pipe.InitBuffer(buf_work, 1024);                       // 1 KB
    pipe.InitBuffer(buf_sc, 32);                           // 32 B (Total ~115 KB < 192 KB UB)

    LocalTensor<bfloat16_t> u_xbf = buf_xbf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> u_gbf = buf_gbf.Get<bfloat16_t>();
    LocalTensor<float> u_xf = buf_xf.Get<float>();
    LocalTensor<float> u_gf = buf_gf.Get<float>();
    LocalTensor<float> u_tmp = buf_tmp.Get<float>();
    LocalTensor<int32_t> u_i32 = buf_tmp.Get<int32_t>();
    LocalTensor<half> u_f16 = buf_f16.Get<half>();
    LocalTensor<int8_t> u_i8 = buf_i8.Get<int8_t>();
    LocalTensor<float> u_work = buf_work.Get<float>();
    LocalTensor<float> u_sc = buf_sc.Get<float>();

    GlobalTensor<bfloat16_t> g_x, g_g, g_ybf;
    GlobalTensor<int8_t> g_yi8;
    GlobalTensor<float> g_ysc;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), (int64_t)T * D);
    g_g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gamma_bf16), D);
    g_ybf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_bf16_out), (int64_t)T * D);
    if (do_quant) {
        g_yi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y_i8_out), (int64_t)T * D);
        g_ysc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_sc_out), T);
    }

    DataCopy(u_gbf, g_g, D);
    PipeBarrier<PIPE_ALL>();
    Cast(u_gf, u_gbf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams sc_out{1, 4, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        DataCopy(u_xbf, g_x[(int64_t)r * D], D);
        PipeBarrier<PIPE_ALL>();

        Cast(u_xf, u_xbf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Mul(u_tmp, u_xf, u_xf, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_tmp, u_work, D);
        PipeBarrier<PIPE_ALL>();
        float denom = vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * inv_d + eps);
        float inv_rms = 1.0f / denom;

        Muls(u_xf, u_xf, inv_rms, D);
        PipeBarrier<PIPE_V>();
        Mul(u_xf, u_xf, u_gf, D);
        PipeBarrier<PIPE_V>();
        Cast(u_xbf, u_xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();

        DataCopy(g_ybf[(int64_t)r * D], u_xbf, D);

        if (do_quant) {
            Cast(u_xf, u_xbf, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Abs(u_tmp, u_xf, D);
            PipeBarrier<PIPE_V>();
            ReduceMax(u_sc, u_tmp, u_work, D, false);
            PipeBarrier<PIPE_ALL>();
            float amax = u_sc.GetValue(0);
            float sc = amax / 127.0f;
            float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            u_sc.SetValue(0, sc);

            Muls(u_xf, u_xf, inv_sc, D);
            PipeBarrier<PIPE_V>();
            Maxs(u_xf, u_xf, -127.0f, D);
            PipeBarrier<PIPE_V>();
            Mins(u_xf, u_xf, 127.0f, D);
            PipeBarrier<PIPE_V>();
            Cast(u_i32, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_V>();
            Cast(u_xf, u_i32, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Cast(u_f16, u_xf, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Cast(u_i8, u_f16, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();

            DataCopy(g_yi8[(int64_t)r * D], u_i8, D);
            DataCopyPad(g_ysc[r], u_sc, sc_out);
            PipeBarrier<PIPE_ALL>();
        } else {
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// Kernel 2: glm53_fused_add_rms_norm_bf16_i8
// Single-pass residual add + RMSNorm + optional INT8 dynamic quant:
//   res_out = bf16(res_in + delta)
//   y_bf16  = RMSNorm(res_out, gamma, eps)
//   if do_quant: (y_i8, y_sc) = DynamicQuant(y_bf16)
// Eliminates 156 separate Add + RmsNorm + DynamicQuant launches per step!
// =============================================================================
extern "C" __global__ __aicore__ void glm53_fused_add_rms_norm_bf16_i8(
    GM_ADDR res_in_bf16,
    GM_ADDR delta_bf16,
    GM_ADDR gamma_bf16,
    GM_ADDR res_out_bf16,
    GM_ADDR y_bf16_out,
    GM_ADDR y_i8_out,
    GM_ADDR y_sc_out,
    int64_t T64,
    int64_t D64,
    int64_t do_quant64,
    uint64_t eps_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    const bool do_quant = ((do_quant64 & 1) != 0);
    const bool delta_is_f16 = ((do_quant64 & 2) != 0);
    const bool y_is_f16 = ((do_quant64 & 4) != 0);
    union { uint32_t u; float f; } eps_cvt;
    eps_cvt.u = static_cast<uint32_t>(eps_bits);
    const float eps = eps_cvt.f;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0 || D <= 0 || D > 6144 || (D % 32) != 0) {
        return;
    }

    const float inv_d = 1.0f / static_cast<float>(D);
    constexpr int32_t MAX_D = 6144;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_xbf, buf_dbf, buf_xf, buf_gf, buf_tmp, buf_f16, buf_i8, buf_work, buf_sc;
    pipe.InitBuffer(buf_xbf, MAX_D * sizeof(bfloat16_t));  // 12 KB
    pipe.InitBuffer(buf_dbf, MAX_D * sizeof(bfloat16_t));  // 12 KB (aliased as half when delta/y is F16)
    pipe.InitBuffer(buf_xf, MAX_D * sizeof(float));        // 24 KB
    pipe.InitBuffer(buf_gf, MAX_D * sizeof(float));        // 24 KB
    pipe.InitBuffer(buf_tmp, MAX_D * sizeof(float));       // 24 KB (aliased as int32_t)
    pipe.InitBuffer(buf_f16, MAX_D * sizeof(half));        // 12 KB
    pipe.InitBuffer(buf_i8, MAX_D * sizeof(int8_t));       // 6 KB
    pipe.InitBuffer(buf_work, 1024);                       // 1 KB
    pipe.InitBuffer(buf_sc, 32);                           // 32 B (Total ~115 KB)

    LocalTensor<bfloat16_t> u_xbf = buf_xbf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> u_dbf = buf_dbf.Get<bfloat16_t>();
    LocalTensor<half> u_df16 = buf_dbf.Get<half>();
    LocalTensor<float> u_xf = buf_xf.Get<float>();
    LocalTensor<float> u_gf = buf_gf.Get<float>();
    LocalTensor<float> u_tmp = buf_tmp.Get<float>();
    LocalTensor<int32_t> u_i32 = buf_tmp.Get<int32_t>();
    LocalTensor<half> u_f16 = buf_f16.Get<half>();
    LocalTensor<int8_t> u_i8 = buf_i8.Get<int8_t>();
    LocalTensor<float> u_work = buf_work.Get<float>();
    LocalTensor<float> u_sc = buf_sc.Get<float>();

    GlobalTensor<bfloat16_t> g_rin, g_del, g_g, g_rout, g_ybf;
    GlobalTensor<half> g_del_f16, g_yf16;
    GlobalTensor<int8_t> g_yi8;
    GlobalTensor<float> g_ysc;
    g_rin.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(res_in_bf16), (int64_t)T * D);
    if (delta_is_f16) {
        g_del_f16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(delta_bf16), (int64_t)T * D);
    } else {
        g_del.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(delta_bf16), (int64_t)T * D);
    }
    g_g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gamma_bf16), D);
    g_rout.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(res_out_bf16), (int64_t)T * D);
    if (y_is_f16) {
        g_yf16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_bf16_out), (int64_t)T * D);
    } else {
        g_ybf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_bf16_out), (int64_t)T * D);
    }
    if (do_quant) {
        g_yi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y_i8_out), (int64_t)T * D);
        g_ysc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_sc_out), T);
    }

    DataCopy(u_dbf, g_g, D);
    PipeBarrier<PIPE_ALL>();
    Cast(u_gf, u_dbf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams sc_out{1, 4, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        DataCopy(u_xbf, g_rin[(int64_t)r * D], D);
        if (delta_is_f16) {
            DataCopy(u_df16, g_del_f16[(int64_t)r * D], D);
        } else {
            DataCopy(u_dbf, g_del[(int64_t)r * D], D);
        }
        PipeBarrier<PIPE_ALL>();

        Cast(u_xf, u_xbf, RoundMode::CAST_NONE, D);
        if (delta_is_f16) {
            Cast(u_tmp, u_df16, RoundMode::CAST_NONE, D);
        } else {
            Cast(u_tmp, u_dbf, RoundMode::CAST_NONE, D);
        }
        PipeBarrier<PIPE_V>();
        Add(u_xf, u_xf, u_tmp, D);
        PipeBarrier<PIPE_V>();
        // Round updated residual to BF16 to match PyTorch residual stream
        Cast(u_xbf, u_xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_rout[(int64_t)r * D], u_xbf, D);

        // RMSNorm on exact BF16-rounded residual
        Cast(u_xf, u_xbf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Mul(u_tmp, u_xf, u_xf, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_tmp, u_work, D);
        PipeBarrier<PIPE_ALL>();
        float denom = vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * inv_d + eps);
        float inv_rms = 1.0f / denom;

        Muls(u_xf, u_xf, inv_rms, D);
        PipeBarrier<PIPE_V>();
        Mul(u_xf, u_xf, u_gf, D);
        PipeBarrier<PIPE_V>();
        if (y_is_f16) {
            Cast(u_df16, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_yf16[(int64_t)r * D], u_df16, D);
        } else {
            Cast(u_dbf, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_ybf[(int64_t)r * D], u_dbf, D);
        }

        if (do_quant) {
            if (y_is_f16) {
                Cast(u_xf, u_df16, RoundMode::CAST_NONE, D);
            } else {
                Cast(u_xf, u_dbf, RoundMode::CAST_NONE, D);
            }
            PipeBarrier<PIPE_V>();
            Abs(u_tmp, u_xf, D);
            PipeBarrier<PIPE_V>();
            ReduceMax(u_sc, u_tmp, u_work, D, false);
            PipeBarrier<PIPE_ALL>();
            float amax = u_sc.GetValue(0);
            float sc = amax / 127.0f;
            float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            u_sc.SetValue(0, sc);

            Muls(u_xf, u_xf, inv_sc, D);
            PipeBarrier<PIPE_V>();
            Maxs(u_xf, u_xf, -127.0f, D);
            PipeBarrier<PIPE_V>();
            Mins(u_xf, u_xf, 127.0f, D);
            PipeBarrier<PIPE_V>();
            Cast(u_i32, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_V>();
            Cast(u_xf, u_i32, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Cast(u_f16, u_xf, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Cast(u_i8, u_f16, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();

            DataCopy(g_yi8[(int64_t)r * D], u_i8, D);
            DataCopyPad(g_ysc[r], u_sc, sc_out);
            PipeBarrier<PIPE_ALL>();
        } else {
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// Kernel 3: glm53_fused_kv_norm_rope_scatter
// GLM-5.3 exact MLA latent KV preparation & paged scatter in ONE AIV launch:
//   kv_raw[T, 576] = [c_kv(512), k_rope(64)]
//   - RMSNorm(512, kv_a_layernorm, eps=1e-5) ONLY on [0..512)
//   - Interleaved RoPE on UNNORMALIZED [512..576) -> half-split [e*c-o*s, o*c+e*s]
//   - Direct 1152-byte paged scatter into kv_cache[slot, 0..576]
// =============================================================================
extern "C" __global__ __aicore__ void glm53_fused_kv_norm_rope_scatter(
    GM_ADDR kv_raw_bf16,      // [T, 576] BF16
    GM_ADDR kv_gamma_bf16,    // [512] BF16
    GM_ADDR cos32_f32,        // [T, 32] F32
    GM_ADDR sin32_f32,        // [T, 32] F32
    GM_ADDR slots_i32,        // [T] I32
    GM_ADDR kv_nope_cache,    // [total_slots, 512] BF16 (PA_BSND [blocks, 128, 1, 512])
    GM_ADDR kv_rope_cache,    // [total_slots, 64]  BF16 (PA_BSND [blocks, 128, 1, 64])
    int64_t T64,
    uint64_t eps_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    union { uint32_t u; float f; } eps_cvt;
    eps_cvt.u = static_cast<uint32_t>(eps_bits);
    const float eps = eps_cvt.f;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0) {
        return;
    }

    constexpr int32_t KV_LORA = 512;
    constexpr int32_t ROPE_D = 64;
    constexpr int32_t TOTAL = 576;
    constexpr float INV_512 = 1.0f / 512.0f;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_gbf, buf_gf, buf_xbf, buf_xf, buf_tmp;
    TBuf<TPosition::VECCALC> buf_cos, buf_sin, buf_rin, buf_rout, buf_e, buf_o, buf_t1, buf_t2;
    TBuf<TPosition::VECCALC> buf_work, buf_sc, buf_slot;
    pipe.InitBuffer(buf_gbf, KV_LORA * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_gf, KV_LORA * sizeof(float));
    pipe.InitBuffer(buf_xbf, TOTAL * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_xf, KV_LORA * sizeof(float));
    pipe.InitBuffer(buf_tmp, KV_LORA * sizeof(float));
    pipe.InitBuffer(buf_cos, 32 * sizeof(float));
    pipe.InitBuffer(buf_sin, 32 * sizeof(float));
    pipe.InitBuffer(buf_rin, ROPE_D * sizeof(float));
    pipe.InitBuffer(buf_rout, ROPE_D * sizeof(float));
    pipe.InitBuffer(buf_e, 32 * sizeof(float));
    pipe.InitBuffer(buf_o, 32 * sizeof(float));
    pipe.InitBuffer(buf_t1, 32 * sizeof(float));
    pipe.InitBuffer(buf_t2, 32 * sizeof(float));
    pipe.InitBuffer(buf_work, 512);
    pipe.InitBuffer(buf_sc, 32);
    pipe.InitBuffer(buf_slot, 32);

    LocalTensor<bfloat16_t> u_gbf = buf_gbf.Get<bfloat16_t>();
    LocalTensor<float> u_gf = buf_gf.Get<float>();
    LocalTensor<bfloat16_t> u_xbf = buf_xbf.Get<bfloat16_t>();
    LocalTensor<float> u_xf = buf_xf.Get<float>();
    LocalTensor<float> u_tmp = buf_tmp.Get<float>();
    LocalTensor<float> u_cos = buf_cos.Get<float>();
    LocalTensor<float> u_sin = buf_sin.Get<float>();
    LocalTensor<float> u_rin = buf_rin.Get<float>();
    LocalTensor<float> u_rout = buf_rout.Get<float>();
    LocalTensor<float> u_e = buf_e.Get<float>();
    LocalTensor<float> u_o = buf_o.Get<float>();
    LocalTensor<float> u_t1 = buf_t1.Get<float>();
    LocalTensor<float> u_t2 = buf_t2.Get<float>();
    LocalTensor<float> u_work = buf_work.Get<float>();
    LocalTensor<float> u_sc = buf_sc.Get<float>();
    LocalTensor<int32_t> u_slot = buf_slot.Get<int32_t>();

    GlobalTensor<bfloat16_t> g_x, g_gamma, g_nope_cache, g_rope_cache;
    GlobalTensor<float> g_cos, g_sin;
    GlobalTensor<int32_t> g_slots;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kv_raw_bf16), (int64_t)T * TOTAL);
    g_gamma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kv_gamma_bf16), KV_LORA);
    g_cos.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos32_f32), (int64_t)T * 32);
    g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin32_f32), (int64_t)T * 32);
    g_slots.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots_i32), T);
    g_nope_cache.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kv_nope_cache));
    g_rope_cache.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kv_rope_cache));

    DataCopy(u_gbf, g_gamma, KV_LORA);
    PipeBarrier<PIPE_ALL>();
    Cast(u_gf, u_gbf, RoundMode::CAST_NONE, KV_LORA);
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams slot_in{1, 4, 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_zero_i32{false, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        DataCopyPad(u_slot, g_slots[r], slot_in, pad_zero_i32);
        DataCopy(u_xbf, g_x[(int64_t)r * TOTAL], TOTAL);
        DataCopy(u_cos, g_cos[(int64_t)r * 32], 32);
        DataCopy(u_sin, g_sin[(int64_t)r * 32], 32);
        PipeBarrier<PIPE_ALL>();

        int32_t slot = u_slot.GetValue(0);
        if (slot < 0) {
            continue;
        }

        // 1. RMSNorm ONLY on [0..512)
        Cast(u_xf, u_xbf, RoundMode::CAST_NONE, KV_LORA);
        Cast(u_rin, u_xbf[KV_LORA], RoundMode::CAST_NONE, ROPE_D);
        PipeBarrier<PIPE_V>();

        Mul(u_tmp, u_xf, u_xf, KV_LORA);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_tmp, u_work, KV_LORA);
        PipeBarrier<PIPE_ALL>();
        float denom = vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * INV_512 + eps);
        float inv_rms = 1.0f / denom;

        Muls(u_xf, u_xf, inv_rms, KV_LORA);
        PipeBarrier<PIPE_V>();
        Mul(u_xf, u_xf, u_gf, KV_LORA);
        PipeBarrier<PIPE_V>();
        Cast(u_xbf, u_xf, RoundMode::CAST_RINT, KV_LORA);

        // 2. Interleaved RoPE on unnormalized [512..576)
        apply_interleave_rope64_ub(u_rin, u_rout, u_cos, u_sin, u_e, u_o, u_t1, u_t2);
        Cast(u_xbf[KV_LORA], u_rout, RoundMode::CAST_RINT, ROPE_D);
        PipeBarrier<PIPE_ALL>();

        // 3. Direct paged scatter into split contiguous kv_nope_cache[slot, 512] & kv_rope_cache[slot, 64]
        DataCopy(g_nope_cache[(int64_t)slot * KV_LORA], u_xbf, KV_LORA);
        DataCopy(g_rope_cache[(int64_t)slot * ROPE_D], u_xbf[KV_LORA], ROPE_D);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 4: glm53_fused_q_rope_concat
// Fuses GLM-5.3 Q split + interleaved RoPE on [192..256):
//   concat_mode == 1: concat(q_abs_nope[T, H, 512], rot(q_raw[T, H, 192..256])) -> q_out[T, H, 576]
//   concat_mode == 0: writes BOTH q_nope_htd[H, T, 192] (into q_abs_nope_bf16 if non-null!)
//                     AND q_rope_out[T, H, 64] (into q_out_bf16) in ONE AIV pass!
// =============================================================================
extern "C" __global__ __aicore__ void glm53_fused_q_rope_concat(
    GM_ADDR q_abs_nope_bf16,  // concat_mode!=0: IN [T, H, 512]; concat_mode==0: OUT [H, T, 192] (optional)
    GM_ADDR q_raw_bf16,       // [T, H_local, 256] BF16 ([0..192) nope, [192..256) rope)
    GM_ADDR cos32_f32,        // [T, 32] F32
    GM_ADDR sin32_f32,        // [T, 32] F32
    GM_ADDR q_out_bf16,       // [T, H_local, 576] if concat_mode!=0 else [T, H_local, 64]
    int64_t T64,
    int64_t H_local64,
    int64_t concat_mode64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t H = static_cast<int32_t>(H_local64);
    const bool do_concat = (concat_mode64 != 0);
    const bool write_nope_htd = (!do_concat && q_abs_nope_bf16 != nullptr);
    const int32_t total_heads = T * H;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (total_heads <= 0) {
        return;
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_nope, buf_r_bf, buf_rin, buf_rout, buf_cos, buf_sin, buf_e, buf_o, buf_t1, buf_t2;
    pipe.InitBuffer(buf_nope, 576 * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_r_bf, 64 * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_rin, 64 * sizeof(float));
    pipe.InitBuffer(buf_rout, 64 * sizeof(float));
    pipe.InitBuffer(buf_cos, 32 * sizeof(float));
    pipe.InitBuffer(buf_sin, 32 * sizeof(float));
    pipe.InitBuffer(buf_e, 32 * sizeof(float));
    pipe.InitBuffer(buf_o, 32 * sizeof(float));
    pipe.InitBuffer(buf_t1, 32 * sizeof(float));
    pipe.InitBuffer(buf_t2, 32 * sizeof(float));

    LocalTensor<bfloat16_t> u_out = buf_nope.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> u_rbf = buf_r_bf.Get<bfloat16_t>();
    LocalTensor<float> u_rin = buf_rin.Get<float>();
    LocalTensor<float> u_rout = buf_rout.Get<float>();
    LocalTensor<float> u_cos = buf_cos.Get<float>();
    LocalTensor<float> u_sin = buf_sin.Get<float>();
    LocalTensor<float> u_e = buf_e.Get<float>();
    LocalTensor<float> u_o = buf_o.Get<float>();
    LocalTensor<float> u_t1 = buf_t1.Get<float>();
    LocalTensor<float> u_t2 = buf_t2.Get<float>();

    GlobalTensor<bfloat16_t> g_nope, g_raw, g_out;
    GlobalTensor<float> g_cos, g_sin;
    g_raw.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_raw_bf16), (int64_t)total_heads * 256);
    g_cos.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos32_f32), (int64_t)T * 32);
    g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin32_f32), (int64_t)T * 32);
    if (do_concat) {
        g_nope.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_abs_nope_bf16), (int64_t)total_heads * 512);
        g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_out_bf16), (int64_t)total_heads * 576);
    } else {
        if (write_nope_htd) {
            g_nope.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_abs_nope_bf16), (int64_t)total_heads * 192);
        }
        g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_out_bf16), (int64_t)total_heads * 64);
    }

    int32_t cached_t = -1;
    for (int32_t idx = blk_idx; idx < total_heads; idx += blk_dim) {
        int32_t t = idx / H;
        int32_t h = idx - t * H;
        if (t != cached_t) {
            DataCopy(u_cos, g_cos[(int64_t)t * 32], 32);
            DataCopy(u_sin, g_sin[(int64_t)t * 32], 32);
            cached_t = t;
        }
        DataCopy(u_rbf, g_raw[(int64_t)idx * 256 + 192], 64);
        if (do_concat) {
            DataCopy(u_out, g_nope[(int64_t)idx * 512], 512);
        } else if (write_nope_htd) {
            DataCopy(u_out, g_raw[(int64_t)idx * 256], 192);
        }
        PipeBarrier<PIPE_ALL>();

        Cast(u_rin, u_rbf, RoundMode::CAST_NONE, 64);
        PipeBarrier<PIPE_ALL>();
        apply_interleave_rope64_ub(u_rin, u_rout, u_cos, u_sin, u_e, u_o, u_t1, u_t2);
        if (do_concat) {
            Cast(u_out[512], u_rout, RoundMode::CAST_RINT, 64);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_out[(int64_t)idx * 576], u_out, 576);
        } else {
            Cast(u_rbf, u_rout, RoundMode::CAST_RINT, 64);
            PipeBarrier<PIPE_ALL>();
            if (write_nope_htd) {
                DataCopy(g_nope[((int64_t)h * T + t) * 192], u_out, 192);
            }
            DataCopy(g_out[(int64_t)idx * 64], u_rbf, 64);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 5: glm53_fused_qli_k_norm_rope_scatter
// For GLM-5.3's 21 full-indexer layers + Layer 78 MTP:
//   wk_out [T, 128] BF16 -> LayerNorm(128, w, b, eps=1e-6) -> BF16
//   -> Interleaved RoPE on FIRST 64 dims [0..64) -> Dynamic INT8 quant (scale F16)
//   -> Paged scatter into index_k_cache[slot, 128] I8 & index_k_scale_cache[slot] F16!
// =============================================================================
extern "C" __global__ __aicore__ void glm53_fused_qli_k_norm_rope_scatter(
    GM_ADDR wk_bf16,         // [T, 128] BF16
    GM_ADDR ln_w_f32,        // [128] F32
    GM_ADDR ln_b_f32,        // [128] F32
    GM_ADDR cos32_f32,       // [T, 32] F32
    GM_ADDR sin32_f32,       // [T, 32] F32
    GM_ADDR slots_i32,       // [T] I32
    GM_ADDR k_cache_i8,      // [total_slots, 128] I8
    GM_ADDR k_scale_f16,     // [total_slots] F16
    int64_t T64,
    uint64_t eps_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    union { uint32_t u; float f; } eps_cvt;
    eps_cvt.u = static_cast<uint32_t>(eps_bits);
    const float eps = eps_cvt.f;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0) {
        return;
    }

    constexpr int32_t D = 128;
    constexpr float INV_D = 1.0f / 128.0f;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_w, buf_b, buf_xbf, buf_xf, buf_tmp, buf_f16, buf_i8;
    TBuf<TPosition::VECCALC> buf_cos, buf_sin, buf_rout, buf_e, buf_o, buf_t1, buf_t2;
    TBuf<TPosition::VECCALC> buf_work, buf_sc, buf_sc16, buf_slot;
    pipe.InitBuffer(buf_w, D * sizeof(float));
    pipe.InitBuffer(buf_b, D * sizeof(float));
    pipe.InitBuffer(buf_xbf, D * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_xf, D * sizeof(float));
    pipe.InitBuffer(buf_tmp, D * sizeof(float));
    pipe.InitBuffer(buf_f16, D * sizeof(half));
    pipe.InitBuffer(buf_i8, D * sizeof(int8_t));
    pipe.InitBuffer(buf_cos, 32 * sizeof(float));
    pipe.InitBuffer(buf_sin, 32 * sizeof(float));
    pipe.InitBuffer(buf_rout, 64 * sizeof(float));
    pipe.InitBuffer(buf_e, 32 * sizeof(float));
    pipe.InitBuffer(buf_o, 32 * sizeof(float));
    pipe.InitBuffer(buf_t1, 32 * sizeof(float));
    pipe.InitBuffer(buf_t2, 32 * sizeof(float));
    pipe.InitBuffer(buf_work, 256);
    pipe.InitBuffer(buf_sc, 32);
    pipe.InitBuffer(buf_sc16, 32);
    pipe.InitBuffer(buf_slot, 32);

    LocalTensor<float> u_w = buf_w.Get<float>();
    LocalTensor<float> u_b = buf_b.Get<float>();
    LocalTensor<bfloat16_t> u_xbf = buf_xbf.Get<bfloat16_t>();
    LocalTensor<float> u_xf = buf_xf.Get<float>();
    LocalTensor<float> u_tmp = buf_tmp.Get<float>();
    LocalTensor<int32_t> u_i32 = buf_tmp.Get<int32_t>();
    LocalTensor<half> u_f16 = buf_f16.Get<half>();
    LocalTensor<int8_t> u_i8 = buf_i8.Get<int8_t>();
    LocalTensor<float> u_cos = buf_cos.Get<float>();
    LocalTensor<float> u_sin = buf_sin.Get<float>();
    LocalTensor<float> u_rout = buf_rout.Get<float>();
    LocalTensor<float> u_e = buf_e.Get<float>();
    LocalTensor<float> u_o = buf_o.Get<float>();
    LocalTensor<float> u_t1 = buf_t1.Get<float>();
    LocalTensor<float> u_t2 = buf_t2.Get<float>();
    LocalTensor<float> u_work = buf_work.Get<float>();
    LocalTensor<float> u_sc = buf_sc.Get<float>();
    LocalTensor<half> u_sc16 = buf_sc16.Get<half>();
    LocalTensor<int32_t> u_slot = buf_slot.Get<int32_t>();

    GlobalTensor<bfloat16_t> g_wk;
    GlobalTensor<float> g_w, g_b, g_cos, g_sin;
    GlobalTensor<int32_t> g_slots;
    GlobalTensor<int8_t> g_kcache;
    GlobalTensor<half> g_ksc;
    g_wk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wk_bf16), (int64_t)T * D);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ln_w_f32), D);
    g_b.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ln_b_f32), D);
    g_cos.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos32_f32), (int64_t)T * 32);
    g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin32_f32), (int64_t)T * 32);
    g_slots.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots_i32), T);
    g_kcache.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(k_cache_i8));
    g_ksc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_scale_f16));

    DataCopy(u_w, g_w, D);
    DataCopy(u_b, g_b, D);
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams slot_in{1, 4, 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_zero_i32{false, 0, 0, 0};
    DataCopyExtParams sc16_out{1, 2, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        DataCopyPad(u_slot, g_slots[r], slot_in, pad_zero_i32);
        DataCopy(u_xbf, g_wk[(int64_t)r * D], D);
        DataCopy(u_cos, g_cos[(int64_t)r * 32], 32);
        DataCopy(u_sin, g_sin[(int64_t)r * 32], 32);
        PipeBarrier<PIPE_ALL>();

        int32_t slot = u_slot.GetValue(0);
        if (slot < 0) {
            continue;
        }

        // 1. Exact LayerNorm(128, w, b, eps=1e-6)
        Cast(u_xf, u_xbf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_xf, u_work, D);
        PipeBarrier<PIPE_ALL>();
        float mean = u_sc.GetValue(0) * INV_D;

        Adds(u_xf, u_xf, -mean, D);
        PipeBarrier<PIPE_V>();
        Mul(u_tmp, u_xf, u_xf, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_tmp, u_work, D);
        PipeBarrier<PIPE_ALL>();
        float denom = vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * INV_D + eps);
        float inv_std = 1.0f / denom;

        Muls(u_xf, u_xf, inv_std, D);
        PipeBarrier<PIPE_V>();
        Mul(u_xf, u_xf, u_w, D);
        PipeBarrier<PIPE_V>();
        Add(u_xf, u_xf, u_b, D);
        PipeBarrier<PIPE_V>();
        Cast(u_xbf, u_xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_V>();
        Cast(u_xf, u_xbf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_ALL>();

        // 2. Interleaved RoPE on FIRST 64 dims [0..64)
        apply_interleave_rope64_ub(u_xf, u_rout, u_cos, u_sin, u_e, u_o, u_t1, u_t2);
        Cast(u_xbf, u_rout, RoundMode::CAST_RINT, 64);
        PipeBarrier<PIPE_V>();
        Cast(u_xf, u_xbf, RoundMode::CAST_NONE, 64);
        PipeBarrier<PIPE_V>();

        // 3. Dynamic INT8 quant (scale F16)
        Abs(u_tmp, u_xf, D);
        PipeBarrier<PIPE_V>();
        ReduceMax(u_sc, u_tmp, u_work, D, false);
        PipeBarrier<PIPE_ALL>();
        float amax = u_sc.GetValue(0);
        float sc = amax / 127.0f;
        float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        u_sc.SetValue(0, sc);
        PipeBarrier<PIPE_ALL>();
        Cast(u_sc16, u_sc, RoundMode::CAST_NONE, 8);

        Muls(u_xf, u_xf, inv_sc, D);
        PipeBarrier<PIPE_V>();
        Maxs(u_xf, u_xf, -127.0f, D);
        PipeBarrier<PIPE_V>();
        Mins(u_xf, u_xf, 127.0f, D);
        PipeBarrier<PIPE_V>();
        Cast(u_i32, u_xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_V>();
        Cast(u_xf, u_i32, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Cast(u_f16, u_xf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Cast(u_i8, u_f16, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();

        DataCopy(g_kcache[(int64_t)slot * D], u_i8, D);
        DataCopyPad(g_ksc[slot], u_sc16, sc16_out);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 6: glm53_fused_qli_q_prep
// Single-pass GLM-5.3 Indexer Q prep for aclnnQuantLightningIndexerV3:
//   - Interleaved RoPE on FIRST 64 dims [0..64) of each of 32 heads
//   - Per-head dynamic INT8 quant + F16 scale
//   - Indexer weight scaling `iw_bf16 * iw_scale -> F16` (iw_scale = 1/64)
//   - Optional 64-head zero-pad (pad64=1) for multi-token verify
// =============================================================================
extern "C" __global__ __aicore__ void glm53_fused_qli_q_prep(
    GM_ADDR iq_bf16,        // [T, 32, 128] BF16
    GM_ADDR cos32_f32,      // [T, 32] F32
    GM_ADDR sin32_f32,      // [T, 32] F32
    GM_ADDR iw_bf16,        // [T, 32] BF16
    GM_ADDR iq_i8_out,      // [T, H_out, 128] I8
    GM_ADDR iq_sc_f16_out,  // [T, H_out] F16
    GM_ADDR iw_f16_out,     // [T, H_out] F16
    int64_t T64,
    int64_t pad64,
    uint64_t iw_scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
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

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_iqbf, buf_iqf, buf_tmp4k, buf_rx, buf_f16, buf_i8, buf_zero_i8;
    TBuf<TPosition::VECCALC> buf_cos, buf_sin, buf_rout, buf_e, buf_o, buf_t1, buf_t2;
    TBuf<TPosition::VECCALC> buf_iwbf, buf_iwf, buf_iw16, buf_sc16, buf_amax;
    pipe.InitBuffer(buf_iqbf, TH * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_iqf, TH * sizeof(float));
    pipe.InitBuffer(buf_tmp4k, TH * sizeof(float));
    pipe.InitBuffer(buf_rx, HR * sizeof(float));
    pipe.InitBuffer(buf_f16, TH * sizeof(half));
    pipe.InitBuffer(buf_i8, TH * sizeof(int8_t));
    pipe.InitBuffer(buf_zero_i8, TH * sizeof(int8_t));
    pipe.InitBuffer(buf_cos, 32 * sizeof(float));
    pipe.InitBuffer(buf_sin, 32 * sizeof(float));
    pipe.InitBuffer(buf_rout, 64 * sizeof(float));
    pipe.InitBuffer(buf_e, 32 * sizeof(float));
    pipe.InitBuffer(buf_o, 32 * sizeof(float));
    pipe.InitBuffer(buf_t1, 32 * sizeof(float));
    pipe.InitBuffer(buf_t2, 32 * sizeof(float));
    pipe.InitBuffer(buf_iwbf, 32 * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_iwf, 64 * sizeof(float));
    pipe.InitBuffer(buf_iw16, 64 * sizeof(half));
    pipe.InitBuffer(buf_sc16, 64 * sizeof(half));
    pipe.InitBuffer(buf_amax, 64 * sizeof(float));

    LocalTensor<bfloat16_t> u_iqbf = buf_iqbf.Get<bfloat16_t>();
    LocalTensor<float> u_iqf = buf_iqf.Get<float>();
    LocalTensor<float> u_tmp4k = buf_tmp4k.Get<float>();
    LocalTensor<int32_t> u_i32_4k = buf_tmp4k.Get<int32_t>();
    LocalTensor<float> u_rx = buf_rx.Get<float>();
    LocalTensor<half> u_f16 = buf_f16.Get<half>();
    LocalTensor<int8_t> u_i8 = buf_i8.Get<int8_t>();
    LocalTensor<int8_t> u_zi8 = buf_zero_i8.Get<int8_t>();
    LocalTensor<int32_t> u_zi32 = buf_zero_i8.Get<int32_t>();
    LocalTensor<float> u_cos = buf_cos.Get<float>();
    LocalTensor<float> u_sin = buf_sin.Get<float>();
    LocalTensor<float> u_rout = buf_rout.Get<float>();
    LocalTensor<float> u_e = buf_e.Get<float>();
    LocalTensor<float> u_o = buf_o.Get<float>();
    LocalTensor<float> u_t1 = buf_t1.Get<float>();
    LocalTensor<float> u_t2 = buf_t2.Get<float>();
    LocalTensor<bfloat16_t> u_iwbf = buf_iwbf.Get<bfloat16_t>();
    LocalTensor<float> u_iwf = buf_iwf.Get<float>();
    LocalTensor<half> u_iw16 = buf_iw16.Get<half>();
    LocalTensor<half> u_sc16 = buf_sc16.Get<half>();
    LocalTensor<float> u_amax = buf_amax.Get<float>();

    GlobalTensor<bfloat16_t> g_iq, g_iw;
    GlobalTensor<float> g_cos, g_sin;
    GlobalTensor<int8_t> g_o_iq;
    GlobalTensor<half> g_o_sc, g_o_iw;
    g_iq.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(iq_bf16), (int64_t)T * TH);
    g_cos.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos32_f32), (int64_t)T * 32);
    g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin32_f32), (int64_t)T * 32);
    g_iw.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(iw_bf16), (int64_t)T * H_IN);
    g_o_iq.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(iq_i8_out), (int64_t)T * H_OUT * HD);
    g_o_sc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(iq_sc_f16_out), (int64_t)T * H_OUT);
    g_o_iw.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(iw_f16_out), (int64_t)T * H_OUT);

    if (pad64 != 0) {
        Duplicate(u_zi32, static_cast<int32_t>(0), TH / 4);
        Duplicate(u_iwf, 0.0f, 64);
        Duplicate(u_sc16, static_cast<half>(0.0f), 64);
    }
    PipeBarrier<PIPE_ALL>();

    for (int32_t t = blk_idx; t < T; t += blk_dim) {
        DataCopy(u_iqbf, g_iq[(int64_t)t * TH], TH);
        DataCopy(u_cos, g_cos[(int64_t)t * 32], 32);
        DataCopy(u_sin, g_sin[(int64_t)t * 32], 32);
        DataCopy(u_iwbf, g_iw[(int64_t)t * H_IN], H_IN);
        PipeBarrier<PIPE_ALL>();

        // 1. Scale indexer weights -> F16
        Cast(u_iwf, u_iwbf, RoundMode::CAST_NONE, H_IN);
        PipeBarrier<PIPE_V>();
        Muls(u_iwf, u_iwf, iw_scale, H_IN);
        PipeBarrier<PIPE_V>();
        Cast(u_iw16, u_iwf, RoundMode::CAST_NONE, H_OUT);

        // 2. Upcast all 32 heads of iq to F32 and rotate FIRST 64 dims [0..64)
        Cast(u_iqf, u_iqbf, RoundMode::CAST_NONE, TH);
        PipeBarrier<PIPE_ALL>();
        for (int32_t h = 0; h < H_IN; ++h) {
            LocalTensor<float> head_rot = u_iqf[h * HD];
            apply_interleave_rope64_ub(head_rot, u_rout, u_cos, u_sin, u_e, u_o, u_t1, u_t2);
            Cast(u_iqbf[h * 64], u_rout, RoundMode::CAST_RINT, 64);
            PipeBarrier<PIPE_V>();
            Cast(head_rot, u_iqbf[h * 64], RoundMode::CAST_NONE, 64);
            PipeBarrier<PIPE_ALL>();
        }

        // 3. Per-head amax across all 32 heads
        Abs(u_tmp4k, u_iqf, TH);
        PipeBarrier<PIPE_V>();
        Max(u_rx, u_tmp4k, u_tmp4k[64], 64, H_IN, BinaryRepeatParams{1, 1, 1, 8, 16, 16});
        PipeBarrier<PIPE_V>();
        WholeReduceMax(u_amax, u_rx, 64, H_IN, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_ALL>();

        for (int32_t h = 0; h < H_IN; ++h) {
            float amax = u_amax.GetValue(h);
            float sc = amax / 127.0f;
            float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            u_iwf.SetValue(h, sc);
            Muls(u_iqf[h * HD], u_iqf[h * HD], inv_sc, HD);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(u_sc16, u_iwf, RoundMode::CAST_NONE, H_IN);

        // 4. Batched 4096-elem INT8 quant
        Maxs(u_iqf, u_iqf, -127.0f, TH);
        PipeBarrier<PIPE_V>();
        Mins(u_iqf, u_iqf, 127.0f, TH);
        PipeBarrier<PIPE_V>();
        Cast(u_i32_4k, u_iqf, RoundMode::CAST_RINT, TH);
        PipeBarrier<PIPE_V>();
        Cast(u_iqf, u_i32_4k, RoundMode::CAST_NONE, TH);
        PipeBarrier<PIPE_V>();
        Cast(u_f16, u_iqf, RoundMode::CAST_NONE, TH);
        PipeBarrier<PIPE_V>();
        Cast(u_i8, u_f16, RoundMode::CAST_RINT, TH);
        PipeBarrier<PIPE_ALL>();

        DataCopy(g_o_iq[(int64_t)t * H_OUT * HD], u_i8, TH);
        if (pad64 != 0) {
            DataCopy(g_o_iq[(int64_t)t * H_OUT * HD + TH], u_zi8, TH);
        }
        DataCopy(g_o_sc[(int64_t)t * H_OUT], u_sc16, H_OUT);
        DataCopy(g_o_iw[(int64_t)t * H_OUT], u_iw16, H_OUT);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 7: glm53_fused_swiglu
// Unclipped SwiGLU `bf16(gate / (1 + exp(-gate)) * up)` for N <= 4096.
//   do_quant == 0: writes BF16 to y_bf16_out (for W4A16 routed experts!)
//   do_quant != 0: writes dynamic INT8 (y_i8_out, y_sc_out) (for W8A8 dense/shared!)
// =============================================================================
extern "C" __global__ __aicore__ void glm53_fused_swiglu(
    GM_ADDR x_gu_bf16,
    GM_ADDR y_bf16_out,
    GM_ADDR y_i8_out,
    GM_ADDR y_sc_out,
    int64_t T64,
    int64_t N64,
    int64_t do_quant64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t N = static_cast<int32_t>(N64);
    const int32_t N2 = 2 * N;
    const bool do_quant = (do_quant64 == 1);
    const bool is_f16 = (do_quant64 == 2);

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0 || N <= 0 || N > 4096 || (N % 32) != 0) {
        return;
    }

    constexpr int32_t MAX_N = 4096;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_gbf, buf_ubf, buf_gf, buf_uf, buf_tmp, buf_f16, buf_i8, buf_work, buf_sc;
    pipe.InitBuffer(buf_gbf, MAX_N * sizeof(bfloat16_t));  // 8 KB (aliased as half when is_f16)
    pipe.InitBuffer(buf_ubf, MAX_N * sizeof(bfloat16_t));  // 8 KB
    pipe.InitBuffer(buf_gf, MAX_N * sizeof(float));        // 16 KB
    pipe.InitBuffer(buf_uf, MAX_N * sizeof(float));        // 16 KB
    pipe.InitBuffer(buf_tmp, MAX_N * sizeof(float));       // 16 KB
    pipe.InitBuffer(buf_f16, MAX_N * sizeof(half));        // 8 KB
    pipe.InitBuffer(buf_i8, MAX_N * sizeof(int8_t));       // 4 KB
    pipe.InitBuffer(buf_work, 1024);                       // 1 KB
    pipe.InitBuffer(buf_sc, 32);                           // Total ~77 KB

    LocalTensor<bfloat16_t> u_gbf = buf_gbf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> u_ubf = buf_ubf.Get<bfloat16_t>();
    LocalTensor<half> u_gf16 = buf_gbf.Get<half>();
    LocalTensor<half> u_uf16 = buf_ubf.Get<half>();
    LocalTensor<float> u_gf = buf_gf.Get<float>();
    LocalTensor<float> u_uf = buf_uf.Get<float>();
    LocalTensor<int32_t> u_i32 = buf_uf.Get<int32_t>();
    LocalTensor<float> u_tmp = buf_tmp.Get<float>();
    LocalTensor<half> u_f16 = buf_f16.Get<half>();
    LocalTensor<int8_t> u_i8 = buf_i8.Get<int8_t>();
    LocalTensor<float> u_work = buf_work.Get<float>();
    LocalTensor<float> u_sc = buf_sc.Get<float>();

    GlobalTensor<bfloat16_t> g_in, g_ybf;
    GlobalTensor<half> g_in_f16, g_yf16;
    GlobalTensor<int8_t> g_yi8;
    GlobalTensor<float> g_ysc;
    if (is_f16) {
        g_in_f16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_gu_bf16), (int64_t)T * N2);
        g_yf16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_bf16_out), (int64_t)T * N);
    } else {
        g_in.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gu_bf16), (int64_t)T * N2);
        if (!do_quant) {
            g_ybf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_bf16_out), (int64_t)T * N);
        } else {
            g_yi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y_i8_out), (int64_t)T * N);
            g_ysc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_sc_out), T);
        }
    }

    DataCopyExtParams sc_out{1, 4, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        if (is_f16) {
            DataCopy(u_gf16, g_in_f16[(int64_t)r * N2], N);
            DataCopy(u_uf16, g_in_f16[(int64_t)r * N2 + N], N);
            PipeBarrier<PIPE_ALL>();
            Cast(u_gf, u_gf16, RoundMode::CAST_NONE, N);
            Cast(u_uf, u_uf16, RoundMode::CAST_NONE, N);
        } else {
            DataCopy(u_gbf, g_in[(int64_t)r * N2], N);
            DataCopy(u_ubf, g_in[(int64_t)r * N2 + N], N);
            PipeBarrier<PIPE_ALL>();
            Cast(u_gf, u_gbf, RoundMode::CAST_NONE, N);
            Cast(u_uf, u_ubf, RoundMode::CAST_NONE, N);
        }
        PipeBarrier<PIPE_V>();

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

        if (is_f16) {
            Cast(u_gf16, u_gf, RoundMode::CAST_RINT, N);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_yf16[(int64_t)r * N], u_gf16, N);
            PipeBarrier<PIPE_ALL>();
        } else if (!do_quant) {
            Cast(u_gbf, u_gf, RoundMode::CAST_RINT, N);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_ybf[(int64_t)r * N], u_gbf, N);
            PipeBarrier<PIPE_ALL>();
        } else {
            Cast(u_gbf, u_gf, RoundMode::CAST_RINT, N);
            PipeBarrier<PIPE_V>();
            Cast(u_gf, u_gbf, RoundMode::CAST_NONE, N);
            PipeBarrier<PIPE_V>();
            Abs(u_tmp, u_gf, N);
            PipeBarrier<PIPE_V>();
            ReduceMax(u_sc, u_tmp, u_work, N, false);
            PipeBarrier<PIPE_ALL>();
            float amax = u_sc.GetValue(0);
            float sc = amax / 127.0f;
            float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            u_sc.SetValue(0, sc);

            Muls(u_tmp, u_gf, inv_sc, N);
            PipeBarrier<PIPE_V>();
            Maxs(u_tmp, u_tmp, -127.0f, N);
            PipeBarrier<PIPE_V>();
            Mins(u_tmp, u_tmp, 127.0f, N);
            PipeBarrier<PIPE_V>();
            Cast(u_i32, u_tmp, RoundMode::CAST_RINT, N);
            PipeBarrier<PIPE_V>();
            Cast(u_tmp, u_i32, RoundMode::CAST_NONE, N);
            PipeBarrier<PIPE_V>();
            Cast(u_f16, u_tmp, RoundMode::CAST_NONE, N);
            PipeBarrier<PIPE_V>();
            Cast(u_i8, u_f16, RoundMode::CAST_RINT, N);
            PipeBarrier<PIPE_ALL>();

            DataCopy(g_yi8[(int64_t)r * N], u_i8, N);
            DataCopyPad(g_ysc[r], u_sc, sc_out);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// Kernel 8: glm53_fused_router_sigmoid
// Sigmoid + e_score_correction_bias + Top-K + optional local [first_exp, last_exp)
// BF16 weight mask in ONE AIV launch! (Used directly in Perf DP1/TP8/EP8 & prefill!)
// =============================================================================
extern "C" __global__ __aicore__ void glm53_fused_router_sigmoid(
    GM_ADDR logits_f32,
    GM_ADDR gate_bias_f32,
    GM_ADDR topk_ids_i32,
    GM_ADDR norm_w_f32,
    GM_ADDR masked_w_bf16,   // Optional [T, K] BF16 or F16 (written if non-null)
    int64_t T64,
    int64_t E64,
    int64_t K64,
    int64_t first_exp64,
    int64_t last_exp64,
    uint64_t scale_bits)     // low 32b = scale f32 bits; bit 32 = logits_is_f16; bit 33 = mw_is_f16
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t E = static_cast<int32_t>(E64);
    const int32_t K = static_cast<int32_t>(K64);
    const int32_t first_exp = static_cast<int32_t>(first_exp64);
    const int32_t last_exp = static_cast<int32_t>(last_exp64);
    const bool do_mask = (masked_w_bf16 != nullptr);
    const bool logits_is_f16 = ((scale_bits >> 32) & 1ULL) != 0ULL;
    const bool mw_is_f16 = ((scale_bits >> 33) & 1ULL) != 0ULL;
    union { uint32_t u; float f; } sc_cvt;
    sc_cvt.u = static_cast<uint32_t>(scale_bits & 0xFFFFFFFFULL);
    const float scale = sc_cvt.f;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0 || E <= 0 || E > 512 || K <= 0 || K > 8) {
        return;
    }

    constexpr int32_t MAX_E = 512;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_x, buf_xf16, buf_bias, buf_tmp, buf_scores, buf_choice, buf_red, buf_work, buf_ids, buf_w, buf_mw, buf_mwf;
    pipe.InitBuffer(buf_x, MAX_E * sizeof(float));
    pipe.InitBuffer(buf_xf16, MAX_E * sizeof(half));
    pipe.InitBuffer(buf_bias, MAX_E * sizeof(float));
    pipe.InitBuffer(buf_tmp, MAX_E * sizeof(float));
    pipe.InitBuffer(buf_scores, MAX_E * sizeof(float));
    pipe.InitBuffer(buf_choice, MAX_E * sizeof(float));
    pipe.InitBuffer(buf_red, 32);
    pipe.InitBuffer(buf_work, 512);
    pipe.InitBuffer(buf_ids, 32);
    pipe.InitBuffer(buf_w, 32);
    pipe.InitBuffer(buf_mw, 32);
    pipe.InitBuffer(buf_mwf, 64);

    LocalTensor<float> x_f32 = buf_x.Get<float>();
    LocalTensor<half> x_f16 = buf_xf16.Get<half>();
    LocalTensor<float> bias_f32 = buf_bias.Get<float>();
    LocalTensor<float> tmp = buf_tmp.Get<float>();
    LocalTensor<float> scores = buf_scores.Get<float>();
    LocalTensor<float> choice = buf_choice.Get<float>();
    LocalTensor<float> red_dst = buf_red.Get<float>();
    LocalTensor<float> red_work = buf_work.Get<float>();
    LocalTensor<int32_t> out_ids = buf_ids.Get<int32_t>();
    LocalTensor<float> out_w = buf_w.Get<float>();
    LocalTensor<uint16_t> out_mw = buf_mw.Get<uint16_t>();
    LocalTensor<half> out_mw_f16 = buf_mw.Get<half>();
    LocalTensor<float> out_mw_f32 = buf_mwf.Get<float>();

    GlobalTensor<float> g_logits, g_bias, g_w;
    GlobalTensor<half> g_logits_f16, g_mw_f16;
    GlobalTensor<int32_t> g_ids;
    GlobalTensor<uint16_t> g_mw;
    if (logits_is_f16) {
        g_logits_f16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(logits_f32), (int64_t)T * E);
    } else {
        g_logits.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logits_f32), (int64_t)T * E);
    }
    g_bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gate_bias_f32), E);
    g_ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_i32), (int64_t)T * K);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(norm_w_f32), (int64_t)T * K);
    if (do_mask) {
        if (mw_is_f16) {
            g_mw_f16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(masked_w_bf16), (int64_t)T * K);
        } else {
            g_mw.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(masked_w_bf16), (int64_t)T * K);
        }
    }

    DataCopy(bias_f32, g_bias, E);
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams copy_out{1, static_cast<uint32_t>(K * sizeof(int32_t)), 0, 0, 0};
    DataCopyExtParams copy_mw{1, static_cast<uint32_t>(K * sizeof(uint16_t)), 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        if (logits_is_f16) {
            DataCopy(x_f16, g_logits_f16[(int64_t)r * E], E);
            PipeBarrier<PIPE_ALL>();
            Cast(x_f32, x_f16, RoundMode::CAST_NONE, E);
            PipeBarrier<PIPE_V>();
        } else {
            DataCopy(x_f32, g_logits[(int64_t)r * E], E);
            PipeBarrier<PIPE_ALL>();
        }
        compute_glm_router_row_ub(
            x_f32, bias_f32, tmp, scores, choice, red_dst, red_work, out_ids, out_w, E, K, scale);
        if (do_mask) {
            if (mw_is_f16) {
                Duplicate(out_mw_f32, 0.0f, 16);
                PipeBarrier<PIPE_ALL>();
                for (int32_t j = 0; j < K; ++j) {
                    int32_t eid = out_ids.GetValue(j);
                    if (eid >= first_exp && eid < last_exp) {
                        out_mw_f32.SetValue(j, out_w.GetValue(j));
                    }
                }
                PipeBarrier<PIPE_ALL>();
                Cast(out_mw_f16, out_mw_f32, RoundMode::CAST_RINT, 16);
            } else {
                for (int32_t j = 0; j < K; ++j) {
                    int32_t eid = out_ids.GetValue(j);
                    if (eid >= first_exp && eid < last_exp) {
                        out_mw.SetValue(j, f32_to_bf16_rne(out_w.GetValue(j)));
                    } else {
                        out_mw.SetValue(j, static_cast<uint16_t>(0));
                    }
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_ids[(int64_t)r * K], out_ids, copy_out);
        if (norm_w_f32 != nullptr) {
            DataCopyPad(g_w[(int64_t)r * K], out_w, copy_out);
        }
        if (do_mask) {
            if (mw_is_f16) {
                DataCopyPad(g_mw_f16[(int64_t)r * K], out_mw_f16, copy_mw);
            } else {
                DataCopyPad(g_mw[(int64_t)r * K], out_mw, copy_mw);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 9: glm53_fused_router_pack_ep8_bf16
// ZeroSync EP8 pack before AllGather (E=256, K=8, H=6144, BF16 or FP16):
//   [x_2B(12288 B) | ids(32 B) | w_f32(32 B)] = 12352 B (64B-aligned!)
//   scale_bits: low 32b = scale f32 bits; bit 32 = logits_is_f16
// =============================================================================
extern "C" __global__ __aicore__ void glm53_fused_router_pack_ep8_bf16(
    GM_ADDR logits_f32,
    GM_ADDR gate_bias_f32,
    GM_ADDR x_bf16,
    GM_ADDR pack_out,
    int64_t T64,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const bool logits_is_f16 = ((scale_bits >> 32) & 1ULL) != 0ULL;
    union { uint32_t u; float f; } sc_cvt;
    sc_cvt.u = static_cast<uint32_t>(scale_bits & 0xFFFFFFFFULL);
    const float scale = sc_cvt.f;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0) {
        return;
    }

    constexpr int32_t E = 256;
    constexpr int32_t K = 8;
    constexpr int32_t H = 6144;
    constexpr int32_t PACK_BYTES = 12352; // 12288 + 32 + 32 = 193 * 64

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_x, buf_xf16, buf_bias, buf_tmp, buf_scores, buf_choice, buf_red, buf_work, buf_ids, buf_w;
    TBuf<TPosition::VECCALC> buf_row;
    pipe.InitBuffer(buf_x, E * sizeof(float));
    pipe.InitBuffer(buf_xf16, E * sizeof(half));
    pipe.InitBuffer(buf_bias, E * sizeof(float));
    pipe.InitBuffer(buf_tmp, E * sizeof(float));
    pipe.InitBuffer(buf_scores, E * sizeof(float));
    pipe.InitBuffer(buf_choice, E * sizeof(float));
    pipe.InitBuffer(buf_red, 32);
    pipe.InitBuffer(buf_work, 512);
    pipe.InitBuffer(buf_ids, 32);
    pipe.InitBuffer(buf_w, 32);
    pipe.InitBuffer(buf_row, PACK_BYTES);

    LocalTensor<float> x_f32 = buf_x.Get<float>();
    LocalTensor<half> x_f16 = buf_xf16.Get<half>();
    LocalTensor<float> bias_f32 = buf_bias.Get<float>();
    LocalTensor<float> tmp = buf_tmp.Get<float>();
    LocalTensor<float> scores = buf_scores.Get<float>();
    LocalTensor<float> choice = buf_choice.Get<float>();
    LocalTensor<float> red_dst = buf_red.Get<float>();
    LocalTensor<float> red_work = buf_work.Get<float>();
    LocalTensor<int32_t> out_ids = buf_ids.Get<int32_t>();
    LocalTensor<float> out_w = buf_w.Get<float>();
    LocalTensor<uint32_t> out_ids_u32 = buf_ids.Get<uint32_t>();
    LocalTensor<uint32_t> out_w_u32 = buf_w.Get<uint32_t>();
    LocalTensor<int8_t> row_ub = buf_row.Get<int8_t>();
    LocalTensor<uint32_t> row_u32 = buf_row.Get<uint32_t>();

    GlobalTensor<float> g_logits, g_bias;
    GlobalTensor<half> g_logits_f16;
    GlobalTensor<int8_t> g_x, g_out;
    if (logits_is_f16) {
        g_logits_f16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(logits_f32), (int64_t)T * E);
    } else {
        g_logits.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logits_f32), (int64_t)T * E);
    }
    g_bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gate_bias_f32), E);
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_bf16), (int64_t)T * (H * 2));
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(pack_out), (int64_t)T * PACK_BYTES);

    DataCopy(bias_f32, g_bias, E);
    PipeBarrier<PIPE_ALL>();

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        if (logits_is_f16) {
            DataCopy(x_f16, g_logits_f16[(int64_t)r * E], E);
            DataCopy(row_ub, g_x[(int64_t)r * (H * 2)], H * 2);
            PipeBarrier<PIPE_ALL>();
            Cast(x_f32, x_f16, RoundMode::CAST_NONE, E);
            PipeBarrier<PIPE_V>();
        } else {
            DataCopy(x_f32, g_logits[(int64_t)r * E], E);
            DataCopy(row_ub, g_x[(int64_t)r * (H * 2)], H * 2);
            PipeBarrier<PIPE_ALL>();
        }

        compute_glm_router_row_ub(
            x_f32, bias_f32, tmp, scores, choice, red_dst, red_work, out_ids, out_w, E, K, scale);

        // 12288 / 4 = 3072 u32 words
        for (int32_t j = 0; j < K; ++j) {
            row_u32.SetValue(3072 + j, out_ids_u32.GetValue(j));
            row_u32.SetValue(3080 + j, out_w_u32.GetValue(j));
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_out[(int64_t)r * PACK_BYTES], row_ub, PACK_BYTES);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 10: glm53_fused_unpack_mask_ep8_bf16
// ZeroSync EP8 unpack after AllGather:
//   pack_ep [T_ep, 12352] -> x_2B [T_ep, 6144], topk_ids [T_ep, 8], masked_w [T_ep, 8] (BF16 or F16)
//   bit 32 of first_exp64: mw_is_f16
// =============================================================================
extern "C" __global__ __aicore__ void glm53_fused_unpack_mask_ep8_bf16(
    GM_ADDR pack_ep,
    GM_ADDR x_bf16_ep,
    GM_ADDR topk_ids_ep,
    GM_ADDR masked_w_bf16,
    int64_t T_ep64,
    int64_t first_exp64,
    int64_t last_exp64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T_ep = static_cast<int32_t>(T_ep64);
    const bool mw_is_f16 = ((static_cast<uint64_t>(first_exp64) >> 32) & 1ULL) != 0ULL;
    const int32_t first_exp = static_cast<int32_t>(first_exp64 & 0xFFFFFFFFLL);
    const int32_t last_exp = static_cast<int32_t>(last_exp64);
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T_ep <= 0) {
        return;
    }

    constexpr int32_t H_BYTES = 12288;
    constexpr int32_t PACK_BYTES = 12352;
    constexpr int32_t K = 8;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_row, buf_ids, buf_mw, buf_mwf;
    pipe.InitBuffer(buf_row, PACK_BYTES);
    pipe.InitBuffer(buf_ids, 32);
    pipe.InitBuffer(buf_mw, 32);
    pipe.InitBuffer(buf_mwf, 64);

    LocalTensor<int8_t> row_ub = buf_row.Get<int8_t>();
    LocalTensor<uint32_t> row_u32 = buf_row.Get<uint32_t>();
    LocalTensor<float> row_f32 = buf_row.Get<float>();
    LocalTensor<int32_t> ids_ub = buf_ids.Get<int32_t>();
    LocalTensor<uint16_t> mw_ub = buf_mw.Get<uint16_t>();
    LocalTensor<half> mw_f16 = buf_mw.Get<half>();
    LocalTensor<float> mw_f32 = buf_mwf.Get<float>();

    GlobalTensor<int8_t> g_pack, g_x;
    GlobalTensor<int32_t> g_ids;
    GlobalTensor<uint16_t> g_mw;
    GlobalTensor<half> g_mw_f16;
    g_pack.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(pack_ep), (int64_t)T_ep * PACK_BYTES);
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_bf16_ep), (int64_t)T_ep * H_BYTES);
    g_ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_ep), (int64_t)T_ep * K);
    if (mw_is_f16) {
        g_mw_f16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(masked_w_bf16), (int64_t)T_ep * K);
    } else {
        g_mw.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(masked_w_bf16), (int64_t)T_ep * K);
    }

    DataCopyExtParams ids_out{1, 32, 0, 0, 0};
    DataCopyExtParams mw_out{1, 16, 0, 0, 0};

    for (int32_t r = blk_idx; r < T_ep; r += blk_dim) {
        DataCopy(row_ub, g_pack[(int64_t)r * PACK_BYTES], PACK_BYTES);
        PipeBarrier<PIPE_ALL>();

        DataCopy(g_x[(int64_t)r * H_BYTES], row_ub, H_BYTES);

        if (mw_is_f16) {
            Duplicate(mw_f32, 0.0f, 16);
            PipeBarrier<PIPE_ALL>();
            for (int32_t j = 0; j < K; ++j) {
                int32_t eid = static_cast<int32_t>(row_u32.GetValue(3072 + j));
                ids_ub.SetValue(j, eid);
                if (eid >= first_exp && eid < last_exp) {
                    mw_f32.SetValue(j, row_f32.GetValue(3080 + j));
                }
            }
            PipeBarrier<PIPE_ALL>();
            Cast(mw_f16, mw_f32, RoundMode::CAST_RINT, 16);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(g_ids[(int64_t)r * K], ids_ub, ids_out);
            DataCopyPad(g_mw_f16[(int64_t)r * K], mw_f16, mw_out);
        } else {
            for (int32_t j = 0; j < K; ++j) {
                int32_t eid = static_cast<int32_t>(row_u32.GetValue(3072 + j));
                ids_ub.SetValue(j, eid);
                if (eid >= first_exp && eid < last_exp) {
                    float w = row_f32.GetValue(3080 + j);
                    mw_ub.SetValue(j, f32_to_bf16_rne(w));
                } else {
                    mw_ub.SetValue(j, static_cast<uint16_t>(0));
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(g_ids[(int64_t)r * K], ids_ub, ids_out);
            DataCopyPad(g_mw[(int64_t)r * K], mw_ub, mw_out);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 11: glm53_fused_cast_f32_argmax (Vocab-Parallel LM Head)
// Single-pass BF16 -> F32 + exact local Top-1 argmax for V_local (19360 or 38720).
// =============================================================================
extern "C" __global__ __aicore__ void glm53_fused_cast_f32_argmax(
    GM_ADDR logits_bf16,
    GM_ADDR logits_f32_out,
    GM_ADDR top1_val_out,
    GM_ADDR top1_idx_out,
    int64_t T64,
    int64_t V64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t V = static_cast<int32_t>(V64);
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0 || V <= 0) {
        return;
    }

    constexpr int32_t CHUNK = 4096;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_bf, buf_f, buf_work, buf_red, buf_val, buf_idx;
    pipe.InitBuffer(buf_bf, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_f, CHUNK * sizeof(float));
    pipe.InitBuffer(buf_work, 1024);
    pipe.InitBuffer(buf_red, 32);
    pipe.InitBuffer(buf_val, 32);
    pipe.InitBuffer(buf_idx, 32);

    LocalTensor<bfloat16_t> u_bf = buf_bf.Get<bfloat16_t>();
    LocalTensor<float> u_f = buf_f.Get<float>();
    LocalTensor<float> u_work = buf_work.Get<float>();
    LocalTensor<float> u_red = buf_red.Get<float>();
    LocalTensor<uint32_t> u_red_u32 = buf_red.Get<uint32_t>();
    LocalTensor<float> u_val = buf_val.Get<float>();
    LocalTensor<int32_t> u_idx = buf_idx.Get<int32_t>();

    GlobalTensor<bfloat16_t> g_in;
    GlobalTensor<float> g_out, g_val;
    GlobalTensor<int32_t> g_idx;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits_bf16), (int64_t)T * V);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logits_f32_out), (int64_t)T * V);
    g_val.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(top1_val_out), T);
    g_idx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(top1_idx_out), T);

    DataCopyExtParams sc_out{1, 4, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        float best_val = -3.4028234e38f;
        int32_t best_idx = 0;

        for (int32_t off = 0; off < V; off += CHUNK) {
            int32_t cur = V - off;
            if (cur > CHUNK) cur = CHUNK;
            DataCopy(u_bf, g_in[(int64_t)r * V + off], cur);
            PipeBarrier<PIPE_ALL>();
            Cast(u_f, u_bf, RoundMode::CAST_NONE, cur);
            PipeBarrier<PIPE_V>();
            DataCopy(g_out[(int64_t)r * V + off], u_f, cur);
            ReduceMax(u_red, u_f, u_work, cur, true);
            PipeBarrier<PIPE_ALL>();
            float cv = u_red.GetValue(0);
            int32_t ci = static_cast<int32_t>(u_red_u32.GetValue(1));
            if (cv > best_val) {
                best_val = cv;
                best_idx = off + ci;
            }
        }

        u_val.SetValue(0, best_val);
        u_idx.SetValue(0, best_idx);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_val[r], u_val, sc_out);
        DataCopyPad(g_idx[r], u_idx, sc_out);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 12: glm53_fused_mtp_eh_norm_cat
// Layer 78 MTP entry: cat(RMSNorm(embed, enorm, eps), RMSNorm(hidden, hnorm, eps))
//   [T, 6144] + [T, 6144] -> [T, 12288] BF16 in ONE AIV pass!
// =============================================================================
extern "C" __global__ __aicore__ void glm53_fused_mtp_eh_norm_cat(
    GM_ADDR embed_bf16,
    GM_ADDR enorm_bf16,
    GM_ADDR hidden_bf16,
    GM_ADDR hnorm_bf16,
    GM_ADDR out_cat_bf16,
    int64_t T64,
    uint64_t eps_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    union { uint32_t u; float f; } eps_cvt;
    eps_cvt.u = static_cast<uint32_t>(eps_bits);
    const float eps = eps_cvt.f;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0) {
        return;
    }

    constexpr int32_t D = 6144;
    constexpr float INV_D = 1.0f / 6144.0f;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_xbf, buf_gbf, buf_xf, buf_egf, buf_hgf, buf_tmp, buf_work, buf_sc;
    pipe.InitBuffer(buf_xbf, D * sizeof(bfloat16_t));  // 12 KB
    pipe.InitBuffer(buf_gbf, D * sizeof(bfloat16_t));  // 12 KB
    pipe.InitBuffer(buf_xf, D * sizeof(float));        // 24 KB
    pipe.InitBuffer(buf_egf, D * sizeof(float));       // 24 KB
    pipe.InitBuffer(buf_hgf, D * sizeof(float));       // 24 KB
    pipe.InitBuffer(buf_tmp, D * sizeof(float));       // 24 KB
    pipe.InitBuffer(buf_work, 1024);                   // 1 KB
    pipe.InitBuffer(buf_sc, 32);                       // Total ~121 KB

    LocalTensor<bfloat16_t> u_xbf = buf_xbf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> u_gbf = buf_gbf.Get<bfloat16_t>();
    LocalTensor<float> u_xf = buf_xf.Get<float>();
    LocalTensor<float> u_egf = buf_egf.Get<float>();
    LocalTensor<float> u_hgf = buf_hgf.Get<float>();
    LocalTensor<float> u_tmp = buf_tmp.Get<float>();
    LocalTensor<float> u_work = buf_work.Get<float>();
    LocalTensor<float> u_sc = buf_sc.Get<float>();

    GlobalTensor<bfloat16_t> g_emb, g_en, g_hid, g_hn, g_out;
    g_emb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(embed_bf16), (int64_t)T * D);
    g_en.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(enorm_bf16), D);
    g_hid.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden_bf16), (int64_t)T * D);
    g_hn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hnorm_bf16), D);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_cat_bf16), (int64_t)T * (2 * D));

    DataCopy(u_gbf, g_en, D);
    PipeBarrier<PIPE_ALL>();
    Cast(u_egf, u_gbf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_ALL>();
    DataCopy(u_gbf, g_hn, D);
    PipeBarrier<PIPE_ALL>();
    Cast(u_hgf, u_gbf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_ALL>();

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        // First half: enorm(embed) -> out[r, 0..6144)
        DataCopy(u_xbf, g_emb[(int64_t)r * D], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_xbf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Mul(u_tmp, u_xf, u_xf, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_tmp, u_work, D);
        PipeBarrier<PIPE_ALL>();
        float inv_e = 1.0f / vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * INV_D + eps);
        Muls(u_xf, u_xf, inv_e, D);
        PipeBarrier<PIPE_V>();
        Mul(u_xf, u_xf, u_egf, D);
        PipeBarrier<PIPE_V>();
        Cast(u_xbf, u_xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_out[(int64_t)r * (2 * D)], u_xbf, D);
        PipeBarrier<PIPE_ALL>();

        // Second half: hnorm(hidden) -> out[r, 6144..12288)
        DataCopy(u_xbf, g_hid[(int64_t)r * D], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_xbf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Mul(u_tmp, u_xf, u_xf, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_tmp, u_work, D);
        PipeBarrier<PIPE_ALL>();
        float inv_h = 1.0f / vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * INV_D + eps);
        Muls(u_xf, u_xf, inv_h, D);
        PipeBarrier<PIPE_V>();
        Mul(u_xf, u_xf, u_hgf, D);
        PipeBarrier<PIPE_V>();
        Cast(u_xbf, u_xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_out[(int64_t)r * (2 * D) + D], u_xbf, D);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 13: glm53_fill_dense_sparse_indices
// On-NPU fill of dense causal sparse_indices [T, topk] (topk <= 4096, multiple of 8):
//   out[r, j] = (j <= pos[r]) ? j : -1
// Eliminates CPU allocation + up to 2 MiB H2D upload per decode step when S <= 2048!
// Runs inside AclGraph with only a tiny [T] I32 `pos_i32` input!
// =============================================================================
extern "C" __global__ __aicore__ void glm53_fill_dense_sparse_indices(
    GM_ADDR pos_i32,     // [T] I32
    GM_ADDR out_i32,     // [T, topk] I32
    int64_t T64,
    int64_t topk64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t topk = static_cast<int32_t>(topk64);
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0 || topk <= 0 || topk > 4096) {
        return;
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_iota, buf_row, buf_pos;
    pipe.InitBuffer(buf_iota, 4096 * sizeof(int32_t)); // 16 KB
    pipe.InitBuffer(buf_row, 4096 * sizeof(int32_t));  // 16 KB
    pipe.InitBuffer(buf_pos, 32);

    LocalTensor<int32_t> u_iota = buf_iota.Get<int32_t>();
    LocalTensor<int32_t> u_row = buf_row.Get<int32_t>();
    LocalTensor<int32_t> u_pos = buf_pos.Get<int32_t>();

    GlobalTensor<int32_t> g_pos, g_out;
    g_pos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_i32), T);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_i32), (int64_t)T * topk);

    // Pre-build [0, 1, 2, ..., topk-1] once per AIV core
    for (int32_t j = 0; j < topk; ++j) {
        u_iota.SetValue(j, j);
    }
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams pos_in{1, 4, 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_zero_i32{false, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        DataCopyPad(u_pos, g_pos[r], pos_in, pad_zero_i32);
        PipeBarrier<PIPE_ALL>();
        int32_t p = u_pos.GetValue(0);
        int32_t n_valid = p + 1;
        if (n_valid < 0) n_valid = 0;
        if (n_valid > topk) n_valid = topk;

        Adds(u_row, u_iota, static_cast<int32_t>(0), topk);
        PipeBarrier<PIPE_ALL>();

        int32_t aligned = (n_valid + 7) & ~7;
        if (aligned > topk) aligned = topk;
        for (int32_t j = n_valid; j < aligned; ++j) {
            u_row.SetValue(j, -1);
        }
        PipeBarrier<PIPE_ALL>();
        if (aligned < topk) {
            Duplicate(u_row[aligned], static_cast<int32_t>(-1), topk - aligned);
            PipeBarrier<PIPE_ALL>();
        }
        DataCopy(g_out[(int64_t)r * topk], u_row, topk);
        PipeBarrier<PIPE_ALL>();
    }
}
