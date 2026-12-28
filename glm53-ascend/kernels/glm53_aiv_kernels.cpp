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
#include "../../ascend_kernels/qli_q_prep.h"
#include "../../ascend_kernels/lm_head.h"
#include "../../ascend_kernels/router_topk.h"

using namespace AscendC;

namespace {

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


// Only for the power-of-two key dimensions 512 and 128. Preserve
// the scalar reciprocal so the FP32 normalization rounds identically.
__aicore__ inline float key_inv_std(LocalTensor<float> sum, float inv_d, float eps) {
    PipeBarrier<PIPE_V>();
    Muls(sum, sum, inv_d, 8);
    PipeBarrier<PIPE_V>();
    Adds(sum, sum, eps, 8);
    PipeBarrier<PIPE_V>();
    Sqrt(sum, sum, 8);
    PipeBarrier<PIPE_ALL>();
    return 1.0f / sum.GetValue(0);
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
// Once the vector cast is ready the DMA store and the next vector
// operation can read the same buffer. Each row drains both before reuse.
template <bool Fixed>
__aicore__ inline void before_norm_store(event_t store_event) {
    if constexpr (Fixed) {
        SetFlag<HardEvent::V_MTE3>(store_event);
        WaitFlag<HardEvent::V_MTE3>(store_event);
        PipeBarrier<PIPE_V>();
    } else {
        PipeBarrier<PIPE_ALL>();
    }
}

template <bool Fixed>
__aicore__ inline void add_norm_quant(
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
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = Fixed ? 6144 : static_cast<int32_t>(D64);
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
    TBuf<TPosition::VECCALC> gamma;
    TBuf<TPosition::VECCALC> buf_xbf, buf_dbf, buf_xf, buf_gf, buf_tmp, buf_f16, buf_i8, buf_work, buf_sc;
    if constexpr (Fixed) pipe.InitBuffer(gamma, MAX_D * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_xbf, MAX_D * sizeof(bfloat16_t));  // 12 KB
    pipe.InitBuffer(buf_dbf, MAX_D * sizeof(bfloat16_t));  // 12 KB (aliased as half when delta/y is F16)
    pipe.InitBuffer(buf_xf, MAX_D * sizeof(float));        // 24 KB
    pipe.InitBuffer(buf_gf, MAX_D * sizeof(float));        // 24 KB
    pipe.InitBuffer(buf_tmp, MAX_D * sizeof(float));       // 24 KB (aliased as int32_t)
    pipe.InitBuffer(buf_f16, MAX_D * sizeof(half));        // 12 KB
    pipe.InitBuffer(buf_i8, MAX_D * sizeof(int8_t));       // 6 KB
    pipe.InitBuffer(buf_work, 1024);                       // 1 KB
    pipe.InitBuffer(buf_sc, 32);                           // 32 B (total under 128 KiB)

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

    event_t store_event{};
    if constexpr (Fixed) {
        // Fetch gamma alongside the two inputs of the first row.
        DataCopy(gamma.Get<bfloat16_t>(), g_g, D);
        store_event = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
        if (do_quant) SetDeqScale(static_cast<half>(1.0f));
    } else {
        DataCopy(u_dbf, g_g, D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_gf, u_dbf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_ALL>();
    }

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
        if constexpr (Fixed) {
            if (r == blk_idx) Cast(u_gf, gamma.Get<bfloat16_t>(), RoundMode::CAST_NONE, D);
        }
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
        before_norm_store<Fixed>(store_event);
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
            before_norm_store<Fixed>(store_event);
            DataCopy(g_yf16[(int64_t)r * D], u_df16, D);
        } else {
            Cast(u_dbf, u_xf, RoundMode::CAST_RINT, D);
            before_norm_store<Fixed>(store_event);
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
            if constexpr (Fixed) {
                // The quantized integers are in [-127,127]. The unit
                // dequantization scale converts them exactly to half.
                Cast(u_f16, u_i32, RoundMode::CAST_NONE, D);
            } else {
                Cast(u_xf, u_i32, RoundMode::CAST_NONE, D);
                PipeBarrier<PIPE_V>();
                Cast(u_f16, u_xf, RoundMode::CAST_NONE, D);
            }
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
    add_norm_quant<false>(res_in_bf16, delta_bf16, gamma_bf16, res_out_bf16, y_bf16_out,
                          y_i8_out, y_sc_out, T64, D64, do_quant64, eps_bits);
}

extern "C" __global__ __aicore__ void glm53_add_norm_6144(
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
    if (D64 != 6144) return;
    add_norm_quant<true>(res_in_bf16, delta_bf16, gamma_bf16, res_out_bf16, y_bf16_out,
                          y_i8_out, y_sc_out, T64, D64, do_quant64, eps_bits);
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
    TBuf<TPosition::VECCALC> buf_cos, buf_sin, buf_rin, buf_rout, buf_e, buf_o, buf_product, buf_pairs;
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
    pipe.InitBuffer(buf_product, 64 * sizeof(float));
    pipe.InitBuffer(buf_pairs, 32 * sizeof(int32_t));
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
    auto product = buf_product.Get<float>();
    auto pairs = buf_pairs.Get<int32_t>();
    CreateVecIndex(pairs, int32_t(0), 32);
    PipeBarrier<PIPE_V>();
    ShiftLeft(pairs, pairs, int32_t(3), 32);
    auto offsets = pairs.ReinterpretCast<uint32_t>();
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
        const float inv_rms = key_inv_std(u_sc, INV_512, eps);

        Muls(u_xf, u_xf, inv_rms, KV_LORA);
        PipeBarrier<PIPE_V>();
        Mul(u_xf, u_xf, u_gf, KV_LORA);
        PipeBarrier<PIPE_V>();
        Cast(u_xbf, u_xf, RoundMode::CAST_RINT, KV_LORA);

        // 2. Interleaved RoPE on unnormalized [512..576)
        ominix_qli::glm_rotate(u_rout, u_rin, u_cos, u_sin, offsets, u_e, u_o, product, 1);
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

    // Tile adjacent heads within a token. Reuse the trig tables and
    // strided DMAs without reducing parallelism at decode batch sizes.
    constexpr int32_t MAX_HEADS = 16;
    int32_t tile = 1;
    while (tile < MAX_HEADS && tile < H && 2 * tile * blk_dim <= total_heads) {
        tile *= 2;
    }
    const int32_t groups = (H + tile - 1) / tile;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_nope, buf_r_bf, buf_rin, buf_rout, buf_trig, buf_evenodd, buf_tmp, buf_idx;
    pipe.InitBuffer(buf_nope, MAX_HEADS * 576 * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_r_bf, MAX_HEADS * 64 * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_rin, MAX_HEADS * 64 * sizeof(float));
    pipe.InitBuffer(buf_rout, MAX_HEADS * 64 * sizeof(float));
    pipe.InitBuffer(buf_trig, 64 * sizeof(float));
    pipe.InitBuffer(buf_evenodd, MAX_HEADS * 64 * sizeof(float));
    pipe.InitBuffer(buf_tmp, MAX_HEADS * 64 * sizeof(float));
    pipe.InitBuffer(buf_idx, MAX_HEADS * 32 * sizeof(int32_t));

    auto u_out = buf_nope.Get<bfloat16_t>(), u_rbf = buf_r_bf.Get<bfloat16_t>();
    auto rin = buf_rin.Get<float>(), rout = buf_rout.Get<float>();
    auto cos = buf_trig.Get<float>(), sin = cos[32];
    auto even = buf_evenodd.Get<float>(), odd = even[MAX_HEADS * 32];
    auto tmp = buf_tmp.Get<float>();
    auto idx = buf_idx.Get<int32_t>();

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

    CreateVecIndex(idx, int32_t(0), tile * 32);
    PipeBarrier<PIPE_V>();
    ShiftLeft(idx, idx, int32_t(3), tile * 32);
    auto offsets = idx.ReinterpretCast<uint32_t>();
    for (int32_t job = blk_idx; job < T * groups; job += blk_dim) {
        const int32_t t = job / groups;
        const int32_t h = (job - t * groups) * tile;
        const uint16_t n = static_cast<uint16_t>(H - h < tile ? H - h : tile);
        const int64_t start = static_cast<int64_t>(t) * H + h;
        DataCopy(cos, g_cos[t * 32], 32);
        DataCopy(sin, g_sin[t * 32], 32);
        DataCopy(u_rbf, g_raw[start * 256 + 192], DataCopyParams{n, 4, 12, 0});
        if (do_concat) {
            DataCopy(u_out, g_nope[start * 512], DataCopyParams{n, 32, 0, 4});
        } else if (write_nope_htd) {
            DataCopy(u_out, g_raw[start * 256], DataCopyParams{n, 12, 4, 0});
        }
        PipeBarrier<PIPE_ALL>();
        Cast(rin, u_rbf, RoundMode::CAST_NONE, n * 64);
        PipeBarrier<PIPE_V>();
        ominix_qli::glm_rotate(rout, rin, cos, sin, offsets, even, odd, tmp, n);
        if (do_concat) {
            Cast(u_out[512], rout, RoundMode::CAST_RINT, 64, n, UnaryRepeatParams{1, 1, 36, 8});
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_out[start * 576], u_out, n * 576);
        } else {
            Cast(u_rbf, rout, RoundMode::CAST_RINT, n * 64);
            PipeBarrier<PIPE_ALL>();
            if (write_nope_htd) {
                // Destination stride is in bytes. Long contexts can exceed
                // the 16-bit block limit of the regular DataCopy form.
                DataCopyExtParams cp{n, 384, 0, static_cast<uint32_t>(T - 1) * 384, 0};
                DataCopyPad(g_nope[(static_cast<int64_t>(h) * T + t) * 192], u_out, cp);
            }
            DataCopy(g_out[start * 64], u_rbf, n * 64);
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
    TBuf<TPosition::VECCALC> buf_cos, buf_sin, buf_rout, buf_e, buf_o, buf_product, buf_pairs;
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
    pipe.InitBuffer(buf_product, 64 * sizeof(float));
    pipe.InitBuffer(buf_pairs, 32 * sizeof(int32_t));
    pipe.InitBuffer(buf_work, 256);
    pipe.InitBuffer(buf_sc, 32);
    pipe.InitBuffer(buf_sc16, 32);
    pipe.InitBuffer(buf_slot, 32);

    LocalTensor<float> u_w = buf_w.Get<float>();
    LocalTensor<float> u_b = buf_b.Get<float>();
    LocalTensor<bfloat16_t> u_xbf = buf_xbf.Get<bfloat16_t>();
    LocalTensor<float> u_xf = buf_xf.Get<float>();
    LocalTensor<float> u_tmp = buf_tmp.Get<float>();
    LocalTensor<half> u_f16 = buf_f16.Get<half>();
    LocalTensor<int8_t> u_i8 = buf_i8.Get<int8_t>();
    LocalTensor<float> u_cos = buf_cos.Get<float>();
    LocalTensor<float> u_sin = buf_sin.Get<float>();
    LocalTensor<float> u_rout = buf_rout.Get<float>();
    LocalTensor<float> u_e = buf_e.Get<float>();
    LocalTensor<float> u_o = buf_o.Get<float>();
    auto product = buf_product.Get<float>();
    auto pairs = buf_pairs.Get<int32_t>();
    CreateVecIndex(pairs, int32_t(0), 32);
    PipeBarrier<PIPE_V>();
    ShiftLeft(pairs, pairs, int32_t(3), 32);
    auto offsets = pairs.ReinterpretCast<uint32_t>();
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
        const float inv_std = key_inv_std(u_sc, INV_D, eps);

        Muls(u_xf, u_xf, inv_std, D);
        PipeBarrier<PIPE_V>();
        Mul(u_xf, u_xf, u_w, D);
        PipeBarrier<PIPE_V>();
        Add(u_xf, u_xf, u_b, D);
        PipeBarrier<PIPE_V>();
        Cast(u_xbf, u_xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_V>();
        Cast(u_xf, u_xbf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        // 2. Interleaved RoPE on FIRST 64 dims [0..64)
        ominix_qli::glm_rotate(u_rout, u_xf, u_cos, u_sin, offsets, u_e, u_o, product, 1);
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
        Cast(u_xf, u_xf, RoundMode::CAST_RINT, D);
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
    ominix_qli::prepare_queries<true>(iq_bf16, cos32_f32, sin32_f32, iw_bf16,
        iq_i8_out, iq_sc_f16_out, iw_f16_out, T64, pad64, iw_scale_bits);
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
    ominix_router::route<ominix_router::GLM>(
        logits_f32, gate_bias_f32, topk_ids_i32, norm_w_f32, masked_w_bf16,
        T64, E64, K64, first_exp64, last_exp64, scale_bits);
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
    ominix_router::pack<12288, 12352, 256, 8, false, ominix_router::GLM>(
        logits_f32, gate_bias_f32, x_bf16, nullptr, pack_out, T64, scale_bits);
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
    ominix_router::unpack<12288, 12352, 8, false, ominix_router::GLM>(
        pack_ep, x_bf16_ep, nullptr, topk_ids_ep, masked_w_bf16, T_ep64, first_exp64, last_exp64);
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

    constexpr int32_t CHUNK = 16384;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_bf, buf_f, buf_work, buf_red, buf_val, buf_idx;
    pipe.InitBuffer(buf_bf, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_f, CHUNK * sizeof(float));
    pipe.InitBuffer(buf_work, 4096);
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

    DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, static_cast<bfloat16_t>(0)};
    DataCopyExtParams sc_out{1, 4, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        float best_val = -__builtin_inff();
        int32_t best_idx = 0;

        for (int32_t off = 0; off < V; off += CHUNK) {
            int32_t cur = V - off;
            if (cur > CHUNK) cur = CHUNK;
            DataCopyExtParams read{1, static_cast<uint32_t>(cur * 2), 0, 0, 0};
            DataCopyPad(u_bf, g_in[(int64_t)r * V + off], read, pad);
            PipeBarrier<PIPE_ALL>();
            Cast(u_f, u_bf, RoundMode::CAST_NONE, cur);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams write{1, static_cast<uint32_t>(cur * 4), 0, 0, 0};
            DataCopyPad(g_out[(int64_t)r * V + off], u_f, write);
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
// On-NPU fill of dense causal sparse_indices [T, topk] (topk <= 4096):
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

    constexpr int32_t MAX_ROWS = 32;
    constexpr int32_t MAX_ELEMENTS = 32768;
    const int32_t stride = (topk + 7) & ~7;
    const int32_t capacity = MAX_ELEMENTS / stride;
    const int32_t target = (T + blk_dim - 1) / blk_dim;
    int32_t tile = target < capacity ? target : capacity;
    if (tile > MAX_ROWS) tile = MAX_ROWS;
    if (blk_idx * tile >= T) return;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_row, buf_pos, buf_iota;
    pipe.InitBuffer(buf_row, MAX_ELEMENTS * sizeof(int32_t));
    pipe.InitBuffer(buf_pos, MAX_ROWS * sizeof(int32_t));
    pipe.InitBuffer(buf_iota, 4096 * sizeof(int32_t));
    auto row = buf_row.Get<int32_t>();
    auto pos = buf_pos.Get<int32_t>();
    auto iota = buf_iota.Get<int32_t>();

    GlobalTensor<int32_t> g_pos, g_out;
    g_pos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_i32), T);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_i32), (int64_t)T * topk);
    if (tile > 1) CreateVecIndex(iota, int32_t(0), topk);
    for (int32_t t = blk_idx * tile; t < T; t += blk_dim * tile) {
        const int32_t rows = T - t < tile ? T - t : tile;
        DataCopyPad(pos, g_pos[t], DataCopyExtParams{1, uint32_t(rows * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Duplicate(row, int32_t(-1), rows * stride);
        PipeBarrier<PIPE_ALL>();
        // The last vector updates only the valid prefix, including a partial
        // block. The row stride is expressed in whole 32-byte blocks.
        for (int32_t j = 0; j < rows; ++j) {
            const int32_t p = pos.GetValue(j);
            if (p < 0) continue;
            const int32_t valid = p >= topk ? topk : p + 1;
            if (tile == 1) {
                CreateVecIndex(row, int32_t(0), valid);
            } else {
                Adds(row[j * stride], iota, int32_t(0), valid);
            }
        }
        PipeBarrier<PIPE_ALL>();
        if (stride == topk) {
            DataCopy(g_out[int64_t(t) * topk], row, rows * topk);
        } else {
            DataCopyPad(g_out[int64_t(t) * topk], row,
                        DataCopyExtParams{uint16_t(rows), uint32_t(topk * 4), 0, 0, 0});
        }
        PipeBarrier<PIPE_ALL>();
    }
}

#include "../../ascend_kernels/routed_swiglu.h"
extern "C" __global__ __aicore__ void glm53_routed_swiglu_f16(
    GM_ADDR src, GM_ADDR counts, GM_ADDR dst, int64_t capacity, int64_t experts) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ominix_moe::routed_swiglu<half, 2048, false>(src, counts, dst, capacity, experts);
}

#include "../../ascend_kernels/moe_dispatch.h"
extern "C" __global__ __aicore__ void glm53_expand_small_f16(
    GM_ADDR src, GM_ADDR ids, GM_ADDR expanded, GM_ADDR row_idx, GM_ADDR group_counts,
    GM_ADDR masked, int64_t rows, int64_t first, int64_t last) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (ids) {
        ominix_moe::expand<12288, 8, false, true>(
            src, ids, expanded, row_idx, group_counts, nullptr, rows, first, last);
    } else {
        ominix_moe::expand<12288, 8, true, true>(
            src, nullptr, expanded, row_idx, group_counts, masked, rows, first, last);
    }
}

// Top-1 only. Each row produces its score bits and local ID together.
extern "C" __global__ __aicore__ void glm53_top1_bf16(
    GM_ADDR logits, GM_ADDR out, int64_t rows, int64_t cols)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ominix::argmax_rows<20480>(logits, out, int(rows), int(cols));
}

#include "../../ascend_kernels/expert_pack.h"
#include "../../ascend_kernels/fp8_weights.h"

extern "C" __global__ __aicore__ void glm53_expert_pack(
    GM_ADDR w, GM_ADDR exp, GM_ADDR table, GM_ADDR out, GM_ADDR sc, int64_t batch, int64_t n, int64_t k) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ominix_int4::repack<false>(w, exp, table, out, sc, batch, n, k);
}

// Use the checkpoint's scale type. FP16 inputs only need a transpose.
// BF16 inputs retain the same conversion table as the host loader.
template<bool Convert>
__aicore__ inline void glm53_transpose_scales(
    GM_ADDR scales, GM_ADDR lookup, GM_ADDR out, int64_t matrices, int64_t n, int64_t k)
{
    constexpr int R = 64, C = 16, Tile = R * C;
    const int cols = k / 128;
    if (matrices <= 0 || n < R || n % R || k % 128 || cols < C || cols % C) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> lut, order, raw, tmp, offset;
    pipe.InitBuffer(order, Tile * 4);
    pipe.InitBuffer(raw, Tile * 2);
    pipe.InitBuffer(tmp, Tile * 4);
    auto indices = order.Get<uint32_t>();
    auto data = raw.Get<uint16_t>();
    GlobalTensor<uint16_t> weights, src, dst;
    GlobalTensor<uint32_t> perm;
    weights.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(lookup));
    perm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(lookup));
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(scales));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(out));
    DataCopy(indices, perm[1152], Tile);
    if constexpr (Convert) {
        pipe.InitBuffer(lut, 65536 * 2);
        pipe.InitBuffer(offset, Tile * 4);
        DataCopy(lut.Get<uint16_t>(), weights[2 * (1152 + Tile)], 65536);
    }
    const DataCopyParams read{R, 1, uint16_t(cols / 16 - 1), 0};
    const DataCopyParams write{C, 4, 0, uint16_t(n / 16 - 4)};
    const int nx = cols / C, ny = n / R;
    for (int t = GetBlockIdx(); t < matrices * nx * ny; t += GetBlockNum()) {
        const int row = t / nx % ny * R;
        const int col = t % nx * C;
        const int64_t matrix = int64_t(t / nx / ny) * n * cols;
        DataCopy(data, src[matrix + row * cols + col], read);
        PipeBarrier<PIPE_ALL>();
        if constexpr (Convert) {
            auto values = tmp.Get<float>();
            auto pos = offset.Get<int32_t>();
            auto mapping = lut.Get<uint16_t>();
            Cast(values, raw.Get<int16_t>(), RoundMode::CAST_NONE, Tile);
            PipeBarrier<PIPE_V>();
            Adds(values, values, 32768.f, Tile);
            PipeBarrier<PIPE_V>();
            Muls(values, values, 2.f, Tile);
            PipeBarrier<PIPE_V>();
            Cast(pos, values, RoundMode::CAST_RINT, Tile);
            PipeBarrier<PIPE_V>();
            Gather(data, mapping, offset.Get<uint32_t>(), 0u, Tile);
            PipeBarrier<PIPE_V>();
        }
        auto result = tmp.Get<uint16_t>();
        Gather(result, data, indices, 0u, Tile);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst[matrix + col * n + row], result, write);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void glm53_expert_scales(
    GM_ADDR, GM_ADDR scales, GM_ADDR lookup, GM_ADDR, GM_ADDR out,
    int64_t matrices, int64_t n, int64_t k)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    glm53_transpose_scales<true>(scales, lookup, out, matrices, n, k);
}

extern "C" __global__ __aicore__ void glm53_expert_scales_f16(
    GM_ADDR, GM_ADDR scales, GM_ADDR lookup, GM_ADDR, GM_ADDR out,
    int64_t matrices, int64_t n, int64_t k)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    glm53_transpose_scales<false>(scales, lookup, out, matrices, n, k);
}

extern "C" __global__ __aicore__ void fp8_to_i8(
    GM_ADDR data, GM_ADDR scales, GM_ADDR lookup, GM_ADDR dest_scales, int64_t rows, int64_t cols,
    int64_t group, int64_t first) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ominix_fp8::quantize(data, scales, lookup, dest_scales, rows, cols, group, first);
}
extern "C" __global__ __aicore__ void fp8_pack_nz(
    GM_ADDR src, GM_ADDR dst, int64_t rows, int64_t cols) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ominix_fp8::pack_bytes<1024, true>(src, dst, rows, cols);
}

extern "C" __global__ __aicore__ void bf16_pack_nz(
    GM_ADDR src, GM_ADDR dst, int64_t rows, int64_t cols) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ominix_fp8::pack_words<1024>(src, dst, rows, cols);
}

// Columns can run independently. Preserve route order, the FP32 sum, and
// the intervening FP16 rounding before adding the shared expert.
template <int Width>
__aicore__ inline void combine_add(GM_ADDR routed, GM_ADDR index, GM_ADDR prob, GM_ADDR shared,
                                   GM_ADDR output, int rows) {
    constexpr int H = 6144, K = 8, Tiles = H / Width;
    static_assert(H % Width == 0 && Width % 128 == 0);
    if (rows <= 0 || rows > 256)
        return;
    int lane = GetBlockIdx(), grid = GetBlockNum();
    TPipe pipe;
    TBuf<TPosition::VECCALC> ib, pb, fb, data_buf, sh_buf, x_buf, sum_buf;
    pipe.InitBuffer(ib, 32);
    pipe.InitBuffer(pb, 32);
    pipe.InitBuffer(fb, 32);
    pipe.InitBuffer(data_buf, K * Width * 2);
    pipe.InitBuffer(sh_buf, Width * 2);
    pipe.InitBuffer(x_buf, Width * 4);
    pipe.InitBuffer(sum_buf, Width * 4);
    auto ids = ib.Get<int32_t>();
    auto p = pb.Get<half>();
    auto weights = fb.Get<float>();
    auto data = data_buf.Get<half>();
    auto residual = sh_buf.Get<half>();
    auto x = x_buf.Get<float>();
    auto sum = sum_buf.Get<float>();
    GlobalTensor<half> src, probs, sh, dst;
    GlobalTensor<int32_t> route;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(routed));
    sh.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(shared));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(output));
    probs.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(prob));
    route.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index));
    for (int task = lane; task < rows * Tiles; task += grid) {
        int row = task / Tiles, col = (task % Tiles) * Width;
        DataCopy(ids, route[row * K], K);
        DataCopyPad(p, probs[row * K], DataCopyExtParams{1, K * 2, 0, 0, 0},
                    DataCopyPadExtParams<half>{false, 0, 0, 0});
        DataCopy(residual, sh[row * H + col], Width);
        PipeBarrier<PIPE_ALL>();
        Cast(weights, p, RoundMode::CAST_NONE, K);
        Duplicate(sum, 0.0f, Width);
        uint32_t mask = 0;
#pragma unroll
        for (int j = 0; j < K; j++) {
            const int idx = ids.GetValue(j);
            if (idx >= 0 && idx < rows * K) {
                DataCopy(data[j * Width], src[idx * H + col], Width);
                mask |= 1u << j;
            }
        }
        PipeBarrier<PIPE_ALL>();
#pragma unroll
        for (int j = 0; j < K; j++) {
            if (mask & (1u << j)) {
                Cast(x, data[j * Width], RoundMode::CAST_NONE, Width);
                PipeBarrier<PIPE_V>();
                Axpy(sum, x, weights.GetValue(j), Width);
                PipeBarrier<PIPE_V>();
            }
        }
        Cast(data, sum, RoundMode::CAST_RINT, Width);
        PipeBarrier<PIPE_V>();
        Add(data, data, residual, Width);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst[row * H + col], data, Width);
        if (task + grid < rows * Tiles)
            PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void glm53_restore_add(GM_ADDR routed, GM_ADDR index, GM_ADDR prob,
                                                        GM_ADDR shared, GM_ADDR output, int64_t rows,
                                                        int64_t width) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (width == 3072)
        combine_add<3072>(routed, index, prob, shared, output, rows);
    else if (width == 6144)
        combine_add<6144>(routed, index, prob, shared, output, rows);
}

// A single token selects eight distinct global experts. Each selected
// local expert therefore has exactly one row. Its compact row is the
// number of selected local IDs smaller than its own ID.
extern "C" __global__ __aicore__ void glm53_dispatch_one(GM_ADDR logits, GM_ADDR bias, GM_ADDR hidden,
                                                         GM_ADDR expanded, GM_ADDR indices,
                                                         GM_ADDR counts, GM_ADDR probabilities,
                                                         int64_t first, int64_t local, uint64_t bits) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int H = 6144, E = 256, K = 8;
    if (first < 0 || (local != 16 && local != 32) || first + local > E)
        return;
    TPipe pipe;
    ominix_router::Router<ominix_router::GLM, E, 1> router;
    router.init(pipe, logits, bias, E, 1ULL << 32);
    TBuf<TPosition::VECCALC> id_buf, wt_buf, out_buf, count_buf, row_buf;
    pipe.InitBuffer(id_buf, 32);
    pipe.InitBuffer(wt_buf, 32);
    pipe.InitBuffer(out_buf, 32);
    pipe.InitBuffer(count_buf, 36 * 8);
    pipe.InitBuffer(row_buf, H * 2);
    auto ids = id_buf.Get<int32_t>();
    auto weights = wt_buf.Get<float>();
    auto masked = out_buf.Get<half>();
    auto hist = count_buf.Get<int32_t>();
    auto row = row_buf.Get<half>();
    GlobalTensor<half> x, y, probs;
    GlobalTensor<int32_t> group, row_id;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(hidden));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(expanded));
    probs.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(probabilities));
    group.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(counts));
    row_id.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(indices));
    union {
        uint32_t u;
        float f;
    } scale;
    scale.u = static_cast<uint32_t>(bits);
    router.load(0, 1);
    DataCopy(row, x, H);
    Duplicate(hist, int32_t(0), 64);
    router.compute(1);
    router.topk(0, K, scale.f, ids, weights);
    uint64_t present = 0;
    int active = 0;
#pragma unroll
    for (int j = 0; j < K; ++j) {
        const int index = ids.GetValue(j) - first;
        if (index >= 0 && index < local) {
            present |= uint64_t(1) << index;
            hist.SetValue(index * 2, 1);
            ++active;
        } else {
            weights.SetValue(j, 0.0f);
        }
    }
    const int lane = GetBlockIdx();
    const int blocks = GetBlockNum();
    for (int i = lane; i < active; i += blocks)
        DataCopy(y[i * H], row, H);
    if (lane != 0)
        return;
#pragma unroll
    for (int j = 0; j < K; ++j) {
        const int index = ids.GetValue(j) - first;
        int pos = -1;
        if (index >= 0 && index < local)
            pos = GetBitCount<1>(present & ((uint64_t(1) << index) - 1));
        ids.SetValue(j, pos);
    }
    PipeBarrier<PIPE_ALL>();
    Cast(masked, weights, RoundMode::CAST_RINT, K);
    DataCopy(row_id, ids, K);
    if ((bits >> 32) & 1) {
        hist.SetValue(2 * local, int32_t(present));
        hist.SetValue(2 * local + 1, int32_t(present >> 32));
#pragma unroll
        for (int j = 2; j < 8; ++j) hist.SetValue(2 * local + j, 0);
        PipeBarrier<PIPE_ALL>();
        DataCopy(group, hist, (local + 4) * 2);
    } else {
        DataCopy(group, hist, local * 2);
    }
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(probs, masked, DataCopyExtParams{1, K * 2, 0, 0, 0});
}
