// =============================================================================
// dsv41_aiv_kernels.cpp — Standalone Ascend C (dav-c220-vec / Ascend 910B1)
//                         fused AIV kernels for DeepSeek-V4.1-Flash.
//
// Compiled directly by build.rs via:
//   ccec --cce-aicore-only --cce-aicore-arch=dav-c220-vec -O2 -x cce -std=c++17
//   ld.lld -m aicorelinux -Ttext=0 ... -static
// Embedded into the pure-Rust binary via include_bytes! and loaded onto AIV
// cores via aclrtBinaryLoadFromData(ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE) +
// aclrtLaunchKernelWithHostArgs (100% AclGraph-capturable, ZERO Python).
// =============================================================================

#include "kernel_operator.h"

using namespace AscendC;

namespace {

// Exact IEEE-754 float32 -> bfloat16 round-to-nearest-even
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

// Vectorized DeepSeek-V4.1 router core in UB:
//   softplus(x) = max(x,0) + ln(1 + exp(-|x|))
//   scores = sqrt(softplus(x))
//   choice = scores + bias
//   Top-K via hardware ReduceMax(..., calIndex=true) -> gather scores -> renorm * scale
__aicore__ inline void compute_router_row_ub(
    LocalTensor<bfloat16_t>& x_bf16,
    LocalTensor<float>& x_f32,
    LocalTensor<float>& bias_f32,
    LocalTensor<float>& tmp1,
    LocalTensor<float>& tmp2,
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
    Cast(x_f32, x_bf16, RoundMode::CAST_NONE, E);
    PipeBarrier<PIPE_V>();

    Maxs(tmp1, x_f32, 0.0f, E);
    Abs(tmp2, x_f32, E);
    PipeBarrier<PIPE_V>();
    Muls(tmp2, tmp2, -1.0f, E);
    PipeBarrier<PIPE_V>();
    Exp(tmp2, tmp2, E);
    PipeBarrier<PIPE_V>();
    Adds(tmp2, tmp2, 1.0f, E);
    PipeBarrier<PIPE_V>();
    Ln(tmp2, tmp2, E);
    PipeBarrier<PIPE_V>();
    Add(tmp1, tmp1, tmp2, E);
    PipeBarrier<PIPE_V>();

    Sqrt(scores, tmp1, E);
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

    float inv = (sum > 0.0f) ? (scale / sum) : 0.0f;
    for (int32_t j = 0; j < K; ++j) {
        out_w.SetValue(j, out_w.GetValue(j) * inv);
    }
}

} // namespace

// =============================================================================
// Kernel 1: dsv41_fused_router (standalone, for eager prefill AllToAllV)
// =============================================================================
extern "C" __global__ __aicore__ void dsv41_fused_router(
    GM_ADDR logits_bf16,
    GM_ADDR gate_bias_f32,
    GM_ADDR topk_ids_i32,
    GM_ADDR norm_w_f32,
    int64_t T64,
    int64_t E64,
    int64_t K64,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t E = static_cast<int32_t>(E64);
    const int32_t K = static_cast<int32_t>(K64);
    union { uint32_t u; float f; } sc_cvt;
    sc_cvt.u = static_cast<uint32_t>(scale_bits);
    const float scale = sc_cvt.f;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0 || E <= 0 || E > 512 || K <= 0 || K > 8) {
        return;
    }

    constexpr int32_t MAX_E = 512;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_bf16, buf_x, buf_bias, buf_tmp1, buf_tmp2;
    TBuf<TPosition::VECCALC> buf_scores, buf_choice, buf_red, buf_work, buf_ids, buf_w;

    pipe.InitBuffer(buf_bf16, MAX_E * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_x, MAX_E * sizeof(float));
    pipe.InitBuffer(buf_bias, MAX_E * sizeof(float));
    pipe.InitBuffer(buf_tmp1, MAX_E * sizeof(float));
    pipe.InitBuffer(buf_tmp2, MAX_E * sizeof(float));
    pipe.InitBuffer(buf_scores, MAX_E * sizeof(float));
    pipe.InitBuffer(buf_choice, MAX_E * sizeof(float));
    pipe.InitBuffer(buf_red, 32);
    pipe.InitBuffer(buf_work, 512);
    pipe.InitBuffer(buf_ids, 32);
    pipe.InitBuffer(buf_w, 32);

    LocalTensor<bfloat16_t> x_bf16 = buf_bf16.Get<bfloat16_t>();
    LocalTensor<float> x_f32 = buf_x.Get<float>();
    LocalTensor<float> bias_f32 = buf_bias.Get<float>();
    LocalTensor<float> tmp1 = buf_tmp1.Get<float>();
    LocalTensor<float> tmp2 = buf_tmp2.Get<float>();
    LocalTensor<float> scores = buf_scores.Get<float>();
    LocalTensor<float> choice = buf_choice.Get<float>();
    LocalTensor<float> red_dst = buf_red.Get<float>();
    LocalTensor<float> red_work = buf_work.Get<float>();
    LocalTensor<int32_t> out_ids = buf_ids.Get<int32_t>();
    LocalTensor<float> out_w = buf_w.Get<float>();

    GlobalTensor<bfloat16_t> g_logits;
    GlobalTensor<float> g_bias, g_w;
    GlobalTensor<int32_t> g_ids;
    g_logits.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits_bf16), T * E);
    g_bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gate_bias_f32), E);
    g_ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_i32), T * K);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(norm_w_f32), T * K);

    DataCopy(bias_f32, g_bias, E);
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams copy_out_params{1, static_cast<uint32_t>(K * sizeof(int32_t)), 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        DataCopy(x_bf16, g_logits[r * E], E);
        PipeBarrier<PIPE_ALL>();

        compute_router_row_ub(
            x_bf16, x_f32, bias_f32, tmp1, tmp2, scores, choice, red_dst, red_work, out_ids, out_w, E, K, scale);
        PipeBarrier<PIPE_ALL>();

        DataCopyPad(g_ids[r * K], out_ids, copy_out_params);
        DataCopyPad(g_w[r * K], out_w, copy_out_params);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 2: dsv41_fused_router_pack_ep8_i8
// Fuses ALL 11 ops before Target EP8 AllGather into ONE single AIV kernel!
// (router E=384,K=6 + 64B-aligned pack [x_i8(5120) | x_sc(4) | ids(24) | w(24) | pad(12)])
// Eliminates intermediate topk_ids & norm_w HBM round-trips completely!
// =============================================================================
extern "C" __global__ __aicore__ void dsv41_fused_router_pack_ep8_i8(
    GM_ADDR logits_bf16,
    GM_ADDR gate_bias_f32,
    GM_ADDR x_i8,
    GM_ADDR x_sc,
    GM_ADDR pack_out,
    int64_t T64,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    union { uint32_t u; float f; } sc_cvt;
    sc_cvt.u = static_cast<uint32_t>(scale_bits);
    const float scale = sc_cvt.f;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0) {
        return;
    }

    constexpr int32_t E = 384;
    constexpr int32_t K = 6;
    constexpr int32_t H = 5120;
    constexpr int32_t PACK_BYTES = 5184;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_bf16, buf_x, buf_bias, buf_tmp1, buf_tmp2;
    TBuf<TPosition::VECCALC> buf_scores, buf_choice, buf_red, buf_work, buf_ids, buf_w;
    TBuf<TPosition::VECCALC> buf_row, buf_sc;

    pipe.InitBuffer(buf_bf16, E * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_x, E * sizeof(float));
    pipe.InitBuffer(buf_bias, E * sizeof(float));
    pipe.InitBuffer(buf_tmp1, E * sizeof(float));
    pipe.InitBuffer(buf_tmp2, E * sizeof(float));
    pipe.InitBuffer(buf_scores, E * sizeof(float));
    pipe.InitBuffer(buf_choice, E * sizeof(float));
    pipe.InitBuffer(buf_red, 32);
    pipe.InitBuffer(buf_work, 512);
    pipe.InitBuffer(buf_ids, 32);
    pipe.InitBuffer(buf_w, 32);
    pipe.InitBuffer(buf_row, PACK_BYTES);
    pipe.InitBuffer(buf_sc, 32);

    LocalTensor<bfloat16_t> x_bf16 = buf_bf16.Get<bfloat16_t>();
    LocalTensor<float> x_f32 = buf_x.Get<float>();
    LocalTensor<float> bias_f32 = buf_bias.Get<float>();
    LocalTensor<float> tmp1 = buf_tmp1.Get<float>();
    LocalTensor<float> tmp2 = buf_tmp2.Get<float>();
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
    LocalTensor<uint32_t> sc_ub = buf_sc.Get<uint32_t>();

    GlobalTensor<bfloat16_t> g_logits;
    GlobalTensor<float> g_bias;
    GlobalTensor<int8_t> g_x, g_out;
    GlobalTensor<uint32_t> g_sc;
    g_logits.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits_bf16), T * E);
    g_bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gate_bias_f32), E);
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_i8), T * H);
    g_sc.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(x_sc), T);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(pack_out), T * PACK_BYTES);

    DataCopy(bias_f32, g_bias, E);
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams sc_in{1, 4, 0, 0, 0};
    DataCopyPadExtParams<uint32_t> pad_zero{false, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        // Load logits, x_i8[5120], and x_sc[4] into UB simultaneously
        DataCopy(x_bf16, g_logits[r * E], E);
        DataCopy(row_ub, g_x[r * H], H);
        DataCopyPad(sc_ub, g_sc[r], sc_in, pad_zero);
        PipeBarrier<PIPE_ALL>();

        compute_router_row_ub(
            x_bf16, x_f32, bias_f32, tmp1, tmp2, scores, choice, red_dst, red_work, out_ids, out_w, E, K, scale);

        row_u32.SetValue(1280, sc_ub.GetValue(0));
        for (int32_t j = 0; j < K; ++j) {
            row_u32.SetValue(1281 + j, out_ids_u32.GetValue(j));
            row_u32.SetValue(1287 + j, out_w_u32.GetValue(j));
        }
        row_u32.SetValue(1293, 0u);
        row_u32.SetValue(1294, 0u);
        row_u32.SetValue(1295, 0u);
        PipeBarrier<PIPE_ALL>();

        DataCopy(g_out[r * PACK_BYTES], row_ub, PACK_BYTES);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 3: dsv41_fused_unpack_mask_i8
// Replaces 10 ops per layer after Target EP8 AllGather!
// =============================================================================
extern "C" __global__ __aicore__ void dsv41_fused_unpack_mask_i8(
    GM_ADDR pack_ep,
    GM_ADDR x_i8_ep,
    GM_ADDR x_sc_ep,
    GM_ADDR topk_ids_ep,
    GM_ADDR masked_w_bf16,
    int64_t T_ep64,
    int64_t first_exp64,
    int64_t last_exp64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T_ep = static_cast<int32_t>(T_ep64);
    const int32_t first_exp = static_cast<int32_t>(first_exp64);
    const int32_t last_exp = static_cast<int32_t>(last_exp64);
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T_ep <= 0) {
        return;
    }

    constexpr int32_t H = 5120;
    constexpr int32_t PACK_BYTES = 5184;
    constexpr int32_t K = 6;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_row, buf_sc, buf_ids, buf_mw;
    pipe.InitBuffer(buf_row, PACK_BYTES);
    pipe.InitBuffer(buf_sc, 32);
    pipe.InitBuffer(buf_ids, 32);
    pipe.InitBuffer(buf_mw, 32);

    LocalTensor<int8_t> row_ub = buf_row.Get<int8_t>();
    LocalTensor<uint32_t> row_u32 = buf_row.Get<uint32_t>();
    LocalTensor<float> row_f32 = buf_row.Get<float>();
    LocalTensor<uint32_t> sc_ub = buf_sc.Get<uint32_t>();
    LocalTensor<int32_t> ids_ub = buf_ids.Get<int32_t>();
    LocalTensor<uint16_t> mw_ub = buf_mw.Get<uint16_t>();

    GlobalTensor<int8_t> g_pack, g_x;
    GlobalTensor<uint32_t> g_sc;
    GlobalTensor<int32_t> g_ids;
    GlobalTensor<uint16_t> g_mw;
    g_pack.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(pack_ep), T_ep * PACK_BYTES);
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_i8_ep), T_ep * H);
    g_sc.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(x_sc_ep), T_ep);
    g_ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_ep), T_ep * K);
    g_mw.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(masked_w_bf16), T_ep * K);

    DataCopyExtParams sc_out{1, 4, 0, 0, 0};
    DataCopyExtParams ids_out{1, 24, 0, 0, 0};
    DataCopyExtParams mw_out{1, 12, 0, 0, 0};

    for (int32_t r = blk_idx; r < T_ep; r += blk_dim) {
        DataCopy(row_ub, g_pack[r * PACK_BYTES], PACK_BYTES);
        PipeBarrier<PIPE_ALL>();

        DataCopy(g_x[r * H], row_ub, H);

        sc_ub.SetValue(0, row_u32.GetValue(1280));
        for (int32_t j = 0; j < K; ++j) {
            int32_t eid = static_cast<int32_t>(row_u32.GetValue(1281 + j));
            ids_ub.SetValue(j, eid);
            if (eid >= first_exp && eid < last_exp) {
                float w = row_f32.GetValue(1287 + j);
                mw_ub.SetValue(j, f32_to_bf16_rne(w));
            } else {
                mw_ub.SetValue(j, static_cast<uint16_t>(0));
            }
        }
        PipeBarrier<PIPE_ALL>();

        DataCopyPad(g_sc[r], sc_ub, sc_out);
        DataCopyPad(g_ids[r * K], ids_ub, ids_out);
        DataCopyPad(g_mw[r * K], mw_ub, mw_out);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 4 & 5: DSpark Fused Router+Pack BF16 (E=128, K=3) & Unpack+Mask BF16
// =============================================================================
extern "C" __global__ __aicore__ void dsv41_fused_router_pack_ep8_bf16(
    GM_ADDR logits_bf16,
    GM_ADDR gate_bias_f32,
    GM_ADDR x_bf16,
    GM_ADDR pack_out,
    int64_t T64,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    union { uint32_t u; float f; } sc_cvt;
    sc_cvt.u = static_cast<uint32_t>(scale_bits);
    const float scale = sc_cvt.f;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0) {
        return;
    }

    constexpr int32_t E = 128;
    constexpr int32_t K = 3;
    constexpr int32_t H_BYTES = 10240;
    constexpr int32_t PACK_BYTES = 10272;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_bf16, buf_x, buf_bias, buf_tmp1, buf_tmp2;
    TBuf<TPosition::VECCALC> buf_scores, buf_choice, buf_red, buf_work, buf_ids, buf_w;
    TBuf<TPosition::VECCALC> buf_row;

    pipe.InitBuffer(buf_bf16, E * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_x, E * sizeof(float));
    pipe.InitBuffer(buf_bias, E * sizeof(float));
    pipe.InitBuffer(buf_tmp1, E * sizeof(float));
    pipe.InitBuffer(buf_tmp2, E * sizeof(float));
    pipe.InitBuffer(buf_scores, E * sizeof(float));
    pipe.InitBuffer(buf_choice, E * sizeof(float));
    pipe.InitBuffer(buf_red, 32);
    pipe.InitBuffer(buf_work, 512);
    pipe.InitBuffer(buf_ids, 32);
    pipe.InitBuffer(buf_w, 32);
    pipe.InitBuffer(buf_row, PACK_BYTES);

    LocalTensor<bfloat16_t> l_bf16 = buf_bf16.Get<bfloat16_t>();
    LocalTensor<float> l_f32 = buf_x.Get<float>();
    LocalTensor<float> bias_f32 = buf_bias.Get<float>();
    LocalTensor<float> tmp1 = buf_tmp1.Get<float>();
    LocalTensor<float> tmp2 = buf_tmp2.Get<float>();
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

    GlobalTensor<bfloat16_t> g_logits;
    GlobalTensor<float> g_bias;
    GlobalTensor<int8_t> g_x, g_out;
    g_logits.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits_bf16), T * E);
    g_bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gate_bias_f32), E);
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_bf16), T * H_BYTES);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(pack_out), T * PACK_BYTES);

    DataCopy(bias_f32, g_bias, E);
    PipeBarrier<PIPE_ALL>();

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        DataCopy(l_bf16, g_logits[r * E], E);
        DataCopy(row_ub, g_x[r * H_BYTES], H_BYTES);
        PipeBarrier<PIPE_ALL>();

        compute_router_row_ub(
            l_bf16, l_f32, bias_f32, tmp1, tmp2, scores, choice, red_dst, red_work, out_ids, out_w, E, K, scale);

        for (int32_t j = 0; j < K; ++j) {
            row_u32.SetValue(2560 + j, out_ids_u32.GetValue(j));
            row_u32.SetValue(2563 + j, out_w_u32.GetValue(j));
        }
        row_u32.SetValue(2566, 0u);
        row_u32.SetValue(2567, 0u);
        PipeBarrier<PIPE_ALL>();

        DataCopy(g_out[r * PACK_BYTES], row_ub, PACK_BYTES);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void dsv41_fused_unpack_mask_bf16(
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
    const int32_t first_exp = static_cast<int32_t>(first_exp64);
    const int32_t last_exp = static_cast<int32_t>(last_exp64);
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T_ep <= 0) {
        return;
    }

    constexpr int32_t H_BYTES = 10240;
    constexpr int32_t PACK_BYTES = 10272;
    constexpr int32_t K = 3;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_row, buf_ids, buf_mw;
    pipe.InitBuffer(buf_row, PACK_BYTES);
    pipe.InitBuffer(buf_ids, 32);
    pipe.InitBuffer(buf_mw, 32);

    LocalTensor<int8_t> row_ub = buf_row.Get<int8_t>();
    LocalTensor<uint32_t> row_u32 = buf_row.Get<uint32_t>();
    LocalTensor<float> row_f32 = buf_row.Get<float>();
    LocalTensor<int32_t> ids_ub = buf_ids.Get<int32_t>();
    LocalTensor<uint16_t> mw_ub = buf_mw.Get<uint16_t>();

    GlobalTensor<int8_t> g_pack, g_x;
    GlobalTensor<int32_t> g_ids;
    GlobalTensor<uint16_t> g_mw;
    g_pack.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(pack_ep), T_ep * PACK_BYTES);
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_bf16_ep), T_ep * H_BYTES);
    g_ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_ep), T_ep * K);
    g_mw.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(masked_w_bf16), T_ep * K);

    DataCopyExtParams ids_out{1, 12, 0, 0, 0};
    DataCopyExtParams mw_out{1, 6, 0, 0, 0};

    for (int32_t r = blk_idx; r < T_ep; r += blk_dim) {
        DataCopy(row_ub, g_pack[r * PACK_BYTES], PACK_BYTES);
        PipeBarrier<PIPE_ALL>();

        DataCopy(g_x[r * H_BYTES], row_ub, H_BYTES);

        for (int32_t j = 0; j < K; ++j) {
            int32_t eid = static_cast<int32_t>(row_u32.GetValue(2560 + j));
            ids_ub.SetValue(j, eid);
            if (eid >= first_exp && eid < last_exp) {
                float w = row_f32.GetValue(2563 + j);
                mw_ub.SetValue(j, f32_to_bf16_rne(w));
            } else {
                mw_ub.SetValue(j, static_cast<uint16_t>(0));
            }
        }
        PipeBarrier<PIPE_ALL>();

        DataCopyPad(g_ids[r * K], ids_ub, ids_out);
        DataCopyPad(g_mw[r * K], mw_ub, mw_out);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 6: dsv41_fused_rms_norm_bf16_i8
// Single-pass UB-resident FFN RMSNorm + DynamicQuant(INT8):
//   Reads x_in [T, 5120] BF16 & gamma [5120] BF16 ONCE,
//   emits BOTH y_bf16 [T, 5120] (for router matmul) AND (y_i8 [T, 5120], y_sc [T])!
// Eliminates 40 dynamic_quant launches + 40 full-hidden HBM reads/step!
// =============================================================================
extern "C" __global__ __aicore__ void dsv41_fused_rms_norm_bf16_i8(
    GM_ADDR x_in_bf16,
    GM_ADDR gamma_bf16,
    GM_ADDR y_bf16_out,
    GM_ADDR y_i8_out,
    GM_ADDR y_sc_out,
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

    constexpr int32_t D = 5120;
    constexpr float INV_D = 1.0f / 5120.0f;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_gamma_bf16, buf_gamma_f32;
    TBuf<TPosition::VECCALC> buf_x_bf16, buf_x_f32, buf_tmp;
    TBuf<TPosition::VECCALC> buf_f16, buf_i8, buf_work, buf_sc;

    pipe.InitBuffer(buf_gamma_bf16, D * sizeof(bfloat16_t)); // 10 KB
    pipe.InitBuffer(buf_gamma_f32, D * sizeof(float));       // 20 KB
    pipe.InitBuffer(buf_x_bf16, D * sizeof(bfloat16_t));     // 10 KB
    pipe.InitBuffer(buf_x_f32, D * sizeof(float));           // 20 KB
    pipe.InitBuffer(buf_tmp, D * sizeof(float));             // 20 KB
    pipe.InitBuffer(buf_f16, D * sizeof(half));              // 10 KB
    pipe.InitBuffer(buf_i8, D * sizeof(int8_t));             //  5 KB
    pipe.InitBuffer(buf_work, 2048);                         //  2 KB
    pipe.InitBuffer(buf_sc, 32);                             // Total ~97 KB < 192 KB UB!

    LocalTensor<bfloat16_t> u_gbf = buf_gamma_bf16.Get<bfloat16_t>();
    LocalTensor<float> u_gf = buf_gamma_f32.Get<float>();
    LocalTensor<bfloat16_t> u_xbf = buf_x_bf16.Get<bfloat16_t>();
    LocalTensor<float> u_xf = buf_x_f32.Get<float>();
    LocalTensor<int32_t> u_i32 = buf_x_f32.Get<int32_t>();
    LocalTensor<float> u_tmp = buf_tmp.Get<float>();
    LocalTensor<half> u_f16 = buf_f16.Get<half>();
    LocalTensor<int8_t> u_i8 = buf_i8.Get<int8_t>();
    LocalTensor<float> u_work = buf_work.Get<float>();
    LocalTensor<float> u_sc = buf_sc.Get<float>();

    GlobalTensor<bfloat16_t> g_x, g_gamma, g_ybf;
    GlobalTensor<int8_t> g_yi8;
    GlobalTensor<float> g_ysc;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_in_bf16), T * D);
    g_gamma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gamma_bf16), D);
    g_ybf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_bf16_out), T * D);
    g_yi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y_i8_out), T * D);
    g_ysc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_sc_out), T);

    // Load & upcast gamma [5120] ONCE per AIV core!
    DataCopy(u_gbf, g_gamma, D);
    PipeBarrier<PIPE_ALL>();
    Cast(u_gf, u_gbf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams sc_out{1, 4, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        DataCopy(u_xbf, g_x[r * D], D);
        PipeBarrier<PIPE_ALL>();

        Cast(u_xf, u_xbf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        // 1. RMSNorm in UB
        Mul(u_tmp, u_xf, u_xf, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_tmp, u_work, D);
        PipeBarrier<PIPE_ALL>();
        float denom = vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * INV_D + eps);
        float inv_rms = 1.0f / denom;

        Muls(u_xf, u_xf, inv_rms, D);
        PipeBarrier<PIPE_V>();
        Mul(u_xf, u_xf, u_gf, D);
        PipeBarrier<PIPE_V>();

        // 2. Emit BF16 output (for router matmul)
        Cast(u_xbf, u_xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_ybf[r * D], u_xbf, D);

        // 3. Bit-exact DynamicQuant(INT8) on the BF16-rounded values (matches `aclnnRmsNorm -> aclnnDynamicQuant`!)
        //    Rounds in FP32 -> INT32 (CAST_RINT) before FP16 -> INT8 so zero FP16 truncation error!
        Cast(u_xf, u_xbf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Abs(u_tmp, u_xf, D);
        PipeBarrier<PIPE_V>();
        ReduceMax(u_sc, u_tmp, u_work, D, false);
        PipeBarrier<PIPE_ALL>();
        float amax = u_sc.GetValue(0);
        float sc = amax / 127.0f;
        float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        u_sc.SetValue(0, sc);

        Muls(u_tmp, u_xf, inv_sc, D);
        PipeBarrier<PIPE_V>();
        Maxs(u_tmp, u_tmp, -127.0f, D);
        PipeBarrier<PIPE_V>();
        Mins(u_tmp, u_tmp, 127.0f, D);
        PipeBarrier<PIPE_V>();
        Cast(u_i32, u_tmp, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_V>();
        Cast(u_tmp, u_i32, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Cast(u_f16, u_tmp, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Cast(u_i8, u_f16, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();

        DataCopy(g_yi8[r * D], u_i8, D);
        DataCopyPad(g_ysc[r], u_sc, sc_out);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 7: dsv41_fused_engram_gate (Ascend 910B1 / dav-c220-vec)
// =============================================================================
extern "C" __global__ __aicore__ void dsv41_fused_engram_gate(
    GM_ADDR hidden_bf16,
    GM_ADDR orig_f32,
    GM_ADDR kv_all_bf16,
    GM_ADDR qk_weight_f32,
    GM_ADDR token_mask_f32,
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

    constexpr int32_t HC = 4;
    constexpr int32_t D = 5120;
    constexpr int32_t CHUNK = 2560;
    constexpr float INV_D = 1.0f / 5120.0f;
    constexpr float INV_SQRT_D = 0.013975424859373686f;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_orig, buf_key_bf16, buf_key_f32, buf_qkw, buf_tmp, buf_work, buf_scalar, buf_mask;
    pipe.InitBuffer(buf_orig, CHUNK * sizeof(float));
    pipe.InitBuffer(buf_key_bf16, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_key_f32, CHUNK * sizeof(float));
    pipe.InitBuffer(buf_qkw, CHUNK * sizeof(float));
    pipe.InitBuffer(buf_tmp, CHUNK * sizeof(float));
    pipe.InitBuffer(buf_work, 1024);
    pipe.InitBuffer(buf_scalar, 32);
    pipe.InitBuffer(buf_mask, 32);

    LocalTensor<float> u_orig = buf_orig.Get<float>();
    LocalTensor<bfloat16_t> u_kbf = buf_key_bf16.Get<bfloat16_t>();
    LocalTensor<float> u_kf = buf_key_f32.Get<float>();
    LocalTensor<float> u_qkw = buf_qkw.Get<float>();
    LocalTensor<float> u_tmp = buf_tmp.Get<float>();
    LocalTensor<float> u_work = buf_work.Get<float>();
    LocalTensor<float> u_sc = buf_scalar.Get<float>();
    LocalTensor<float> u_mask = buf_mask.Get<float>();

    GlobalTensor<bfloat16_t> g_hid, g_kv;
    GlobalTensor<float> g_orig, g_qkw, g_mask;
    g_hid.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden_bf16), T * HC * D);
    g_orig.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(orig_f32), T * HC * D);
    g_kv.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kv_all_bf16), T * (HC + 1) * D);
    g_qkw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qk_weight_f32), HC * D);
    g_mask.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(token_mask_f32), T);

    DataCopyExtParams mask_in{1, 4, 0, 0, 0};
    DataCopyPadExtParams<float> pad_zero{false, 0, 0, 0.0f};

    const int32_t total_rows = T * HC;
    for (int32_t row = blk_idx; row < total_rows; row += blk_dim) {
        const int32_t t = row / HC;
        const int32_t h = row % HC;
        const int32_t hid_base = row * D;
        const int32_t key_base = (t * (HC + 1) + h) * D;
        const int32_t val_base = (t * (HC + 1) + HC) * D;
        const int32_t qkw_base = h * D;

        float sum_orig_sq = 0.0f;
        float sum_key_sq = 0.0f;
        float dot_raw = 0.0f;

        DataCopyPad(u_mask, g_mask[t], mask_in, pad_zero);

        for (int32_t c = 0; c < 2; ++c) {
            const int32_t off = c * CHUNK;
            DataCopy(u_orig, g_orig[hid_base + off], CHUNK);
            DataCopy(u_kbf, g_kv[key_base + off], CHUNK);
            DataCopy(u_qkw, g_qkw[qkw_base + off], CHUNK);
            PipeBarrier<PIPE_ALL>();

            Cast(u_kf, u_kbf, RoundMode::CAST_NONE, CHUNK);
            PipeBarrier<PIPE_V>();

            Mul(u_tmp, u_orig, u_orig, CHUNK);
            PipeBarrier<PIPE_V>();
            ReduceSum(u_sc, u_tmp, u_work, CHUNK);
            PipeBarrier<PIPE_ALL>();
            sum_orig_sq += u_sc.GetValue(0);

            Mul(u_tmp, u_kf, u_kf, CHUNK);
            PipeBarrier<PIPE_V>();
            ReduceSum(u_sc, u_tmp, u_work, CHUNK);
            PipeBarrier<PIPE_ALL>();
            sum_key_sq += u_sc.GetValue(0);

            Mul(u_tmp, u_orig, u_qkw, CHUNK);
            PipeBarrier<PIPE_V>();
            Mul(u_tmp, u_tmp, u_kf, CHUNK);
            PipeBarrier<PIPE_V>();
            ReduceSum(u_sc, u_tmp, u_work, CHUNK);
            PipeBarrier<PIPE_ALL>();
            dot_raw += u_sc.GetValue(0);
        }

        float denom_o = vec_sqrt_scalar(u_sc, sum_orig_sq * INV_D + eps);
        float denom_k = vec_sqrt_scalar(u_sc, sum_key_sq * INV_D + eps);
        float dot = dot_raw / (denom_o * denom_k) * INV_SQRT_D;

        float abs_d = (dot < 0.0f) ? -dot : dot;
        if (abs_d < 1e-6f) {
            abs_d = 1e-6f;
        }
        float mag = vec_sqrt_scalar(u_sc, abs_d);
        float signed_val = (dot < 0.0f) ? -mag : mag;
        float gate = (1.0f / (1.0f + vec_exp_scalar(u_sc, -signed_val))) * u_mask.GetValue(0);

        for (int32_t c = 0; c < 2; ++c) {
            const int32_t off = c * CHUNK;
            DataCopy(u_kbf, g_hid[hid_base + off], CHUNK);
            PipeBarrier<PIPE_ALL>();
            Cast(u_orig, u_kbf, RoundMode::CAST_NONE, CHUNK);
            PipeBarrier<PIPE_ALL>();

            DataCopy(u_kbf, g_kv[val_base + off], CHUNK);
            PipeBarrier<PIPE_ALL>();
            Cast(u_kf, u_kbf, RoundMode::CAST_NONE, CHUNK);
            PipeBarrier<PIPE_V>();

            Axpy(u_orig, u_kf, gate, CHUNK);
            PipeBarrier<PIPE_V>();
            Cast(u_kbf, u_orig, RoundMode::CAST_RINT, CHUNK);
            PipeBarrier<PIPE_ALL>();

            DataCopy(g_hid[hid_base + off], u_kbf, CHUNK);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// Kernel 8: dsv41_fused_mhc_collapse
// Fuses final delayed mHC collapse:
//   y[t, d] = BF16(sum_{h=0..3} float(hidden[t, h, d]) * pre_mix[t, h])
// Replaces 4 ops (cast BF16->F32 + mul + reduce_sum + cast F32->BF16).
// =============================================================================
extern "C" __global__ __aicore__ void dsv41_fused_mhc_collapse(
    GM_ADDR hidden_bf16,
    GM_ADDR pre_mix_f32,
    GM_ADDR y_bf16_out,
    int64_t T64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0) {
        return;
    }

    constexpr int32_t HC = 4;
    constexpr int32_t D = 5120;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_bf, buf_f, buf_acc, buf_pm;
    pipe.InitBuffer(buf_bf, D * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_f, D * sizeof(float));
    pipe.InitBuffer(buf_acc, D * sizeof(float));
    pipe.InitBuffer(buf_pm, 32);

    LocalTensor<bfloat16_t> u_bf = buf_bf.Get<bfloat16_t>();
    LocalTensor<float> u_f = buf_f.Get<float>();
    LocalTensor<float> u_acc = buf_acc.Get<float>();
    LocalTensor<float> u_pm = buf_pm.Get<float>();

    GlobalTensor<bfloat16_t> g_hid, g_out;
    GlobalTensor<float> g_pm;
    g_hid.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden_bf16), T * HC * D);
    g_pm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pre_mix_f32), T * HC);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_bf16_out), T * D);

    DataCopyExtParams pm_in{1, 16, 0, 0, 0};
    DataCopyPadExtParams<float> pad_zero{false, 0, 0, 0.0f};

    for (int32_t t = blk_idx; t < T; t += blk_dim) {
        DataCopyPad(u_pm, g_pm[t * HC], pm_in, pad_zero);
        PipeBarrier<PIPE_ALL>();

        DataCopy(u_bf, g_hid[(t * HC) * D], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_acc, u_bf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Muls(u_acc, u_acc, u_pm.GetValue(0), D);
        PipeBarrier<PIPE_V>();

        for (int32_t h = 1; h < HC; ++h) {
            DataCopy(u_bf, g_hid[(t * HC + h) * D], D);
            PipeBarrier<PIPE_ALL>();
            Cast(u_f, u_bf, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Axpy(u_acc, u_f, u_pm.GetValue(h), D);
            PipeBarrier<PIPE_V>();
        }

        Cast(u_bf, u_acc, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_out[t * D], u_bf, D);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 9: dsv41_fused_clipped_swiglu_quant_i8
// Bit-exact DeepSeek-V4.1 `aclnnClippedSwiglu(limit=10.0) + aclnnDynamicQuant(INT8)`
// in ONE UB-resident AIV pass for all 40 W8A8 shared experts (`[T, 4608] -> ([T, 2304] I8, [T] F32)`).
// =============================================================================
extern "C" __global__ __aicore__ void dsv41_fused_clipped_swiglu_quant_i8(
    GM_ADDR x_gu_bf16,
    GM_ADDR y_i8_out,
    GM_ADDR y_sc_out,
    int64_t T64,
    uint64_t limit_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    union { uint32_t u; float f; } lim_cvt;
    lim_cvt.u = static_cast<uint32_t>(limit_bits);
    const float limit = lim_cvt.f;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0) {
        return;
    }

    constexpr int32_t N = 2304;
    constexpr int32_t N2 = 4608;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_gbf, buf_ubf, buf_gf, buf_uf, buf_tmp, buf_f16, buf_i8, buf_work, buf_sc;
    pipe.InitBuffer(buf_gbf, N * sizeof(bfloat16_t)); // 4.5 KB
    pipe.InitBuffer(buf_ubf, N * sizeof(bfloat16_t)); // 4.5 KB
    pipe.InitBuffer(buf_gf, N * sizeof(float));       // 9.0 KB
    pipe.InitBuffer(buf_uf, N * sizeof(float));       // 9.0 KB
    pipe.InitBuffer(buf_tmp, N * sizeof(float));      // 9.0 KB
    pipe.InitBuffer(buf_f16, N * sizeof(half));       // 4.5 KB
    pipe.InitBuffer(buf_i8, N * sizeof(int8_t));      // 2.25 KB
    pipe.InitBuffer(buf_work, 1024);
    pipe.InitBuffer(buf_sc, 32);

    LocalTensor<bfloat16_t> u_gbf = buf_gbf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> u_ubf = buf_ubf.Get<bfloat16_t>();
    LocalTensor<float> u_gf = buf_gf.Get<float>();
    LocalTensor<float> u_uf = buf_uf.Get<float>();
    LocalTensor<int32_t> u_i32 = buf_uf.Get<int32_t>();
    LocalTensor<float> u_tmp = buf_tmp.Get<float>();
    LocalTensor<half> u_f16 = buf_f16.Get<half>();
    LocalTensor<int8_t> u_i8 = buf_i8.Get<int8_t>();
    LocalTensor<float> u_work = buf_work.Get<float>();
    LocalTensor<float> u_sc = buf_sc.Get<float>();

    GlobalTensor<bfloat16_t> g_in;
    GlobalTensor<int8_t> g_yi8;
    GlobalTensor<float> g_ysc;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gu_bf16), T * N2);
    g_yi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y_i8_out), T * N);
    g_ysc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_sc_out), T);

    DataCopyExtParams sc_out{1, 4, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        DataCopy(u_gbf, g_in[r * N2], N);
        DataCopy(u_ubf, g_in[r * N2 + N], N);
        PipeBarrier<PIPE_ALL>();

        Cast(u_gf, u_gbf, RoundMode::CAST_NONE, N);
        Cast(u_uf, u_ubf, RoundMode::CAST_NONE, N);
        PipeBarrier<PIPE_V>();

        // Exact ClippedSwiglu(alpha=1.0, limit=10.0, beta=0.0):
        //   gate_c = min(gate, limit), up_c = clamp(up, -limit, limit)
        //   act = bf16(gate_c / (1 + exp(-gate_c)) * up_c)
        Mins(u_gf, u_gf, limit, N);
        Mins(u_uf, u_uf, limit, N);
        PipeBarrier<PIPE_V>();
        Maxs(u_uf, u_uf, -limit, N);
        // Clamp -gate to <= 80.0 to prevent exp overflow on very negative gates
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

        // Match aclnnClippedSwiglu BF16 rounding before dynamic quant
        Cast(u_gbf, u_gf, RoundMode::CAST_RINT, N);
        PipeBarrier<PIPE_V>();
        Cast(u_gf, u_gbf, RoundMode::CAST_NONE, N);
        PipeBarrier<PIPE_V>();

        // Bit-exact DynamicQuant(INT8)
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

        DataCopy(g_yi8[r * N], u_i8, N);
        DataCopyPad(g_ysc[r], u_sc, sc_out);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 10: dsv41_fused_qli_prep
// Replaces 10-14 ops per QLI layer (8 layers/step on long-context > 1K tokens):
//   - Interleaved partial RoPE on iq[:, 0..32, 64..128] (rotary_mode=1)
//   - Per-head dynamic INT8 quant + F16 scale
//   - Indexer weight scaling `iw_bf16 * idx_w_scale -> F16`
//   - Optional direct 64-head zero-padding (`pad_to_64=1`) for C2 verify!
// =============================================================================
extern "C" __global__ __aicore__ void dsv41_fused_qli_prep(
    GM_ADDR iq_bf16,
    GM_ADDR cos_f32,
    GM_ADDR sin_f32,
    GM_ADDR iw_bf16,
    GM_ADDR iq_i8_out,
    GM_ADDR iq_sc_f16_out,
    GM_ADDR iw_f16_out,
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
    TBuf<TPosition::VECCALC> buf_iqbf, buf_iqf, buf_tmp4k, buf_rx, buf_rswap, buf_f16, buf_i8, buf_zero_i8;
    TBuf<TPosition::VECCALC> buf_cos, buf_sin, buf_sign, buf_off64, buf_iwbf, buf_iwf, buf_iw16, buf_sc16, buf_amax;
    pipe.InitBuffer(buf_iqbf, TH * sizeof(bfloat16_t));  // 8 KB
    pipe.InitBuffer(buf_iqf, TH * sizeof(float));        // 16 KB
    pipe.InitBuffer(buf_tmp4k, TH * sizeof(float));      // 16 KB (aliased as int32_t)
    pipe.InitBuffer(buf_rx, HR * sizeof(float));         // 8 KB
    pipe.InitBuffer(buf_rswap, HR * sizeof(float));      // 8 KB
    pipe.InitBuffer(buf_f16, TH * sizeof(half));         // 8 KB
    pipe.InitBuffer(buf_i8, TH * sizeof(int8_t));        // 4 KB
    pipe.InitBuffer(buf_zero_i8, TH * sizeof(int8_t));   // 4 KB
    pipe.InitBuffer(buf_cos, 64 * sizeof(float));        // 256 B
    pipe.InitBuffer(buf_sin, 64 * sizeof(float));        // 256 B
    pipe.InitBuffer(buf_sign, 64 * sizeof(float));       // 256 B
    pipe.InitBuffer(buf_off64, 64 * sizeof(uint32_t));   // 256 B
    pipe.InitBuffer(buf_iwbf, 32 * sizeof(bfloat16_t));  // 64 B
    pipe.InitBuffer(buf_iwf, 64 * sizeof(float));        // 256 B
    pipe.InitBuffer(buf_iw16, 64 * sizeof(half));        // 128 B
    pipe.InitBuffer(buf_sc16, 64 * sizeof(half));        // 128 B
    pipe.InitBuffer(buf_amax, 64 * sizeof(float));       // 256 B

    LocalTensor<bfloat16_t> u_iqbf = buf_iqbf.Get<bfloat16_t>();
    LocalTensor<float> u_iqf = buf_iqf.Get<float>();
    LocalTensor<float> u_tmp4k = buf_tmp4k.Get<float>();
    LocalTensor<int32_t> u_i32_4k = buf_tmp4k.Get<int32_t>();
    LocalTensor<float> u_rx = buf_rx.Get<float>();
    LocalTensor<float> u_rswap = buf_rswap.Get<float>();
    LocalTensor<half> u_f16 = buf_f16.Get<half>();
    LocalTensor<int8_t> u_i8 = buf_i8.Get<int8_t>();
    LocalTensor<int8_t> u_zi8 = buf_zero_i8.Get<int8_t>();
    LocalTensor<int32_t> u_zi32 = buf_zero_i8.Get<int32_t>();
    LocalTensor<float> u_cos = buf_cos.Get<float>();
    LocalTensor<float> u_sin = buf_sin.Get<float>();
    LocalTensor<float> u_sign = buf_sign.Get<float>();
    LocalTensor<uint32_t> u_off64 = buf_off64.Get<uint32_t>();
    LocalTensor<bfloat16_t> u_iwbf = buf_iwbf.Get<bfloat16_t>();
    LocalTensor<float> u_iwf = buf_iwf.Get<float>();
    LocalTensor<half> u_iw16 = buf_iw16.Get<half>();
    LocalTensor<half> u_sc16 = buf_sc16.Get<half>();
    LocalTensor<float> u_amax = buf_amax.Get<float>();

    GlobalTensor<bfloat16_t> g_iq, g_iw;
    GlobalTensor<float> g_cos, g_sin;
    GlobalTensor<int8_t> g_o_iq;
    GlobalTensor<half> g_o_sc, g_o_iw;
    g_iq.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(iq_bf16), T * TH);
    g_cos.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_f32), T * 64);
    g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin_f32), T * 64);
    g_iw.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(iw_bf16), T * H_IN);
    g_o_iq.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(iq_i8_out), T * H_OUT * HD);
    g_o_sc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(iq_sc_f16_out), T * H_OUT);
    g_o_iw.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(iw_f16_out), T * H_OUT);

    // Precompute once per core: pair-swap byte offsets [4, 0, 12, 8, ...] and alternating [-1, +1, ...]
    for (int32_t k = 0; k < 64; k += 2) {
        u_off64.SetValue(k, static_cast<uint32_t>((k + 1) * 4));
        u_off64.SetValue(k + 1, static_cast<uint32_t>(k * 4));
        u_sign.SetValue(k, -1.0f);
        u_sign.SetValue(k + 1, 1.0f);
    }
    if (pad64 != 0) {
        Duplicate(u_zi32, static_cast<int32_t>(0), TH / 4);
        Duplicate(u_iwf, 0.0f, 64);
        Duplicate(u_sc16, static_cast<half>(0.0f), 64);
    }
    PipeBarrier<PIPE_ALL>();

    for (int32_t t = blk_idx; t < T; t += blk_dim) {
        DataCopy(u_iqbf, g_iq[t * TH], TH);
        DataCopy(u_cos, g_cos[t * 64], 64);
        DataCopy(u_sin, g_sin[t * 64], 64);
        DataCopy(u_iwbf, g_iw[t * H_IN], H_IN);
        PipeBarrier<PIPE_ALL>();

        // 1. Scale indexer weights -> F16 (with optional zero tail 32..64)
        Cast(u_iwf, u_iwbf, RoundMode::CAST_NONE, H_IN);
        PipeBarrier<PIPE_V>();
        Muls(u_iwf, u_iwf, iw_scale, H_IN);
        PipeBarrier<PIPE_V>();
        Cast(u_iw16, u_iwf, RoundMode::CAST_NONE, H_OUT);

        // 2. Upcast all 32 heads of iq to F32
        Cast(u_iqf, u_iqbf, RoundMode::CAST_NONE, TH);
        Mul(u_sin, u_sin, u_sign, 64); // [-s0, +s0, -s2, +s2, ...]
        PipeBarrier<PIPE_V>();

        // 3. Fully vectorized interleaved RoPE on [32, 64..128] in V-pipe!
        //    u_rx[h, 0..64]    = iq[h, 64..128] * cos[0..64]
        //    u_rswap[h, 0..64] = swap_pairs(iq[h, 64..128]) * [-s0, +s0, ...]
        Mul(u_rx, u_iqf[64], u_cos, 64, H_IN, BinaryRepeatParams{1, 1, 1, 8, 16, 0});
        for (int32_t h = 0; h < H_IN; ++h) {
            Gather(u_rswap[h * 64], u_iqf[h * HD + 64], u_off64, 0, 64);
        }
        PipeBarrier<PIPE_V>();
        Mul(u_rswap, u_rswap, u_sin, 64, H_IN, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
        PipeBarrier<PIPE_V>();
        Add(u_rx, u_rx, u_rswap, HR);
        PipeBarrier<PIPE_V>();
        // Match aclnnInplacePartialRotaryMul BF16 rounding ONLY on the rotated 64..128 half
        // (0..64 is already exact BF16!), then scatter back into u_iqf[:, 64..128].
        Cast(u_iqbf, u_rx, RoundMode::CAST_RINT, HR);
        PipeBarrier<PIPE_V>();
        Cast(u_rx, u_iqbf, RoundMode::CAST_NONE, HR);
        PipeBarrier<PIPE_V>();
        Adds(u_iqf[64], u_rx, 0.0f, 64, H_IN, UnaryRepeatParams{1, 1, 16, 8});
        PipeBarrier<PIPE_V>();

        // 4. Batched per-head amax across all 32 heads in 2 vector ops (ZERO per-head stalls!)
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

        // 5. ONE batched 4096-elem exact INT8 quant burst!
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

        DataCopy(g_o_iq[t * H_OUT * HD], u_i8, TH);
        if (pad64 != 0) {
            DataCopy(g_o_iq[t * H_OUT * HD + TH], u_zi8, TH);
        }
        DataCopy(g_o_sc[t * H_OUT], u_sc16, H_OUT);
        DataCopy(g_o_iw[t * H_OUT], u_iw16, H_OUT);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 11: dsv41_fused_c2_pool_norm
// Replaces 14 ops per C2 compressor layer (layers 2, 8, 14):
//   optional step carry copy + carry gather + sigmoid(g0 - c_gate) gated pool + BF16 + RMSNorm!
// =============================================================================
extern "C" __global__ __aicore__ void dsv41_fused_c2_pool_norm(
    GM_ADDR c_kvg_f32,     // [T, 1024] F32 (0..512 = c_kv, 512..1024 = c_gate)
    GM_ADDR carry_kv_f32,  // [C, 512] F32
    GM_ADDR carry_g_f32,   // [C, 512] F32
    GM_ADDR read_idx_i32,  // [T] I32
    GM_ADDR norm_w_bf16,   // [512] BF16
    GM_ADDR step_kv_f32,   // [T, 512] F32 (used when save_step != 0)
    GM_ADDR step_g_f32,    // [T, 512] F32 (used when save_step != 0)
    GM_ADDR latent_out,    // [T, 512] BF16
    int64_t T64,
    int64_t save_step64,
    uint64_t eps_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const bool cat_mode = (save_step64 != 0);
    const bool write_step = (step_kv_f32 != nullptr) && (step_g_f32 != nullptr);
    union { uint32_t u; float f; } eps_cvt;
    eps_cvt.u = static_cast<uint32_t>(eps_bits);
    const float eps = eps_cvt.f;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0) {
        return;
    }

    constexpr int32_t HD = 512;
    constexpr int32_t HD2 = 1024;
    constexpr float INV_HD = 1.0f / 512.0f;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_wbf, buf_wf, buf_ckv, buf_cg, buf_kv0, buf_g0, buf_tmp, buf_ones, buf_bf, buf_idx, buf_work, buf_sc;
    pipe.InitBuffer(buf_wbf, HD * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_wf, HD * sizeof(float));
    pipe.InitBuffer(buf_ckv, HD * sizeof(float));
    pipe.InitBuffer(buf_cg, HD * sizeof(float));
    pipe.InitBuffer(buf_kv0, HD * sizeof(float));
    pipe.InitBuffer(buf_g0, HD * sizeof(float));
    pipe.InitBuffer(buf_tmp, HD * sizeof(float));
    pipe.InitBuffer(buf_ones, HD * sizeof(float));
    pipe.InitBuffer(buf_bf, HD * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_idx, 32);
    pipe.InitBuffer(buf_work, 512);
    pipe.InitBuffer(buf_sc, 32);

    LocalTensor<bfloat16_t> u_wbf = buf_wbf.Get<bfloat16_t>();
    LocalTensor<float> u_wf = buf_wf.Get<float>();
    LocalTensor<float> u_ckv = buf_ckv.Get<float>();
    LocalTensor<float> u_cg = buf_cg.Get<float>();
    LocalTensor<float> u_kv0 = buf_kv0.Get<float>();
    LocalTensor<float> u_g0 = buf_g0.Get<float>();
    LocalTensor<float> u_tmp = buf_tmp.Get<float>();
    LocalTensor<float> u_ones = buf_ones.Get<float>();
    LocalTensor<bfloat16_t> u_bf = buf_bf.Get<bfloat16_t>();
    LocalTensor<int32_t> u_idx = buf_idx.Get<int32_t>();
    LocalTensor<float> u_work = buf_work.Get<float>();
    LocalTensor<float> u_sc = buf_sc.Get<float>();

    GlobalTensor<float> g_kvg, g_carry_kv, g_carry_g, g_step_kv, g_step_g;
    GlobalTensor<int32_t> g_idx;
    GlobalTensor<bfloat16_t> g_nw, g_out;
    g_kvg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c_kvg_f32), T * HD2);
    g_carry_kv.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(carry_kv_f32), 4096 * HD);
    g_carry_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(carry_g_f32), 4096 * HD);
    g_idx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(read_idx_i32), T);
    g_nw.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_w_bf16), HD);
    if (write_step) {
        g_step_kv.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(step_kv_f32), T * HD);
        g_step_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(step_g_f32), T * HD);
    }
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(latent_out), T * HD);

    DataCopy(u_wbf, g_nw, HD);
    Duplicate(u_ones, 1.0f, HD);
    PipeBarrier<PIPE_ALL>();
    Cast(u_wf, u_wbf, RoundMode::CAST_NONE, HD);
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams idx_in{1, 4, 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_z{false, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        DataCopy(u_ckv, g_kvg[r * HD2], HD);
        DataCopy(u_cg, g_kvg[r * HD2 + HD], HD);
        DataCopyPad(u_idx, g_idx[r], idx_in, pad_z);
        PipeBarrier<PIPE_ALL>();

        if (write_step) {
            DataCopy(g_step_kv[r * HD], u_ckv, HD);
            DataCopy(g_step_g[r * HD], u_cg, HD);
        }

        int32_t idx = u_idx.GetValue(0);
        if (cat_mode && idx < T) {
            DataCopy(u_kv0, g_kvg[idx * HD2], HD);
            DataCopy(u_g0, g_kvg[idx * HD2 + HD], HD);
        } else {
            int32_t c_idx = cat_mode ? (idx - T) : idx;
            DataCopy(u_kv0, g_carry_kv[c_idx * HD], HD);
            DataCopy(u_g0, g_carry_g[c_idx * HD], HD);
        }
        PipeBarrier<PIPE_ALL>();

        // w0 = sigmoid(g0 - c_gate)
        Sub(u_tmp, u_g0, u_cg, HD);
        PipeBarrier<PIPE_V>();
        Maxs(u_tmp, u_tmp, -80.0f, HD);
        PipeBarrier<PIPE_V>();
        Mins(u_tmp, u_tmp, 80.0f, HD);
        PipeBarrier<PIPE_V>();
        Muls(u_tmp, u_tmp, -1.0f, HD);
        PipeBarrier<PIPE_V>();
        Exp(u_tmp, u_tmp, HD);
        PipeBarrier<PIPE_V>();
        Adds(u_tmp, u_tmp, 1.0f, HD);
        PipeBarrier<PIPE_V>();
        Div(u_g0, u_ones, u_tmp, HD);
        PipeBarrier<PIPE_V>();

        // pooled = c_kv + w0 * (kv0 - c_kv) -> BF16 -> RMSNorm(comp.norm)
        Sub(u_tmp, u_kv0, u_ckv, HD);
        PipeBarrier<PIPE_V>();
        Mul(u_tmp, u_g0, u_tmp, HD);
        PipeBarrier<PIPE_V>();
        Add(u_tmp, u_ckv, u_tmp, HD);
        PipeBarrier<PIPE_V>();

        Cast(u_bf, u_tmp, RoundMode::CAST_RINT, HD);
        PipeBarrier<PIPE_V>();
        Cast(u_ckv, u_bf, RoundMode::CAST_NONE, HD);
        PipeBarrier<PIPE_V>();

        Mul(u_tmp, u_ckv, u_ckv, HD);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_tmp, u_work, HD);
        PipeBarrier<PIPE_ALL>();
        float denom = vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * INV_HD + eps);
        float inv_rms = 1.0f / denom;

        Muls(u_ckv, u_ckv, inv_rms, HD);
        PipeBarrier<PIPE_V>();
        Mul(u_ckv, u_ckv, u_wf, HD);
        PipeBarrier<PIPE_V>();
        Cast(u_bf, u_ckv, RoundMode::CAST_RINT, HD);
        PipeBarrier<PIPE_ALL>();

        DataCopy(g_out[r * HD], u_bf, HD);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 12: dsv41_fused_cast_f32_argmax
// Single-pass Target LM-head epilogue:
//   logits_f32_out[r, :] = float(logits_bf16[r, :])
//   top1_val[r], top1_idx[r] = argmax(logits_f32_out[r, :])
// Halves LM-head epilogue HBM bandwidth (no second pass over [bc, 32320] F32)!
// =============================================================================
extern "C" __global__ __aicore__ void dsv41_fused_cast_f32_argmax(
    GM_ADDR logits_bf16,
    GM_ADDR logits_f32_out,
    GM_ADDR top1_val_out,
    GM_ADDR top1_idx_i64_out,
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
    TBuf<TPosition::VECCALC> buf_bf, buf_f32, buf_work, buf_red, buf_val, buf_idx;
    pipe.InitBuffer(buf_bf, CHUNK * sizeof(bfloat16_t)); // 8 KB
    pipe.InitBuffer(buf_f32, CHUNK * sizeof(float));     // 16 KB
    pipe.InitBuffer(buf_work, 2048);
    pipe.InitBuffer(buf_red, 32);
    pipe.InitBuffer(buf_val, 32);
    pipe.InitBuffer(buf_idx, 32);

    LocalTensor<bfloat16_t> u_bf = buf_bf.Get<bfloat16_t>();
    LocalTensor<float> u_f32 = buf_f32.Get<float>();
    LocalTensor<float> u_work = buf_work.Get<float>();
    LocalTensor<float> u_red = buf_red.Get<float>();
    LocalTensor<uint32_t> u_red_u32 = buf_red.Get<uint32_t>();
    LocalTensor<float> u_val = buf_val.Get<float>();
    LocalTensor<int64_t> u_idx = buf_idx.Get<int64_t>();

    GlobalTensor<bfloat16_t> g_in;
    GlobalTensor<float> g_f32, g_val;
    GlobalTensor<int64_t> g_idx;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits_bf16), T * V);
    g_f32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logits_f32_out), T * V);
    g_val.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(top1_val_out), T);
    g_idx.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(top1_idx_i64_out), T);

    DataCopyExtParams val_out{1, 4, 0, 0, 0};
    DataCopyExtParams idx_out{1, 8, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        float best_val = -1e38f;
        int64_t best_idx = 0;
        const int32_t row_base = r * V;

        for (int32_t off = 0; off < V; off += CHUNK) {
            int32_t n = V - off;
            if (n > CHUNK) {
                n = CHUNK;
            }
            DataCopy(u_bf, g_in[row_base + off], n);
            PipeBarrier<PIPE_ALL>();
            Cast(u_f32, u_bf, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_f32[row_base + off], u_f32, n);
            ReduceMax(u_red, u_f32, u_work, n, true);
            PipeBarrier<PIPE_ALL>();
            float cv = u_red.GetValue(0);
            int64_t ci = static_cast<int64_t>(u_red_u32.GetValue(1)) + static_cast<int64_t>(off);
            if (cv > best_val) {
                best_val = cv;
                best_idx = ci;
            }
        }
        u_val.SetValue(0, best_val);
        u_idx.SetValue(0, best_idx);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_val[r], u_val, val_out);
        DataCopyPad(g_idx[r], u_idx, idx_out);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 13: dsv41_fused_markov_local_argmax
// Fuses 6 ops per DSpark Markov step (5 steps/draft = 30 ops eliminated!) and
// removes ALL [bc, 32320] F32 intermediate HBM traffic:
//   step_bf16[r, :] = BF16(base_logits_bf16[r * k_draft + step_j, :] + m_bias_bf16[r, :])
//   local_val[r], global_idx[r] = argmax(F32(step_bf16)) + vocab_offset
// =============================================================================
extern "C" __global__ __aicore__ void dsv41_fused_markov_local_argmax(
    GM_ADDR base_logits_bf16, // [B * K_draft, V] BF16
    GM_ADDR m_bias_bf16,      // [B, V] BF16
    GM_ADDR local_val_out,    // [B] F32
    GM_ADDR global_idx_out,   // [B] I32
    int64_t B64,
    int64_t V64,
    int64_t k_draft64,
    int64_t step_j64,
    int64_t vocab_offset64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t B = static_cast<int32_t>(B64);
    const int32_t V = static_cast<int32_t>(V64);
    const int32_t k_draft = static_cast<int32_t>(k_draft64);
    const int32_t step_j = static_cast<int32_t>(step_j64);
    const int32_t vocab_offset = static_cast<int32_t>(vocab_offset64);
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (B <= 0 || V <= 0) {
        return;
    }

    constexpr int32_t CHUNK = 4096;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_b0, buf_b1, buf_f0, buf_f1, buf_work, buf_red, buf_val, buf_idx;
    pipe.InitBuffer(buf_b0, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_b1, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_f0, CHUNK * sizeof(float));
    pipe.InitBuffer(buf_f1, CHUNK * sizeof(float));
    pipe.InitBuffer(buf_work, 2048);
    pipe.InitBuffer(buf_red, 32);
    pipe.InitBuffer(buf_val, 32);
    pipe.InitBuffer(buf_idx, 32);

    LocalTensor<bfloat16_t> u_b0 = buf_b0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> u_b1 = buf_b1.Get<bfloat16_t>();
    LocalTensor<float> u_f0 = buf_f0.Get<float>();
    LocalTensor<float> u_f1 = buf_f1.Get<float>();
    LocalTensor<float> u_work = buf_work.Get<float>();
    LocalTensor<float> u_red = buf_red.Get<float>();
    LocalTensor<uint32_t> u_red_u32 = buf_red.Get<uint32_t>();
    LocalTensor<float> u_val = buf_val.Get<float>();
    LocalTensor<int32_t> u_idx = buf_idx.Get<int32_t>();

    GlobalTensor<bfloat16_t> g_base, g_bias;
    GlobalTensor<float> g_val;
    GlobalTensor<int32_t> g_idx;
    g_base.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base_logits_bf16), B * k_draft * V);
    g_bias.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(m_bias_bf16), B * V);
    g_val.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(local_val_out), B);
    g_idx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(global_idx_out), B);

    DataCopyExtParams out4{1, 4, 0, 0, 0};

    for (int32_t r = blk_idx; r < B; r += blk_dim) {
        float best_val = -1e38f;
        int32_t best_idx = 0;
        const int32_t base_row = (r * k_draft + step_j) * V;
        const int32_t bias_row = r * V;

        for (int32_t off = 0; off < V; off += CHUNK) {
            int32_t n = V - off;
            if (n > CHUNK) {
                n = CHUNK;
            }
            DataCopy(u_b0, g_base[base_row + off], n);
            DataCopy(u_b1, g_bias[bias_row + off], n);
            PipeBarrier<PIPE_ALL>();

            Cast(u_f0, u_b0, RoundMode::CAST_NONE, n);
            Cast(u_f1, u_b1, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Add(u_f0, u_f0, u_f1, n);
            PipeBarrier<PIPE_V>();
            // Match BF16 inplace_add rounding before F32 argmax
            Cast(u_b0, u_f0, RoundMode::CAST_RINT, n);
            PipeBarrier<PIPE_V>();
            Cast(u_f0, u_b0, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();

            ReduceMax(u_red, u_f0, u_work, n, true);
            PipeBarrier<PIPE_ALL>();
            float cv = u_red.GetValue(0);
            int32_t ci = static_cast<int32_t>(u_red_u32.GetValue(1)) + off;
            if (cv > best_val) {
                best_val = cv;
                best_idx = ci;
            }
        }
        u_val.SetValue(0, best_val);
        u_idx.SetValue(0, best_idx + vocab_offset);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_val[r], u_val, out4);
        DataCopyPad(g_idx[r], u_idx, out4);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 14: dsv41_fused_engram_gate_quarot (Ascend 910B1 / dav-c220-vec)
// Single-pass UB-resident fusion of `cast(BF16->F32) + QuaRot block-32 matmul +
// engram_gate + in-place hidden update` (replaces 33 ops/layer with 1 AIV launch!).
// Eliminates BOTH `aclnnCast` + `aclnnMatmul([T*4*160, 32], [32, 32])` AND 320 KB/tok
// HBM traffic while keeping `hidden [5120]` resident in UB for the entire row!
// =============================================================================
extern "C" __global__ __aicore__ void dsv41_fused_engram_gate_quarot(
    GM_ADDR hidden_bf16,
    GM_ADDR quarot_t_f32,   // [32, 32] F32 (uniform block-32 rotation_block.T)
    GM_ADDR kv_all_bf16,
    GM_ADDR qk_weight_f32,
    GM_ADDR token_mask_f32,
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

    constexpr int32_t HC = 4;
    constexpr int32_t D = 5120;
    constexpr int32_t NB = 160; // 5120 / 32
    constexpr float INV_D = 1.0f / 5120.0f;
    constexpr float INV_SQRT_D = 0.013975424859373686f;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_hf, buf_kbf, buf_kf, buf_qkw, buf_tmp;
    TBuf<TPosition::VECCALC> buf_qt, buf_qorig, buf_off160, buf_col, buf_wkcol, buf_sq, buf_sum_sq, buf_sum_dp;
    TBuf<TPosition::VECCALC> buf_work, buf_sc, buf_mask;
    pipe.InitBuffer(buf_hf, D * sizeof(float));          // 20 KB (hidden F32 kept resident!)
    pipe.InitBuffer(buf_kbf, D * sizeof(bfloat16_t));    // 10 KB
    pipe.InitBuffer(buf_kf, D * sizeof(float));          // 20 KB
    pipe.InitBuffer(buf_qkw, D * sizeof(float));         // 20 KB
    pipe.InitBuffer(buf_tmp, D * sizeof(float));         // 20 KB
    pipe.InitBuffer(buf_qt, 1024 * sizeof(float));       //  4 KB
    pipe.InitBuffer(buf_qorig, 1024 * sizeof(float));    //  4 KB (transposed: row j = quarot_t[:, j])
    pipe.InitBuffer(buf_off160, NB * sizeof(uint32_t));  // 640 B
    pipe.InitBuffer(buf_col, NB * sizeof(float));        // 640 B
    pipe.InitBuffer(buf_wkcol, NB * sizeof(float));      // 640 B
    pipe.InitBuffer(buf_sq, NB * sizeof(float));         // 640 B
    pipe.InitBuffer(buf_sum_sq, NB * sizeof(float));     // 640 B
    pipe.InitBuffer(buf_sum_dp, NB * sizeof(float));     // 640 B
    pipe.InitBuffer(buf_work, 2048);                     //  2 KB
    pipe.InitBuffer(buf_sc, 32);
    pipe.InitBuffer(buf_mask, 32);                       // Total ~104 KB < 192 KB UB!

    LocalTensor<float> u_hf = buf_hf.Get<float>();
    LocalTensor<bfloat16_t> u_kbf = buf_kbf.Get<bfloat16_t>();
    LocalTensor<float> u_kf = buf_kf.Get<float>();
    LocalTensor<float> u_qkw = buf_qkw.Get<float>();
    LocalTensor<float> u_tmp = buf_tmp.Get<float>();
    LocalTensor<float> u_qt = buf_qt.Get<float>();
    LocalTensor<float> u_qorig = buf_qorig.Get<float>();
    LocalTensor<uint32_t> u_off160 = buf_off160.Get<uint32_t>();
    LocalTensor<float> u_col = buf_col.Get<float>();
    LocalTensor<float> u_wkcol = buf_wkcol.Get<float>();
    LocalTensor<float> u_sq = buf_sq.Get<float>();
    LocalTensor<float> u_sum_sq = buf_sum_sq.Get<float>();
    LocalTensor<float> u_sum_dp = buf_sum_dp.Get<float>();
    LocalTensor<float> u_work = buf_work.Get<float>();
    LocalTensor<float> u_sc = buf_sc.Get<float>();
    LocalTensor<float> u_mask = buf_mask.Get<float>();

    GlobalTensor<bfloat16_t> g_hid, g_kv;
    GlobalTensor<float> g_qt, g_qkw, g_mask;
    g_hid.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden_bf16), T * HC * D);
    g_qt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(quarot_t_f32), 1024);
    g_kv.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kv_all_bf16), T * (HC + 1) * D);
    g_qkw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qk_weight_f32), HC * D);
    g_mask.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(token_mask_f32), T);

    // Load & transpose [32, 32] quarot_t ONCE per core so u_qorig[j, 0..32] = quarot_t[0..32, j]
    DataCopy(u_qt, g_qt, 1024);
    for (int32_t b = 0; b < NB; ++b) {
        u_off160.SetValue(b, static_cast<uint32_t>(b * 32 * 4));
    }
    PipeBarrier<PIPE_ALL>();
    for (int32_t j = 0; j < 32; ++j) {
        for (int32_t i = 0; i < 32; ++i) {
            u_qorig.SetValue(j * 32 + i, u_qt.GetValue(i * 32 + j));
        }
    }
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams mask_in{1, 4, 0, 0, 0};
    DataCopyPadExtParams<float> pad_zero{false, 0, 0, 0.0f};

    const int32_t total_rows = T * HC;
    for (int32_t row = blk_idx; row < total_rows; row += blk_dim) {
        const int32_t t = row / HC;
        const int32_t h = row % HC;
        const int32_t hid_base = row * D;
        const int32_t key_base = (t * (HC + 1) + h) * D;
        const int32_t val_base = (t * (HC + 1) + HC) * D;
        const int32_t qkw_base = h * D;

        // 1. Load hidden [5120] ONCE (stays in u_hf until final writeback!)
        DataCopy(u_kbf, g_hid[hid_base], D);
        DataCopy(u_qkw, g_qkw[qkw_base], D);
        DataCopyPad(u_mask, g_mask[t], mask_in, pad_zero);
        PipeBarrier<PIPE_ALL>();
        Cast(u_hf, u_kbf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_ALL>();

        // 2. Load key [5120] -> u_kf, compute sum_key_sq & u_qkw = qk_weight * key
        DataCopy(u_kbf, g_kv[key_base], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_kf, u_kbf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        Mul(u_tmp, u_kf, u_kf, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_tmp, u_work, D);
        Mul(u_qkw, u_qkw, u_kf, D); // u_qkw now holds `qk_weight * key` [160, 32]!
        PipeBarrier<PIPE_ALL>();
        float sum_key_sq = u_sc.GetValue(0);

        // 3. Vectorized QuaRot block-32 unrotation & dot/norm accumulation across all 160 blocks in UB!
        //    For each j in 0..32:
        //      u_col[0..160] = sum_{i=0..32} u_hf[b, i] * u_qorig[j, i]  (2 hardware vector ops!)
        Duplicate(u_sum_sq, 0.0f, NB);
        Duplicate(u_sum_dp, 0.0f, NB);
        PipeBarrier<PIPE_V>();
        for (int32_t j = 0; j < 32; ++j) {
            Mul(u_tmp, u_hf, u_qorig[j * 32], 32, NB, BinaryRepeatParams{1, 1, 1, 4, 4, 0});
            Gather(u_wkcol, u_qkw, u_off160, static_cast<uint32_t>(j * 4), NB);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(u_col, u_tmp, 32, NB, 1, 1, 4);
            PipeBarrier<PIPE_V>();
            Mul(u_sq, u_col, u_col, NB);
            Mul(u_wkcol, u_col, u_wkcol, NB);
            PipeBarrier<PIPE_V>();
            Add(u_sum_sq, u_sum_sq, u_sq, NB);
            Add(u_sum_dp, u_sum_dp, u_wkcol, NB);
            PipeBarrier<PIPE_V>();
        }
        ReduceSum(u_sc, u_sum_sq, u_work, NB);
        PipeBarrier<PIPE_ALL>();
        float sum_orig_sq = u_sc.GetValue(0);

        ReduceSum(u_sc, u_sum_dp, u_work, NB);
        PipeBarrier<PIPE_ALL>();
        float dot_raw = u_sc.GetValue(0);

        float denom_o = vec_sqrt_scalar(u_sc, sum_orig_sq * INV_D + eps);
        float denom_k = vec_sqrt_scalar(u_sc, sum_key_sq * INV_D + eps);
        float dot = dot_raw / (denom_o * denom_k) * INV_SQRT_D;

        float abs_d = (dot < 0.0f) ? -dot : dot;
        if (abs_d < 1e-6f) {
            abs_d = 1e-6f;
        }
        float mag = vec_sqrt_scalar(u_sc, abs_d);
        float signed_val = (dot < 0.0f) ? -mag : mag;
        float gate = (1.0f / (1.0f + vec_exp_scalar(u_sc, -signed_val))) * u_mask.GetValue(0);

        // 4. Load val [5120], update resident u_hf in place, write back BF16 ONCE!
        DataCopy(u_kbf, g_kv[val_base], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_kf, u_kbf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        Axpy(u_hf, u_kf, gate, D);
        PipeBarrier<PIPE_V>();
        Cast(u_kbf, u_hf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_hid[hid_base], u_kbf, D);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 15: dsv41_fused_kv_norm_rope_scatter (Ascend 910B1 / dav-c220-vec)
// Single-pass UB-resident SWA KV norm + interleaved partial RoPE[448..512] + paged scatter!
// Replaces 3 launches/layer (rms_norm + inplace_partial_rotary_mul + scatter_nd_update)
// with 1 AIV launch (120 -> 40 launches/step in Target, 9 -> 3 in DSpark)!
// =============================================================================
extern "C" __global__ __aicore__ void dsv41_fused_kv_norm_rope_scatter(
    GM_ADDR kv_raw_bf16,    // [T, 512] BF16
    GM_ADDR gamma_bf16,     // [512] BF16
    GM_ADDR cos_f32,        // [T, 64] F32 (interleaved [c0,c0,c1,c1,...])
    GM_ADDR sin_f32,        // [T, 64] F32 (interleaved [s0,s0,s1,s1,...])
    GM_ADDR slots_i32,      // [T] I32 flat slot index into paged cache
    GM_ADDR kv_cache_bf16,  // [total_slots, 512] BF16 (updated at flat_slots[r])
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

    constexpr int32_t D = 512;
    constexpr int32_t R = 64;
    constexpr int32_t R_OFF = 448;
    constexpr float INV_D = 1.0f / 512.0f;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_gbf, buf_gf, buf_xbf, buf_xf, buf_tmp;
    TBuf<TPosition::VECCALC> buf_cos, buf_sin, buf_r, buf_rswap, buf_work, buf_sc, buf_slot;
    pipe.InitBuffer(buf_gbf, D * sizeof(bfloat16_t));   // 1 KB
    pipe.InitBuffer(buf_gf, D * sizeof(float));         // 2 KB
    pipe.InitBuffer(buf_xbf, D * sizeof(bfloat16_t));   // 1 KB
    pipe.InitBuffer(buf_xf, D * sizeof(float));         // 2 KB
    pipe.InitBuffer(buf_tmp, D * sizeof(float));        // 2 KB
    pipe.InitBuffer(buf_cos, R * sizeof(float));        // 256 B
    pipe.InitBuffer(buf_sin, R * sizeof(float));        // 256 B
    pipe.InitBuffer(buf_r, R * sizeof(float));          // 256 B
    pipe.InitBuffer(buf_rswap, R * sizeof(float));      // 256 B
    pipe.InitBuffer(buf_work, 512);                     // 512 B
    pipe.InitBuffer(buf_sc, 32);                        // 32 B
    pipe.InitBuffer(buf_slot, 32);                      // 32 B (Total ~9.6 KB)

    LocalTensor<bfloat16_t> u_gbf = buf_gbf.Get<bfloat16_t>();
    LocalTensor<float> u_gf = buf_gf.Get<float>();
    LocalTensor<bfloat16_t> u_xbf = buf_xbf.Get<bfloat16_t>();
    LocalTensor<float> u_xf = buf_xf.Get<float>();
    LocalTensor<float> u_tmp = buf_tmp.Get<float>();
    LocalTensor<float> u_cos = buf_cos.Get<float>();
    LocalTensor<float> u_sin = buf_sin.Get<float>();
    LocalTensor<float> u_r = buf_r.Get<float>();
    LocalTensor<float> u_rswap = buf_rswap.Get<float>();
    LocalTensor<float> u_work = buf_work.Get<float>();
    LocalTensor<float> u_sc = buf_sc.Get<float>();
    LocalTensor<int32_t> u_slot = buf_slot.Get<int32_t>();

    GlobalTensor<bfloat16_t> g_x, g_gamma, g_cache;
    GlobalTensor<float> g_cos, g_sin;
    GlobalTensor<int32_t> g_slots;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kv_raw_bf16), (int64_t)T * D);
    g_gamma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gamma_bf16), D);
    g_cos.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_f32), (int64_t)T * R);
    g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin_f32), (int64_t)T * R);
    g_slots.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots_i32), T);
    g_cache.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kv_cache_bf16));

    // Load & upcast kv_norm weight [512] ONCE per AIV core
    DataCopy(u_gbf, g_gamma, D);
    PipeBarrier<PIPE_ALL>();
    Cast(u_gf, u_gbf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams slot_in{1, 4, 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_zero_i32{false, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        DataCopyPad(u_slot, g_slots[r], slot_in, pad_zero_i32);
        DataCopy(u_xbf, g_x[(int64_t)r * D], D);
        DataCopy(u_cos, g_cos[(int64_t)r * R], R);
        DataCopy(u_sin, g_sin[(int64_t)r * R], R);
        PipeBarrier<PIPE_ALL>();

        int32_t slot = u_slot.GetValue(0);
        if (slot < 0) {
            continue;
        }

        // 1. Exact RMSNorm(512) -> BF16
        Cast(u_xf, u_xbf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Mul(u_tmp, u_xf, u_xf, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_tmp, u_work, D);
        PipeBarrier<PIPE_ALL>();
        float denom = vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * INV_D + eps);
        float inv_rms = 1.0f / denom;

        Muls(u_xf, u_xf, inv_rms, D);
        PipeBarrier<PIPE_V>();
        Mul(u_xf, u_xf, u_gf, D);
        PipeBarrier<PIPE_V>();
        Cast(u_xbf, u_xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_V>();

        // 2. Exact interleaved partial RoPE on [448..512] (rotary_mode=1, on BF16-rounded normed KV)
        Cast(u_r, u_xbf[R_OFF], RoundMode::CAST_NONE, R);
        PipeBarrier<PIPE_ALL>();
        for (int32_t j = 0; j < 32; ++j) {
            float a = u_r.GetValue(2 * j);
            float b = u_r.GetValue(2 * j + 1);
            u_rswap.SetValue(2 * j, -b);
            u_rswap.SetValue(2 * j + 1, a);
        }
        PipeBarrier<PIPE_ALL>();
        Mul(u_r, u_r, u_cos, R);
        Mul(u_tmp, u_rswap, u_sin, R);
        PipeBarrier<PIPE_V>();
        Add(u_r, u_r, u_tmp, R);
        PipeBarrier<PIPE_V>();
        Cast(u_xbf[R_OFF], u_r, RoundMode::CAST_RINT, R);
        PipeBarrier<PIPE_ALL>();

        // 3. Direct paged scatter store into kv_cache[slot, 0..512]
        DataCopy(g_cache[(int64_t)slot * D], u_xbf, D);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 16: dsv41_fused_mhc_collapse_norm (Ascend 910B1 / dav-c220-vec)
// Single-pass collapse + RMSNorm:
//   x_in[t, d]   = BF16(sum_{c=0..3} float(hidden[t, c, d]) * pre_mix[t, c])
//   x_norm[t, d] = RMSNorm(x_in[t, :], gamma, eps)
// Used on Layer 0 / Engram Layers 1 & 14 Attn entry + Final Collapse+Norm!
// =============================================================================
extern "C" __global__ __aicore__ void dsv41_fused_mhc_collapse_norm(
    GM_ADDR hidden_bf16,    // [T, 4, 5120] BF16
    GM_ADDR pre_mix_f32,    // [T, 4] F32
    GM_ADDR gamma_bf16,     // [5120] BF16
    GM_ADDR y_norm_out,     // [T, 5120] BF16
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

    constexpr int32_t HC = 4;
    constexpr int32_t D = 5120;
    constexpr float INV_D = 1.0f / 5120.0f;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_gf, buf_bf, buf_f, buf_acc, buf_tmp, buf_work, buf_sc, buf_pm;
    pipe.InitBuffer(buf_gf, D * sizeof(float));         // 20 KB
    pipe.InitBuffer(buf_bf, D * sizeof(bfloat16_t));    // 10 KB
    pipe.InitBuffer(buf_f, D * sizeof(float));          // 20 KB
    pipe.InitBuffer(buf_acc, D * sizeof(float));        // 20 KB
    pipe.InitBuffer(buf_tmp, D * sizeof(float));        // 20 KB
    pipe.InitBuffer(buf_work, 2048);                    //  2 KB
    pipe.InitBuffer(buf_sc, 32);                        // 32 B
    pipe.InitBuffer(buf_pm, 32);                        // 32 B (Total ~92 KB)

    LocalTensor<float> u_gf = buf_gf.Get<float>();
    LocalTensor<bfloat16_t> u_bf = buf_bf.Get<bfloat16_t>();
    LocalTensor<float> u_f = buf_f.Get<float>();
    LocalTensor<float> u_acc = buf_acc.Get<float>();
    LocalTensor<float> u_tmp = buf_tmp.Get<float>();
    LocalTensor<float> u_work = buf_work.Get<float>();
    LocalTensor<float> u_sc = buf_sc.Get<float>();
    LocalTensor<float> u_pm = buf_pm.Get<float>();

    GlobalTensor<bfloat16_t> g_hid, g_gamma, g_out;
    GlobalTensor<float> g_pm;
    g_hid.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden_bf16), (int64_t)T * HC * D);
    g_pm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pre_mix_f32), (int64_t)T * HC);
    g_gamma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gamma_bf16), D);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_norm_out), (int64_t)T * D);

    DataCopy(u_bf, g_gamma, D);
    PipeBarrier<PIPE_ALL>();
    Cast(u_gf, u_bf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams pm_in{1, 16, 0, 0, 0};
    DataCopyPadExtParams<float> pad_zero{false, 0, 0, 0.0f};

    for (int32_t t = blk_idx; t < T; t += blk_dim) {
        DataCopyPad(u_pm, g_pm[(int64_t)t * HC], pm_in, pad_zero);
        PipeBarrier<PIPE_ALL>();

        DataCopy(u_bf, g_hid[((int64_t)t * HC) * D], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_acc, u_bf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Muls(u_acc, u_acc, u_pm.GetValue(0), D);
        PipeBarrier<PIPE_V>();

        for (int32_t c = 1; c < HC; ++c) {
            DataCopy(u_bf, g_hid[((int64_t)t * HC + c) * D], D);
            PipeBarrier<PIPE_ALL>();
            Cast(u_f, u_bf, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Axpy(u_acc, u_f, u_pm.GetValue(c), D);
            PipeBarrier<PIPE_V>();
        }

        // Round x_in to BF16 before RMSNorm (matches `mhc_pre.hin -> rms_norm` bit-for-bit!)
        Cast(u_bf, u_acc, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_V>();
        Cast(u_acc, u_bf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        Mul(u_tmp, u_acc, u_acc, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_tmp, u_work, D);
        PipeBarrier<PIPE_ALL>();
        float denom = vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * INV_D + eps);
        float inv_rms = 1.0f / denom;

        Muls(u_acc, u_acc, inv_rms, D);
        PipeBarrier<PIPE_V>();
        Mul(u_acc, u_acc, u_gf, D);
        PipeBarrier<PIPE_V>();
        Cast(u_bf, u_acc, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_out[(int64_t)t * D], u_bf, D);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 17: dsv41_fused_mhc_post_collapse_norm (Ascend 910B1 / dav-c220-vec)
// Single-pass UB-resident fusion of:
//   (1) Exact `aclnnMhcPost`:
//       hidden_next[t, c, d] = BF16(h_post[t, c] * h_out[t, d] + sum_{j=0..3} h_res[t, j, c] * hidden_in[t, j, d])
//   (2) Exact `mhc_collapse`:
//       x_in[t, d] = BF16(sum_{c=0..3} float(hidden_next[t, c, d]) * pre_mix_next[t, c])
//   (3) Exact `rms_norm`:
//       x_norm[t, d] = BF16(RMSNorm(x_in[t, :], gamma, eps))
//   (4) Optional (`emit_i8 != 0`) exact `dynamic_quant(INT8)`:
//       (x_i8[t, d], x_sc[t]) = DynamicQuant(x_norm[t, :])
// Enables overlapping ALL 80 calls to `aclnnMhcPreSinkhornV2` on `aux_stream`
// concurrently with SMLA+TP_RS and W4A8 MoE+EP8_RS (zero HBM re-read of 4-stream residual)!
// =============================================================================
extern "C" __global__ __aicore__ void dsv41_fused_mhc_post_collapse_norm(
    GM_ADDR hidden_in_bf16,    // [T, 4, 5120] BF16
    GM_ADDR h_res_f32,         // [T, 4, 4] F32 (row=in_head, col=out_head matching aclnnMhcPost!)
    GM_ADDR h_out_bf16,        // [T, 5120] BF16
    GM_ADDR h_post_f32,        // [T, 4] F32
    GM_ADDR pre_mix_next_f32,  // [T, 4] F32
    GM_ADDR gamma_bf16,        // [5120] BF16
    GM_ADDR hidden_next_bf16,  // [T, 4, 5120] BF16
    GM_ADDR x_norm_bf16,       // [T, 5120] BF16
    GM_ADDR x_i8_out,          // [T, 5120] I8  (used when emit_i8 != 0)
    GM_ADDR x_sc_out,          // [T] F32       (used when emit_i8 != 0)
    int64_t T64,
    int64_t emit_i8,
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

    constexpr int32_t HC = 4;
    constexpr int32_t D = 5120;
    constexpr float INV_D = 1.0f / 5120.0f;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_gf, buf_h_in, buf_hout_f, buf_acc_col, buf_out_c, buf_tmp, buf_bf;
    TBuf<TPosition::VECCALC> buf_work, buf_hp, buf_pm, buf_hr, buf_sc;
    pipe.InitBuffer(buf_gf, D * sizeof(float));              // 20 KB
    pipe.InitBuffer(buf_h_in, HC * D * sizeof(bfloat16_t));  // 40 KB (also aliases u_f16+u_i8 in step 4!)
    pipe.InitBuffer(buf_hout_f, D * sizeof(float));          // 20 KB
    pipe.InitBuffer(buf_acc_col, D * sizeof(float));         // 20 KB
    pipe.InitBuffer(buf_out_c, D * sizeof(float));           // 20 KB (also aliases u_i32 in step 4!)
    pipe.InitBuffer(buf_tmp, D * sizeof(float));             // 20 KB
    pipe.InitBuffer(buf_bf, D * sizeof(bfloat16_t));         // 10 KB
    pipe.InitBuffer(buf_work, 2048);                         //  2 KB
    pipe.InitBuffer(buf_hp, 32);
    pipe.InitBuffer(buf_pm, 32);
    pipe.InitBuffer(buf_hr, 64);
    pipe.InitBuffer(buf_sc, 32);                             // Total ~152 KB < 192 KB UB!

    LocalTensor<float> u_gf = buf_gf.Get<float>();
    LocalTensor<bfloat16_t> u_h_in = buf_h_in.Get<bfloat16_t>();
    LocalTensor<half> u_f16 = buf_h_in.Get<half>();
    LocalTensor<int8_t> u_i8 = buf_h_in.Get<int8_t>()[D * 2]; // offset 10240 bytes inside 40KB buf_h_in
    LocalTensor<float> u_hout_f = buf_hout_f.Get<float>();
    LocalTensor<float> u_acc_col = buf_acc_col.Get<float>();
    LocalTensor<float> u_out_c = buf_out_c.Get<float>();
    LocalTensor<int32_t> u_i32 = buf_out_c.Get<int32_t>();
    LocalTensor<float> u_tmp = buf_tmp.Get<float>();
    LocalTensor<bfloat16_t> u_bf = buf_bf.Get<bfloat16_t>();
    LocalTensor<float> u_work = buf_work.Get<float>();
    LocalTensor<float> u_hp = buf_hp.Get<float>();
    LocalTensor<float> u_pm = buf_pm.Get<float>();
    LocalTensor<float> u_hr = buf_hr.Get<float>();
    LocalTensor<float> u_sc = buf_sc.Get<float>();

    GlobalTensor<bfloat16_t> g_hid_in, g_hout, g_gamma, g_hid_next, g_xnorm;
    GlobalTensor<float> g_hres, g_hpost, g_pm, g_xsc;
    GlobalTensor<int8_t> g_xi8;
    g_hid_in.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden_in_bf16), (int64_t)T * HC * D);
    g_hres.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(h_res_f32), (int64_t)T * HC * HC);
    g_hout.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(h_out_bf16), (int64_t)T * D);
    g_hpost.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(h_post_f32), (int64_t)T * HC);
    g_pm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pre_mix_next_f32), (int64_t)T * HC);
    g_gamma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gamma_bf16), D);
    g_hid_next.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden_next_bf16), (int64_t)T * HC * D);
    g_xnorm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_norm_bf16), (int64_t)T * D);
    if (emit_i8 != 0) {
        g_xi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_i8_out), (int64_t)T * D);
        g_xsc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x_sc_out), T);
    }

    // Load & upcast gamma [5120] ONCE per AIV core
    DataCopy(u_bf, g_gamma, D);
    PipeBarrier<PIPE_ALL>();
    Cast(u_gf, u_bf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams p4_in{1, 16, 0, 0, 0};
    DataCopyExtParams p16_in{1, 64, 0, 0, 0};
    DataCopyPadExtParams<float> pad_zero{false, 0, 0, 0.0f};
    DataCopyExtParams sc_out{1, 4, 0, 0, 0};

    for (int32_t t = blk_idx; t < T; t += blk_dim) {
        DataCopyPad(u_hp, g_hpost[(int64_t)t * HC], p4_in, pad_zero);
        DataCopyPad(u_pm, g_pm[(int64_t)t * HC], p4_in, pad_zero);
        DataCopyPad(u_hr, g_hres[(int64_t)t * HC * HC], p16_in, pad_zero);
        DataCopy(u_bf, g_hout[(int64_t)t * D], D);
        DataCopy(u_h_in, g_hid_in[(int64_t)t * HC * D], HC * D);
        PipeBarrier<PIPE_ALL>();

        Cast(u_hout_f, u_bf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        float hp[4];
        float pm[4];
        float hr[16];
        for (int32_t i = 0; i < 4; ++i) {
            hp[i] = u_hp.GetValue(i);
            pm[i] = u_pm.GetValue(i);
        }
        for (int32_t i = 0; i < 16; ++i) {
            hr[i] = u_hr.GetValue(i);
        }

        // 1 & 2. Exact aclnnMhcPost (4 output streams) + immediate in-UB collapse into u_acc_col!
        for (int32_t c = 0; c < HC; ++c) {
            Muls(u_out_c, u_hout_f, hp[c], D);
            PipeBarrier<PIPE_V>();
            for (int32_t j = 0; j < HC; ++j) {
                Cast(u_tmp, u_h_in[j * D], RoundMode::CAST_NONE, D);
                PipeBarrier<PIPE_V>();
                Muls(u_tmp, u_tmp, hr[j * 4 + c], D);
                PipeBarrier<PIPE_V>();
                Add(u_out_c, u_out_c, u_tmp, D);
                PipeBarrier<PIPE_V>();
            }
            Cast(u_bf, u_out_c, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_hid_next[((int64_t)t * HC + c) * D], u_bf, D);

            // Accumulate BF16-rounded hidden_next[t, c, :] * pre_mix_next[t, c]
            Cast(u_tmp, u_bf, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            if (c == 0) {
                Muls(u_acc_col, u_tmp, pm[0], D);
            } else {
                Axpy(u_acc_col, u_tmp, pm[c], D);
            }
            PipeBarrier<PIPE_ALL>();
        }

        // 3. Exact BF16-rounded x_in -> RMSNorm -> x_norm BF16
        Cast(u_bf, u_acc_col, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_V>();
        Cast(u_out_c, u_bf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        Mul(u_tmp, u_out_c, u_out_c, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_tmp, u_work, D);
        PipeBarrier<PIPE_ALL>();
        float denom = vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * INV_D + eps);
        float inv_rms = 1.0f / denom;

        Muls(u_out_c, u_out_c, inv_rms, D);
        PipeBarrier<PIPE_V>();
        Mul(u_out_c, u_out_c, u_gf, D);
        PipeBarrier<PIPE_V>();
        Cast(u_bf, u_out_c, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_xnorm[(int64_t)t * D], u_bf, D);

        // 4. Optional exact DynamicQuant(INT8) (identical to Kernel 6 dsv41_fused_rms_norm_bf16_i8!)
        if (emit_i8 != 0) {
            Cast(u_out_c, u_bf, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Abs(u_tmp, u_out_c, D);
            PipeBarrier<PIPE_V>();
            ReduceMax(u_sc, u_tmp, u_work, D, false);
            PipeBarrier<PIPE_ALL>();
            float amax = u_sc.GetValue(0);
            float sc = amax / 127.0f;
            float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            u_sc.SetValue(0, sc);

            Muls(u_tmp, u_out_c, inv_sc, D);
            PipeBarrier<PIPE_V>();
            Maxs(u_tmp, u_tmp, -127.0f, D);
            PipeBarrier<PIPE_V>();
            Mins(u_tmp, u_tmp, 127.0f, D);
            PipeBarrier<PIPE_V>();
            Cast(u_i32, u_tmp, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_V>();
            Cast(u_tmp, u_i32, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Cast(u_f16, u_tmp, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Cast(u_i8, u_f16, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();

            DataCopy(g_xi8[(int64_t)t * D], u_i8, D);
            DataCopyPad(g_xsc[t], u_sc, sc_out);
            PipeBarrier<PIPE_ALL>();
        } else {
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// Kernel 18: dsv41_fused_router_pack_ep8_bf16_384
// Native 1214 W4A16 Group-32 MoE (E=384, K=6, H=5120 BF16):
//   Fuses sqrtsoftplus router + bias + top-6 + 64B-aligned EP8 BF16 pack:
//   [x_bf16 (10240 B) | topk_ids (24 B) | norm_w_f32 (24 B) | pad (16 B)] = 10304 B
// =============================================================================
extern "C" __global__ __aicore__ void dsv41_fused_router_pack_ep8_bf16_384(
    GM_ADDR logits_bf16,
    GM_ADDR gate_bias_f32,
    GM_ADDR x_bf16,
    GM_ADDR pack_out,
    int64_t T64,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    union { uint32_t u; float f; } sc_cvt;
    sc_cvt.u = static_cast<uint32_t>(scale_bits);
    const float scale = sc_cvt.f;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0) {
        return;
    }

    constexpr int32_t E = 384;
    constexpr int32_t K = 6;
    constexpr int32_t H_BYTES = 10240;
    constexpr int32_t PACK_BYTES = 10304; // 10240 + 24 + 24 + 16 = 161 * 64

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_bf16, buf_x, buf_bias, buf_tmp1, buf_tmp2;
    TBuf<TPosition::VECCALC> buf_scores, buf_choice, buf_red, buf_work, buf_ids, buf_w;
    TBuf<TPosition::VECCALC> buf_row;

    pipe.InitBuffer(buf_bf16, E * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_x, E * sizeof(float));
    pipe.InitBuffer(buf_bias, E * sizeof(float));
    pipe.InitBuffer(buf_tmp1, E * sizeof(float));
    pipe.InitBuffer(buf_tmp2, E * sizeof(float));
    pipe.InitBuffer(buf_scores, E * sizeof(float));
    pipe.InitBuffer(buf_choice, E * sizeof(float));
    pipe.InitBuffer(buf_red, 32);
    pipe.InitBuffer(buf_work, 512);
    pipe.InitBuffer(buf_ids, 32);
    pipe.InitBuffer(buf_w, 32);
    pipe.InitBuffer(buf_row, PACK_BYTES);

    LocalTensor<bfloat16_t> l_bf16 = buf_bf16.Get<bfloat16_t>();
    LocalTensor<float> l_f32 = buf_x.Get<float>();
    LocalTensor<float> bias_f32 = buf_bias.Get<float>();
    LocalTensor<float> tmp1 = buf_tmp1.Get<float>();
    LocalTensor<float> tmp2 = buf_tmp2.Get<float>();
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

    GlobalTensor<bfloat16_t> g_logits;
    GlobalTensor<float> g_bias;
    GlobalTensor<int8_t> g_x, g_out;
    g_logits.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits_bf16), (int64_t)T * E);
    g_bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gate_bias_f32), E);
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_bf16), (int64_t)T * H_BYTES);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(pack_out), (int64_t)T * PACK_BYTES);

    DataCopy(bias_f32, g_bias, E);
    PipeBarrier<PIPE_ALL>();

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        DataCopy(l_bf16, g_logits[(int64_t)r * E], E);
        DataCopy(row_ub, g_x[(int64_t)r * H_BYTES], H_BYTES);
        PipeBarrier<PIPE_ALL>();

        compute_router_row_ub(
            l_bf16, l_f32, bias_f32, tmp1, tmp2, scores, choice, red_dst, red_work, out_ids, out_w, E, K, scale);

        for (int32_t j = 0; j < K; ++j) {
            row_u32.SetValue(2560 + j, out_ids_u32.GetValue(j));
            row_u32.SetValue(2566 + j, out_w_u32.GetValue(j));
        }
        row_u32.SetValue(2572, 0u);
        row_u32.SetValue(2573, 0u);
        row_u32.SetValue(2574, 0u);
        row_u32.SetValue(2575, 0u);
        PipeBarrier<PIPE_ALL>();

        DataCopy(g_out[(int64_t)r * PACK_BYTES], row_ub, PACK_BYTES);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// Kernel 19: dsv41_fused_unpack_mask_bf16_384
// Unpacks [T_ep, 10304] I8 -> x_bf16_ep [T_ep, 5120], topk_ids [T_ep, 6], masked_w [T_ep, 6] BF16
// =============================================================================
extern "C" __global__ __aicore__ void dsv41_fused_unpack_mask_bf16_384(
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
    const int32_t first_exp = static_cast<int32_t>(first_exp64);
    const int32_t last_exp = static_cast<int32_t>(last_exp64);
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T_ep <= 0) {
        return;
    }

    constexpr int32_t H_BYTES = 10240;
    constexpr int32_t PACK_BYTES = 10304;
    constexpr int32_t K = 6;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_row, buf_ids, buf_mw;
    pipe.InitBuffer(buf_row, PACK_BYTES);
    pipe.InitBuffer(buf_ids, 32);
    pipe.InitBuffer(buf_mw, 32);

    LocalTensor<int8_t> row_ub = buf_row.Get<int8_t>();
    LocalTensor<uint32_t> row_u32 = buf_row.Get<uint32_t>();
    LocalTensor<float> row_f32 = buf_row.Get<float>();
    LocalTensor<int32_t> ids_ub = buf_ids.Get<int32_t>();
    LocalTensor<uint16_t> mw_ub = buf_mw.Get<uint16_t>();

    GlobalTensor<int8_t> g_pack, g_x;
    GlobalTensor<int32_t> g_ids;
    GlobalTensor<uint16_t> g_mw;
    g_pack.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(pack_ep), (int64_t)T_ep * PACK_BYTES);
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_bf16_ep), (int64_t)T_ep * H_BYTES);
    g_ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_ep), (int64_t)T_ep * K);
    g_mw.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(masked_w_bf16), (int64_t)T_ep * K);

    DataCopyExtParams ids_out{1, 24, 0, 0, 0};
    DataCopyExtParams mw_out{1, 12, 0, 0, 0};

    for (int32_t r = blk_idx; r < T_ep; r += blk_dim) {
        DataCopy(row_ub, g_pack[(int64_t)r * PACK_BYTES], PACK_BYTES);
        PipeBarrier<PIPE_ALL>();

        DataCopy(g_x[(int64_t)r * H_BYTES], row_ub, H_BYTES);

        for (int32_t j = 0; j < K; ++j) {
            int32_t eid = static_cast<int32_t>(row_u32.GetValue(2560 + j));
            ids_ub.SetValue(j, eid);
            if (eid >= first_exp && eid < last_exp) {
                float w = row_f32.GetValue(2566 + j);
                mw_ub.SetValue(j, f32_to_bf16_rne(w));
            } else {
                mw_ub.SetValue(j, static_cast<uint16_t>(0));
            }
        }
        PipeBarrier<PIPE_ALL>();

        DataCopyPad(g_ids[(int64_t)r * K], ids_ub, ids_out);
        DataCopyPad(g_mw[(int64_t)r * K], mw_ub, mw_out);
        PipeBarrier<PIPE_ALL>();
    }
}
