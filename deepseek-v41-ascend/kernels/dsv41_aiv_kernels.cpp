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

        // 3. Dynamic per-token INT8 quant directly from hot UB u_xf!
        Abs(u_tmp, u_xf, D);
        PipeBarrier<PIPE_V>();
        ReduceMax(u_sc, u_tmp, u_work, D, false);
        PipeBarrier<PIPE_ALL>();
        float amax = u_sc.GetValue(0);
        float sc = amax / 127.0f;
        float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        u_sc.SetValue(0, sc);

        Muls(u_tmp, u_xf, inv_sc, D);
        PipeBarrier<PIPE_V>();
        Maxs(u_tmp, u_tmp, -127.0f, D);
        PipeBarrier<PIPE_V>();
        Mins(u_tmp, u_tmp, 127.0f, D);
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
