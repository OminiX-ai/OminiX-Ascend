// =============================================================================
// mistral5_aiv_kernels.cpp — Standalone Ascend C (dav-c220-vec / Ascend 910B)
//                            fused AIV kernels for Mistral 5 Flash
//                            (NemoChonk-Flash-422B-A24B-Preview).
//
// Zero Python, 100% AclGraph-capturable, embedded as ELF via build.rs.
// =============================================================================

#include "kernel_operator.h"

using namespace AscendC;

namespace {

__aicore__ inline float bits_to_f32(uint32_t u) {
    union { uint32_t u; float f; } c;
    c.u = u;
    return c.f;
}

__aicore__ inline uint16_t f32_to_bf16_rne(float v) {
    union { float f; uint32_t u; } c;
    c.f = v;
    uint32_t u = c.u;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

__aicore__ inline float bf16_u16_to_f32(uint16_t b) {
    return bits_to_f32(static_cast<uint32_t>(b) << 16);
}

__aicore__ inline float bf16_round_f32(float v) {
    return bf16_u16_to_f32(f32_to_bf16_rne(v));
}

__aicore__ inline float e8m0_to_f32(uint8_t s) {
    if (s == 0u) {
        // OCP MX E8M0 0x00 = 2^-127 (IEEE 754 subnormal 0x00400000)
        return bits_to_f32(0x00400000u);
    }
    return bits_to_f32(static_cast<uint32_t>(s) << 23);
}

__aicore__ inline float e2m1_nib_to_f32(uint8_t nib) {
    static constexpr float LUT[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nib & 0x0Fu];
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

__aicore__ inline float vec_ln_scalar(LocalTensor<float>& tmp, float x) {
    tmp.SetValue(0, x);
    PipeBarrier<PIPE_ALL>();
    Ln(tmp, tmp, 8);
    PipeBarrier<PIPE_ALL>();
    return tmp.GetValue(0);
}

__aicore__ inline float vec_sigmoid_scalar(LocalTensor<float>& tmp, float x) {
    float e = vec_exp_scalar(tmp, -x);
    return 1.0f / (1.0f + e);
}

__aicore__ inline float clamped_relu2_scalar(LocalTensor<float>& tmp, float v, float scale) {
    if (v <= 0.0f) return 0.0f;
    float z = v / scale;
    if (z > 20.0f) z = 20.0f;
    float em2z = vec_exp_scalar(tmp, -2.0f * z);
    float th = (1.0f - em2z) / (1.0f + em2z);
    float r = scale * th;
    return r * r;
}

} // namespace

// =============================================================================
// 1. m5_init_wide_streams: embed [T, D] BF16 -> streams [T, 3, D] BF16
// =============================================================================
extern "C" __global__ __aicore__ void m5_init_wide_streams(
    GM_ADDR embed_bf16,
    GM_ADDR streams_bf16,
    int64_t T64,
    int64_t D64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0 || D <= 0) return;

    constexpr int32_t CHUNK = 4096;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, CHUNK * sizeof(bfloat16_t));
    LocalTensor<bfloat16_t> ub = buf.Get<bfloat16_t>();

    GlobalTensor<bfloat16_t> g_in, g_out;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(embed_bf16), static_cast<uint64_t>(T) * D);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(streams_bf16), static_cast<uint64_t>(T) * 3 * D);

    for (int32_t t = blk_idx; t < T; t += blk_dim) {
        for (int32_t off = 0; off < D; off += CHUNK) {
            int32_t len = (D - off < CHUNK) ? (D - off) : CHUNK;
            DataCopyExtParams cp{1, static_cast<uint32_t>(len * 2), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, static_cast<bfloat16_t>(0)};
            DataCopyPad(ub, g_in[static_cast<uint64_t>(t) * D + off], cp, pad);
            PipeBarrier<PIPE_ALL>();
            uint64_t base = static_cast<uint64_t>(t) * 3 * D + off;
            DataCopyPad(g_out[base], ub, cp);
            DataCopyPad(g_out[base + D], ub, cp);
            DataCopyPad(g_out[base + 2 * D], ub, cp);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// 2. m5_wide_residual_fused: 3-stream Wide Residual Write + Single/Dual Read + RMSNorm
// flags bit0 = DO_WRITE, bit1 = DO_EXTRA, bit2 = DO_READ2
// Supports arbitrary D <= 6144 (D=5632 -> single-pass UB-cached m1/m2, zero HBM re-read!)
// =============================================================================
extern "C" __global__ __aicore__ void m5_wide_residual_fused(
    GM_ADDR streams_in_bf16,   // [T, 3, D] BF16
    GM_ADDR update_bf16,       // [T, D] BF16 (when DO_WRITE)
    GM_ADDR extra_bf16,        // [T, D] BF16 (when DO_EXTRA)
    GM_ADDR write_logit_bf16,  // [3] BF16
    GM_ADDR ret_logit_bf16,    // [3] BF16
    GM_ADDR read_logit1_bf16,  // [3] BF16
    GM_ADDR weight1_bf16,      // [D] BF16
    GM_ADDR read_logit2_bf16,  // [3] BF16 (when DO_READ2)
    GM_ADDR weight2_bf16,      // [D] BF16 (when DO_READ2)
    GM_ADDR streams_out_bf16,  // [T, 3, D] BF16 (when DO_WRITE)
    GM_ADDR out1_bf16,         // [T, D] BF16
    GM_ADDR out2_bf16,         // [T, D] BF16 (when DO_READ2)
    int64_t T64,
    int64_t D64,
    int64_t flags,
    uint64_t max_forget_bits,
    uint64_t eps_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 6144) return;

    const bool do_write = (flags & 1) != 0;
    const bool do_extra = (flags & 2) != 0;
    const bool do_read2 = (flags & 4) != 0;
    const float max_forget = bits_to_f32(static_cast<uint32_t>(max_forget_bits));
    const float eps = bits_to_f32(static_cast<uint32_t>(eps_bits));

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    constexpr int32_t MAX_D = 6144;
    constexpr int32_t CHUNK = 1536; // 5632 = 3*1536 + 1024; all multiples of 64!

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_m1, b_m2, b_s0, b_s1, b_s2, b_u, b_bf, b_w, b_work, b_sc;
    pipe.InitBuffer(b_m1, MAX_D * sizeof(float));        // 24 KB
    pipe.InitBuffer(b_m2, MAX_D * sizeof(float));        // 24 KB
    pipe.InitBuffer(b_s0, CHUNK * sizeof(float));        //  6 KB
    pipe.InitBuffer(b_s1, CHUNK * sizeof(float));        //  6 KB
    pipe.InitBuffer(b_s2, CHUNK * sizeof(float));        //  6 KB
    pipe.InitBuffer(b_u,  CHUNK * sizeof(float));        //  6 KB
    pipe.InitBuffer(b_bf, CHUNK * sizeof(bfloat16_t));   //  3 KB
    pipe.InitBuffer(b_w,  CHUNK * sizeof(float));        //  6 KB
    pipe.InitBuffer(b_work, 2048);                       //  2 KB
    pipe.InitBuffer(b_sc, 256);                          //  0.25 KB  (Total ~83 KB << 192 KB)

    LocalTensor<float> m1_all = b_m1.Get<float>();
    LocalTensor<float> m2_all = b_m2.Get<float>();
    LocalTensor<float> s0 = b_s0.Get<float>();
    LocalTensor<float> s1 = b_s1.Get<float>();
    LocalTensor<float> s2 = b_s2.Get<float>();
    LocalTensor<float> u  = b_u.Get<float>();
    LocalTensor<bfloat16_t> bf = b_bf.Get<bfloat16_t>();
    LocalTensor<float> wf = b_w.Get<float>();
    LocalTensor<float> work = b_work.Get<float>();
    LocalTensor<float> sc = b_sc.Get<float>();
    LocalTensor<uint16_t> lg_u16 = b_sc.Get<uint16_t>(); // reuse top half? No, use b_bf!

    // Read small [3] BF16 logits into scalar floats using b_bf[0..16]
    LocalTensor<uint16_t> bf_u16 = b_bf.Get<uint16_t>();
    DataCopyExtParams cp3{1, 6, 0, 0, 0};
    DataCopyPadExtParams<uint16_t> pad_u16{false, 0, 0, 0};

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    float r0 = 1.0f, r1 = 1.0f, r2 = 1.0f;
    if (do_write) {
        GlobalTensor<uint16_t> g_wl, g_rl;
        g_wl.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(write_logit_bf16), 3);
        g_rl.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(ret_logit_bf16), 3);
        DataCopyPad(bf_u16, g_wl, cp3, pad_u16);
        PipeBarrier<PIPE_ALL>();
        float wl0 = bf16_u16_to_f32(bf_u16.GetValue(0));
        float wl1 = bf16_u16_to_f32(bf_u16.GetValue(1));
        float wl2 = bf16_u16_to_f32(bf_u16.GetValue(2));
        w0 = 2.0f * vec_sigmoid_scalar(sc, wl0);
        w1 = 2.0f * vec_sigmoid_scalar(sc, wl1);
        w2 = 2.0f * vec_sigmoid_scalar(sc, wl2);

        DataCopyPad(bf_u16, g_rl, cp3, pad_u16);
        PipeBarrier<PIPE_ALL>();
        float rl0 = bf16_u16_to_f32(bf_u16.GetValue(0));
        float rl1 = bf16_u16_to_f32(bf_u16.GetValue(1));
        float rl2 = bf16_u16_to_f32(bf_u16.GetValue(2));
        r0 = 1.0f - max_forget * vec_sigmoid_scalar(sc, -rl0);
        r1 = 1.0f - max_forget * vec_sigmoid_scalar(sc, -rl1);
        r2 = 1.0f - max_forget * vec_sigmoid_scalar(sc, -rl2);
    }

    GlobalTensor<uint16_t> g_r1;
    g_r1.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(read_logit1_bf16), 3);
    DataCopyPad(bf_u16, g_r1, cp3, pad_u16);
    PipeBarrier<PIPE_ALL>();
    float f1_0 = bf16_round_f32(vec_sigmoid_scalar(sc, bf16_u16_to_f32(bf_u16.GetValue(0))));
    float f1_1 = bf16_round_f32(vec_sigmoid_scalar(sc, bf16_u16_to_f32(bf_u16.GetValue(1))));
    float f1_2 = bf16_round_f32(vec_sigmoid_scalar(sc, bf16_u16_to_f32(bf_u16.GetValue(2))));

    float f2_0 = 0.0f, f2_1 = 0.0f, f2_2 = 0.0f;
    if (do_read2) {
        GlobalTensor<uint16_t> g_r2;
        g_r2.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(read_logit2_bf16), 3);
        DataCopyPad(bf_u16, g_r2, cp3, pad_u16);
        PipeBarrier<PIPE_ALL>();
        f2_0 = bf16_round_f32(vec_sigmoid_scalar(sc, bf16_u16_to_f32(bf_u16.GetValue(0))));
        f2_1 = bf16_round_f32(vec_sigmoid_scalar(sc, bf16_u16_to_f32(bf_u16.GetValue(1))));
        f2_2 = bf16_round_f32(vec_sigmoid_scalar(sc, bf16_u16_to_f32(bf_u16.GetValue(2))));
    }

    GlobalTensor<bfloat16_t> g_sin, g_sout, g_u, g_ex, g_w1, g_w2, g_o1, g_o2;
    g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(streams_in_bf16), static_cast<uint64_t>(T) * 3 * D);
    if (do_write) {
        g_u.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(update_bf16), static_cast<uint64_t>(T) * D);
        g_sout.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(streams_out_bf16), static_cast<uint64_t>(T) * 3 * D);
        if (do_extra) {
            g_ex.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(extra_bf16), static_cast<uint64_t>(T) * D);
        }
    }
    g_w1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight1_bf16), D);
    g_o1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out1_bf16), static_cast<uint64_t>(T) * D);
    if (do_read2) {
        g_w2.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight2_bf16), D);
        g_o2.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out2_bf16), static_cast<uint64_t>(T) * D);
    }

    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};

    for (int32_t t = blk_idx; t < T; t += blk_dim) {
        uint64_t s_row = static_cast<uint64_t>(t) * 3 * D;
        uint64_t u_row = static_cast<uint64_t>(t) * D;
        float ss1 = 0.0f;
        float ss2 = 0.0f;

        for (int32_t off = 0; off < D; off += CHUNK) {
            int32_t len = (D - off < CHUNK) ? (D - off) : CHUNK;
            DataCopyExtParams cp{1, static_cast<uint32_t>(len * 2), 0, 0, 0};

            DataCopyPad(bf, g_sin[s_row + off], cp, pad_bf);
            PipeBarrier<PIPE_ALL>();
            Cast(s0, bf, RoundMode::CAST_NONE, len);

            DataCopyPad(bf, g_sin[s_row + D + off], cp, pad_bf);
            PipeBarrier<PIPE_ALL>();
            Cast(s1, bf, RoundMode::CAST_NONE, len);

            DataCopyPad(bf, g_sin[s_row + 2 * D + off], cp, pad_bf);
            PipeBarrier<PIPE_ALL>();
            Cast(s2, bf, RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();

            if (do_write) {
                DataCopyPad(bf, g_u[u_row + off], cp, pad_bf);
                PipeBarrier<PIPE_ALL>();
                Cast(u, bf, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();
                if (do_extra) {
                    DataCopyPad(bf, g_ex[u_row + off], cp, pad_bf);
                    PipeBarrier<PIPE_ALL>();
                    Cast(wf, bf, RoundMode::CAST_NONE, len);
                    PipeBarrier<PIPE_V>();
                    Add(u, u, wf, len);
                    PipeBarrier<PIPE_V>();
                }
                // ns_i = bf16(s_i * r_i + u * w_i)
                Muls(s0, s0, r0, len);
                Muls(s1, s1, r1, len);
                Muls(s2, s2, r2, len);
                PipeBarrier<PIPE_V>();
                Axpy(s0, u, w0, len);
                Axpy(s1, u, w1, len);
                Axpy(s2, u, w2, len);
                PipeBarrier<PIPE_V>();

                Cast(bf, s0, RoundMode::CAST_RINT, len);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(g_sout[s_row + off], bf, cp);
                Cast(s0, bf, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_ALL>();

                Cast(bf, s1, RoundMode::CAST_RINT, len);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(g_sout[s_row + D + off], bf, cp);
                Cast(s1, bf, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_ALL>();

                Cast(bf, s2, RoundMode::CAST_RINT, len);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(g_sout[s_row + 2 * D + off], bf, cp);
                Cast(s2, bf, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_ALL>();
            }

            // mix1 = bf16(f1_0*s0 + f1_1*s1 + f1_2*s2)
            Muls(wf, s0, f1_0, len);
            PipeBarrier<PIPE_V>();
            Axpy(wf, s1, f1_1, len);
            PipeBarrier<PIPE_V>();
            Axpy(wf, s2, f1_2, len);
            PipeBarrier<PIPE_V>();
            Cast(bf, wf, RoundMode::CAST_RINT, len);
            PipeBarrier<PIPE_V>();
            Cast(wf, bf, RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();
            // Store into m1_all[off..off+len] & accumulate ss1
            LocalTensor<float> m1_dst = m1_all[off];
            Adds(m1_dst, wf, 0.0f, len);
            Mul(u, wf, wf, len);
            PipeBarrier<PIPE_V>();
            ReduceSum(sc, u, work, len);
            PipeBarrier<PIPE_ALL>();
            ss1 += sc.GetValue(0);

            if (do_read2) {
                Muls(wf, s0, f2_0, len);
                PipeBarrier<PIPE_V>();
                Axpy(wf, s1, f2_1, len);
                PipeBarrier<PIPE_V>();
                Axpy(wf, s2, f2_2, len);
                PipeBarrier<PIPE_V>();
                Cast(bf, wf, RoundMode::CAST_RINT, len);
                PipeBarrier<PIPE_V>();
                Cast(wf, bf, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();
                LocalTensor<float> m2_dst = m2_all[off];
                Adds(m2_dst, wf, 0.0f, len);
                Mul(u, wf, wf, len);
                PipeBarrier<PIPE_V>();
                ReduceSum(sc, u, work, len);
                PipeBarrier<PIPE_ALL>();
                ss2 += sc.GetValue(0);
            }
        }

        float rstd1 = 1.0f / vec_sqrt_scalar(sc, ss1 / static_cast<float>(D) + eps);
        float rstd2 = do_read2 ? (1.0f / vec_sqrt_scalar(sc, ss2 / static_cast<float>(D) + eps)) : 0.0f;

        // Pass 2: normalize directly from m1_all / m2_all in UB!
        for (int32_t off = 0; off < D; off += CHUNK) {
            int32_t len = (D - off < CHUNK) ? (D - off) : CHUNK;
            DataCopyExtParams cp{1, static_cast<uint32_t>(len * 2), 0, 0, 0};

            DataCopyPad(bf, g_w1[off], cp, pad_bf);
            PipeBarrier<PIPE_ALL>();
            Cast(wf, bf, RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();
            Muls(u, m1_all[off], rstd1, len);
            PipeBarrier<PIPE_V>();
            Mul(u, u, wf, len);
            PipeBarrier<PIPE_V>();
            Cast(bf, u, RoundMode::CAST_RINT, len);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(g_o1[u_row + off], bf, cp);
            PipeBarrier<PIPE_ALL>();

            if (do_read2) {
                DataCopyPad(bf, g_w2[off], cp, pad_bf);
                PipeBarrier<PIPE_ALL>();
                Cast(wf, bf, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();
                Muls(u, m2_all[off], rstd2, len);
                PipeBarrier<PIPE_V>();
                Mul(u, u, wf, len);
                PipeBarrier<PIPE_V>();
                Cast(bf, u, RoundMode::CAST_RINT, len);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(g_o2[u_row + off], bf, cp);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

// =============================================================================
// 3. m5_clamped_relu2: out = bf16(max(0, s * tanh(clamp(x / s, -20, 20)))^2)
// =============================================================================
extern "C" __global__ __aicore__ void m5_clamped_relu2(
    GM_ADDR x_bf16,
    GM_ADDR out_bf16,
    int64_t N64,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t N = N64;
    if (N <= 0) return;
    const float s = bits_to_f32(static_cast<uint32_t>(scale_bits));
    const float inv_s_neg2 = -2.0f / s;
    const float max_x = 20.0f * s;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    constexpr int32_t CHUNK = 4096;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_bf, b_x, b_e, b_num, b_den;
    pipe.InitBuffer(b_bf,  CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_x,   CHUNK * sizeof(float));
    pipe.InitBuffer(b_e,   CHUNK * sizeof(float));
    pipe.InitBuffer(b_num, CHUNK * sizeof(float));
    pipe.InitBuffer(b_den, CHUNK * sizeof(float));

    LocalTensor<bfloat16_t> bf = b_bf.Get<bfloat16_t>();
    LocalTensor<float> x = b_x.Get<float>();
    LocalTensor<float> e = b_e.Get<float>();
    LocalTensor<float> num = b_num.Get<float>();
    LocalTensor<float> den = b_den.Get<float>();

    GlobalTensor<bfloat16_t> g_in, g_out;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), static_cast<uint64_t>(N));
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(N));
    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};

    int64_t total_chunks = (N + CHUNK - 1) / CHUNK;
    for (int64_t c = blk_idx; c < total_chunks; c += blk_dim) {
        int64_t off = c * CHUNK;
        int32_t len = static_cast<int32_t>((N - off < CHUNK) ? (N - off) : CHUNK);
        int32_t vlen = ((len + 63) / 64) * 64;
        DataCopyExtParams cp{1, static_cast<uint32_t>(len * 2), 0, 0, 0};

        DataCopyPad(bf, g_in[off], cp, pad_bf);
        PipeBarrier<PIPE_ALL>();
        Cast(x, bf, RoundMode::CAST_NONE, vlen);
        PipeBarrier<PIPE_V>();

        // Clamp to [0, 20*s] -> e = exp(-2*x/s) -> tanh = (1-e)/(1+e) -> (s*tanh)^2
        Maxs(x, x, 0.0f, vlen);
        PipeBarrier<PIPE_V>();
        Mins(x, x, max_x, vlen);
        PipeBarrier<PIPE_V>();
        Muls(e, x, inv_s_neg2, vlen);
        PipeBarrier<PIPE_V>();
        Exp(e, e, vlen);
        PipeBarrier<PIPE_V>();

        Muls(num, e, -1.0f, vlen);
        Adds(den, e, 1.0f, vlen);
        PipeBarrier<PIPE_V>();
        Adds(num, num, 1.0f, vlen);
        PipeBarrier<PIPE_V>();
        Div(x, num, den, vlen);
        PipeBarrier<PIPE_V>();
        Muls(x, x, s, vlen);
        PipeBarrier<PIPE_V>();
        Mul(x, x, x, vlen);
        PipeBarrier<PIPE_V>();

        Cast(bf, x, RoundMode::CAST_RINT, vlen);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_out[off], bf, cp);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// 4. m5_causal_conv1d_silu: Zero-copy strided causal depthwise conv1d (k=4) + SiLU
// Reads x [T, X_STRIDE] BF16 (channels [0..C)), state [3, C] BF16, weight [C, 4] BF16
// Writes out [T, C] BF16, new_state [3, C] BF16
// =============================================================================
extern "C" __global__ __aicore__ void m5_causal_conv1d_silu(
    GM_ADDR state_in_bf16,   // [3, C] BF16
    GM_ADDR x_bf16,          // [T, X_STRIDE] BF16
    GM_ADDR weight_bf16,     // [C, 4] BF16
    GM_ADDR out_bf16,        // [T, C] BF16
    GM_ADDR state_out_bf16,  // [3, C] BF16
    int64_t T64,
    int64_t C64,
    int64_t X_STRIDE64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t C = static_cast<int32_t>(C64);
    const int32_t X_STRIDE = static_cast<int32_t>(X_STRIDE64);
    if (T <= 0 || C <= 0) return;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    constexpr int32_t CHUNK = 256;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_w0, b_w1, b_w2, b_w3, b_s0, b_s1, b_s2, b_xt, b_y, b_tmp, b_bf, b_wraw;
    pipe.InitBuffer(b_w0,   CHUNK * sizeof(float));
    pipe.InitBuffer(b_w1,   CHUNK * sizeof(float));
    pipe.InitBuffer(b_w2,   CHUNK * sizeof(float));
    pipe.InitBuffer(b_w3,   CHUNK * sizeof(float));
    pipe.InitBuffer(b_s0,   CHUNK * sizeof(float));
    pipe.InitBuffer(b_s1,   CHUNK * sizeof(float));
    pipe.InitBuffer(b_s2,   CHUNK * sizeof(float));
    pipe.InitBuffer(b_xt,   CHUNK * sizeof(float));
    pipe.InitBuffer(b_y,    CHUNK * sizeof(float));
    pipe.InitBuffer(b_tmp,  CHUNK * sizeof(float));
    pipe.InitBuffer(b_bf,   CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_wraw, CHUNK * 4 * sizeof(uint16_t));

    LocalTensor<float> w0 = b_w0.Get<float>();
    LocalTensor<float> w1 = b_w1.Get<float>();
    LocalTensor<float> w2 = b_w2.Get<float>();
    LocalTensor<float> w3 = b_w3.Get<float>();
    LocalTensor<float> s0 = b_s0.Get<float>();
    LocalTensor<float> s1 = b_s1.Get<float>();
    LocalTensor<float> s2 = b_s2.Get<float>();
    LocalTensor<float> xt = b_xt.Get<float>();
    LocalTensor<float> y  = b_y.Get<float>();
    LocalTensor<float> tmp = b_tmp.Get<float>();
    LocalTensor<bfloat16_t> bf = b_bf.Get<bfloat16_t>();
    LocalTensor<uint16_t> wraw = b_wraw.Get<uint16_t>();

    GlobalTensor<bfloat16_t> g_sin, g_sout, g_x, g_out;
    GlobalTensor<uint16_t> g_w;
    g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(state_in_bf16), static_cast<uint64_t>(3) * C);
    g_sout.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(state_out_bf16), static_cast<uint64_t>(3) * C);
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), static_cast<uint64_t>(T) * X_STRIDE);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(T) * C);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(weight_bf16), static_cast<uint64_t>(C) * 4);

    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};
    DataCopyPadExtParams<uint16_t> pad_u16{false, 0, 0, 0};

    int32_t n_chunks = (C + CHUNK - 1) / CHUNK;
    for (int32_t ch = blk_idx; ch < n_chunks; ch += blk_dim) {
        int32_t c0 = ch * CHUNK;
        int32_t len = (C - c0 < CHUNK) ? (C - c0) : CHUNK;
        int32_t vlen = ((len + 63) / 64) * 64;
        DataCopyExtParams cp_c{1, static_cast<uint32_t>(len * 2), 0, 0, 0};
        DataCopyExtParams cp_w{1, static_cast<uint32_t>(len * 4 * 2), 0, 0, 0};

        // Load & deinterleave weight [len, 4] -> w0, w1, w2, w3
        DataCopyPad(wraw, g_w[static_cast<uint64_t>(c0) * 4], cp_w, pad_u16);
        PipeBarrier<PIPE_ALL>();
        for (int32_t i = 0; i < len; ++i) {
            w0.SetValue(i, bf16_u16_to_f32(wraw.GetValue(i * 4 + 0)));
            w1.SetValue(i, bf16_u16_to_f32(wraw.GetValue(i * 4 + 1)));
            w2.SetValue(i, bf16_u16_to_f32(wraw.GetValue(i * 4 + 2)));
            w3.SetValue(i, bf16_u16_to_f32(wraw.GetValue(i * 4 + 3)));
        }
        // Load initial conv state [0, 1, 2]
        DataCopyPad(bf, g_sin[c0], cp_c, pad_bf);
        PipeBarrier<PIPE_ALL>();
        Cast(s0, bf, RoundMode::CAST_NONE, vlen);
        DataCopyPad(bf, g_sin[C + c0], cp_c, pad_bf);
        PipeBarrier<PIPE_ALL>();
        Cast(s1, bf, RoundMode::CAST_NONE, vlen);
        DataCopyPad(bf, g_sin[2 * C + c0], cp_c, pad_bf);
        PipeBarrier<PIPE_ALL>();
        Cast(s2, bf, RoundMode::CAST_NONE, vlen);
        PipeBarrier<PIPE_ALL>();

        for (int32_t t = 0; t < T; ++t) {
            DataCopyPad(bf, g_x[static_cast<uint64_t>(t) * X_STRIDE + c0], cp_c, pad_bf);
            PipeBarrier<PIPE_ALL>();
            Cast(xt, bf, RoundMode::CAST_NONE, vlen);
            PipeBarrier<PIPE_V>();

            Mul(y, w0, s0, vlen);
            Mul(tmp, w1, s1, vlen);
            PipeBarrier<PIPE_V>();
            Add(y, y, tmp, vlen);
            Mul(tmp, w2, s2, vlen);
            PipeBarrier<PIPE_V>();
            Add(y, y, tmp, vlen);
            Mul(tmp, w3, xt, vlen);
            PipeBarrier<PIPE_V>();
            Add(y, y, tmp, vlen);
            PipeBarrier<PIPE_V>();

            // SiLU: y / (1 + exp(-y))
            Muls(tmp, y, -1.0f, vlen);
            PipeBarrier<PIPE_V>();
            Exp(tmp, tmp, vlen);
            PipeBarrier<PIPE_V>();
            Adds(tmp, tmp, 1.0f, vlen);
            PipeBarrier<PIPE_V>();
            Div(tmp, y, tmp, vlen);
            PipeBarrier<PIPE_V>();

            Cast(bf, tmp, RoundMode::CAST_RINT, vlen);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(g_out[static_cast<uint64_t>(t) * C + c0], bf, cp_c);
            PipeBarrier<PIPE_ALL>();

            // Shift conv state
            Adds(s0, s1, 0.0f, vlen);
            PipeBarrier<PIPE_V>();
            Adds(s1, s2, 0.0f, vlen);
            PipeBarrier<PIPE_V>();
            Adds(s2, xt, 0.0f, vlen);
            PipeBarrier<PIPE_V>();
        }

        // Write updated conv state
        Cast(bf, s0, RoundMode::CAST_RINT, vlen);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_sout[c0], bf, cp_c);
        PipeBarrier<PIPE_ALL>();

        Cast(bf, s1, RoundMode::CAST_RINT, vlen);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_sout[C + c0], bf, cp_c);
        PipeBarrier<PIPE_ALL>();

        Cast(bf, s2, RoundMode::CAST_RINT, vlen);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_sout[2 * C + c0], bf, cp_c);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// 5. m5_gdp_step_packed: UB-resident 3-step Householder Gated Delta Product (K=128, V=64)
// Grid: H * 8 blocks (each block owns 8 V-rows of 1 head -> S_tile [8, 128] = 4 KB in UB!)
// ZERO HBM state reload across t = 0..T-1!
// =============================================================================
extern "C" __global__ __aicore__ void m5_gdp_step_packed(
    GM_ADDR conv_qkv_bf16,     // [T, 704*H] BF16
    GM_ADDR qkv_gate_db_bf16,  // [T, 772*H] BF16
    GM_ADDR a_log_f32,         // [H] F32
    GM_ADDR dt_bias_f32,       // [H] F32
    GM_ADDR init_state_f32,    // [H, 64, 128] F32
    GM_ADDR out_bf16,          // [T, H, 64] BF16
    GM_ADDR out_state_f32,     // [H, 64, 128] F32 (if save_snaps==0) OR [T, H, 64, 128] F32
    int64_t T64,
    int64_t H64,
    int64_t save_snaps,
    uint64_t lower_bound_bits,
    uint64_t q_scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t H = static_cast<int32_t>(H64);
    if (T <= 0 || H <= 0) return;

    const float lower_bound = bits_to_f32(static_cast<uint32_t>(lower_bound_bits));
    const float q_scale = bits_to_f32(static_cast<uint32_t>(q_scale_bits));

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    const int32_t total_tiles = H * 8;

    const int32_t conv_stride = 704 * H;
    const int32_t proj_stride = 772 * H;
    const int32_t k_off_base = 128 * H;
    const int32_t v_off_base = 512 * H;
    const int32_t dec_off = 768 * H;
    const int32_t beta_off = 769 * H;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_s, b_kv, b_tmp, b_bf, b_vbf, b_out, b_work, b_sc;
    pipe.InitBuffer(b_s,    8 * 128 * sizeof(float));     // 4 KB
    pipe.InitBuffer(b_kv,   128 * sizeof(float));         // 0.5 KB
    pipe.InitBuffer(b_tmp,  128 * sizeof(float));         // 0.5 KB
    pipe.InitBuffer(b_bf,   128 * sizeof(bfloat16_t));    // 0.25 KB
    pipe.InitBuffer(b_vbf,  32);                          // 8 BF16 (16 B)
    pipe.InitBuffer(b_out,  32);                          // 8 BF16 (16 B)
    pipe.InitBuffer(b_work, 512);
    pipe.InitBuffer(b_sc,   64);

    LocalTensor<float> S = b_s.Get<float>();
    LocalTensor<float> kv = b_kv.Get<float>();
    LocalTensor<float> tmp = b_tmp.Get<float>();
    LocalTensor<bfloat16_t> bf128 = b_bf.Get<bfloat16_t>();
    LocalTensor<uint16_t> u16_sm = b_vbf.Get<uint16_t>();
    LocalTensor<uint16_t> out_u16 = b_out.Get<uint16_t>();
    LocalTensor<float> work = b_work.Get<float>();
    LocalTensor<float> sc = b_sc.Get<float>();

    GlobalTensor<bfloat16_t> g_conv;
    GlobalTensor<uint16_t> g_conv_u16, g_proj_u16, g_out_u16;
    GlobalTensor<float> g_alog, g_dtb, g_s_in, g_s_out;
    g_conv.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_qkv_bf16), static_cast<uint64_t>(T) * conv_stride);
    g_conv_u16.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(conv_qkv_bf16), static_cast<uint64_t>(T) * conv_stride);
    g_proj_u16.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(qkv_gate_db_bf16), static_cast<uint64_t>(T) * proj_stride);
    g_out_u16.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(out_bf16), static_cast<uint64_t>(T) * H * 64);
    g_alog.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a_log_f32), H);
    g_dtb.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt_bias_f32), H);
    g_s_in.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(init_state_f32), static_cast<uint64_t>(H) * 64 * 128);
    g_s_out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_state_f32),
                            static_cast<uint64_t>(save_snaps ? T : 1) * H * 64 * 128);

    DataCopyExtParams cp_1f{1, 4, 0, 0, 0};
    DataCopyExtParams cp_1u16{1, 2, 0, 0, 0};
    DataCopyExtParams cp_3u16{1, 6, 0, 0, 0};
    DataCopyExtParams cp_8u16{1, 16, 0, 0, 0};
    DataCopyExtParams cp_128bf{1, 256, 0, 0, 0};
    DataCopyPadExtParams<float> pad_f{false, 0, 0, 0.0f};
    DataCopyPadExtParams<uint16_t> pad_u16{false, 0, 0, 0};
    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};

    for (int32_t tile = blk_idx; tile < total_tiles; tile += blk_dim) {
        int32_t h = tile / 8;
        int32_t v_base = (tile % 8) * 8;

        DataCopyPad(sc, g_alog[h], cp_1f, pad_f);
        PipeBarrier<PIPE_ALL>();
        float alog_h = sc.GetValue(0);
        DataCopyPad(sc, g_dtb[h], cp_1f, pad_f);
        PipeBarrier<PIPE_ALL>();
        float dtb_h = sc.GetValue(0);
        float neg_exp_a = -vec_exp_scalar(sc, alog_h);

        // Load S[h, v_base..v_base+8, 0..128] once!
        uint64_t s_tile_off = static_cast<uint64_t>(h) * (64 * 128) + static_cast<uint64_t>(v_base) * 128;
        DataCopy(S, g_s_in[s_tile_off], 8 * 128);
        PipeBarrier<PIPE_ALL>();

        for (int32_t t = 0; t < T; ++t) {
            uint64_t conv_row = static_cast<uint64_t>(t) * conv_stride;
            uint64_t proj_row = static_cast<uint64_t>(t) * proj_stride;

            // 1. Decay gate
            DataCopyPad(u16_sm, g_proj_u16[proj_row + dec_off + h], cp_1u16, pad_u16);
            PipeBarrier<PIPE_ALL>();
            float x_dec = bf16_u16_to_f32(u16_sm.GetValue(0)) + dtb_h;
            float sp = (x_dec <= 20.0f) ? vec_ln_scalar(sc, 1.0f + vec_exp_scalar(sc, x_dec)) : x_dec;
            float g = neg_exp_a * sp;
            if (g < lower_bound) g = lower_bound;
            float eg = vec_exp_scalar(sc, g);
            Muls(S, S, eg, 8 * 128);
            PipeBarrier<PIPE_V>();

            // Load 3 beta values
            DataCopyPad(u16_sm, g_proj_u16[proj_row + beta_off + h * 3], cp_3u16, pad_u16);
            PipeBarrier<PIPE_ALL>();
            float betas[3];
            for (int32_t m = 0; m < 3; ++m) {
                betas[m] = vec_sigmoid_scalar(sc, bf16_u16_to_f32(u16_sm.GetValue(m)));
            }

            // 2. Three Householder delta-rule updates
            uint64_t k_th = conv_row + k_off_base + static_cast<uint64_t>(h) * 384;
            uint64_t v_th = conv_row + v_off_base + static_cast<uint64_t>(h) * 192;
            for (int32_t m = 0; m < 3; ++m) {
                DataCopyPad(bf128, g_conv[k_th + m * 128], cp_128bf, pad_bf);
                DataCopyPad(u16_sm, g_conv_u16[v_th + m * 64 + v_base], cp_8u16, pad_u16);
                PipeBarrier<PIPE_ALL>();

                Cast(kv, bf128, RoundMode::CAST_NONE, 128);
                PipeBarrier<PIPE_V>();
                Mul(tmp, kv, kv, 128);
                PipeBarrier<PIPE_V>();
                ReduceSum(sc, tmp, work, 128);
                PipeBarrier<PIPE_ALL>();
                float k_inv = 1.0f / vec_sqrt_scalar(sc, sc.GetValue(0) + 1e-6f);
                Muls(kv, kv, k_inv, 128);
                PipeBarrier<PIPE_V>();

                float bm = betas[m];
                for (int32_t r = 0; r < 8; ++r) {
                    LocalTensor<float> sr = S[r * 128];
                    Mul(tmp, sr, kv, 128);
                    PipeBarrier<PIPE_V>();
                    ReduceSum(sc, tmp, work, 128);
                    PipeBarrier<PIPE_ALL>();
                    float vp = sc.GetValue(0);
                    float vr = bf16_u16_to_f32(u16_sm.GetValue(r));
                    float delta = bm * (vr - vp);
                    Axpy(sr, kv, delta, 128);
                    PipeBarrier<PIPE_V>();
                }
            }

            // 3. Query read after all 3 updates
            DataCopyPad(bf128, g_conv[conv_row + static_cast<uint64_t>(h) * 128], cp_128bf, pad_bf);
            PipeBarrier<PIPE_ALL>();
            Cast(kv, bf128, RoundMode::CAST_NONE, 128);
            PipeBarrier<PIPE_V>();
            Mul(tmp, kv, kv, 128);
            PipeBarrier<PIPE_V>();
            ReduceSum(sc, tmp, work, 128);
            PipeBarrier<PIPE_ALL>();
            float q_inv = q_scale / vec_sqrt_scalar(sc, sc.GetValue(0) + 1e-6f);
            Muls(kv, kv, q_inv, 128);
            PipeBarrier<PIPE_V>();

            for (int32_t r = 0; r < 8; ++r) {
                LocalTensor<float> sr = S[r * 128];
                Mul(tmp, sr, kv, 128);
                PipeBarrier<PIPE_V>();
                ReduceSum(sc, tmp, work, 128);
                PipeBarrier<PIPE_ALL>();
                out_u16.SetValue(r, f32_to_bf16_rne(sc.GetValue(0)));
            }
            PipeBarrier<PIPE_ALL>();
            uint64_t oo = (static_cast<uint64_t>(t) * H + h) * 64 + v_base;
            DataCopyPad(g_out_u16[oo], out_u16, cp_8u16);
            if (save_snaps) {
                uint64_t snap_off = static_cast<uint64_t>(t) * H * (64 * 128) + s_tile_off;
                DataCopy(g_s_out[snap_off], S, 8 * 128);
            }
            PipeBarrier<PIPE_ALL>();
        }

        if (!save_snaps) {
            DataCopy(g_s_out[s_tile_off], S, 8 * 128);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// 6. m5_gated_rms_norm: out = rms_norm(x * silu(gate), eps) * weight (D=64)
// Supports packed strided gate (gate_stride > 0, gate_col_off = 704*H) OR dense (gate_stride == 0)
// =============================================================================
extern "C" __global__ __aicore__ void m5_gated_rms_norm(
    GM_ADDR x_bf16,      // [T, H, 64] BF16
    GM_ADDR gate_bf16,   // [T, H, 64] OR [T, gate_stride] BF16
    GM_ADDR weight_bf16, // [H * 64] BF16
    GM_ADDR out_bf16,    // [T, H, 64] BF16
    int64_t T64,
    int64_t H64,
    int64_t gate_stride64,
    int64_t gate_col_off64,
    uint64_t eps_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t H = static_cast<int32_t>(H64);
    if (T <= 0 || H <= 0) return;

    const int32_t gate_stride = static_cast<int32_t>(gate_stride64);
    const int32_t gate_col_off = static_cast<int32_t>(gate_col_off64);
    const float eps = bits_to_f32(static_cast<uint32_t>(eps_bits));

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    const int32_t total = T * H;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x, b_g, b_w, b_tmp, b_bf, b_work, b_sc;
    pipe.InitBuffer(b_x, 64 * sizeof(float));
    pipe.InitBuffer(b_g, 64 * sizeof(float));
    pipe.InitBuffer(b_w, 64 * sizeof(float));
    pipe.InitBuffer(b_tmp, 64 * sizeof(float));
    pipe.InitBuffer(b_bf, 64 * sizeof(bfloat16_t));
    pipe.InitBuffer(b_work, 256);
    pipe.InitBuffer(b_sc, 64);

    LocalTensor<float> x = b_x.Get<float>();
    LocalTensor<float> g = b_g.Get<float>();
    LocalTensor<float> w = b_w.Get<float>();
    LocalTensor<float> tmp = b_tmp.Get<float>();
    LocalTensor<bfloat16_t> bf = b_bf.Get<bfloat16_t>();
    LocalTensor<float> work = b_work.Get<float>();
    LocalTensor<float> sc = b_sc.Get<float>();

    GlobalTensor<bfloat16_t> g_x, g_gate, g_w, g_out;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), static_cast<uint64_t>(T) * H * 64);
    g_gate.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_bf16),
                           static_cast<uint64_t>(T) * (gate_stride > 0 ? gate_stride : H * 64));
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight_bf16), static_cast<uint64_t>(H) * 64);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(T) * H * 64);

    DataCopyExtParams cp64{1, 128, 0, 0, 0};
    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};

    for (int32_t idx = blk_idx; idx < total; idx += blk_dim) {
        int32_t t = idx / H;
        int32_t h = idx % H;
        uint64_t base = static_cast<uint64_t>(idx) * 64;
        uint64_t gbase = (gate_stride > 0)
            ? (static_cast<uint64_t>(t) * gate_stride + gate_col_off + static_cast<uint64_t>(h) * 64)
            : base;

        DataCopyPad(bf, g_x[base], cp64, pad_bf);
        PipeBarrier<PIPE_ALL>();
        Cast(x, bf, RoundMode::CAST_NONE, 64);

        DataCopyPad(bf, g_gate[gbase], cp64, pad_bf);
        PipeBarrier<PIPE_ALL>();
        Cast(g, bf, RoundMode::CAST_NONE, 64);

        DataCopyPad(bf, g_w[static_cast<uint64_t>(h) * 64], cp64, pad_bf);
        PipeBarrier<PIPE_ALL>();
        Cast(w, bf, RoundMode::CAST_NONE, 64);
        PipeBarrier<PIPE_V>();

        // silu(g) = g / (1 + exp(-g))
        Muls(tmp, g, -1.0f, 64);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, 64);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, 64);
        PipeBarrier<PIPE_V>();
        Div(tmp, g, tmp, 64);
        PipeBarrier<PIPE_V>();
        Mul(x, x, tmp, 64); // y = x * silu(g)
        PipeBarrier<PIPE_V>();

        Mul(tmp, x, x, 64);
        PipeBarrier<PIPE_V>();
        ReduceSum(sc, tmp, work, 64);
        PipeBarrier<PIPE_ALL>();
        float rstd = 1.0f / vec_sqrt_scalar(sc, sc.GetValue(0) * (1.0f / 64.0f) + eps);

        Muls(x, x, rstd, 64);
        PipeBarrier<PIPE_V>();
        Mul(x, x, w, 64);
        PipeBarrier<PIPE_V>();
        Cast(bf, x, RoundMode::CAST_RINT, 64);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_out[base], bf, cp64);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// 7. m5_layer_norm_bf16: Exact FP32 LayerNorm for DSA Indexer (D = 128 or 5632)
// =============================================================================
extern "C" __global__ __aicore__ void m5_layer_norm_bf16(
    GM_ADDR x_bf16,
    GM_ADDR w_bf16,
    GM_ADDR b_bf16,
    GM_ADDR out_bf16,
    int64_t T64,
    int64_t D64,
    uint64_t eps_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 8192) return;
    const float eps = bits_to_f32(static_cast<uint32_t>(eps_bits));

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    constexpr int32_t MAX_D = 8192;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x, b_w, b_b, b_tmp, b_bf, b_work, b_sc;
    pipe.InitBuffer(b_x, MAX_D * sizeof(float));
    pipe.InitBuffer(b_w, MAX_D * sizeof(float));
    pipe.InitBuffer(b_b, MAX_D * sizeof(float));
    pipe.InitBuffer(b_tmp, MAX_D * sizeof(float));
    pipe.InitBuffer(b_bf, MAX_D * sizeof(bfloat16_t));
    pipe.InitBuffer(b_work, 2048);
    pipe.InitBuffer(b_sc, 64);

    LocalTensor<float> x = b_x.Get<float>();
    LocalTensor<float> w = b_w.Get<float>();
    LocalTensor<float> b = b_b.Get<float>();
    LocalTensor<float> tmp = b_tmp.Get<float>();
    LocalTensor<bfloat16_t> bf = b_bf.Get<bfloat16_t>();
    LocalTensor<float> work = b_work.Get<float>();
    LocalTensor<float> sc = b_sc.Get<float>();

    GlobalTensor<bfloat16_t> g_x, g_w, g_b, g_out;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), static_cast<uint64_t>(T) * D);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_bf16), D);
    g_b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b_bf16), D);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(T) * D);

    DataCopyExtParams cp{1, static_cast<uint32_t>(D * 2), 0, 0, 0};
    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};

    DataCopyPad(bf, g_w, cp, pad_bf);
    PipeBarrier<PIPE_ALL>();
    Cast(w, bf, RoundMode::CAST_NONE, D);
    DataCopyPad(bf, g_b, cp, pad_bf);
    PipeBarrier<PIPE_ALL>();
    Cast(b, bf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_ALL>();

    for (int32_t t = blk_idx; t < T; t += blk_dim) {
        DataCopyPad(bf, g_x[static_cast<uint64_t>(t) * D], cp, pad_bf);
        PipeBarrier<PIPE_ALL>();
        Cast(x, bf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        ReduceSum(sc, x, work, D);
        PipeBarrier<PIPE_ALL>();
        float mean = sc.GetValue(0) / static_cast<float>(D);

        Adds(x, x, -mean, D);
        PipeBarrier<PIPE_V>();
        Mul(tmp, x, x, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(sc, tmp, work, D);
        PipeBarrier<PIPE_ALL>();
        float rstd = 1.0f / vec_sqrt_scalar(sc, sc.GetValue(0) / static_cast<float>(D) + eps);

        Muls(x, x, rstd, D);
        PipeBarrier<PIPE_V>();
        Mul(x, x, w, D);
        PipeBarrier<PIPE_V>();
        Add(x, x, b, D);
        PipeBarrier<PIPE_V>();
        Cast(bf, x, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_out[static_cast<uint64_t>(t) * D], bf, cp);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// 8. m5_dsa_indexer_scores: Lightning Indexer (8 heads x 128 dim, causal -inf)
// score[t, j] = sum_{h=0..7} (w[t, h] * 0.03125) * max(0, dot(q[t, h], k[j]))
// =============================================================================
extern "C" __global__ __aicore__ void m5_dsa_indexer_scores(
    GM_ADDR q_bf16,      // [T, 8, 128] BF16
    GM_ADDR keys_bf16,   // [N, 128] BF16
    GM_ADDR w_bf16,      // [T, 8] BF16
    GM_ADDR scores_f32,  // [T, N] F32
    int64_t T64,
    int64_t N64,
    int64_t p0_64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t N = static_cast<int32_t>(N64);
    const int32_t p0 = static_cast<int32_t>(p0_64);
    if (T <= 0 || N <= 0) return;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    constexpr int32_t J_TILE = 32;
    const int32_t n_jtiles = (N + J_TILE - 1) / J_TILE;
    const int32_t total_jobs = T * n_jtiles;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_q, b_k, b_tmp, b_bf, b_w, b_out, b_work, b_sc;
    pipe.InitBuffer(b_q,   8 * 128 * sizeof(float));
    pipe.InitBuffer(b_k,   128 * sizeof(float));
    pipe.InitBuffer(b_tmp, 128 * sizeof(float));
    pipe.InitBuffer(b_bf,  8 * 128 * sizeof(bfloat16_t));
    pipe.InitBuffer(b_w,   32);
    pipe.InitBuffer(b_out, J_TILE * sizeof(float));
    pipe.InitBuffer(b_work, 512);
    pipe.InitBuffer(b_sc,   64);

    LocalTensor<float> Q = b_q.Get<float>();
    LocalTensor<float> K = b_k.Get<float>();
    LocalTensor<float> tmp = b_tmp.Get<float>();
    LocalTensor<bfloat16_t> bf = b_bf.Get<bfloat16_t>();
    LocalTensor<uint16_t> w_u16 = b_w.Get<uint16_t>();
    LocalTensor<float> out_tile = b_out.Get<float>();
    LocalTensor<float> work = b_work.Get<float>();
    LocalTensor<float> sc = b_sc.Get<float>();

    GlobalTensor<bfloat16_t> g_q, g_k;
    GlobalTensor<uint16_t> g_w;
    GlobalTensor<float> g_scores;
    g_q.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_bf16), static_cast<uint64_t>(T) * 1024);
    g_k.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(keys_bf16), static_cast<uint64_t>(N) * 128);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(w_bf16), static_cast<uint64_t>(T) * 8);
    g_scores.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scores_f32), static_cast<uint64_t>(T) * N);

    DataCopyExtParams cp_q{1, 1024 * 2, 0, 0, 0};
    DataCopyExtParams cp_k{1, 128 * 2, 0, 0, 0};
    DataCopyExtParams cp_w{1, 8 * 2, 0, 0, 0};
    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};
    DataCopyPadExtParams<uint16_t> pad_u16{false, 0, 0, 0};

    int32_t loaded_t = -1;
    float wh[8];
    const float neg_inf = bits_to_f32(0xFF800000u);

    for (int32_t job = blk_idx; job < total_jobs; job += blk_dim) {
        int32_t t = job / n_jtiles;
        int32_t jt = job % n_jtiles;
        int32_t j0 = jt * J_TILE;
        int32_t jlen = (N - j0 < J_TILE) ? (N - j0) : J_TILE;
        int32_t max_key = p0 + t;

        if (t != loaded_t) {
            DataCopyPad(bf, g_q[static_cast<uint64_t>(t) * 1024], cp_q, pad_bf);
            DataCopyPad(w_u16, g_w[static_cast<uint64_t>(t) * 8], cp_w, pad_u16);
            PipeBarrier<PIPE_ALL>();
            Cast(Q, bf, RoundMode::CAST_NONE, 1024);
            for (int32_t h = 0; h < 8; ++h) {
                wh[h] = bf16_u16_to_f32(w_u16.GetValue(h)) * 0.03125f;
            }
            PipeBarrier<PIPE_ALL>();
            loaded_t = t;
        }

        for (int32_t jj = 0; jj < jlen; ++jj) {
            int32_t j = j0 + jj;
            if (j > max_key) {
                out_tile.SetValue(jj, neg_inf);
                continue;
            }
            DataCopyPad(bf, g_k[static_cast<uint64_t>(j) * 128], cp_k, pad_bf);
            PipeBarrier<PIPE_ALL>();
            Cast(K, bf, RoundMode::CAST_NONE, 128);
            PipeBarrier<PIPE_V>();

            float acc = 0.0f;
            for (int32_t h = 0; h < 8; ++h) {
                Mul(tmp, Q[h * 128], K, 128);
                PipeBarrier<PIPE_V>();
                ReduceSum(sc, tmp, work, 128);
                PipeBarrier<PIPE_ALL>();
                float d = sc.GetValue(0);
                if (d > 0.0f) acc += wh[h] * d;
            }
            out_tile.SetValue(jj, acc);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams cp_out{1, static_cast<uint32_t>(jlen * 4), 0, 0, 0};
        DataCopyPad(g_scores[static_cast<uint64_t>(t) * N + j0], out_tile, cp_out);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// 9. m5_moe_router_topk512: Mistral 5 LatentMoE Router (E=512, K=10, NORMALIZED_SIGMOID)
// Input logits_f32 [T, 512] F32, biases_f32 [512] F32 -> topk_ids [T, 10] I32, topk_w [T, 10] F32
// =============================================================================
extern "C" __global__ __aicore__ void m5_moe_router_topk512(
    GM_ADDR logits_f32,
    GM_ADDR biases_f32,
    GM_ADDR topk_ids_i32,
    GM_ADDR topk_w_f32,
    int64_t T64,
    int64_t bias_on_logits,
    uint64_t routed_scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    if (T <= 0) return;
    constexpr int32_t E = 512;
    constexpr int32_t K = 10;
    const float routed_scale = bits_to_f32(static_cast<uint32_t>(routed_scale_bits));

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x, b_bias, b_scores, b_choice, b_tmp, b_red, b_work, b_ids, b_w;
    pipe.InitBuffer(b_x,      E * sizeof(float));
    pipe.InitBuffer(b_bias,   E * sizeof(float));
    pipe.InitBuffer(b_scores, E * sizeof(float));
    pipe.InitBuffer(b_choice, E * sizeof(float));
    pipe.InitBuffer(b_tmp,    E * sizeof(float));
    pipe.InitBuffer(b_red,    32);
    pipe.InitBuffer(b_work,   512);
    pipe.InitBuffer(b_ids,    64);
    pipe.InitBuffer(b_w,      64);

    LocalTensor<float> x = b_x.Get<float>();
    LocalTensor<float> bias = b_bias.Get<float>();
    LocalTensor<float> scores = b_scores.Get<float>();
    LocalTensor<float> choice = b_choice.Get<float>();
    LocalTensor<float> tmp = b_tmp.Get<float>();
    LocalTensor<float> red_dst = b_red.Get<float>();
    LocalTensor<uint32_t> red_u32 = b_red.Get<uint32_t>();
    LocalTensor<float> red_work = b_work.Get<float>();
    LocalTensor<int32_t> out_ids = b_ids.Get<int32_t>();
    LocalTensor<float> out_w = b_w.Get<float>();

    GlobalTensor<float> g_logits, g_bias, g_w;
    GlobalTensor<int32_t> g_ids;
    g_logits.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logits_f32), static_cast<uint64_t>(T) * E);
    g_bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(biases_f32), E);
    g_ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_i32), static_cast<uint64_t>(T) * K);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_f32), static_cast<uint64_t>(T) * K);

    DataCopy(bias, g_bias, E);
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams cp_out{1, K * 4, 0, 0, 0};

    for (int32_t t = blk_idx; t < T; t += blk_dim) {
        DataCopy(x, g_logits[static_cast<uint64_t>(t) * E], E);
        PipeBarrier<PIPE_ALL>();

        // scores = 1 / (1 + exp(-x))
        Muls(tmp, x, -1.0f, E);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, E);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, E);
        PipeBarrier<PIPE_V>();
        Duplicate(scores, 1.0f, E);
        PipeBarrier<PIPE_V>();
        Div(scores, scores, tmp, E);
        PipeBarrier<PIPE_V>();

        if (bias_on_logits) {
            Add(choice, x, bias, E);
        } else {
            Add(choice, scores, bias, E);
        }
        PipeBarrier<PIPE_V>();

        float denom = 0.0f;
        for (int32_t j = 0; j < K; ++j) {
            ReduceMax(red_dst, choice, red_work, E, true);
            PipeBarrier<PIPE_ALL>();
            int32_t best = static_cast<int32_t>(red_u32.GetValue(1));
            if (best < 0 || best >= E) best = 0;
            out_ids.SetValue(j, best);
            float sv = scores.GetValue(best);
            out_w.SetValue(j, sv);
            denom += sv;
            choice.SetValue(best, -3.4e38f);
            PipeBarrier<PIPE_ALL>();
        }
        float inv = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
        for (int32_t j = 0; j < K; ++j) {
            out_w.SetValue(j, bf16_round_f32(out_w.GetValue(j) * inv));
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_ids[static_cast<uint64_t>(t) * K], out_ids, cp_out);
        DataCopyPad(g_w[static_cast<uint64_t>(t) * K], out_w, cp_out);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// 10. m5_mxfp4_dequant_bf16: 100% SIMD-Vectorized OCP MXFP4 (E2M1 + E8M0) -> BF16
// - Hardware vgather on 256-entry FP16-pair LUT (1 KB) + E8M0 LUT (1 KB)
// - Hardware vbrcb 4-call 32x scale broadcast (ZERO scale_idx table / init loop!)
// - True 2-stage software-pipelined TQue<VECIN,2> / TQue<VECOUT,2> MTE2/V/MTE3 overlap
// w_u8 [N, K/2] U8, scale_u8 [N, K/32] U8 -> out_bf16 [N, K] BF16
// =============================================================================
__aicore__ inline void init_mxfp4_luts_fast(
    LocalTensor<uint32_t>& lut_pair_u32,
    LocalTensor<float>& lut_e8m0_f32)
{
    static constexpr uint16_t E2M1_F16[16] = {
        0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u,
        0x8000u, 0xB800u, 0xBC00u, 0xBE00u, 0xC000u, 0xC200u, 0xC400u, 0xC600u
    };
    for (int32_t b = 0; b < 256; ++b) {
        uint32_t lo = static_cast<uint32_t>(E2M1_F16[b & 0x0F]);
        uint32_t hi = static_cast<uint32_t>(E2M1_F16[(b >> 4) & 0x0F]);
        lut_pair_u32.SetValue(b, lo | (hi << 16));
        lut_e8m0_f32.SetValue(b, e8m0_to_f32(static_cast<uint8_t>(b)));
    }
}

// Broadcast n_grp_pad (multiple of 8) E8M0 float scales -> n_grp_pad * 32 floats via 4 hardware vbrcb calls!
__aicore__ inline void brcb_expand_32x(
    LocalTensor<float>& s_exp,
    const LocalTensor<float>& s_f32,
    int32_t n_grp_pad)
{
    const uint8_t rep = static_cast<uint8_t>(n_grp_pad >> 3);
    BrcbRepeatParams bp(4u, 32u);
    Brcb(s_exp[0],  s_f32, rep, bp);
    Brcb(s_exp[8],  s_f32, rep, bp);
    Brcb(s_exp[16], s_f32, rep, bp);
    Brcb(s_exp[24], s_f32, rep, bp);
}

extern "C" __global__ __aicore__ void m5_mxfp4_dequant_bf16(
    GM_ADDR w_u8,
    GM_ADDR scale_u8,
    GM_ADDR out_bf16,
    int64_t N64,
    int64_t K64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t total_elems = N64 * K64;
    if (total_elems <= 0 || (K64 % 32) != 0) return;

    const int64_t total_groups = total_elems / 32;
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    const int64_t grp_per_blk = (total_groups + blk_dim - 1) / blk_dim;
    const int64_t g_begin = static_cast<int64_t>(blk_idx) * grp_per_blk;
    int64_t g_end = g_begin + grp_per_blk;
    if (g_end > total_groups) g_end = total_groups;
    if (g_begin >= g_end) return;

    constexpr int32_t G_TILE = 192;              // 192 groups = 6144 elems = 3072 w bytes = 192 scale bytes (all 32B aligned!)
    constexpr int32_t E_TILE = G_TILE * 32;      // 6144 elems
    constexpr int32_t B_TILE = E_TILE / 2;       // 3072 bytes

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> q_w, q_s;
    TQue<QuePosition::VECOUT, 2> q_out;
    TBuf<TPosition::VECCALC> b_lut_p, b_lut_e;
    TBuf<TPosition::VECCALC> b_th, b_oi32, b_unp, b_wf, b_sh, b_soi32, b_sf, b_sexp;

    pipe.InitBuffer(q_w, 2, B_TILE);
    pipe.InitBuffer(q_s, 2, G_TILE);
    pipe.InitBuffer(q_out, 2, E_TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(b_lut_p, 256 * sizeof(uint32_t));
    pipe.InitBuffer(b_lut_e, 256 * sizeof(float));
    pipe.InitBuffer(b_th,    B_TILE * sizeof(half));
    pipe.InitBuffer(b_oi32,  B_TILE * sizeof(int32_t));
    pipe.InitBuffer(b_unp,   B_TILE * sizeof(uint32_t));
    pipe.InitBuffer(b_wf,    E_TILE * sizeof(float));
    pipe.InitBuffer(b_sh,    G_TILE * sizeof(half));
    pipe.InitBuffer(b_soi32, G_TILE * sizeof(int32_t));
    pipe.InitBuffer(b_sf,    G_TILE * sizeof(float));
    pipe.InitBuffer(b_sexp,  E_TILE * sizeof(float));

    LocalTensor<uint32_t> lut_pair_u32 = b_lut_p.Get<uint32_t>();
    LocalTensor<float> lut_e8m0_f32 = b_lut_e.Get<float>();
    LocalTensor<half> tmp_h = b_th.Get<half>();
    LocalTensor<int32_t> offs_i32 = b_oi32.Get<int32_t>();
    LocalTensor<uint32_t> offs_u32 = offs_i32.ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t> unpacked_u32 = b_unp.Get<uint32_t>();
    LocalTensor<half> unpacked_h = unpacked_u32.ReinterpretCast<half>();
    LocalTensor<float> w_f32 = b_wf.Get<float>();
    LocalTensor<half> s_h = b_sh.Get<half>();
    LocalTensor<int32_t> s_offs_i32 = b_soi32.Get<int32_t>();
    LocalTensor<uint32_t> s_offs_u32 = s_offs_i32.ReinterpretCast<uint32_t>();
    LocalTensor<float> s_f32 = b_sf.Get<float>();
    LocalTensor<float> s_exp = b_sexp.Get<float>();

    init_mxfp4_luts_fast(lut_pair_u32, lut_e8m0_f32);
    PipeBarrier<PIPE_ALL>();

    GlobalTensor<uint8_t> g_w, g_s;
    GlobalTensor<bfloat16_t> g_out;
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(w_u8), static_cast<uint64_t>(total_elems / 2));
    g_s.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(scale_u8), static_cast<uint64_t>(total_groups));
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(total_elems));

    DataCopyPadExtParams<uint8_t> pad_u8{false, 0, 0, 0};

#define M5_DEQ_ISSUE_LOAD(G0_VAL) do { \
        const int64_t _g0 = (G0_VAL); \
        const int32_t _ng = static_cast<int32_t>((g_end - _g0 < G_TILE) ? (g_end - _g0) : G_TILE); \
        LocalTensor<uint8_t> _wu8 = q_w.AllocTensor<uint8_t>(); \
        LocalTensor<uint8_t> _su8 = q_s.AllocTensor<uint8_t>(); \
        if (_ng == G_TILE) { \
            DataCopy(_wu8, g_w[static_cast<uint64_t>(_g0) * 16], B_TILE); \
            DataCopy(_su8, g_s[static_cast<uint64_t>(_g0)], G_TILE); \
        } else { \
            DataCopyExtParams _cpw{1, static_cast<uint32_t>(_ng * 16), 0, 0, 0}; \
            DataCopyExtParams _cps{1, static_cast<uint32_t>(_ng), 0, 0, 0}; \
            DataCopyPad(_wu8, g_w[static_cast<uint64_t>(_g0) * 16], _cpw, pad_u8); \
            DataCopyPad(_su8, g_s[static_cast<uint64_t>(_g0)], _cps, pad_u8); \
        } \
        q_w.EnQue(_wu8); \
        q_s.EnQue(_su8); \
    } while (0)

    M5_DEQ_ISSUE_LOAD(g_begin);

    for (int64_t g0 = g_begin; g0 < g_end; g0 += G_TILE) {
        const int64_t g_next = g0 + G_TILE;
        if (g_next < g_end) {
            M5_DEQ_ISSUE_LOAD(g_next);
        }

        const int32_t n_grp = static_cast<int32_t>((g_end - g0 < G_TILE) ? (g_end - g0) : G_TILE);
        const int32_t n_elems = n_grp * 32;
        const int32_t n_bytes = n_grp * 16;
        const int32_t n_grp_pad = (n_grp + 31) & ~31;

        LocalTensor<uint8_t> in_w = q_w.DeQue<uint8_t>();
        LocalTensor<uint8_t> in_s = q_s.DeQue<uint8_t>();
        LocalTensor<bfloat16_t> out_bf = q_out.AllocTensor<bfloat16_t>();

        // 1. Vectorized E2M1 nibble-pair unpack via hardware vgather
        Cast(tmp_h, in_w, RoundMode::CAST_NONE, n_bytes);
        PipeBarrier<PIPE_V>();
        Muls(tmp_h, tmp_h, static_cast<half>(4.0f), n_bytes);
        PipeBarrier<PIPE_V>();
        Cast(offs_i32, tmp_h, RoundMode::CAST_RINT, n_bytes);
        PipeBarrier<PIPE_V>();
        Gather(unpacked_u32, lut_pair_u32, offs_u32, 0u, static_cast<uint32_t>(n_bytes));
        PipeBarrier<PIPE_V>();
        Cast(w_f32, unpacked_h, RoundMode::CAST_NONE, n_elems);

        // 2. Vectorized E8M0 scale decode + 4-call vbrcb 32x broadcast
        Cast(s_h, in_s, RoundMode::CAST_NONE, n_grp_pad);
        PipeBarrier<PIPE_V>();
        Muls(s_h, s_h, static_cast<half>(4.0f), n_grp_pad);
        PipeBarrier<PIPE_V>();
        Cast(s_offs_i32, s_h, RoundMode::CAST_RINT, n_grp_pad);
        PipeBarrier<PIPE_V>();
        Gather(s_f32, lut_e8m0_f32, s_offs_u32, 0u, static_cast<uint32_t>(n_grp_pad));
        PipeBarrier<PIPE_V>();
        brcb_expand_32x(s_exp, s_f32, n_grp_pad);
        PipeBarrier<PIPE_V>();

        // 3. Apply E8M0 scale and round to BF16
        Mul(w_f32, w_f32, s_exp, n_elems);
        PipeBarrier<PIPE_V>();
        Cast(out_bf, w_f32, RoundMode::CAST_RINT, n_elems);

        q_w.FreeTensor(in_w);
        q_s.FreeTensor(in_s);
        q_out.EnQue(out_bf);

        LocalTensor<bfloat16_t> out_ready = q_out.DeQue<bfloat16_t>();
        if (n_grp == G_TILE) {
            DataCopy(g_out[static_cast<uint64_t>(g0) * 32], out_ready, E_TILE);
        } else {
            DataCopyExtParams cp_o{1, static_cast<uint32_t>(n_elems * 2), 0, 0, 0};
            DataCopyPad(g_out[static_cast<uint64_t>(g0) * 32], out_ready, cp_o);
        }
        q_out.FreeTensor(out_ready);
    }
}

// =============================================================================
// 11. m5_mxfp4_gemv_fused: 100% SIMD-Vectorized Software-Pipelined MXFP4 GEMV
// [T, K] x [N, K]^T -> [T, N] for T <= 8 (Decode & MTP Speculative Verify)
// - Hardware vgather E2M1 pair unpack + 4-call vbrcb 32x E8M0 broadcast
// - True 2-stage software-pipelined MTE2/Vector overlap via TQue<VECIN, 2>
// - X cached in UB, zero V<->S inner barriers, vectorized epilogue + burst write
// =============================================================================
extern "C" __global__ __aicore__ void m5_mxfp4_gemv_fused(
    GM_ADDR x_bf16,      // [T, K] BF16
    GM_ADDR w_u8,        // [N, K/2] U8
    GM_ADDR scale_u8,    // [N, K/32] U8
    GM_ADDR alpha_f32,   // [T] F32 (only used when mode == 2)
    GM_ADDR out_bf16,    // [T, N] BF16
    int64_t T64,
    int64_t N64,
    int64_t K64,
    int64_t mode,
    uint64_t param_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t N = static_cast<int32_t>(N64);
    const int32_t K = static_cast<int32_t>(K64);
    if (T <= 0 || T > 8 || N <= 0 || K <= 0 || (K % 32) != 0) return;

    const float param = bits_to_f32(static_cast<uint32_t>(param_bits));
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    const int32_t rows_per_blk = (N + blk_dim - 1) / blk_dim;
    const int32_t r_begin = blk_idx * rows_per_blk;
    int32_t r_end = r_begin + rows_per_blk;
    if (r_end > N) r_end = N;
    if (r_begin >= r_end) return;

    const int32_t K_bytes = K / 2;
    const int32_t K_groups = K / 32;

    // Max tile K = 1536 (exact single pass for w1 K=1536!); for K > 1536, step_k = 1024 (exact 7 passes for w2 K=7168!)
    // With scale_idx removed via vbrcb, we bump MAX_ELEMS to 4096 -> 4 rows of K=1024 (w2) or 2 rows of K=1536 (w1)!
    constexpr int32_t MAX_K_TILE = 1536;
    constexpr int32_t MAX_ELEMS  = 4096;           // 4*1024 or 2*1536 (3072)
    constexpr int32_t MAX_BYTES  = MAX_ELEMS / 2;  // 2048
    constexpr int32_t MAX_GROUPS = MAX_ELEMS / 32; // 128
    constexpr int32_t R_STRIP    = 64;             // 64 rows per epilogue burst

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> q_w, q_s;
    TBuf<TPosition::VECCALC> b_lut_p, b_lut_e, b_cidx;
    TBuf<TPosition::VECCALC> b_x, b_xbf, b_acc_pad, b_res_pad;
    TBuf<TPosition::VECCALC> b_th, b_oi32, b_unp, b_wf, b_sh, b_soi32, b_sf, b_sexp;
    TBuf<TPosition::VECCALC> b_dot, b_work, b_ep0, b_ep1, b_ep2, b_epbf, b_alpha;

    pipe.InitBuffer(q_w, 2, MAX_BYTES);                         // 4 KB
    pipe.InitBuffer(q_s, 2, MAX_GROUPS);                        // 256 B
    pipe.InitBuffer(b_lut_p,   256 * sizeof(uint32_t));         // 1 KB
    pipe.InitBuffer(b_lut_e,   256 * sizeof(float));            // 1 KB
    pipe.InitBuffer(b_cidx,    R_STRIP * sizeof(uint32_t));     // 256 B
    pipe.InitBuffer(b_x,       8 * MAX_K_TILE * sizeof(float)); // 48 KB
    pipe.InitBuffer(b_xbf,     MAX_K_TILE * sizeof(bfloat16_t));// 3 KB
    pipe.InitBuffer(b_acc_pad, 8 * R_STRIP * 8 * sizeof(float));// 16 KB
    pipe.InitBuffer(b_res_pad, 8 * sizeof(float));              // 32 B
    pipe.InitBuffer(b_th,      MAX_BYTES * sizeof(half));       // 4 KB
    pipe.InitBuffer(b_oi32,    MAX_BYTES * sizeof(int32_t));    // 8 KB
    pipe.InitBuffer(b_unp,     MAX_BYTES * sizeof(uint32_t));   // 8 KB
    pipe.InitBuffer(b_wf,      MAX_ELEMS * sizeof(float));      // 16 KB
    pipe.InitBuffer(b_sh,      MAX_GROUPS * sizeof(half));      // 256 B
    pipe.InitBuffer(b_soi32,   MAX_GROUPS * sizeof(int32_t));   // 512 B
    pipe.InitBuffer(b_sf,      MAX_GROUPS * sizeof(float));     // 512 B
    pipe.InitBuffer(b_sexp,    MAX_ELEMS * sizeof(float));      // 16 KB
    pipe.InitBuffer(b_dot,     MAX_K_TILE * sizeof(float));     // 6 KB
    pipe.InitBuffer(b_work,    1024);                           // 1 KB
    pipe.InitBuffer(b_ep0,     R_STRIP * sizeof(float));        // 256 B
    pipe.InitBuffer(b_ep1,     R_STRIP * sizeof(float));        // 256 B
    pipe.InitBuffer(b_ep2,     R_STRIP * sizeof(float));        // 256 B
    pipe.InitBuffer(b_epbf,    R_STRIP * sizeof(bfloat16_t));   // 128 B
    pipe.InitBuffer(b_alpha,   32);                             // 32 B
    // Total UB = ~136 KB (< 192 KB)

    LocalTensor<uint32_t> lut_pair_u32 = b_lut_p.Get<uint32_t>();
    LocalTensor<float> lut_e8m0_f32 = b_lut_e.Get<float>();
    LocalTensor<uint32_t> compact_idx_u32 = b_cidx.Get<uint32_t>();
    LocalTensor<float> X = b_x.Get<float>();
    LocalTensor<bfloat16_t> x_bf = b_xbf.Get<bfloat16_t>();
    LocalTensor<float> acc_pad = b_acc_pad.Get<float>();
    LocalTensor<float> res_pad = b_res_pad.Get<float>();
    LocalTensor<half> tmp_h = b_th.Get<half>();
    LocalTensor<int32_t> offs_i32 = b_oi32.Get<int32_t>();
    LocalTensor<uint32_t> offs_u32 = offs_i32.ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t> unpacked_u32 = b_unp.Get<uint32_t>();
    LocalTensor<half> unpacked_h = unpacked_u32.ReinterpretCast<half>();
    LocalTensor<float> w_f32 = b_wf.Get<float>();
    LocalTensor<half> s_h = b_sh.Get<half>();
    LocalTensor<int32_t> s_offs_i32 = b_soi32.Get<int32_t>();
    LocalTensor<uint32_t> s_offs_u32 = s_offs_i32.ReinterpretCast<uint32_t>();
    LocalTensor<float> s_f32 = b_sf.Get<float>();
    LocalTensor<float> s_exp = b_sexp.Get<float>();
    LocalTensor<float> dot_tmp = b_dot.Get<float>();
    LocalTensor<float> work = b_work.Get<float>();
    LocalTensor<float> ep0 = b_ep0.Get<float>();
    LocalTensor<float> ep1 = b_ep1.Get<float>();
    LocalTensor<float> ep2 = b_ep2.Get<float>();
    LocalTensor<bfloat16_t> epbf = b_epbf.Get<bfloat16_t>();
    LocalTensor<float> alpha_ub = b_alpha.Get<float>();

    init_mxfp4_luts_fast(lut_pair_u32, lut_e8m0_f32);
    for (int32_t i = 0; i < R_STRIP; ++i) {
        compact_idx_u32.SetValue(i, static_cast<uint32_t>(i * 32));
    }

    GlobalTensor<bfloat16_t> g_x, g_out;
    GlobalTensor<uint8_t> g_w, g_s;
    GlobalTensor<float> g_alpha;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), static_cast<uint64_t>(T) * K);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(w_u8), static_cast<uint64_t>(N) * K_bytes);
    g_s.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(scale_u8), static_cast<uint64_t>(N) * K_groups);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(T) * N);

    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};
    DataCopyPadExtParams<uint8_t> pad_u8{false, 0, 0, 0};
    DataCopyPadExtParams<float> pad_f{false, 0, 0, 0.0f};

    float alphas[8];
    if (mode == 2) {
        g_alpha.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alpha_f32), T);
        DataCopyExtParams cp_a{1, static_cast<uint32_t>(T * 4), 0, 0, 0};
        DataCopyPad(alpha_ub, g_alpha, cp_a, pad_f);
        PipeBarrier<PIPE_ALL>();
        for (int32_t t = 0; t < T; ++t) alphas[t] = alpha_ub.GetValue(t);
    } else {
        PipeBarrier<PIPE_ALL>();
    }

    const bool single_k_pass = (K <= MAX_K_TILE);
    const int32_t step_k = single_k_pass ? K : 1024;

    if (single_k_pass) {
        DataCopyExtParams cp_x{1, static_cast<uint32_t>(K * 2), 0, 0, 0};
        for (int32_t t = 0; t < T; ++t) {
            DataCopyPad(x_bf, g_x[static_cast<uint64_t>(t) * K], cp_x, pad_bf);
            PipeBarrier<PIPE_ALL>();
            Cast(X[t * MAX_K_TILE], x_bf, RoundMode::CAST_NONE, K);
            PipeBarrier<PIPE_ALL>();
        }
    }

    for (int32_t r_strip = r_begin; r_strip < r_end; r_strip += R_STRIP) {
        const int32_t strip_rows = (r_end - r_strip < R_STRIP) ? (r_end - r_strip) : R_STRIP;
        Duplicate(acc_pad, 0.0f, T * R_STRIP * 8);
        PipeBarrier<PIPE_V>();

        for (int32_t k0 = 0; k0 < K; k0 += step_k) {
            const int32_t klen = (K - k0 < step_k) ? (K - k0) : step_k;
            const int32_t klen_b = klen / 2;
            const int32_t klen_g = klen / 32;

            if (!single_k_pass) {
                DataCopyExtParams cp_x{1, static_cast<uint32_t>(klen * 2), 0, 0, 0};
                for (int32_t t = 0; t < T; ++t) {
                    DataCopyPad(x_bf, g_x[static_cast<uint64_t>(t) * K + k0], cp_x, pad_bf);
                    PipeBarrier<PIPE_ALL>();
                    Cast(X[t * MAX_K_TILE], x_bf, RoundMode::CAST_NONE, klen);
                    PipeBarrier<PIPE_ALL>();
                }
            }

            const bool can_batch = single_k_pass || ((klen_g % 32) == 0 && (klen_b % 32) == 0);
            int32_t max_rb = can_batch ? (MAX_ELEMS / klen) : 1;
            if (max_rb < 1) max_rb = 1;
            if (max_rb > 4) max_rb = 4;

#define M5_GEMV_ISSUE_LOAD(RL_IDX) do { \
                const int32_t _rl = (RL_IDX); \
                const int32_t _rbc = (strip_rows - _rl < max_rb) ? (strip_rows - _rl) : max_rb; \
                const int32_t _rabs = r_strip + _rl; \
                const int32_t _tb = _rbc * klen_b; \
                const int32_t _tg = _rbc * klen_g; \
                LocalTensor<uint8_t> _wu8 = q_w.AllocTensor<uint8_t>(); \
                LocalTensor<uint8_t> _su8 = q_s.AllocTensor<uint8_t>(); \
                if (single_k_pass) { \
                    if ((_tb % 32) == 0 && ((static_cast<uint64_t>(_rabs) * K_bytes) % 32) == 0) { \
                        DataCopy(_wu8, g_w[static_cast<uint64_t>(_rabs) * K_bytes], _tb); \
                    } else { \
                        DataCopyExtParams _cpw{1, static_cast<uint32_t>(_tb), 0, 0, 0}; \
                        DataCopyPad(_wu8, g_w[static_cast<uint64_t>(_rabs) * K_bytes], _cpw, pad_u8); \
                    } \
                    if ((_tg % 32) == 0 && ((static_cast<uint64_t>(_rabs) * K_groups) % 32) == 0) { \
                        DataCopy(_su8, g_s[static_cast<uint64_t>(_rabs) * K_groups], _tg); \
                    } else { \
                        DataCopyExtParams _cps{1, static_cast<uint32_t>(_tg), 0, 0, 0}; \
                        DataCopyPad(_su8, g_s[static_cast<uint64_t>(_rabs) * K_groups], _cps, pad_u8); \
                    } \
                } else { \
                    DataCopyExtParams _cpw{static_cast<uint16_t>(_rbc), static_cast<uint32_t>(klen_b), static_cast<uint32_t>(K_bytes - klen_b), 0u, 0u}; \
                    DataCopyExtParams _cps{static_cast<uint16_t>(_rbc), static_cast<uint32_t>(klen_g), static_cast<uint32_t>(K_groups - klen_g), 0u, 0u}; \
                    DataCopyPad(_wu8, g_w[static_cast<uint64_t>(_rabs) * K_bytes + k0 / 2], _cpw, pad_u8); \
                    DataCopyPad(_su8, g_s[static_cast<uint64_t>(_rabs) * K_groups + k0 / 32], _cps, pad_u8); \
                } \
                q_w.EnQue(_wu8); \
                q_s.EnQue(_su8); \
            } while (0)

            M5_GEMV_ISSUE_LOAD(0);

            for (int32_t rl = 0; rl < strip_rows; rl += max_rb) {
                const int32_t rl_next = rl + max_rb;
                if (rl_next < strip_rows) {
                    M5_GEMV_ISSUE_LOAD(rl_next);
                }

                const int32_t rb_cnt = (strip_rows - rl < max_rb) ? (strip_rows - rl) : max_rb;
                const int32_t tot_elems = rb_cnt * klen;
                const int32_t tot_bytes = rb_cnt * klen_b;
                const int32_t tot_grps  = rb_cnt * klen_g;
                const int32_t tot_grps_pad = (tot_grps + 31) & ~31;

                LocalTensor<uint8_t> in_w = q_w.DeQue<uint8_t>();
                LocalTensor<uint8_t> in_s = q_s.DeQue<uint8_t>();

                // 1. Vectorized E2M1 unpack
                Cast(tmp_h, in_w, RoundMode::CAST_NONE, tot_bytes);
                PipeBarrier<PIPE_V>();
                Muls(tmp_h, tmp_h, static_cast<half>(4.0f), tot_bytes);
                PipeBarrier<PIPE_V>();
                Cast(offs_i32, tmp_h, RoundMode::CAST_RINT, tot_bytes);
                PipeBarrier<PIPE_V>();
                Gather(unpacked_u32, lut_pair_u32, offs_u32, 0u, static_cast<uint32_t>(tot_bytes));
                PipeBarrier<PIPE_V>();
                Cast(w_f32, unpacked_h, RoundMode::CAST_NONE, tot_elems);

                // 2. Vectorized E8M0 scale decode + 4-call vbrcb 32x broadcast
                Cast(s_h, in_s, RoundMode::CAST_NONE, tot_grps_pad);
                PipeBarrier<PIPE_V>();
                Muls(s_h, s_h, static_cast<half>(4.0f), tot_grps_pad);
                PipeBarrier<PIPE_V>();
                Cast(s_offs_i32, s_h, RoundMode::CAST_RINT, tot_grps_pad);
                PipeBarrier<PIPE_V>();
                Gather(s_f32, lut_e8m0_f32, s_offs_u32, 0u, static_cast<uint32_t>(tot_grps_pad));
                PipeBarrier<PIPE_V>();
                brcb_expand_32x(s_exp, s_f32, tot_grps_pad);
                PipeBarrier<PIPE_V>();
                Mul(w_f32, w_f32, s_exp, tot_elems);
                PipeBarrier<PIPE_V>();

                q_w.FreeTensor(in_w);
                q_s.FreeTensor(in_s);

                // 3. Vector dot + accumulate purely in PIPE_V (ZERO V<->S barriers!)
                for (int32_t rb = 0; rb < rb_cnt; ++rb) {
                    const int32_t row_off = rb * klen;
                    for (int32_t t = 0; t < T; ++t) {
                        Mul(dot_tmp, w_f32[row_off], X[t * MAX_K_TILE], klen);
                        PipeBarrier<PIPE_V>();
                        const int32_t acc_off = (t * R_STRIP + rl + rb) * 8;
                        if (k0 == 0) {
                            ReduceSum(acc_pad[acc_off], dot_tmp, work, klen);
                        } else {
                            ReduceSum(res_pad, dot_tmp, work, klen);
                            PipeBarrier<PIPE_V>();
                            Add(acc_pad[acc_off], acc_pad[acc_off], res_pad, 8);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
        }

        // Vectorized epilogue + contiguous burst write for all strip_rows per token t
        const int32_t sr_pad = (strip_rows + 15) & ~15;
        DataCopyExtParams cp_out{1, static_cast<uint32_t>(strip_rows * 2), 0, 0, 0};
        for (int32_t t = 0; t < T; ++t) {
            Gather(ep0, acc_pad[t * R_STRIP * 8], compact_idx_u32, 0u, static_cast<uint32_t>(R_STRIP));
            PipeBarrier<PIPE_V>();
            if (mode == 0) {
                Cast(epbf, ep0, RoundMode::CAST_RINT, sr_pad);
            } else if (mode == 1) {
                Cast(epbf, ep0, RoundMode::CAST_RINT, sr_pad);
                PipeBarrier<PIPE_V>();
                Cast(ep0, epbf, RoundMode::CAST_NONE, sr_pad);
                PipeBarrier<PIPE_V>();
                Maxs(ep0, ep0, 0.0f, sr_pad);
                PipeBarrier<PIPE_V>();
                Mins(ep0, ep0, 20.0f * param, sr_pad);
                PipeBarrier<PIPE_V>();
                Muls(ep1, ep0, -2.0f / param, sr_pad);
                PipeBarrier<PIPE_V>();
                Exp(ep1, ep1, sr_pad);
                PipeBarrier<PIPE_V>();
                Adds(ep2, ep1, 1.0f, sr_pad);
                Muls(ep1, ep1, -1.0f, sr_pad);
                PipeBarrier<PIPE_V>();
                Adds(ep1, ep1, 1.0f, sr_pad);
                PipeBarrier<PIPE_V>();
                Div(ep0, ep1, ep2, sr_pad);
                PipeBarrier<PIPE_V>();
                Muls(ep0, ep0, param, sr_pad);
                PipeBarrier<PIPE_V>();
                Mul(ep0, ep0, ep0, sr_pad);
                PipeBarrier<PIPE_V>();
                Cast(epbf, ep0, RoundMode::CAST_RINT, sr_pad);
            } else {
                Cast(epbf, ep0, RoundMode::CAST_RINT, sr_pad);
                PipeBarrier<PIPE_V>();
                Cast(ep0, epbf, RoundMode::CAST_NONE, sr_pad);
                PipeBarrier<PIPE_V>();
                Muls(ep0, ep0, alphas[t], sr_pad);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(epbf, g_out[static_cast<uint64_t>(t) * N + r_strip], cp_out, pad_bf);
                PipeBarrier<PIPE_ALL>();
                Cast(ep1, epbf, RoundMode::CAST_NONE, sr_pad);
                PipeBarrier<PIPE_V>();
                Add(ep1, ep1, ep0, sr_pad);
                PipeBarrier<PIPE_V>();
                Cast(epbf, ep1, RoundMode::CAST_RINT, sr_pad);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(g_out[static_cast<uint64_t>(t) * N + r_strip], epbf, cp_out);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// 12. m5_mqa_attn_bf16: Online-Softmax MQA NoPE Attention (head_dim=256, n_kv_heads=1)
// Supports BOTH dense causal (is_sparse==0, K_len=n_keys) AND sparse top-k (is_sparse==1, K_len=topk)
// =============================================================================
extern "C" __global__ __aicore__ void m5_mqa_attn_bf16(
    GM_ADDR q_bf16,       // [T, H_q, 256] BF16
    GM_ADDR k_bf16,       // [N, 256] BF16
    GM_ADDR v_bf16,       // [N, 256] BF16
    GM_ADDR topk_idx_i32, // [T, K_len] I32 (only used when is_sparse != 0)
    GM_ADDR out_bf16,     // [T, H_q, 256] BF16
    int64_t T64,
    int64_t Hq64,
    int64_t N64,
    int64_t K_len64,
    int64_t p0_64,
    int64_t is_sparse,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t Hq = static_cast<int32_t>(Hq64);
    const int32_t N = static_cast<int32_t>(N64);
    const int32_t K_len = static_cast<int32_t>(K_len64);
    const int32_t p0 = static_cast<int32_t>(p0_64);
    if (T <= 0 || Hq <= 0 || K_len <= 0) return;

    constexpr int32_t D = 256;
    const float scale = bits_to_f32(static_cast<uint32_t>(scale_bits));
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    const int32_t total = T * Hq;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_q, b_k, b_v, b_o, b_tmp, b_bf, b_idx, b_work, b_sc;
    pipe.InitBuffer(b_q,   D * sizeof(float));
    pipe.InitBuffer(b_k,   D * sizeof(float));
    pipe.InitBuffer(b_v,   D * sizeof(float));
    pipe.InitBuffer(b_o,   D * sizeof(float));
    pipe.InitBuffer(b_tmp, D * sizeof(float));
    pipe.InitBuffer(b_bf,  D * sizeof(bfloat16_t));
    pipe.InitBuffer(b_idx, 64 * sizeof(int32_t));
    pipe.InitBuffer(b_work, 512);
    pipe.InitBuffer(b_sc,   64);

    LocalTensor<float> Q = b_q.Get<float>();
    LocalTensor<float> K = b_k.Get<float>();
    LocalTensor<float> V = b_v.Get<float>();
    LocalTensor<float> O = b_o.Get<float>();
    LocalTensor<float> tmp = b_tmp.Get<float>();
    LocalTensor<bfloat16_t> bf = b_bf.Get<bfloat16_t>();
    LocalTensor<int32_t> idx_buf = b_idx.Get<int32_t>();
    LocalTensor<float> work = b_work.Get<float>();
    LocalTensor<float> sc = b_sc.Get<float>();

    GlobalTensor<bfloat16_t> g_q, g_k, g_v, g_out;
    GlobalTensor<int32_t> g_idx;
    g_q.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_bf16), static_cast<uint64_t>(T) * Hq * D);
    g_k.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_bf16), static_cast<uint64_t>(N) * D);
    g_v.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_bf16), static_cast<uint64_t>(N) * D);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(T) * Hq * D);
    if (is_sparse) {
        g_idx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_idx_i32), static_cast<uint64_t>(T) * K_len);
    }

    DataCopyExtParams cp_d{1, D * 2, 0, 0, 0};
    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};
    DataCopyPadExtParams<int32_t> pad_i32{false, 0, 0, 0};

    for (int32_t job = blk_idx; job < total; job += blk_dim) {
        int32_t t = job / Hq;
        int32_t h = job % Hq;
        int32_t max_pos = p0 + t;

        DataCopyPad(bf, g_q[static_cast<uint64_t>(job) * D], cp_d, pad_bf);
        PipeBarrier<PIPE_ALL>();
        Cast(Q, bf, RoundMode::CAST_NONE, D);
        Duplicate(O, 0.0f, D);
        PipeBarrier<PIPE_V>();

        float m_i = -3.4e38f;
        float l_i = 0.0f;

        if (!is_sparse) {
            int32_t lim = (max_pos + 1 < K_len) ? (max_pos + 1) : K_len;
            for (int32_t j = 0; j < lim; ++j) {
                DataCopyPad(bf, g_k[static_cast<uint64_t>(j) * D], cp_d, pad_bf);
                PipeBarrier<PIPE_ALL>();
                Cast(K, bf, RoundMode::CAST_NONE, D);
                DataCopyPad(bf, g_v[static_cast<uint64_t>(j) * D], cp_d, pad_bf);
                PipeBarrier<PIPE_ALL>();
                Cast(V, bf, RoundMode::CAST_NONE, D);
                PipeBarrier<PIPE_V>();

                Mul(tmp, Q, K, D);
                PipeBarrier<PIPE_V>();
                ReduceSum(sc, tmp, work, D);
                PipeBarrier<PIPE_ALL>();
                float s = sc.GetValue(0) * scale;

                float m_new = (s > m_i) ? s : m_i;
                float alpha = (l_i > 0.0f) ? vec_exp_scalar(sc, m_i - m_new) : 0.0f;
                float beta  = vec_exp_scalar(sc, s - m_new);
                if (l_i > 0.0f) {
                    Muls(O, O, alpha, D);
                    PipeBarrier<PIPE_V>();
                }
                Axpy(O, V, beta, D);
                PipeBarrier<PIPE_V>();
                l_i = l_i * alpha + beta;
                m_i = m_new;
            }
        } else {
            for (int32_t off = 0; off < K_len; off += 64) {
                int32_t clen = (K_len - off < 64) ? (K_len - off) : 64;
                DataCopyExtParams cp_i{1, static_cast<uint32_t>(clen * 4), 0, 0, 0};
                DataCopyPad(idx_buf, g_idx[static_cast<uint64_t>(t) * K_len + off], cp_i, pad_i32);
                PipeBarrier<PIPE_ALL>();
                for (int32_t ci = 0; ci < clen; ++ci) {
                    int32_t pos = idx_buf.GetValue(ci);
                    if (pos < 0 || pos >= N || pos > max_pos) continue;
                    DataCopyPad(bf, g_k[static_cast<uint64_t>(pos) * D], cp_d, pad_bf);
                    PipeBarrier<PIPE_ALL>();
                    Cast(K, bf, RoundMode::CAST_NONE, D);
                    DataCopyPad(bf, g_v[static_cast<uint64_t>(pos) * D], cp_d, pad_bf);
                    PipeBarrier<PIPE_ALL>();
                    Cast(V, bf, RoundMode::CAST_NONE, D);
                    PipeBarrier<PIPE_V>();

                    Mul(tmp, Q, K, D);
                    PipeBarrier<PIPE_V>();
                    ReduceSum(sc, tmp, work, D);
                    PipeBarrier<PIPE_ALL>();
                    float s = sc.GetValue(0) * scale;

                    float m_new = (s > m_i) ? s : m_i;
                    float alpha = (l_i > 0.0f) ? vec_exp_scalar(sc, m_i - m_new) : 0.0f;
                    float beta  = vec_exp_scalar(sc, s - m_new);
                    if (l_i > 0.0f) {
                        Muls(O, O, alpha, D);
                        PipeBarrier<PIPE_V>();
                    }
                    Axpy(O, V, beta, D);
                    PipeBarrier<PIPE_V>();
                    l_i = l_i * alpha + beta;
                    m_i = m_new;
                }
            }
        }

        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        Muls(O, O, inv_l, D);
        PipeBarrier<PIPE_V>();
        Cast(bf, O, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_out[static_cast<uint64_t>(job) * D], bf, cp_d);
        PipeBarrier<PIPE_ALL>();
    }
}


// =============================================================================
// 13. m5_mxfp4_dequant_topk_rows: Zero-Sync NPU-side Top-K Expert w1 Dequant
// Reads topk_ids[tok_idx, 0..K_top] directly from HBM (ZERO D2H sync!),
// dequantizes K_top sliced MXFP4 w1 experts [R, K] into contiguous [K_top * R, K] BF16!
// =============================================================================
extern "C" __global__ __aicore__ void m5_mxfp4_dequant_topk_rows(
    GM_ADDR bank_w_u8,    // [E, R, K/2] U8
    GM_ADDR bank_s_u8,    // [E, R, K/32] U8
    GM_ADDR topk_ids_i32, // [T, K_top] I32
    GM_ADDR out_bf16,     // [K_top * R, K] BF16
    int64_t tok_idx,
    int64_t K_top64,
    int64_t R64,
    int64_t K64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t K_top = static_cast<int32_t>(K_top64);
    const int64_t elems_per_exp = R64 * K64;
    if (K_top <= 0 || K_top > 16 || elems_per_exp <= 0 || (K64 % 32) != 0) return;

    const int64_t grp_per_exp = elems_per_exp / 32;
    const int64_t total_groups = static_cast<int64_t>(K_top) * grp_per_exp;
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    const int64_t grp_per_blk = (total_groups + blk_dim - 1) / blk_dim;
    const int64_t g_begin = static_cast<int64_t>(blk_idx) * grp_per_blk;
    int64_t g_end = g_begin + grp_per_blk;
    if (g_end > total_groups) g_end = total_groups;
    if (g_begin >= g_end) return;

    constexpr int32_t G_TILE = 192; // 6144 elems = 3072 w bytes = 192 scale bytes
    constexpr int32_t E_TILE = G_TILE * 32;
    constexpr int32_t B_TILE = E_TILE / 2;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> q_w, q_s;
    TQue<QuePosition::VECOUT, 2> q_out;
    TBuf<TPosition::VECCALC> b_lut_p, b_lut_e, b_ids;
    TBuf<TPosition::VECCALC> b_th, b_oi32, b_unp, b_wf, b_sh, b_soi32, b_sf, b_sexp;

    pipe.InitBuffer(q_w, 2, B_TILE);
    pipe.InitBuffer(q_s, 2, G_TILE);
    pipe.InitBuffer(q_out, 2, E_TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(b_lut_p, 256 * sizeof(uint32_t));
    pipe.InitBuffer(b_lut_e, 256 * sizeof(float));
    pipe.InitBuffer(b_ids,   64);
    pipe.InitBuffer(b_th,    B_TILE * sizeof(half));
    pipe.InitBuffer(b_oi32,  B_TILE * sizeof(int32_t));
    pipe.InitBuffer(b_unp,   B_TILE * sizeof(uint32_t));
    pipe.InitBuffer(b_wf,    E_TILE * sizeof(float));
    pipe.InitBuffer(b_sh,    G_TILE * sizeof(half));
    pipe.InitBuffer(b_soi32, G_TILE * sizeof(int32_t));
    pipe.InitBuffer(b_sf,    G_TILE * sizeof(float));
    pipe.InitBuffer(b_sexp,  E_TILE * sizeof(float));

    LocalTensor<uint32_t> lut_pair_u32 = b_lut_p.Get<uint32_t>();
    LocalTensor<float> lut_e8m0_f32 = b_lut_e.Get<float>();
    LocalTensor<int32_t> ids_ub = b_ids.Get<int32_t>();
    LocalTensor<half> tmp_h = b_th.Get<half>();
    LocalTensor<int32_t> offs_i32 = b_oi32.Get<int32_t>();
    LocalTensor<uint32_t> offs_u32 = offs_i32.ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t> unpacked_u32 = b_unp.Get<uint32_t>();
    LocalTensor<half> unpacked_h = unpacked_u32.ReinterpretCast<half>();
    LocalTensor<float> w_f32 = b_wf.Get<float>();
    LocalTensor<half> s_h = b_sh.Get<half>();
    LocalTensor<int32_t> s_offs_i32 = b_soi32.Get<int32_t>();
    LocalTensor<uint32_t> s_offs_u32 = s_offs_i32.ReinterpretCast<uint32_t>();
    LocalTensor<float> s_f32 = b_sf.Get<float>();
    LocalTensor<float> s_exp = b_sexp.Get<float>();

    GlobalTensor<int32_t> g_ids;
    g_ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_i32), static_cast<uint64_t>(tok_idx + 1) * K_top);
    DataCopyExtParams cp_ids{1, static_cast<uint32_t>(K_top * 4), 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_i32{false, 0, 0, 0};
    DataCopyPad(ids_ub, g_ids[static_cast<uint64_t>(tok_idx) * K_top], cp_ids, pad_i32);
    init_mxfp4_luts_fast(lut_pair_u32, lut_e8m0_f32);
    PipeBarrier<PIPE_ALL>();

    int32_t eids[16];
    for (int32_t k = 0; k < K_top; ++k) eids[k] = ids_ub.GetValue(k);

    GlobalTensor<uint8_t> g_w, g_s;
    GlobalTensor<bfloat16_t> g_out;
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(bank_w_u8));
    g_s.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(bank_s_u8));
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(total_groups) * 32);
    DataCopyPadExtParams<uint8_t> pad_u8{false, 0, 0, 0};

    int64_t g0 = g_begin;
    while (g0 < g_end) {
        const int32_t k_slot = static_cast<int32_t>(g0 / grp_per_exp);
        const int64_t g_in_e = g0 - static_cast<int64_t>(k_slot) * grp_per_exp;
        int64_t rem_e = grp_per_exp - g_in_e;
        int64_t rem_b = g_end - g0;
        int64_t step = rem_e < rem_b ? rem_e : rem_b;
        if (step > G_TILE) step = G_TILE;
        const int32_t n_grp = static_cast<int32_t>(step);
        const int32_t n_elems = n_grp * 32;
        const int32_t n_bytes = n_grp * 16;
        const int32_t n_grp_pad = (n_grp + 31) & ~31;

        const uint64_t src_g = static_cast<uint64_t>(eids[k_slot]) * static_cast<uint64_t>(grp_per_exp) + static_cast<uint64_t>(g_in_e);
        LocalTensor<uint8_t> wu8 = q_w.AllocTensor<uint8_t>();
        LocalTensor<uint8_t> su8 = q_s.AllocTensor<uint8_t>();
        if (n_grp == G_TILE && ((src_g * 16) % 32) == 0 && (src_g % 32) == 0) {
            DataCopy(wu8, g_w[src_g * 16], B_TILE);
            DataCopy(su8, g_s[src_g], G_TILE);
        } else {
            DataCopyExtParams cp_w{1, static_cast<uint32_t>(n_bytes), 0, 0, 0};
            DataCopyExtParams cp_s{1, static_cast<uint32_t>(n_grp), 0, 0, 0};
            DataCopyPad(wu8, g_w[src_g * 16], cp_w, pad_u8);
            DataCopyPad(su8, g_s[src_g], cp_s, pad_u8);
        }
        q_w.EnQue(wu8);
        q_s.EnQue(su8);

        LocalTensor<uint8_t> in_w = q_w.DeQue<uint8_t>();
        LocalTensor<uint8_t> in_s = q_s.DeQue<uint8_t>();
        LocalTensor<bfloat16_t> out_bf = q_out.AllocTensor<bfloat16_t>();

        Cast(tmp_h, in_w, RoundMode::CAST_NONE, n_bytes);
        PipeBarrier<PIPE_V>();
        Muls(tmp_h, tmp_h, static_cast<half>(4.0f), n_bytes);
        PipeBarrier<PIPE_V>();
        Cast(offs_i32, tmp_h, RoundMode::CAST_RINT, n_bytes);
        PipeBarrier<PIPE_V>();
        Gather(unpacked_u32, lut_pair_u32, offs_u32, 0u, static_cast<uint32_t>(n_bytes));
        PipeBarrier<PIPE_V>();
        Cast(w_f32, unpacked_h, RoundMode::CAST_NONE, n_elems);

        Cast(s_h, in_s, RoundMode::CAST_NONE, n_grp_pad);
        PipeBarrier<PIPE_V>();
        Muls(s_h, s_h, static_cast<half>(4.0f), n_grp_pad);
        PipeBarrier<PIPE_V>();
        Cast(s_offs_i32, s_h, RoundMode::CAST_RINT, n_grp_pad);
        PipeBarrier<PIPE_V>();
        Gather(s_f32, lut_e8m0_f32, s_offs_u32, 0u, static_cast<uint32_t>(n_grp_pad));
        PipeBarrier<PIPE_V>();
        brcb_expand_32x(s_exp, s_f32, n_grp_pad);
        PipeBarrier<PIPE_V>();

        Mul(w_f32, w_f32, s_exp, n_elems);
        PipeBarrier<PIPE_V>();
        Cast(out_bf, w_f32, RoundMode::CAST_RINT, n_elems);

        q_w.FreeTensor(in_w);
        q_s.FreeTensor(in_s);
        q_out.EnQue(out_bf);

        LocalTensor<bfloat16_t> out_ready = q_out.DeQue<bfloat16_t>();
        if (n_grp == G_TILE) {
            DataCopy(g_out[static_cast<uint64_t>(g0) * 32], out_ready, E_TILE);
        } else {
            DataCopyExtParams cp_o{1, static_cast<uint32_t>(n_elems * 2), 0, 0, 0};
            DataCopyPad(g_out[static_cast<uint64_t>(g0) * 32], out_ready, cp_o);
        }
        q_out.FreeTensor(out_ready);
        g0 += step;
    }
}

// =============================================================================
// 14. m5_mxfp4_dequant_topk_w2_concat: Zero-Sync NPU-side Top-K Expert w2 Dequant
// Dequantizes K_top sliced w2 experts [R, K_loc] directly into side-by-side
// [R, K_top * K_loc] BF16 so ONE Cube matmul sums all K_top experts simultaneously!
// =============================================================================
extern "C" __global__ __aicore__ void m5_mxfp4_dequant_topk_w2_concat(
    GM_ADDR bank_w_u8,    // [E, R, K_loc/2] U8 (e.g. [512, 1536, 448])
    GM_ADDR bank_s_u8,    // [E, R, K_loc/32] U8 (e.g. [512, 1536, 28])
    GM_ADDR topk_ids_i32, // [T, K_top] I32
    GM_ADDR out_bf16,     // [R, K_top * K_loc] BF16 (e.g. [1536, 8960])
    int64_t tok_idx,
    int64_t K_top64,
    int64_t R64,
    int64_t K_loc64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t K_top = static_cast<int32_t>(K_top64);
    const int32_t R = static_cast<int32_t>(R64);
    const int32_t K_loc = static_cast<int32_t>(K_loc64);
    if (K_top <= 0 || K_top > 16 || R <= 0 || K_loc <= 0 || (K_loc % 32) != 0) return;

    const int32_t total_jobs = K_top * R;
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    const int32_t jobs_per_blk = (total_jobs + blk_dim - 1) / blk_dim;
    const int32_t j_begin = blk_idx * jobs_per_blk;
    int32_t j_end = j_begin + jobs_per_blk;
    if (j_end > total_jobs) j_end = total_jobs;
    if (j_begin >= j_end) return;

    const int32_t K_bytes = K_loc / 2;
    const int32_t K_grps  = K_loc / 32;
    const int32_t out_stride = K_top * K_loc;

    constexpr int32_t MAX_ELEMS = 4096; // Fits 4 rows of K_loc=896 (3584 elems) or 2 rows of 1792!
    constexpr int32_t MAX_BYTES = MAX_ELEMS / 2;
    constexpr int32_t MAX_GRPS  = MAX_ELEMS / 32;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> q_w, q_s;
    TQue<QuePosition::VECOUT, 2> q_out;
    TBuf<TPosition::VECCALC> b_lut_p, b_lut_e, b_ids;
    TBuf<TPosition::VECCALC> b_th, b_oi32, b_unp, b_wf, b_sh, b_soi32, b_sf, b_sexp;

    pipe.InitBuffer(q_w, 2, MAX_BYTES);
    pipe.InitBuffer(q_s, 2, MAX_GRPS);
    pipe.InitBuffer(q_out, 2, MAX_ELEMS * sizeof(bfloat16_t));
    pipe.InitBuffer(b_lut_p, 256 * sizeof(uint32_t));
    pipe.InitBuffer(b_lut_e, 256 * sizeof(float));
    pipe.InitBuffer(b_ids,   64);
    pipe.InitBuffer(b_th,    MAX_BYTES * sizeof(half));
    pipe.InitBuffer(b_oi32,  MAX_BYTES * sizeof(int32_t));
    pipe.InitBuffer(b_unp,   MAX_BYTES * sizeof(uint32_t));
    pipe.InitBuffer(b_wf,    MAX_ELEMS * sizeof(float));
    pipe.InitBuffer(b_sh,    MAX_GRPS * sizeof(half));
    pipe.InitBuffer(b_soi32, MAX_GRPS * sizeof(int32_t));
    pipe.InitBuffer(b_sf,    MAX_GRPS * sizeof(float));
    pipe.InitBuffer(b_sexp,  MAX_ELEMS * sizeof(float));

    LocalTensor<uint32_t> lut_pair_u32 = b_lut_p.Get<uint32_t>();
    LocalTensor<float> lut_e8m0_f32 = b_lut_e.Get<float>();
    LocalTensor<int32_t> ids_ub = b_ids.Get<int32_t>();
    LocalTensor<half> tmp_h = b_th.Get<half>();
    LocalTensor<int32_t> offs_i32 = b_oi32.Get<int32_t>();
    LocalTensor<uint32_t> offs_u32 = offs_i32.ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t> unpacked_u32 = b_unp.Get<uint32_t>();
    LocalTensor<half> unpacked_h = unpacked_u32.ReinterpretCast<half>();
    LocalTensor<float> w_f32 = b_wf.Get<float>();
    LocalTensor<half> s_h = b_sh.Get<half>();
    LocalTensor<int32_t> s_offs_i32 = b_soi32.Get<int32_t>();
    LocalTensor<uint32_t> s_offs_u32 = s_offs_i32.ReinterpretCast<uint32_t>();
    LocalTensor<float> s_f32 = b_sf.Get<float>();
    LocalTensor<float> s_exp = b_sexp.Get<float>();

    GlobalTensor<int32_t> g_ids;
    g_ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_i32), static_cast<uint64_t>(tok_idx + 1) * K_top);
    DataCopyExtParams cp_ids{1, static_cast<uint32_t>(K_top * 4), 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_i32{false, 0, 0, 0};
    DataCopyPad(ids_ub, g_ids[static_cast<uint64_t>(tok_idx) * K_top], cp_ids, pad_i32);
    init_mxfp4_luts_fast(lut_pair_u32, lut_e8m0_f32);
    PipeBarrier<PIPE_ALL>();

    int32_t eids[16];
    for (int32_t k = 0; k < K_top; ++k) eids[k] = ids_ub.GetValue(k);

    GlobalTensor<uint8_t> g_w, g_s;
    GlobalTensor<bfloat16_t> g_out;
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(bank_w_u8));
    g_s.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(bank_s_u8));
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(R) * out_stride);
    DataCopyPadExtParams<uint8_t> pad_u8{false, 0, 0, 0};

    // Fast path when K_loc <= MAX_ELEMS (true for TP8=896, TP4=1792, TP2=3584!)
    const int32_t max_rb = (K_loc <= MAX_ELEMS) ? (MAX_ELEMS / K_loc) : 1;
    const uint64_t exp_w_bytes = static_cast<uint64_t>(R) * K_bytes;
    const uint64_t exp_s_bytes = static_cast<uint64_t>(R) * K_grps;

    int32_t j = j_begin;
    while (j < j_end) {
        const int32_t k_slot = j / R;
        const int32_t r0 = j - k_slot * R;
        const int32_t eid = eids[k_slot];
        int32_t r_cnt = R - r0;
        if (r_cnt > j_end - j) r_cnt = j_end - j;
        if (r_cnt > max_rb) r_cnt = max_rb;

        if (K_loc <= MAX_ELEMS) {
            const int32_t n_elems = r_cnt * K_loc;
            const int32_t n_bytes = r_cnt * K_bytes;
            const int32_t n_grps  = r_cnt * K_grps;
            const int32_t n_grps_pad = (n_grps + 31) & ~31;

            LocalTensor<uint8_t> wu8 = q_w.AllocTensor<uint8_t>();
            LocalTensor<uint8_t> su8 = q_s.AllocTensor<uint8_t>();
            const uint64_t w_off = static_cast<uint64_t>(eid) * exp_w_bytes + static_cast<uint64_t>(r0) * K_bytes;
            const uint64_t s_off = static_cast<uint64_t>(eid) * exp_s_bytes + static_cast<uint64_t>(r0) * K_grps;
            if ((n_bytes % 32) == 0 && (w_off % 32) == 0) {
                DataCopy(wu8, g_w[w_off], n_bytes);
            } else {
                DataCopyExtParams cp_w{1, static_cast<uint32_t>(n_bytes), 0, 0, 0};
                DataCopyPad(wu8, g_w[w_off], cp_w, pad_u8);
            }
            DataCopyExtParams cp_s{1, static_cast<uint32_t>(n_grps), 0, 0, 0};
            DataCopyPad(su8, g_s[s_off], cp_s, pad_u8);
            q_w.EnQue(wu8);
            q_s.EnQue(su8);

            LocalTensor<uint8_t> in_w = q_w.DeQue<uint8_t>();
            LocalTensor<uint8_t> in_s = q_s.DeQue<uint8_t>();
            LocalTensor<bfloat16_t> out_bf = q_out.AllocTensor<bfloat16_t>();

            Cast(tmp_h, in_w, RoundMode::CAST_NONE, n_bytes);
            PipeBarrier<PIPE_V>();
            Muls(tmp_h, tmp_h, static_cast<half>(4.0f), n_bytes);
            PipeBarrier<PIPE_V>();
            Cast(offs_i32, tmp_h, RoundMode::CAST_RINT, n_bytes);
            PipeBarrier<PIPE_V>();
            Gather(unpacked_u32, lut_pair_u32, offs_u32, 0u, static_cast<uint32_t>(n_bytes));
            PipeBarrier<PIPE_V>();
            Cast(w_f32, unpacked_h, RoundMode::CAST_NONE, n_elems);

            Cast(s_h, in_s, RoundMode::CAST_NONE, n_grps_pad);
            PipeBarrier<PIPE_V>();
            Muls(s_h, s_h, static_cast<half>(4.0f), n_grps_pad);
            PipeBarrier<PIPE_V>();
            Cast(s_offs_i32, s_h, RoundMode::CAST_RINT, n_grps_pad);
            PipeBarrier<PIPE_V>();
            Gather(s_f32, lut_e8m0_f32, s_offs_u32, 0u, static_cast<uint32_t>(n_grps_pad));
            PipeBarrier<PIPE_V>();
            brcb_expand_32x(s_exp, s_f32, n_grps_pad);
            PipeBarrier<PIPE_V>();

            Mul(w_f32, w_f32, s_exp, n_elems);
            PipeBarrier<PIPE_V>();
            Cast(out_bf, w_f32, RoundMode::CAST_RINT, n_elems);

            q_w.FreeTensor(in_w);
            q_s.FreeTensor(in_s);
            q_out.EnQue(out_bf);

            LocalTensor<bfloat16_t> out_ready = q_out.DeQue<bfloat16_t>();
            // 2D strided store: r_cnt rows, each K_loc*2 bytes, dstStride = (K_top - 1) * K_loc*2 bytes
            const uint64_t dst_off = static_cast<uint64_t>(r0) * out_stride + static_cast<uint64_t>(k_slot) * K_loc;
            DataCopyExtParams cp_o{
                static_cast<uint16_t>(r_cnt),
                static_cast<uint32_t>(K_loc * 2),
                0u,
                static_cast<uint32_t>((K_top - 1) * K_loc * 2),
                0u};
            DataCopyPad(g_out[dst_off], out_ready, cp_o);
            q_out.FreeTensor(out_ready);
        } else {
            // Fallback for K_loc > 4096 (e.g., TP1 K_loc=7168): tile along K_loc in chunks of 3584
            for (int32_t k0 = 0; k0 < K_loc; k0 += 3584) {
                const int32_t klen = (K_loc - k0 < 3584) ? (K_loc - k0) : 3584;
                const int32_t nb = klen / 2;
                const int32_t ng = klen / 32;
                const int32_t ng_pad = (ng + 31) & ~31;
                LocalTensor<uint8_t> wu8 = q_w.AllocTensor<uint8_t>();
                LocalTensor<uint8_t> su8 = q_s.AllocTensor<uint8_t>();
                DataCopyExtParams cp_w{1, static_cast<uint32_t>(nb), 0, 0, 0};
                DataCopyExtParams cp_s{1, static_cast<uint32_t>(ng), 0, 0, 0};
                DataCopyPad(wu8, g_w[static_cast<uint64_t>(eid) * exp_w_bytes + static_cast<uint64_t>(r0) * K_bytes + k0 / 2], cp_w, pad_u8);
                DataCopyPad(su8, g_s[static_cast<uint64_t>(eid) * exp_s_bytes + static_cast<uint64_t>(r0) * K_grps + k0 / 32], cp_s, pad_u8);
                q_w.EnQue(wu8); q_s.EnQue(su8);
                LocalTensor<uint8_t> in_w = q_w.DeQue<uint8_t>();
                LocalTensor<uint8_t> in_s = q_s.DeQue<uint8_t>();
                LocalTensor<bfloat16_t> out_bf = q_out.AllocTensor<bfloat16_t>();
                Cast(tmp_h, in_w, RoundMode::CAST_NONE, nb); PipeBarrier<PIPE_V>();
                Muls(tmp_h, tmp_h, static_cast<half>(4.0f), nb); PipeBarrier<PIPE_V>();
                Cast(offs_i32, tmp_h, RoundMode::CAST_RINT, nb); PipeBarrier<PIPE_V>();
                Gather(unpacked_u32, lut_pair_u32, offs_u32, 0u, static_cast<uint32_t>(nb)); PipeBarrier<PIPE_V>();
                Cast(w_f32, unpacked_h, RoundMode::CAST_NONE, klen);
                Cast(s_h, in_s, RoundMode::CAST_NONE, ng_pad); PipeBarrier<PIPE_V>();
                Muls(s_h, s_h, static_cast<half>(4.0f), ng_pad); PipeBarrier<PIPE_V>();
                Cast(s_offs_i32, s_h, RoundMode::CAST_RINT, ng_pad); PipeBarrier<PIPE_V>();
                Gather(s_f32, lut_e8m0_f32, s_offs_u32, 0u, static_cast<uint32_t>(ng_pad)); PipeBarrier<PIPE_V>();
                brcb_expand_32x(s_exp, s_f32, ng_pad); PipeBarrier<PIPE_V>();
                Mul(w_f32, w_f32, s_exp, klen); PipeBarrier<PIPE_V>();
                Cast(out_bf, w_f32, RoundMode::CAST_RINT, klen);
                q_w.FreeTensor(in_w); q_s.FreeTensor(in_s); q_out.EnQue(out_bf);
                LocalTensor<bfloat16_t> out_ready = q_out.DeQue<bfloat16_t>();
                DataCopyExtParams cp_o{1, static_cast<uint32_t>(klen * 2), 0, 0, 0};
                DataCopyPad(g_out[static_cast<uint64_t>(r0) * out_stride + static_cast<uint64_t>(k_slot) * K_loc + k0], out_ready, cp_o);
                q_out.FreeTensor(out_ready);
            }
        }
        j += r_cnt;
    }
}

// =============================================================================
// 15. m5_clamped_relu2_weighted: Fused clamped_relu2(x, scale) * topk_w[tok_idx, k]
// Applies router weight directly into activated hidden vector [K_top, H_loc] so
// a single w2 Cube matmul produces the exact weighted sum over all K_top experts!
// =============================================================================
extern "C" __global__ __aicore__ void m5_clamped_relu2_weighted(
    GM_ADDR x_bf16,      // [K_top, H_loc] BF16
    GM_ADDR topk_w_f32,  // [T, K_top] F32
    GM_ADDR out_bf16,    // [K_top, H_loc] BF16
    int64_t tok_idx,
    int64_t K_top64,
    int64_t H_loc64,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t K_top = static_cast<int32_t>(K_top64);
    const int32_t H_loc = static_cast<int32_t>(H_loc64);
    if (K_top <= 0 || K_top > 16 || H_loc <= 0) return;

    const float scale = bits_to_f32(static_cast<uint32_t>(scale_bits));
    const float inv_neg2 = -2.0f / scale;
    const float max_x = 20.0f * scale;
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    constexpr int32_t CHUNK = 2048;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_bf, b_x, b_e, b_d, b_w;
    pipe.InitBuffer(b_bf, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_x,  CHUNK * sizeof(float));
    pipe.InitBuffer(b_e,  CHUNK * sizeof(float));
    pipe.InitBuffer(b_d,  CHUNK * sizeof(float));
    pipe.InitBuffer(b_w,  64);

    LocalTensor<bfloat16_t> bf = b_bf.Get<bfloat16_t>();
    LocalTensor<float> xf = b_x.Get<float>();
    LocalTensor<float> ef = b_e.Get<float>();
    LocalTensor<float> df = b_d.Get<float>();
    LocalTensor<float> w_ub = b_w.Get<float>();

    GlobalTensor<bfloat16_t> g_x, g_out;
    GlobalTensor<float> g_w;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), static_cast<uint64_t>(K_top) * H_loc);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(K_top) * H_loc);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_f32), static_cast<uint64_t>(tok_idx + 1) * K_top);

    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};
    DataCopyPadExtParams<float> pad_f{false, 0, 0, 0.0f};
    DataCopyExtParams cp_w{1, static_cast<uint32_t>(K_top * 4), 0, 0, 0};
    DataCopyPad(w_ub, g_w[static_cast<uint64_t>(tok_idx) * K_top], cp_w, pad_f);
    PipeBarrier<PIPE_ALL>();

    float ws[16];
    for (int32_t k = 0; k < K_top; ++k) ws[k] = w_ub.GetValue(k);

    for (int32_t k = blk_idx; k < K_top; k += blk_dim) {
        const float wk = ws[k];
        for (int32_t c0 = 0; c0 < H_loc; c0 += CHUNK) {
            const int32_t len = (H_loc - c0 < CHUNK) ? (H_loc - c0) : CHUNK;
            const int32_t pad_len = (len + 15) & ~15;
            DataCopyExtParams cp{1, static_cast<uint32_t>(len * 2), 0, 0, 0};
            DataCopyPad(bf, g_x[static_cast<uint64_t>(k) * H_loc + c0], cp, pad_bf);
            PipeBarrier<PIPE_ALL>();
            Cast(xf, bf, RoundMode::CAST_NONE, pad_len);
            PipeBarrier<PIPE_V>();
            Maxs(xf, xf, 0.0f, pad_len);
            PipeBarrier<PIPE_V>();
            Mins(xf, xf, max_x, pad_len);
            PipeBarrier<PIPE_V>();
            Muls(ef, xf, inv_neg2, pad_len);
            PipeBarrier<PIPE_V>();
            Exp(ef, ef, pad_len);
            PipeBarrier<PIPE_V>();
            Adds(df, ef, 1.0f, pad_len);
            Muls(ef, ef, -1.0f, pad_len);
            PipeBarrier<PIPE_V>();
            Adds(ef, ef, 1.0f, pad_len);
            PipeBarrier<PIPE_V>();
            Div(xf, ef, df, pad_len);
            PipeBarrier<PIPE_V>();
            Muls(xf, xf, scale, pad_len);
            PipeBarrier<PIPE_V>();
            Mul(xf, xf, xf, pad_len);
            PipeBarrier<PIPE_V>();
            // Multiply by router weight wk (keep exact bf16 rounding before scaling)
            Cast(bf, xf, RoundMode::CAST_RINT, pad_len);
            PipeBarrier<PIPE_V>();
            Cast(xf, bf, RoundMode::CAST_NONE, pad_len);
            PipeBarrier<PIPE_V>();
            Muls(xf, xf, wk, pad_len);
            PipeBarrier<PIPE_V>();
            Cast(bf, xf, RoundMode::CAST_RINT, pad_len);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(g_out[static_cast<uint64_t>(k) * H_loc + c0], bf, cp);
            PipeBarrier<PIPE_ALL>();
        }
    }
}


// =============================================================================
// 16. Batched Row Gather for MoE Prefill/Batching: dst[i, :] = src[idx[off + i], :]
// =============================================================================
extern "C" __global__ __aicore__ void m5_gather_rows_bf16(
    GM_ADDR src_bf16,   // [T, D] BF16
    GM_ADDR idx_i32,    // [>= off + M] I32
    GM_ADDR dst_bf16,   // [M, D] BF16
    int64_t off64,
    int64_t M64,
    int64_t D64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t off = static_cast<int32_t>(off64);
    const int32_t M = static_cast<int32_t>(M64);
    const int32_t D = static_cast<int32_t>(D64);
    if (M <= 0 || D <= 0) return;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    constexpr int32_t CHUNK = 2048;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_row, b_idx;
    pipe.InitBuffer(b_row, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_idx, 32);

    LocalTensor<bfloat16_t> row = b_row.Get<bfloat16_t>();
    LocalTensor<int32_t> idx_ub = b_idx.Get<int32_t>();

    GlobalTensor<bfloat16_t> g_src, g_dst;
    GlobalTensor<int32_t> g_idx;
    g_src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src_bf16));
    g_dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dst_bf16), static_cast<uint64_t>(M) * D);
    g_idx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx_i32), static_cast<uint64_t>(off + M));

    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};
    DataCopyPadExtParams<int32_t> pad_i{false, 0, 0, 0};
    DataCopyExtParams cp_i{1, 4, 0, 0, 0};

    for (int32_t i = blk_idx; i < M; i += blk_dim) {
        DataCopyPad(idx_ub, g_idx[static_cast<uint64_t>(off + i)], cp_i, pad_i);
        PipeBarrier<PIPE_ALL>();
        const int32_t ti = idx_ub.GetValue(0);
        for (int32_t c0 = 0; c0 < D; c0 += CHUNK) {
            const int32_t len = (D - c0 < CHUNK) ? (D - c0) : CHUNK;
            DataCopyExtParams cp{1, static_cast<uint32_t>(len * 2), 0, 0, 0};
            DataCopyPad(row, g_src[static_cast<uint64_t>(ti) * D + c0], cp, pad_bf);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(g_dst[static_cast<uint64_t>(i) * D + c0], row, cp);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// 17. Zero-Race Batched Weighted Scatter-Add for MoE:
//     dst[idx[off + i], :] += w[off + i] * src[i, :]
//     Safe across AIV cores because within one expert all idx[off..off+M] are strictly unique!
// =============================================================================
extern "C" __global__ __aicore__ void m5_scatter_weighted_add_bf16(
    GM_ADDR src_bf16,   // [M, D] BF16
    GM_ADDR idx_i32,    // [>= off + M] I32
    GM_ADDR w_f32,      // [>= off + M] F32
    GM_ADDR dst_bf16,   // [T, D] BF16 (read-modify-write)
    int64_t off64,
    int64_t M64,
    int64_t D64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t off = static_cast<int32_t>(off64);
    const int32_t M = static_cast<int32_t>(M64);
    const int32_t D = static_cast<int32_t>(D64);
    if (M <= 0 || D <= 0) return;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    constexpr int32_t CHUNK = 2048;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_sbf, b_dbf, b_sf, b_df, b_idx, b_w;
    pipe.InitBuffer(b_sbf, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_dbf, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_sf,  CHUNK * sizeof(float));
    pipe.InitBuffer(b_df,  CHUNK * sizeof(float));
    pipe.InitBuffer(b_idx, 32);
    pipe.InitBuffer(b_w,   32);

    LocalTensor<bfloat16_t> sbf = b_sbf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> dbf = b_dbf.Get<bfloat16_t>();
    LocalTensor<float> sf = b_sf.Get<float>();
    LocalTensor<float> df = b_df.Get<float>();
    LocalTensor<int32_t> idx_ub = b_idx.Get<int32_t>();
    LocalTensor<float> w_ub = b_w.Get<float>();

    GlobalTensor<bfloat16_t> g_src, g_dst;
    GlobalTensor<int32_t> g_idx;
    GlobalTensor<float> g_w;
    g_src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src_bf16), static_cast<uint64_t>(M) * D);
    g_dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dst_bf16));
    g_idx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx_i32), static_cast<uint64_t>(off + M));
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w_f32), static_cast<uint64_t>(off + M));

    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};
    DataCopyPadExtParams<int32_t> pad_i{false, 0, 0, 0};
    DataCopyPadExtParams<float> pad_f{false, 0, 0, 0.0f};
    DataCopyExtParams cp_4{1, 4, 0, 0, 0};

    for (int32_t i = blk_idx; i < M; i += blk_dim) {
        DataCopyPad(idx_ub, g_idx[static_cast<uint64_t>(off + i)], cp_4, pad_i);
        DataCopyPad(w_ub, g_w[static_cast<uint64_t>(off + i)], cp_4, pad_f);
        PipeBarrier<PIPE_ALL>();
        const int32_t ti = idx_ub.GetValue(0);
        const float wi = w_ub.GetValue(0);

        for (int32_t c0 = 0; c0 < D; c0 += CHUNK) {
            const int32_t len = (D - c0 < CHUNK) ? (D - c0) : CHUNK;
            const int32_t pad_len = (len + 15) & ~15;
            DataCopyExtParams cp{1, static_cast<uint32_t>(len * 2), 0, 0, 0};
            DataCopyPad(sbf, g_src[static_cast<uint64_t>(i) * D + c0], cp, pad_bf);
            DataCopyPad(dbf, g_dst[static_cast<uint64_t>(ti) * D + c0], cp, pad_bf);
            PipeBarrier<PIPE_ALL>();
            Cast(sf, sbf, RoundMode::CAST_NONE, pad_len);
            Cast(df, dbf, RoundMode::CAST_NONE, pad_len);
            PipeBarrier<PIPE_V>();
            Muls(sf, sf, wi, pad_len);
            PipeBarrier<PIPE_V>();
            Add(df, df, sf, pad_len);
            PipeBarrier<PIPE_V>();
            Cast(dbf, df, RoundMode::CAST_RINT, pad_len);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(g_dst[static_cast<uint64_t>(ti) * D + c0], dbf, cp);
            PipeBarrier<PIPE_ALL>();
        }
    }
}


// =============================================================================
// 18. m5_mxfp4_topk_w1_gemv: Zero-Sync Multi-Token Fused TP8 MXFP4 Top-K W1 GEMV
//     + Fused clamped_relu2(y, scale) * topk_w[ti, k] Epilogue!
//     Eliminates 27.5 MB/tok BF16 scratch write+read + Cube launch + activation launch!
//     x_bf16: [T, K=1536], bank_w: [E, H_loc=896, K/2], bank_s: [E, H_loc=896, K/32]
//     out_bf16: [T, K_top=10, H_loc=896]
// =============================================================================
extern "C" __global__ __aicore__ void m5_mxfp4_topk_w1_gemv(
    GM_ADDR x_bf16,      // [T, K] BF16
    GM_ADDR bank_w_u8,   // [E, H_loc, K/2] U8
    GM_ADDR bank_s_u8,   // [E, H_loc, K/32] U8
    GM_ADDR topk_ids_i32,// [T, K_top] I32
    GM_ADDR topk_w_f32,  // [T, K_top] F32
    GM_ADDR out_bf16,    // [T, K_top, H_loc] BF16
    int64_t T64,
    int64_t K_top64,
    int64_t H_loc64,
    int64_t K64,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t K_top = static_cast<int32_t>(K_top64);
    const int32_t H_loc = static_cast<int32_t>(H_loc64);
    const int32_t K = static_cast<int32_t>(K64);
    if (T <= 0 || K_top <= 0 || K_top > 16 || H_loc <= 0 || K <= 0 || K > 1536 || (K % 64) != 0) return;

    const float scale = bits_to_f32(static_cast<uint32_t>(scale_bits));
    const float inv_neg2 = -2.0f / scale;
    const float max_x = 20.0f * scale;
    const int32_t K_bytes = K / 2;
    const int32_t K_groups = K / 32;
    const int32_t K_rep64 = K / 64; // 24 for K=1536

    constexpr int32_t R_STRIP = 64;
    constexpr int32_t MAX_K = 1536;
    constexpr int32_t RB = 2; // 2 rows * 1536 = 3072 elems per pipelined tile
    constexpr int32_t MAX_ELEMS = RB * MAX_K;       // 3072
    constexpr int32_t MAX_BYTES = MAX_ELEMS / 2;    // 1536
    constexpr int32_t MAX_GROUPS = MAX_ELEMS / 32;  // 96 (exact multiple of 32!)

    const int32_t n_strips = (H_loc + R_STRIP - 1) / R_STRIP; // 14 for H_loc=896
    const int32_t total_tasks = T * K_top * n_strips;
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    const int32_t tasks_per_blk = (total_tasks + blk_dim - 1) / blk_dim;
    const int32_t task_begin = blk_idx * tasks_per_blk;
    int32_t task_end = task_begin + tasks_per_blk;
    if (task_end > total_tasks) task_end = total_tasks;
    if (task_begin >= task_end) return;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> q_w, q_s;
    TBuf<TPosition::VECCALC> b_lut_p, b_lut_e, b_cidx;
    TBuf<TPosition::VECCALC> b_x, b_xbf, b_ids, b_tw, b_acc_pad;
    TBuf<TPosition::VECCALC> b_th, b_oi32, b_unp, b_wf, b_sh, b_soi32, b_sf, b_sexp;
    TBuf<TPosition::VECCALC> b_dot, b_ep0, b_ep1, b_ep2, b_epbf;

    pipe.InitBuffer(q_w, 2, MAX_BYTES);                        // 3 KB
    pipe.InitBuffer(q_s, 2, MAX_GROUPS + 32);                  // 256 B
    pipe.InitBuffer(b_lut_p,   256 * sizeof(uint32_t));        // 1 KB
    pipe.InitBuffer(b_lut_e,   256 * sizeof(float));           // 1 KB
    pipe.InitBuffer(b_cidx,    R_STRIP * sizeof(uint32_t));    // 256 B
    pipe.InitBuffer(b_x,       MAX_K * sizeof(float));         // 6 KB
    pipe.InitBuffer(b_xbf,     MAX_K * sizeof(bfloat16_t));    // 3 KB
    pipe.InitBuffer(b_ids,     64);                            // 64 B
    pipe.InitBuffer(b_tw,      64);                            // 64 B
    pipe.InitBuffer(b_acc_pad, R_STRIP * 8 * sizeof(float));   // 2 KB
    pipe.InitBuffer(b_th,      MAX_BYTES * sizeof(half));      // 3 KB
    pipe.InitBuffer(b_oi32,    MAX_BYTES * sizeof(int32_t));   // 6 KB
    pipe.InitBuffer(b_unp,     MAX_BYTES * sizeof(uint32_t));  // 6 KB
    pipe.InitBuffer(b_wf,      MAX_ELEMS * sizeof(float));     // 12 KB
    pipe.InitBuffer(b_sh,      (MAX_GROUPS + 32) * sizeof(half));
    pipe.InitBuffer(b_soi32,   (MAX_GROUPS + 32) * sizeof(int32_t));
    pipe.InitBuffer(b_sf,      (MAX_GROUPS + 32) * sizeof(float));
    pipe.InitBuffer(b_sexp,    (MAX_ELEMS + 1024) * sizeof(float)); // 16 KB
    pipe.InitBuffer(b_dot,     MAX_K * sizeof(float));         // 6 KB
    pipe.InitBuffer(b_ep0,     R_STRIP * sizeof(float));
    pipe.InitBuffer(b_ep1,     R_STRIP * sizeof(float));
    pipe.InitBuffer(b_ep2,     R_STRIP * sizeof(float));
    pipe.InitBuffer(b_epbf,    R_STRIP * sizeof(bfloat16_t));
    // Total UB ~ 68 KB (< 192 KB)

    LocalTensor<uint32_t> lut_pair_u32 = b_lut_p.Get<uint32_t>();
    LocalTensor<float> lut_e8m0_f32 = b_lut_e.Get<float>();
    LocalTensor<uint32_t> compact_idx_u32 = b_cidx.Get<uint32_t>();
    LocalTensor<float> X = b_x.Get<float>();
    LocalTensor<bfloat16_t> x_bf = b_xbf.Get<bfloat16_t>();
    LocalTensor<int32_t> ids_ub = b_ids.Get<int32_t>();
    LocalTensor<float> tw_ub = b_tw.Get<float>();
    LocalTensor<float> acc_pad = b_acc_pad.Get<float>();
    LocalTensor<half> tmp_h = b_th.Get<half>();
    LocalTensor<int32_t> offs_i32 = b_oi32.Get<int32_t>();
    LocalTensor<uint32_t> offs_u32 = offs_i32.ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t> unpacked_u32 = b_unp.Get<uint32_t>();
    LocalTensor<half> unpacked_h = unpacked_u32.ReinterpretCast<half>();
    LocalTensor<float> w_f32 = b_wf.Get<float>();
    LocalTensor<half> s_h = b_sh.Get<half>();
    LocalTensor<int32_t> s_offs_i32 = b_soi32.Get<int32_t>();
    LocalTensor<uint32_t> s_offs_u32 = s_offs_i32.ReinterpretCast<uint32_t>();
    LocalTensor<float> s_f32 = b_sf.Get<float>();
    LocalTensor<float> s_exp = b_sexp.Get<float>();
    LocalTensor<float> dot = b_dot.Get<float>();
    LocalTensor<float> ep0 = b_ep0.Get<float>();
    LocalTensor<float> ep1 = b_ep1.Get<float>();
    LocalTensor<float> ep2 = b_ep2.Get<float>();
    LocalTensor<bfloat16_t> epbf = b_epbf.Get<bfloat16_t>();

    init_mxfp4_luts_fast(lut_pair_u32, lut_e8m0_f32);
    for (int32_t r = 0; r < R_STRIP; ++r) {
        compact_idx_u32.SetValue(r, static_cast<uint32_t>(r * 8 * 4));
    }
    PipeBarrier<PIPE_ALL>();

    const uint64_t exp_w_stride = static_cast<uint64_t>(H_loc) * K_bytes;
    const uint64_t exp_s_stride = static_cast<uint64_t>(H_loc) * K_groups;

    GlobalTensor<bfloat16_t> g_x, g_out;
    GlobalTensor<uint8_t> g_w, g_s;
    GlobalTensor<int32_t> g_ids;
    GlobalTensor<float> g_tw;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), static_cast<uint64_t>(T) * K);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(bank_w_u8));
    g_s.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(bank_s_u8));
    g_ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_i32), static_cast<uint64_t>(T) * K_top);
    g_tw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_f32), static_cast<uint64_t>(T) * K_top);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(T) * K_top * H_loc);

    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};
    DataCopyPadExtParams<uint8_t> pad_u8{false, 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_i{false, 0, 0, 0};
    DataCopyPadExtParams<float> pad_f{false, 0, 0, 0.0f};

    int32_t cached_ti = -1;
    int32_t eids_cache[16];
    float tw_cache[16];

    for (int32_t task = task_begin; task < task_end; ++task) {
        const int32_t ti = task / (K_top * n_strips);
        const int32_t rem = task % (K_top * n_strips);
        const int32_t ki = rem / n_strips;
        const int32_t strip = rem % n_strips;
        const int32_t r_start = strip * R_STRIP;
        const int32_t strip_rows = (H_loc - r_start < R_STRIP) ? (H_loc - r_start) : R_STRIP;

        if (ti != cached_ti) {
            cached_ti = ti;
            DataCopyExtParams cp_x{1, static_cast<uint32_t>(K * 2), 0, 0, 0};
            DataCopyExtParams cp_kt{1, static_cast<uint32_t>(K_top * 4), 0, 0, 0};
            DataCopyPad(x_bf, g_x[static_cast<uint64_t>(ti) * K], cp_x, pad_bf);
            DataCopyPad(ids_ub, g_ids[static_cast<uint64_t>(ti) * K_top], cp_kt, pad_i);
            DataCopyPad(tw_ub, g_tw[static_cast<uint64_t>(ti) * K_top], cp_kt, pad_f);
            PipeBarrier<PIPE_ALL>();
            Cast(X, x_bf, RoundMode::CAST_NONE, K);
            for (int32_t k = 0; k < K_top; ++k) {
                eids_cache[k] = ids_ub.GetValue(k);
                tw_cache[k] = tw_ub.GetValue(k);
            }
            PipeBarrier<PIPE_ALL>();
        }

        const int32_t eid = eids_cache[ki];
        const float wk = tw_cache[ki];
        const uint64_t w_base = static_cast<uint64_t>(eid) * exp_w_stride + static_cast<uint64_t>(r_start) * K_bytes;
        const uint64_t s_base = static_cast<uint64_t>(eid) * exp_s_stride + static_cast<uint64_t>(r_start) * K_groups;

#define M5_W1_ISSUE(RL_IDX) do { \
            const int32_t _rl = (RL_IDX); \
            const int32_t _rbc = (strip_rows - _rl < RB) ? (strip_rows - _rl) : RB; \
            const int32_t _tb = _rbc * K_bytes; \
            const int32_t _tg = _rbc * K_groups; \
            LocalTensor<uint8_t> _wu8 = q_w.AllocTensor<uint8_t>(); \
            LocalTensor<uint8_t> _su8 = q_s.AllocTensor<uint8_t>(); \
            if ((_tb % 32) == 0 && ((w_base + static_cast<uint64_t>(_rl) * K_bytes) % 32) == 0) { \
                DataCopy(_wu8, g_w[w_base + static_cast<uint64_t>(_rl) * K_bytes], _tb); \
            } else { \
                DataCopyExtParams _cpw{1, static_cast<uint32_t>(_tb), 0, 0, 0}; \
                DataCopyPad(_wu8, g_w[w_base + static_cast<uint64_t>(_rl) * K_bytes], _cpw, pad_u8); \
            } \
            if ((_tg % 32) == 0 && ((s_base + static_cast<uint64_t>(_rl) * K_groups) % 32) == 0) { \
                DataCopy(_su8, g_s[s_base + static_cast<uint64_t>(_rl) * K_groups], _tg); \
            } else { \
                DataCopyExtParams _cps{1, static_cast<uint32_t>(_tg), 0, 0, 0}; \
                DataCopyPad(_su8, g_s[s_base + static_cast<uint64_t>(_rl) * K_groups], _cps, pad_u8); \
            } \
            q_w.EnQue(_wu8); \
            q_s.EnQue(_su8); \
        } while (0)

        M5_W1_ISSUE(0);
        for (int32_t rl = 0; rl < strip_rows; rl += RB) {
            if (rl + RB < strip_rows) {
                M5_W1_ISSUE(rl + RB);
            }
            const int32_t rbc = (strip_rows - rl < RB) ? (strip_rows - rl) : RB;
            const int32_t n_elems = rbc * K;
            const int32_t n_bytes = rbc * K_bytes;
            const int32_t n_grp = rbc * K_groups;
            const int32_t n_grp_pad = (n_grp + 31) & ~31;

            LocalTensor<uint8_t> in_w = q_w.DeQue<uint8_t>();
            LocalTensor<uint8_t> in_s = q_s.DeQue<uint8_t>();

            Cast(tmp_h, in_w, RoundMode::CAST_NONE, n_bytes);
            Cast(s_h, in_s, RoundMode::CAST_NONE, n_grp_pad);
            PipeBarrier<PIPE_V>();
            Cast(offs_i32, tmp_h, RoundMode::CAST_RINT, n_bytes);
            Cast(s_offs_i32, s_h, RoundMode::CAST_RINT, n_grp_pad);
            PipeBarrier<PIPE_V>();
            ShiftLeft(offs_i32, offs_i32, static_cast<int32_t>(2), n_bytes);
            ShiftLeft(s_offs_i32, s_offs_i32, static_cast<int32_t>(2), n_grp_pad);
            PipeBarrier<PIPE_V>();
            Gather(unpacked_u32, lut_pair_u32, offs_u32, 0u, static_cast<uint32_t>(n_bytes));
            Gather(s_f32, lut_e8m0_f32, s_offs_u32, 0u, static_cast<uint32_t>(n_grp_pad));
            PipeBarrier<PIPE_V>();
            Cast(w_f32, unpacked_h, RoundMode::CAST_NONE, n_elems);
            brcb_expand_32x(s_exp, s_f32, n_grp_pad);
            PipeBarrier<PIPE_V>();
            Mul(w_f32, w_f32, s_exp, n_elems);
            PipeBarrier<PIPE_V>();

            q_w.FreeTensor(in_w);
            q_s.FreeTensor(in_s);

            for (int32_t j = 0; j < rbc; ++j) {
                Mul(dot, w_f32[j * K], X, K);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(dot, dot, 64, K_rep64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(acc_pad[(rl + j) * 8], dot, K_rep64, 1, 1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
        }
#undef M5_W1_ISSUE

        // Vectorized epilogue: compact 64 floats -> clamped_relu2(scale=16.0) -> bf16 -> * wk -> bf16 -> burst store!
        const int32_t sr_pad = (strip_rows + 15) & ~15;
        Gather(ep0, acc_pad, compact_idx_u32, 0u, static_cast<uint32_t>(sr_pad));
        PipeBarrier<PIPE_V>();
        Maxs(ep0, ep0, 0.0f, sr_pad);
        PipeBarrier<PIPE_V>();
        Mins(ep0, ep0, max_x, sr_pad);
        PipeBarrier<PIPE_V>();
        Muls(ep1, ep0, inv_neg2, sr_pad);
        PipeBarrier<PIPE_V>();
        Exp(ep1, ep1, sr_pad);
        PipeBarrier<PIPE_V>();
        Adds(ep2, ep1, 1.0f, sr_pad);
        Muls(ep1, ep1, -1.0f, sr_pad);
        PipeBarrier<PIPE_V>();
        Adds(ep1, ep1, 1.0f, sr_pad);
        PipeBarrier<PIPE_V>();
        Div(ep0, ep1, ep2, sr_pad);
        PipeBarrier<PIPE_V>();
        Muls(ep0, ep0, scale, sr_pad);
        PipeBarrier<PIPE_V>();
        Mul(ep0, ep0, ep0, sr_pad);
        PipeBarrier<PIPE_V>();
        Cast(epbf, ep0, RoundMode::CAST_RINT, sr_pad);
        PipeBarrier<PIPE_V>();
        Cast(ep0, epbf, RoundMode::CAST_NONE, sr_pad);
        PipeBarrier<PIPE_V>();
        Muls(ep0, ep0, wk, sr_pad);
        PipeBarrier<PIPE_V>();
        Cast(epbf, ep0, RoundMode::CAST_RINT, sr_pad);
        PipeBarrier<PIPE_ALL>();

        const uint64_t out_off = (static_cast<uint64_t>(ti) * K_top + ki) * H_loc + r_start;
        if (strip_rows == R_STRIP && (out_off % 16) == 0) {
            DataCopy(g_out[out_off], epbf, R_STRIP);
        } else {
            DataCopyExtParams cp_o{1, static_cast<uint32_t>(strip_rows * 2), 0, 0, 0};
            DataCopyPad(g_out[out_off], epbf, cp_o);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// 19. m5_mxfp4_topk_w2_gemv: Zero-Sync Multi-Token Fused TP8 MXFP4 Top-K W2 GEMV
//     Caches h1_w[ti, 0..10, 0..896] (35.8 KB) in UB, streams all 10 experts' MXFP4 w2
//     directly into UB with 2-stage pipelining, accumulates in FP32, writes [T, 1536] BF16!
// =============================================================================
extern "C" __global__ __aicore__ void m5_mxfp4_topk_w2_gemv(
    GM_ADDR h1_w_bf16,   // [T, K_top, H_loc=896] BF16
    GM_ADDR bank_w_u8,   // [E, R=1536, H_loc/2=448] U8
    GM_ADDR bank_s_u8,   // [E, R=1536, H_loc/32=28] U8
    GM_ADDR topk_ids_i32,// [T, K_top] I32
    GM_ADDR out_bf16,    // [T, R=1536] BF16
    int64_t T64,
    int64_t K_top64,
    int64_t R64,
    int64_t H_loc64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t K_top = static_cast<int32_t>(K_top64);
    const int32_t R = static_cast<int32_t>(R64);
    const int32_t H_loc = static_cast<int32_t>(H_loc64);
    if (T <= 0 || K_top <= 0 || K_top > 12 || R <= 0 || H_loc <= 0 || H_loc > 1024 || (H_loc % 64) != 0) return;

    const int32_t H_bytes = H_loc / 2;   // 448 (exact 14*32B!)
    const int32_t H_groups = H_loc / 32; // 28
    const int32_t H_rep64 = H_loc / 64;  // 14

    constexpr int32_t R_STRIP = 32;      // 1536/32 = 48 strips -> EXACTLY 1 strip per AIV core at T=1!
    constexpr int32_t RB = 4;            // 4 rows * 896 = 3584 elems per pipelined tile
    constexpr int32_t MAX_ELEMS = RB * 1024;
    constexpr int32_t MAX_BYTES = MAX_ELEMS / 2;
    constexpr int32_t MAX_GROUPS = MAX_ELEMS / 32;

    const int32_t n_strips = (R + R_STRIP - 1) / R_STRIP;
    const int32_t total_tasks = T * n_strips;
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    const int32_t tasks_per_blk = (total_tasks + blk_dim - 1) / blk_dim;
    const int32_t task_begin = blk_idx * tasks_per_blk;
    int32_t task_end = task_begin + tasks_per_blk;
    if (task_end > total_tasks) task_end = total_tasks;
    if (task_begin >= task_end) return;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> q_w, q_s;
    TBuf<TPosition::VECCALC> b_lut_p, b_lut_e, b_cidx;
    TBuf<TPosition::VECCALC> b_h1, b_h1bf, b_ids, b_acc_pad, b_res_pad;
    TBuf<TPosition::VECCALC> b_th, b_oi32, b_unp, b_wf, b_sh, b_soi32, b_sf, b_sexp;
    TBuf<TPosition::VECCALC> b_dot, b_ep0, b_epbf;

    pipe.InitBuffer(q_w, 2, MAX_BYTES);                         // 4 KB
    pipe.InitBuffer(q_s, 2, MAX_GROUPS + 32);                   // 320 B
    pipe.InitBuffer(b_lut_p,   256 * sizeof(uint32_t));         // 1 KB
    pipe.InitBuffer(b_lut_e,   256 * sizeof(float));            // 1 KB
    pipe.InitBuffer(b_cidx,    R_STRIP * sizeof(uint32_t));     // 128 B
    pipe.InitBuffer(b_h1,      12 * 1024 * sizeof(float));      // 48 KB
    pipe.InitBuffer(b_h1bf,    1024 * sizeof(bfloat16_t));      // 2 KB
    pipe.InitBuffer(b_ids,     64);                             // 64 B
    pipe.InitBuffer(b_acc_pad, R_STRIP * 8 * sizeof(float));    // 1 KB
    pipe.InitBuffer(b_res_pad, 8 * sizeof(float));              // 32 B
    pipe.InitBuffer(b_th,      MAX_BYTES * sizeof(half));       // 4 KB
    pipe.InitBuffer(b_oi32,    MAX_BYTES * sizeof(int32_t));    // 8 KB
    pipe.InitBuffer(b_unp,     MAX_BYTES * sizeof(uint32_t));   // 8 KB
    pipe.InitBuffer(b_wf,      MAX_ELEMS * sizeof(float));      // 16 KB
    pipe.InitBuffer(b_sh,      (MAX_GROUPS + 32) * sizeof(half));
    pipe.InitBuffer(b_soi32,   (MAX_GROUPS + 32) * sizeof(int32_t));
    pipe.InitBuffer(b_sf,      (MAX_GROUPS + 32) * sizeof(float));
    pipe.InitBuffer(b_sexp,    (MAX_ELEMS + 1024) * sizeof(float)); // 20 KB
    pipe.InitBuffer(b_dot,     1024 * sizeof(float));           // 4 KB
    pipe.InitBuffer(b_ep0,     R_STRIP * sizeof(float));
    pipe.InitBuffer(b_epbf,    R_STRIP * sizeof(bfloat16_t));
    // Total UB ~ 120 KB (< 192 KB)

    LocalTensor<uint32_t> lut_pair_u32 = b_lut_p.Get<uint32_t>();
    LocalTensor<float> lut_e8m0_f32 = b_lut_e.Get<float>();
    LocalTensor<uint32_t> compact_idx_u32 = b_cidx.Get<uint32_t>();
    LocalTensor<float> H1 = b_h1.Get<float>();
    LocalTensor<bfloat16_t> h1_bf = b_h1bf.Get<bfloat16_t>();
    LocalTensor<int32_t> ids_ub = b_ids.Get<int32_t>();
    LocalTensor<float> acc_pad = b_acc_pad.Get<float>();
    LocalTensor<float> res_pad = b_res_pad.Get<float>();
    LocalTensor<half> tmp_h = b_th.Get<half>();
    LocalTensor<int32_t> offs_i32 = b_oi32.Get<int32_t>();
    LocalTensor<uint32_t> offs_u32 = offs_i32.ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t> unpacked_u32 = b_unp.Get<uint32_t>();
    LocalTensor<half> unpacked_h = unpacked_u32.ReinterpretCast<half>();
    LocalTensor<float> w_f32 = b_wf.Get<float>();
    LocalTensor<half> s_h = b_sh.Get<half>();
    LocalTensor<int32_t> s_offs_i32 = b_soi32.Get<int32_t>();
    LocalTensor<uint32_t> s_offs_u32 = s_offs_i32.ReinterpretCast<uint32_t>();
    LocalTensor<float> s_f32 = b_sf.Get<float>();
    LocalTensor<float> s_exp = b_sexp.Get<float>();
    LocalTensor<float> dot = b_dot.Get<float>();
    LocalTensor<float> ep0 = b_ep0.Get<float>();
    LocalTensor<bfloat16_t> epbf = b_epbf.Get<bfloat16_t>();

    init_mxfp4_luts_fast(lut_pair_u32, lut_e8m0_f32);
    for (int32_t r = 0; r < R_STRIP; ++r) {
        compact_idx_u32.SetValue(r, static_cast<uint32_t>(r * 8 * 4));
    }
    PipeBarrier<PIPE_ALL>();

    const uint64_t exp_w_stride = static_cast<uint64_t>(R) * H_bytes;
    const uint64_t exp_s_stride = static_cast<uint64_t>(R) * H_groups;

    GlobalTensor<bfloat16_t> g_h1, g_out;
    GlobalTensor<uint8_t> g_w, g_s;
    GlobalTensor<int32_t> g_ids;
    g_h1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(h1_w_bf16), static_cast<uint64_t>(T) * K_top * H_loc);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(bank_w_u8));
    g_s.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(bank_s_u8));
    g_ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_i32), static_cast<uint64_t>(T) * K_top);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(T) * R);

    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};
    DataCopyPadExtParams<uint8_t> pad_u8{false, 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_i{false, 0, 0, 0};

    int32_t cached_ti = -1;
    int32_t eids_cache[16];

    for (int32_t task = task_begin; task < task_end; ++task) {
        const int32_t ti = task / n_strips;
        const int32_t strip = task % n_strips;
        const int32_t r_start = strip * R_STRIP;
        const int32_t strip_rows = (R - r_start < R_STRIP) ? (R - r_start) : R_STRIP;

        if (ti != cached_ti) {
            cached_ti = ti;
            DataCopyExtParams cp_ids{1, static_cast<uint32_t>(K_top * 4), 0, 0, 0};
            DataCopyPad(ids_ub, g_ids[static_cast<uint64_t>(ti) * K_top], cp_ids, pad_i);
            DataCopyExtParams cp_h{1, static_cast<uint32_t>(H_loc * 2), 0, 0, 0};
            for (int32_t k = 0; k < K_top; ++k) {
                DataCopyPad(h1_bf, g_h1[(static_cast<uint64_t>(ti) * K_top + k) * H_loc], cp_h, pad_bf);
                PipeBarrier<PIPE_ALL>();
                Cast(H1[k * 1024], h1_bf, RoundMode::CAST_NONE, H_loc);
                PipeBarrier<PIPE_ALL>();
            }
            for (int32_t k = 0; k < K_top; ++k) eids_cache[k] = ids_ub.GetValue(k);
            PipeBarrier<PIPE_ALL>();
        }

        Duplicate(acc_pad, 0.0f, R_STRIP * 8);
        PipeBarrier<PIPE_V>();

        for (int32_t ki = 0; ki < K_top; ++ki) {
            const int32_t eid = eids_cache[ki];
            const uint64_t w_base = static_cast<uint64_t>(eid) * exp_w_stride + static_cast<uint64_t>(r_start) * H_bytes;
            const uint64_t s_base = static_cast<uint64_t>(eid) * exp_s_stride + static_cast<uint64_t>(r_start) * H_groups;

#define M5_W2_ISSUE(RL_IDX) do { \
                const int32_t _rl = (RL_IDX); \
                const int32_t _rbc = (strip_rows - _rl < RB) ? (strip_rows - _rl) : RB; \
                const int32_t _tb = _rbc * H_bytes; \
                const int32_t _tg = _rbc * H_groups; \
                LocalTensor<uint8_t> _wu8 = q_w.AllocTensor<uint8_t>(); \
                LocalTensor<uint8_t> _su8 = q_s.AllocTensor<uint8_t>(); \
                if ((_tb % 32) == 0 && ((w_base + static_cast<uint64_t>(_rl) * H_bytes) % 32) == 0) { \
                    DataCopy(_wu8, g_w[w_base + static_cast<uint64_t>(_rl) * H_bytes], _tb); \
                } else { \
                    DataCopyExtParams _cpw{1, static_cast<uint32_t>(_tb), 0, 0, 0}; \
                    DataCopyPad(_wu8, g_w[w_base + static_cast<uint64_t>(_rl) * H_bytes], _cpw, pad_u8); \
                } \
                if ((_tg % 32) == 0 && ((s_base + static_cast<uint64_t>(_rl) * H_groups) % 32) == 0) { \
                    DataCopy(_su8, g_s[s_base + static_cast<uint64_t>(_rl) * H_groups], _tg); \
                } else { \
                    DataCopyExtParams _cps{1, static_cast<uint32_t>(_tg), 0, 0, 0}; \
                    DataCopyPad(_su8, g_s[s_base + static_cast<uint64_t>(_rl) * H_groups], _cps, pad_u8); \
                } \
                q_w.EnQue(_wu8); \
                q_s.EnQue(_su8); \
            } while (0)

            M5_W2_ISSUE(0);
            for (int32_t rl = 0; rl < strip_rows; rl += RB) {
                if (rl + RB < strip_rows) {
                    M5_W2_ISSUE(rl + RB);
                }
                const int32_t rbc = (strip_rows - rl < RB) ? (strip_rows - rl) : RB;
                const int32_t n_elems = rbc * H_loc;
                const int32_t n_bytes = rbc * H_bytes;
                const int32_t n_grp = rbc * H_groups;
                const int32_t n_grp_pad = (n_grp + 31) & ~31;

                LocalTensor<uint8_t> in_w = q_w.DeQue<uint8_t>();
                LocalTensor<uint8_t> in_s = q_s.DeQue<uint8_t>();

                Cast(tmp_h, in_w, RoundMode::CAST_NONE, n_bytes);
                Cast(s_h, in_s, RoundMode::CAST_NONE, n_grp_pad);
                PipeBarrier<PIPE_V>();
                Cast(offs_i32, tmp_h, RoundMode::CAST_RINT, n_bytes);
                Cast(s_offs_i32, s_h, RoundMode::CAST_RINT, n_grp_pad);
                PipeBarrier<PIPE_V>();
                ShiftLeft(offs_i32, offs_i32, static_cast<int32_t>(2), n_bytes);
                ShiftLeft(s_offs_i32, s_offs_i32, static_cast<int32_t>(2), n_grp_pad);
                PipeBarrier<PIPE_V>();
                Gather(unpacked_u32, lut_pair_u32, offs_u32, 0u, static_cast<uint32_t>(n_bytes));
                Gather(s_f32, lut_e8m0_f32, s_offs_u32, 0u, static_cast<uint32_t>(n_grp_pad));
                PipeBarrier<PIPE_V>();
                Cast(w_f32, unpacked_h, RoundMode::CAST_NONE, n_elems);
                brcb_expand_32x(s_exp, s_f32, n_grp_pad);
                PipeBarrier<PIPE_V>();
                Mul(w_f32, w_f32, s_exp, n_elems);
                PipeBarrier<PIPE_V>();

                q_w.FreeTensor(in_w);
                q_s.FreeTensor(in_s);

                for (int32_t j = 0; j < rbc; ++j) {
                    Mul(dot, w_f32[j * H_loc], H1[ki * 1024], H_loc);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(dot, dot, 64, H_rep64, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(res_pad, dot, H_rep64, 1, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                    Add(acc_pad[(rl + j) * 8], acc_pad[(rl + j) * 8], res_pad, 8);
                    PipeBarrier<PIPE_V>();
                }
            }
#undef M5_W2_ISSUE
        }

        const int32_t sr_pad = (strip_rows + 15) & ~15;
        Gather(ep0, acc_pad, compact_idx_u32, 0u, static_cast<uint32_t>(sr_pad));
        PipeBarrier<PIPE_V>();
        Cast(epbf, ep0, RoundMode::CAST_RINT, sr_pad);
        PipeBarrier<PIPE_ALL>();

        const uint64_t out_off = static_cast<uint64_t>(ti) * R + r_start;
        if (strip_rows == R_STRIP && (out_off % 16) == 0) {
            DataCopy(g_out[out_off], epbf, R_STRIP);
        } else {
            DataCopyExtParams cp_o{1, static_cast<uint32_t>(strip_rows * 2), 0, 0, 0};
            DataCopyPad(g_out[out_off], epbf, cp_o);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// 20. m5_mxfp4_dequant_expert_list_bf16: Single-launch batched MXFP4->BF16 dequant
//     of `G` active experts listed in `expert_ids[G]` into contiguous `[G, R, K]` BF16
//     for 1-launch Cube `aclnnGroupedMatmulV4` on large batches / prefill!
// =============================================================================
extern "C" __global__ __aicore__ void m5_mxfp4_dequant_expert_list_bf16(
    GM_ADDR bank_w_u8,   // [E, R, K/2] U8
    GM_ADDR bank_s_u8,   // [E, R, K/32] U8
    GM_ADDR exp_ids_i32, // [G] I32
    GM_ADDR out_bf16,    // [G, R, K] BF16
    int64_t G64,
    int64_t R64,
    int64_t K64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t G = static_cast<int32_t>(G64);
    const int32_t R = static_cast<int32_t>(R64);
    const int32_t K = static_cast<int32_t>(K64);
    if (G <= 0 || R <= 0 || K <= 0 || (K % 32) != 0) return;

    const int32_t grps_per_exp = R * (K / 32);
    const int32_t total_grps = G * grps_per_exp;
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    const int32_t grps_per_blk = (total_grps + blk_dim - 1) / blk_dim;
    const int32_t g_begin = blk_idx * grps_per_blk;
    int32_t g_end = g_begin + grps_per_blk;
    if (g_end > total_grps) g_end = total_grps;
    if (g_begin >= g_end) return;

    constexpr int32_t G_TILE = 256;
    constexpr int32_t E_TILE = G_TILE * 32; // 8192
    constexpr int32_t B_TILE = E_TILE / 2;  // 4096

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> q_w, q_s;
    TQue<QuePosition::VECOUT, 2> q_out;
    TBuf<TPosition::VECCALC> b_lut_p, b_lut_e, b_id;
    TBuf<TPosition::VECCALC> b_th, b_oi32, b_unp, b_wf, b_sh, b_soi32, b_sf, b_sexp;

    pipe.InitBuffer(q_w, 2, B_TILE);
    pipe.InitBuffer(q_s, 2, G_TILE);
    pipe.InitBuffer(q_out, 2, E_TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(b_lut_p, 256 * sizeof(uint32_t));
    pipe.InitBuffer(b_lut_e, 256 * sizeof(float));
    pipe.InitBuffer(b_id,    32);
    pipe.InitBuffer(b_th,    B_TILE * sizeof(half));
    pipe.InitBuffer(b_oi32,  B_TILE * sizeof(int32_t));
    pipe.InitBuffer(b_unp,   B_TILE * sizeof(uint32_t));
    pipe.InitBuffer(b_wf,    E_TILE * sizeof(float));
    pipe.InitBuffer(b_sh,    G_TILE * sizeof(half));
    pipe.InitBuffer(b_soi32, G_TILE * sizeof(int32_t));
    pipe.InitBuffer(b_sf,    G_TILE * sizeof(float));
    pipe.InitBuffer(b_sexp,  E_TILE * sizeof(float));

    LocalTensor<uint32_t> lut_pair_u32 = b_lut_p.Get<uint32_t>();
    LocalTensor<float> lut_e8m0_f32 = b_lut_e.Get<float>();
    LocalTensor<int32_t> id_ub = b_id.Get<int32_t>();
    LocalTensor<half> tmp_h = b_th.Get<half>();
    LocalTensor<int32_t> offs_i32 = b_oi32.Get<int32_t>();
    LocalTensor<uint32_t> offs_u32 = offs_i32.ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t> unpacked_u32 = b_unp.Get<uint32_t>();
    LocalTensor<half> unpacked_h = unpacked_u32.ReinterpretCast<half>();
    LocalTensor<float> w_f32 = b_wf.Get<float>();
    LocalTensor<half> s_h = b_sh.Get<half>();
    LocalTensor<int32_t> s_offs_i32 = b_soi32.Get<int32_t>();
    LocalTensor<uint32_t> s_offs_u32 = s_offs_i32.ReinterpretCast<uint32_t>();
    LocalTensor<float> s_f32 = b_sf.Get<float>();
    LocalTensor<float> s_exp = b_sexp.Get<float>();

    init_mxfp4_luts_fast(lut_pair_u32, lut_e8m0_f32);
    PipeBarrier<PIPE_ALL>();

    GlobalTensor<uint8_t> g_w, g_s;
    GlobalTensor<int32_t> g_ids;
    GlobalTensor<bfloat16_t> g_out;
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(bank_w_u8));
    g_s.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(bank_s_u8));
    g_ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(exp_ids_i32), G);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(total_grps) * 32);

    DataCopyPadExtParams<uint8_t> pad_u8{false, 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_i{false, 0, 0, 0};
    DataCopyExtParams cp_id{1, 4, 0, 0, 0};

    int32_t cached_gi = -1;
    int32_t cached_eid = 0;

#define M5_EXP_ISSUE_LOAD(G_CUR, N_GRP_OUT) do {         const int32_t _gcur = (G_CUR);         const int32_t _gi = _gcur / grps_per_exp;         const int32_t _lg = _gcur % grps_per_exp;         int32_t _rem = grps_per_exp - _lg;         int32_t _ng = (g_end - _gcur < G_TILE) ? (g_end - _gcur) : G_TILE;         if (_ng > _rem) _ng = _rem;         (N_GRP_OUT) = _ng;         if (_gi != cached_gi) {             cached_gi = _gi;             DataCopyPad(id_ub, g_ids[_gi], cp_id, pad_i);             PipeBarrier<PIPE_ALL>();             cached_eid = id_ub.GetValue(0);         }         const int32_t _nb = _ng * 16;         const uint64_t _sg = static_cast<uint64_t>(cached_eid) * grps_per_exp + _lg;         LocalTensor<uint8_t> _iw = q_w.AllocTensor<uint8_t>();         LocalTensor<uint8_t> _is = q_s.AllocTensor<uint8_t>();         if ((_nb % 32) == 0 && ((_sg * 16) % 32) == 0) {             DataCopy(_iw, g_w[_sg * 16], _nb);         } else {             DataCopyExtParams _cpw{1, static_cast<uint32_t>(_nb), 0, 0, 0};             DataCopyPad(_iw, g_w[_sg * 16], _cpw, pad_u8);         }         if ((_ng % 32) == 0 && (_sg % 32) == 0) {             DataCopy(_is, g_s[_sg], _ng);         } else {             DataCopyExtParams _cps{1, static_cast<uint32_t>(_ng), 0, 0, 0};             DataCopyPad(_is, g_s[_sg], _cps, pad_u8);         }         q_w.EnQue(_iw);         q_s.EnQue(_is);     } while (0)

    int32_t g0 = g_begin;
    int32_t n_grp_cur = 0;
    M5_EXP_ISSUE_LOAD(g0, n_grp_cur);
    while (g0 < g_end) {
        const int32_t n_grp = n_grp_cur;
        const int32_t g_next = g0 + n_grp;
        int32_t n_grp_next = 0;
        if (g_next < g_end) {
            M5_EXP_ISSUE_LOAD(g_next, n_grp_next);
        }

        const int32_t n_elems = n_grp * 32;
        const int32_t n_bytes = n_grp * 16;
        const int32_t n_grp_pad = (n_grp + 31) & ~31;

        LocalTensor<uint8_t> w_r = q_w.DeQue<uint8_t>();
        LocalTensor<uint8_t> s_r = q_s.DeQue<uint8_t>();
        LocalTensor<bfloat16_t> out_bf = q_out.AllocTensor<bfloat16_t>();

        Cast(tmp_h, w_r, RoundMode::CAST_NONE, n_bytes);
        Cast(s_h, s_r, RoundMode::CAST_NONE, n_grp_pad);
        PipeBarrier<PIPE_V>();
        Cast(offs_i32, tmp_h, RoundMode::CAST_RINT, n_bytes);
        Cast(s_offs_i32, s_h, RoundMode::CAST_RINT, n_grp_pad);
        PipeBarrier<PIPE_V>();
        ShiftLeft(offs_i32, offs_i32, static_cast<int32_t>(2), n_bytes);
        ShiftLeft(s_offs_i32, s_offs_i32, static_cast<int32_t>(2), n_grp_pad);
        PipeBarrier<PIPE_V>();
        Gather(unpacked_u32, lut_pair_u32, offs_u32, 0u, static_cast<uint32_t>(n_bytes));
        Gather(s_f32, lut_e8m0_f32, s_offs_u32, 0u, static_cast<uint32_t>(n_grp_pad));
        PipeBarrier<PIPE_V>();
        Cast(w_f32, unpacked_h, RoundMode::CAST_NONE, n_elems);
        brcb_expand_32x(s_exp, s_f32, n_grp_pad);
        PipeBarrier<PIPE_V>();
        Mul(w_f32, w_f32, s_exp, n_elems);
        PipeBarrier<PIPE_V>();
        Cast(out_bf, w_f32, RoundMode::CAST_RINT, n_elems);

        q_w.FreeTensor(w_r);
        q_s.FreeTensor(s_r);
        q_out.EnQue(out_bf);

        LocalTensor<bfloat16_t> out_ready = q_out.DeQue<bfloat16_t>();
        if ((n_elems % 16) == 0) {
            DataCopy(g_out[static_cast<uint64_t>(g0) * 32], out_ready, n_elems);
        } else {
            DataCopyExtParams cp_o{1, static_cast<uint32_t>(n_elems * 2), 0, 0, 0};
            DataCopyPad(g_out[static_cast<uint64_t>(g0) * 32], out_ready, cp_o);
        }
        q_out.FreeTensor(out_ready);
        g0 = g_next;
        n_grp_cur = n_grp_next;
    }
#undef M5_EXP_ISSUE_LOAD
}

// =============================================================================
// 21. m5_reduce_topk_outputs_bf16: Zero-race single-launch reduction of
//     GroupedMatmul outputs: out[ti, :] = sum_{k: slot>=0} w[ti, k] * src[slot, :]
// =============================================================================
extern "C" __global__ __aicore__ void m5_reduce_topk_outputs_bf16(
    GM_ADDR src_bf16,    // [M_tot, D] BF16
    GM_ADDR slots_i32,   // [T, K_top] I32 (-1 if expert not on this rank)
    GM_ADDR topk_w_f32,  // [T, K_top] F32
    GM_ADDR out_bf16,    // [T, D] BF16
    int64_t T64,
    int64_t K_top64,
    int64_t D64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t K_top = static_cast<int32_t>(K_top64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || K_top <= 0 || K_top > 16 || D <= 0) return;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    constexpr int32_t CHUNK = 2048;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_sbf, b_sf, b_acc, b_obf, b_sl, b_w;
    pipe.InitBuffer(b_sbf, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_sf,  CHUNK * sizeof(float));
    pipe.InitBuffer(b_acc, CHUNK * sizeof(float));
    pipe.InitBuffer(b_obf, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_sl,  64);
    pipe.InitBuffer(b_w,   64);

    LocalTensor<bfloat16_t> sbf = b_sbf.Get<bfloat16_t>();
    LocalTensor<float> sf = b_sf.Get<float>();
    LocalTensor<float> acc = b_acc.Get<float>();
    LocalTensor<bfloat16_t> obf = b_obf.Get<bfloat16_t>();
    LocalTensor<int32_t> sl_ub = b_sl.Get<int32_t>();
    LocalTensor<float> w_ub = b_w.Get<float>();

    GlobalTensor<bfloat16_t> g_src, g_out;
    GlobalTensor<int32_t> g_sl;
    GlobalTensor<float> g_w;
    g_src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src_bf16));
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(T) * D);
    g_sl.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots_i32), static_cast<uint64_t>(T) * K_top);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_f32), static_cast<uint64_t>(T) * K_top);

    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};
    DataCopyPadExtParams<int32_t> pad_i{false, 0, 0, -1};
    DataCopyPadExtParams<float> pad_f{false, 0, 0, 0.0f};
    DataCopyExtParams cp_kt{1, static_cast<uint32_t>(K_top * 4), 0, 0, 0};

    int32_t sl_arr[16];
    float w_arr[16];

    for (int32_t ti = blk_idx; ti < T; ti += blk_dim) {
        DataCopyPad(sl_ub, g_sl[static_cast<uint64_t>(ti) * K_top], cp_kt, pad_i);
        DataCopyPad(w_ub, g_w[static_cast<uint64_t>(ti) * K_top], cp_kt, pad_f);
        PipeBarrier<PIPE_ALL>();
        for (int32_t k = 0; k < K_top; ++k) {
            sl_arr[k] = sl_ub.GetValue(k);
            w_arr[k] = w_ub.GetValue(k);
        }

        for (int32_t c0 = 0; c0 < D; c0 += CHUNK) {
            const int32_t len = (D - c0 < CHUNK) ? (D - c0) : CHUNK;
            const int32_t pad_len = (len + 15) & ~15;
            Duplicate(acc, 0.0f, pad_len);
            PipeBarrier<PIPE_V>();

            DataCopyExtParams cp{1, static_cast<uint32_t>(len * 2), 0, 0, 0};
            for (int32_t k = 0; k < K_top; ++k) {
                const int32_t slot = sl_arr[k];
                if (slot < 0) continue;
                DataCopyPad(sbf, g_src[static_cast<uint64_t>(slot) * D + c0], cp, pad_bf);
                PipeBarrier<PIPE_ALL>();
                Cast(sf, sbf, RoundMode::CAST_NONE, pad_len);
                PipeBarrier<PIPE_V>();
                Muls(sf, sf, w_arr[k], pad_len);
                PipeBarrier<PIPE_V>();
                Add(acc, acc, sf, pad_len);
                PipeBarrier<PIPE_V>();
            }
            Cast(obf, acc, RoundMode::CAST_RINT, pad_len);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(g_out[static_cast<uint64_t>(ti) * D + c0], obf, cp);
            PipeBarrier<PIPE_ALL>();
        }
    }
}


// =============================================================================
// 22. m5_scale_causal_mask_f32: Fused BF16->F32 + scale + causal mask (-inf for j > p0 + ti)
//     scores_bf: [T, Hq, N] BF16 -> scores_f32: [T, Hq, N] F32
// =============================================================================
extern "C" __global__ __aicore__ void m5_scale_causal_mask_f32(
    GM_ADDR in_bf16,    // [T * Hq, N] BF16
    GM_ADDR pos_i32,    // [1] I32 or nullptr (if non-null, overrides p0_64!)
    GM_ADDR out_f32,    // [T * Hq, N] F32
    int64_t T64,
    int64_t Hq64,
    int64_t N64,
    int64_t p0_64,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t Hq = static_cast<int32_t>(Hq64);
    const int32_t N = static_cast<int32_t>(N64);
    if (T <= 0 || Hq <= 0 || N <= 0) return;

    const float scale = bits_to_f32(static_cast<uint32_t>(scale_bits));
    const float neg_inf = bits_to_f32(0xFF800000u);
    const int32_t total_rows = T * Hq;
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    constexpr int32_t CHUNK = 2048;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_pos, b_bf, b_f;
    pipe.InitBuffer(b_pos, 32);
    pipe.InitBuffer(b_bf, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_f,  CHUNK * sizeof(float));
    LocalTensor<int32_t> pos_ub = b_pos.Get<int32_t>();
    LocalTensor<bfloat16_t> bf = b_bf.Get<bfloat16_t>();
    LocalTensor<float> xf = b_f.Get<float>();

    int32_t p0 = static_cast<int32_t>(p0_64);
    if (pos_i32 != nullptr) {
        GlobalTensor<int32_t> g_pos;
        g_pos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_i32), 1);
        DataCopyPadExtParams<int32_t> pad_i{false, 0, 0, 0};
        DataCopyExtParams cp_p{1, 4, 0, 0, 0};
        DataCopyPad(pos_ub, g_pos, cp_p, pad_i);
        PipeBarrier<PIPE_ALL>();
        p0 = pos_ub.GetValue(0);
    }

    GlobalTensor<bfloat16_t> g_in;
    GlobalTensor<float> g_out;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(in_bf16), static_cast<uint64_t>(total_rows) * N);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_f32), static_cast<uint64_t>(total_rows) * N);

    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};

    for (int32_t row = blk_idx; row < total_rows; row += blk_dim) {
        const int32_t ti = row / Hq;
        const int32_t lim = (p0 + ti + 1 < N) ? (p0 + ti + 1) : N;
        for (int32_t j0 = 0; j0 < N; j0 += CHUNK) {
            const int32_t len = (N - j0 < CHUNK) ? (N - j0) : CHUNK;
            const int32_t pad_len = (len + 15) & ~15;
            if (j0 >= lim) {
                Duplicate(xf, neg_inf, pad_len);
                PipeBarrier<PIPE_ALL>();
            } else {
                DataCopyExtParams cp_in{1, static_cast<uint32_t>(len * 2), 0, 0, 0};
                DataCopyPad(bf, g_in[static_cast<uint64_t>(row) * N + j0], cp_in, pad_bf);
                PipeBarrier<PIPE_ALL>();
                Cast(xf, bf, RoundMode::CAST_NONE, pad_len);
                PipeBarrier<PIPE_V>();
                Muls(xf, xf, scale, pad_len);
                PipeBarrier<PIPE_ALL>();
                const int32_t valid = lim - j0;
                if (valid < len) {
                    for (int32_t k = valid; k < len; ++k) {
                        xf.SetValue(k, neg_inf);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            }
            DataCopyExtParams cp_out{1, static_cast<uint32_t>(len * 4), 0, 0, 0};
            DataCopyPad(g_out[static_cast<uint64_t>(row) * N + j0], xf, cp_out);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// 23. m5_dsa_indexer_reduce_f32: Vectorized 8-head ReLU-weighted Lightning Indexer
//     Reduction after Cube `raw_dots_bf [T, 8, N] = q_idx [T*8, 128] @ keys [N, 128]^T`!
//     out[t, j] = (j > p0 + t) ? -inf : sum_{h=0..7} (w[t, h] * 0.03125) * relu(raw_dots[t, h, j])
// =============================================================================
extern "C" __global__ __aicore__ void m5_dsa_indexer_reduce_f32(
    GM_ADDR raw_dots_bf16, // [T, 8, N] BF16
    GM_ADDR w_bf16,        // [T, 8] BF16
    GM_ADDR scores_f32,    // [T, N] F32
    int64_t T64,
    int64_t N64,
    int64_t p0_64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t N = static_cast<int32_t>(N64);
    const int32_t p0 = static_cast<int32_t>(p0_64);
    if (T <= 0 || N <= 0) return;

    const float neg_inf = bits_to_f32(0xFF800000u);
    constexpr int32_t CHUNK = 2048;
    const int32_t n_chunks = (N + CHUNK - 1) / CHUNK;
    const int32_t total_jobs = T * n_chunks;
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_bf, b_d, b_acc, b_w;
    pipe.InitBuffer(b_bf,  CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_d,   CHUNK * sizeof(float));
    pipe.InitBuffer(b_acc, CHUNK * sizeof(float));
    pipe.InitBuffer(b_w,   32);

    LocalTensor<bfloat16_t> bf = b_bf.Get<bfloat16_t>();
    LocalTensor<float> df = b_d.Get<float>();
    LocalTensor<float> acc = b_acc.Get<float>();
    LocalTensor<uint16_t> w_u16 = b_w.Get<uint16_t>();

    GlobalTensor<bfloat16_t> g_dots;
    GlobalTensor<uint16_t> g_w;
    GlobalTensor<float> g_out;
    g_dots.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(raw_dots_bf16), static_cast<uint64_t>(T) * 8 * N);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(w_bf16), static_cast<uint64_t>(T) * 8);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scores_f32), static_cast<uint64_t>(T) * N);

    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};
    DataCopyPadExtParams<uint16_t> pad_u16{false, 0, 0, 0};
    DataCopyExtParams cp_w{1, 16, 0, 0, 0};

    int32_t loaded_t = -1;
    float wh[8];

    for (int32_t job = blk_idx; job < total_jobs; job += blk_dim) {
        const int32_t ti = job / n_chunks;
        const int32_t ci = job % n_chunks;
        const int32_t j0 = ci * CHUNK;
        const int32_t len = (N - j0 < CHUNK) ? (N - j0) : CHUNK;
        const int32_t pad_len = (len + 15) & ~15;
        const int32_t lim = (p0 + ti + 1 < N) ? (p0 + ti + 1) : N;

        if (ti != loaded_t) {
            loaded_t = ti;
            DataCopyPad(w_u16, g_w[static_cast<uint64_t>(ti) * 8], cp_w, pad_u16);
            PipeBarrier<PIPE_ALL>();
            for (int32_t h = 0; h < 8; ++h) {
                wh[h] = bf16_u16_to_f32(w_u16.GetValue(h)) * 0.03125f;
            }
        }

        if (j0 >= lim) {
            Duplicate(acc, neg_inf, pad_len);
            PipeBarrier<PIPE_ALL>();
        } else {
            Duplicate(acc, 0.0f, pad_len);
            PipeBarrier<PIPE_V>();
            DataCopyExtParams cp_in{1, static_cast<uint32_t>(len * 2), 0, 0, 0};
            for (int32_t h = 0; h < 8; ++h) {
                const uint64_t off = (static_cast<uint64_t>(ti) * 8 + h) * N + j0;
                DataCopyPad(bf, g_dots[off], cp_in, pad_bf);
                PipeBarrier<PIPE_ALL>();
                Cast(df, bf, RoundMode::CAST_NONE, pad_len);
                PipeBarrier<PIPE_V>();
                Maxs(df, df, 0.0f, pad_len);
                PipeBarrier<PIPE_V>();
                Muls(df, df, wh[h], pad_len);
                PipeBarrier<PIPE_V>();
                Add(acc, acc, df, pad_len);
                PipeBarrier<PIPE_V>();
            }
            const int32_t valid = lim - j0;
            if (valid < len) {
                PipeBarrier<PIPE_ALL>();
                for (int32_t k = valid; k < len; ++k) {
                    acc.SetValue(k, neg_inf);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
        DataCopyExtParams cp_out{1, static_cast<uint32_t>(len * 4), 0, 0, 0};
        DataCopyPad(g_out[static_cast<uint64_t>(ti) * N + j0], acc, cp_out);
        PipeBarrier<PIPE_ALL>();
    }
}

// =============================================================================
// 24. m5_dsa_write_kv_at_pos: Device-side offset KV + Indexer-K write for AclGraph!
//     Writes `t` rows into `k_cache[p0..p0+t, 256]`, `v_cache[p0..p0+t, 256]`,
//     and optional `ik_cache[p0..p0+t, 128]`, reading `p0 = pos_i32[0]` on NPU!
// =============================================================================
extern "C" __global__ __aicore__ void m5_dsa_write_kv_at_pos(
    GM_ADDR k_new_bf16,  // [T, 256]
    GM_ADDR v_new_bf16,  // [T, 256]
    GM_ADDR ik_new_bf16, // [T, 128] or null
    GM_ADDR k_cache,     // [Cap, 256]
    GM_ADDR v_cache,     // [Cap, 256]
    GM_ADDR ik_cache,    // [Cap, 128] or null
    GM_ADDR pos_i32,     // [1] I32
    int64_t T64,
    int64_t has_ik64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t has_ik = static_cast<int32_t>(has_ik64);
    if (T <= 0) return;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_pos, b_kv;
    pipe.InitBuffer(b_pos, 32);
    pipe.InitBuffer(b_kv,  512); // 256 bf16 = 512 bytes
    LocalTensor<int32_t> pos_ub = b_pos.Get<int32_t>();
    LocalTensor<bfloat16_t> kv_ub = b_kv.Get<bfloat16_t>();

    GlobalTensor<int32_t> g_pos;
    GlobalTensor<bfloat16_t> g_kn, g_vn, g_ikn, g_kc, g_vc, g_ikc;
    g_pos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_i32), 1);
    g_kn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_new_bf16), static_cast<uint64_t>(T) * 256);
    g_vn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_new_bf16), static_cast<uint64_t>(T) * 256);
    g_kc.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_cache));
    g_vc.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_cache));
    if (has_ik) {
        g_ikn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ik_new_bf16), static_cast<uint64_t>(T) * 128);
        g_ikc.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ik_cache));
    }

    DataCopyPadExtParams<int32_t> pad_i{false, 0, 0, 0};
    DataCopyExtParams cp_p{1, 4, 0, 0, 0};
    DataCopyPad(pos_ub, g_pos, cp_p, pad_i);
    PipeBarrier<PIPE_ALL>();
    const int32_t p0 = pos_ub.GetValue(0);

    for (int32_t ti = blk_idx; ti < T; ti += blk_dim) {
        const uint64_t dst_row = static_cast<uint64_t>(p0 + ti);
        DataCopy(kv_ub, g_kn[static_cast<uint64_t>(ti) * 256], 256);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_kc[dst_row * 256], kv_ub, 256);
        PipeBarrier<PIPE_ALL>();

        DataCopy(kv_ub, g_vn[static_cast<uint64_t>(ti) * 256], 256);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_vc[dst_row * 256], kv_ub, 256);
        PipeBarrier<PIPE_ALL>();

        if (has_ik) {
            DataCopy(kv_ub, g_ikn[static_cast<uint64_t>(ti) * 128], 128);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_ikc[dst_row * 128], kv_ub, 128);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// =============================================================================
// 25. m5_mqa_attn_vec_pos: Vectorized B_KV=32 Flash-MQA Attention (D=256)
//     Reads `p0` from device `pos_i32[0]` when `pos_i32 != nullptr` (100% AclGraph compatible!),
//     otherwise uses `p0_64`. Supports BOTH dense causal AND sparse top-K (`is_sparse != 0`)!
//     Eliminates 32x PIPE_ALL barriers vs scalar m5_mqa_attn_bf16!
// =============================================================================
extern "C" __global__ __aicore__ void m5_mqa_attn_vec_pos(
    GM_ADDR q_bf16,       // [T, Hq, 256] BF16
    GM_ADDR k_bf16,       // [Cap, 256] BF16
    GM_ADDR v_bf16,       // [Cap, 256] BF16
    GM_ADDR topk_idx_i32, // [T, K_len] I32 (only when is_sparse != 0)
    GM_ADDR pos_i32,      // [1] I32 or null (if non-null, overrides p0_64 & sets dense K_len = p0 + T)
    GM_ADDR out_bf16,     // [T, Hq, 256] BF16
    int64_t T64,
    int64_t Hq64,
    int64_t N64,
    int64_t K_len64,
    int64_t p0_64,
    int64_t is_sparse,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t Hq = static_cast<int32_t>(Hq64);
    if (T <= 0 || Hq <= 0) return;

    constexpr int32_t D = 256;
    constexpr int32_t B_KV = 32;
    const float scale = bits_to_f32(static_cast<uint32_t>(scale_bits));
    const float neg_inf = bits_to_f32(0xFF800000u);
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    const int32_t total = T * Hq;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_pos, b_q, b_kbf, b_vbf, b_kf, b_vf, b_o, b_tmp;
    TBuf<TPosition::VECCALC> b_sc, b_pr, b_dot, b_idx, b_cidx, b_work, b_obf;

    pipe.InitBuffer(b_pos,  32);
    pipe.InitBuffer(b_q,    D * sizeof(float));                  // 1 KB
    pipe.InitBuffer(b_kbf,  B_KV * D * sizeof(bfloat16_t));      // 16 KB
    pipe.InitBuffer(b_vbf,  B_KV * D * sizeof(bfloat16_t));      // 16 KB
    pipe.InitBuffer(b_kf,   B_KV * D * sizeof(float));           // 32 KB
    pipe.InitBuffer(b_vf,   B_KV * D * sizeof(float));           // 32 KB
    pipe.InitBuffer(b_o,    D * sizeof(float));                  // 1 KB
    pipe.InitBuffer(b_tmp,  D * sizeof(float));                  // 1 KB
    pipe.InitBuffer(b_sc,   B_KV * 8 * sizeof(float));           // 1 KB (padded for WholeReduceSum!)
    pipe.InitBuffer(b_pr,   B_KV * sizeof(float));               // 128 B
    pipe.InitBuffer(b_dot,  64 * sizeof(float));                 // 256 B
    pipe.InitBuffer(b_idx,  B_KV * sizeof(int32_t));             // 128 B
    pipe.InitBuffer(b_cidx, B_KV * sizeof(uint32_t));            // 128 B
    pipe.InitBuffer(b_work, 512);
    pipe.InitBuffer(b_obf,  D * sizeof(bfloat16_t));             // 512 B
    // Total UB ~ 102 KB (< 192 KB)

    LocalTensor<int32_t> pos_ub = b_pos.Get<int32_t>();
    LocalTensor<float> Q = b_q.Get<float>();
    LocalTensor<bfloat16_t> K_bf = b_kbf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> V_bf = b_vbf.Get<bfloat16_t>();
    LocalTensor<float> K_f = b_kf.Get<float>();
    LocalTensor<float> V_f = b_vf.Get<float>();
    LocalTensor<float> O = b_o.Get<float>();
    LocalTensor<float> tmp = b_tmp.Get<float>();
    LocalTensor<float> sc_pad = b_sc.Get<float>();
    LocalTensor<float> probs = b_pr.Get<float>();
    LocalTensor<float> dot = b_dot.Get<float>();
    LocalTensor<int32_t> idx_ub = b_idx.Get<int32_t>();
    LocalTensor<uint32_t> cidx_u32 = b_cidx.Get<uint32_t>();
    LocalTensor<float> work = b_work.Get<float>();
    LocalTensor<bfloat16_t> obf = b_obf.Get<bfloat16_t>();

    for (int32_t i = 0; i < B_KV; ++i) cidx_u32.SetValue(i, static_cast<uint32_t>(i * 8 * 4));
    int32_t p0 = static_cast<int32_t>(p0_64);
    int32_t N = static_cast<int32_t>(N64);
    int32_t K_len = static_cast<int32_t>(K_len64);
    if (pos_i32 != nullptr) {
        GlobalTensor<int32_t> g_pos;
        g_pos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_i32), 1);
        DataCopyPadExtParams<int32_t> pad_i{false, 0, 0, 0};
        DataCopyExtParams cp_p{1, 4, 0, 0, 0};
        DataCopyPad(pos_ub, g_pos, cp_p, pad_i);
        PipeBarrier<PIPE_ALL>();
        p0 = pos_ub.GetValue(0);
        N = p0 + T;
        if (!is_sparse) K_len = N;
    } else {
        PipeBarrier<PIPE_ALL>();
    }
    if (K_len <= 0) return;

    GlobalTensor<bfloat16_t> g_q, g_k, g_v, g_out;
    GlobalTensor<int32_t> g_idx;
    g_q.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_bf16), static_cast<uint64_t>(T) * Hq * D);
    g_k.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_bf16));
    g_v.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_bf16));
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(T) * Hq * D);
    if (is_sparse) {
        g_idx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_idx_i32), static_cast<uint64_t>(T) * K_len);
    }

    DataCopyPadExtParams<int32_t> pad_i{false, 0, 0, -1};

    for (int32_t job = blk_idx; job < total; job += blk_dim) {
        const int32_t ti = job / Hq;
        const int32_t max_pos = p0 + ti;

        DataCopy(obf, g_q[static_cast<uint64_t>(job) * D], D);
        PipeBarrier<PIPE_ALL>();
        Cast(Q, obf, RoundMode::CAST_NONE, D);
        Duplicate(O, 0.0f, D);
        PipeBarrier<PIPE_V>();

        float m_i = -3.4e38f;
        float l_i = 0.0f;

        const int32_t lim = (!is_sparse) ? ((max_pos + 1 < K_len) ? (max_pos + 1) : K_len) : K_len;

        for (int32_t j0 = 0; j0 < lim; j0 += B_KV) {
            const int32_t blen = (lim - j0 < B_KV) ? (lim - j0) : B_KV;
            int32_t valid_cnt = blen;

            if (!is_sparse) {
                // Single aligned burst load of blen*256 BF16 K and V!
                DataCopy(K_bf, g_k[static_cast<uint64_t>(j0) * D], blen * D);
                DataCopy(V_bf, g_v[static_cast<uint64_t>(j0) * D], blen * D);
                PipeBarrier<PIPE_ALL>();
            } else {
                DataCopyExtParams cp_i{1, static_cast<uint32_t>(blen * 4), 0, 0, 0};
                DataCopyPad(idx_ub, g_idx[static_cast<uint64_t>(ti) * K_len + j0], cp_i, pad_i);
                PipeBarrier<PIPE_ALL>();
                valid_cnt = 0;
                for (int32_t bi = 0; bi < blen; ++bi) {
                    const int32_t pos = idx_ub.GetValue(bi);
                    if (pos >= 0 && pos < N && pos <= max_pos) {
                        DataCopy(K_bf[valid_cnt * D], g_k[static_cast<uint64_t>(pos) * D], D);
                        DataCopy(V_bf[valid_cnt * D], g_v[static_cast<uint64_t>(pos) * D], D);
                        valid_cnt += 1;
                    }
                }
                if (valid_cnt == 0) continue;
                PipeBarrier<PIPE_ALL>();
            }

            Cast(K_f, K_bf, RoundMode::CAST_NONE, valid_cnt * D);
            Cast(V_f, V_bf, RoundMode::CAST_NONE, valid_cnt * D);
            PipeBarrier<PIPE_V>();

            // Vectorized Q * K dot products for all valid_cnt keys (ZERO PIPE_ALL inside!)
            for (int32_t bi = 0; bi < valid_cnt; ++bi) {
                Mul(tmp, Q, K_f[bi * D], D);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(dot, tmp, 64, 4, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(sc_pad[bi * 8], dot, 4, 1, 1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            Gather(probs, sc_pad, cidx_u32, 0u, B_KV);
            PipeBarrier<PIPE_V>();
            Muls(probs, probs, scale, valid_cnt);
            PipeBarrier<PIPE_ALL>();
            for (int32_t bi = valid_cnt; bi < B_KV; ++bi) {
                probs.SetValue(bi, neg_inf);
            }
            PipeBarrier<PIPE_ALL>();

            // Block softmax update (ONE ReduceMax + ONE Exp + ONE ReduceSum per 32 keys!)
            ReduceMax(dot, probs, work, B_KV, false);
            PipeBarrier<PIPE_ALL>();
            const float m_blk = dot.GetValue(0);
            const float m_new = (m_blk > m_i) ? m_blk : m_i;

            Adds(probs, probs, -m_new, B_KV);
            PipeBarrier<PIPE_V>();
            Exp(probs, probs, B_KV);
            PipeBarrier<PIPE_ALL>();
            for (int32_t bi = valid_cnt; bi < B_KV; ++bi) {
                probs.SetValue(bi, 0.0f);
            }
            PipeBarrier<PIPE_ALL>();
            ReduceSum(dot, probs, work, B_KV);
            PipeBarrier<PIPE_ALL>();
            const float l_blk = dot.GetValue(0);

            if (l_i > 0.0f) {
                const float alpha = vec_exp_scalar(dot, m_i - m_new);
                Muls(O, O, alpha, D);
                PipeBarrier<PIPE_V>();
                l_i = l_i * alpha + l_blk;
            } else {
                l_i = l_blk;
            }
            m_i = m_new;

            // Weighted V accumulation across valid_cnt keys
            for (int32_t bi = 0; bi < valid_cnt; ++bi) {
                const float p = probs.GetValue(bi);
                Axpy(O, V_f[bi * D], p, D);
                PipeBarrier<PIPE_V>();
            }
        }

        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        Muls(O, O, inv_l, D);
        PipeBarrier<PIPE_V>();
        Cast(obf, O, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_out[static_cast<uint64_t>(job) * D], obf, D);
        PipeBarrier<PIPE_ALL>();
    }
}
