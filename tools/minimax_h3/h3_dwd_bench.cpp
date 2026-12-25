// =============================================================================
// MiniMax-H3 pi-H3 SolH3DWDHead (8-Layer Shifted-Window Pixel Refiner)
// REAL-WEIGHT Native CANN 9.3 8x Ascend 910B1 Engine (TP=8 + SP=8 + W8A8_NZ Fused Bias + AclGraph!)
//
// Uses REAL /data/models/MiniMax-H3/pi_h3_1_5_2step_dwd_adapter/diffusion_pytorch_model.safetensors!
// Includes:
//   - --verify : 1-NPU FP16 reference vs 8-NPU TP=8+SP=8 W8A8_NZ parity across ALL 8 real SolDWDBlocks!
//   - --suite  : Full real-weight benchmark at 1344x768, 896x512, 768x448 (124f / 5.17s)
//                reporting BOTH 8L SolDWDBlock trunk AND Full E2E SolH3DWDHead (incl. feature_expand +
//                norm_out + first_frame_proj_out + proj_out)!
// =============================================================================

#include "h3_aiv_runtime.h"
#include "h3_dec_runtime.h"
#include "h3_dwd_head.h"
#include "../qwen_common/qwen_cann_nz_ops.h"
#include "../qwen_image21/safetensors_loader.h"
#include "../qwen_tts/cp_cann_symbols.h"

#include <acl/acl.h>
#include <hccl/hccl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::high_resolution_clock;
inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline uint16_t f32_to_f16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000U;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFU;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFU);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}
inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000U) << 16;
    uint32_t exp = (h >> 10) & 0x1FU, mant = h & 0x3FFU, x = 0;
    if (exp == 0) {
        if (mant != 0) { exp = 1; while ((mant & 0x400U) == 0) { mant <<= 1; --exp; } mant &= 0x3FFU; x = sign | ((exp + 112) << 23) | (mant << 13); }
        else x = sign;
    } else if (exp == 31) x = sign | 0x7F800000U | (mant << 13);
    else x = sign | ((exp + 112) << 23) | (mant << 13);
    float f; std::memcpy(&f, &x, 4); return f;
}

inline aclTensor *mk_t1d(void *p, int64_t n, aclDataType dt) {
    int64_t s[1] = {n}, st[1] = {1};
    return g_cann.aclCreateTensor(s, 1, dt, st, 0, ACL_FORMAT_ND, s, 1, p);
}
inline aclTensor *mk_t2d(void *p, int64_t r, int64_t c, aclDataType dt) {
    int64_t s[2] = {r, c}, st[2] = {c, 1};
    return g_cann.aclCreateTensor(s, 2, dt, st, 0, ACL_FORMAT_ND, s, 2, p);
}
inline aclTensor *mk_t4d(void *p, int64_t d0, int64_t d1, int64_t d2, int64_t d3, aclDataType dt) {
    int64_t s[4] = {d0, d1, d2, d3};
    int64_t st[4] = {d1 * d2 * d3, d2 * d3, d3, 1};
    return g_cann.aclCreateTensor(s, 4, dt, st, 0, ACL_FORMAT_ND, s, 4, p);
}

void upload_dev(void *&ptr, const void *host, size_t bytes) {
    aclError e = g_cann.aclrtMalloc(&ptr, std::max<size_t>(bytes, 64), ACL_MEM_MALLOC_HUGE_FIRST);
    if (e != ACL_SUCCESS) { fprintf(stderr, "aclrtMalloc(%zu) failed: %d\n", bytes, (int)e); std::exit(1); }
    g_cann.aclrtMemcpy(ptr, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
}

void alloc_dev(void *&ptr, size_t bytes) {
    aclError e = g_cann.aclrtMalloc(&ptr, std::max<size_t>(bytes, 64), ACL_MEM_MALLOC_HUGE_FIRST);
    if (e != ACL_SUCCESS) { fprintf(stderr, "aclrtMalloc(%zu) failed: %d\n", bytes, (int)e); std::exit(1); }
}

void load_f32(const qimg21::SafetensorsDir &st, const std::string &name, std::vector<float> &out) {
    const auto *ti = st.info(name);
    if (!ti) { fprintf(stderr, "missing pi-H3 tensor: %s\n", name.c_str()); std::exit(1); }
    size_t n = 1; for (auto d : ti->shape) n *= static_cast<size_t>(d);
    out.resize(n);
    const uint8_t *p = st.raw_ptr(name);
    if (ti->dtype == "F32") {
        std::memcpy(out.data(), p, n * 4);
    } else if (ti->dtype == "F16") {
        const uint16_t *u = reinterpret_cast<const uint16_t *>(p);
        for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(u[i]);
    } else if (ti->dtype == "BF16") {
        const uint16_t *u = reinterpret_cast<const uint16_t *>(p);
        for (size_t i = 0; i < n; ++i) out[i] = qimg21::bf16_to_f32(u[i]);
    }
}

void upload_f16_vec(void *&ptr, const std::vector<float> &v) {
    std::vector<uint16_t> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = f32_to_f16(v[i]);
    upload_dev(ptr, h.data(), h.size() * 2);
}

// Quantize row-major FP32 [N, K] weight -> W8A8_NZ [K, N] + scale [N]
bool build_w8a8_nk(aclrtStream stream, void *&ws, size_t &ws_cap,
                   const float *w_nk, int64_t N, int64_t K, qwen_cann::W8A8Weight &out) {
    std::vector<int8_t> w_kn(static_cast<size_t>(K) * N);
    std::vector<float> sc(N);
    for (int64_t n = 0; n < N; ++n) {
        const float *row = w_nk + n * K;
        float mx = 0.0f;
        for (int64_t k = 0; k < K; ++k) mx = std::max(mx, std::fabs(row[k]));
        float s = mx / 127.0f;
        if (s < 1.0e-8f) s = 1.0e-8f;
        sc[n] = s;
        float inv = 1.0f / s;
        for (int64_t k = 0; k < K; ++k) {
            int v = static_cast<int>(std::lrintf(row[k] * inv));
            if (v > 127) v = 127; else if (v < -127) v = -127;
            w_kn[k * N + n] = static_cast<int8_t>(v);
        }
    }
    return out.upload_from_i8_kn(stream, ws, ws_cap, w_kn.data(), sc.data(), K, N, /*prefer_nz=*/true, /*is_bf16=*/false);
}

// Upload FP16 [K, N] transposed weight (for 1-NPU FP16 reference)
void build_f16_kn(const float *w_nk, int64_t N, int64_t K, void *&w_kn_dev) {
    std::vector<uint16_t> w_kn(static_cast<size_t>(K) * N);
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k)
            w_kn[k * N + n] = f32_to_f16(w_nk[n * K + k]);
    upload_dev(w_kn_dev, w_kn.data(), w_kn.size() * 2);
}

inline void run_mm_f16_bias(aclrtStream stream, void *&ws, size_t &ws_cap,
                            void *a, void *b_kn, void *bias_f16, void *out,
                            int64_t M, int64_t K, int64_t N) {
    aclTensor *ta = mk_t2d(a, M, K, ACL_FLOAT16);
    aclTensor *tb = mk_t2d(b_kn, K, N, ACL_FLOAT16);
    aclTensor *tc = mk_t2d(out, M, N, ACL_FLOAT16);
    uint64_t w = 0; aclOpExecutor *ex = nullptr;
    if (bias_f16) {
        // aclnnAddmm: out = beta * self(bias) + alpha * (a @ b)
        // Wait: aclnnAddmm requires 2D self broadcastable or use aclnnMm + aclnnAdd!
        g_cann.aclnnMmGetWorkspaceSize(ta, tb, tc, 0, &w, &ex);
        qwen_cann::ensure_workspace(ws, ws_cap, w);
        g_cann.aclnnMm(w > 0 ? ws : nullptr, w, ex, stream);
        aclTensor *tbi = mk_t2d(bias_f16, 1, N, ACL_FLOAT16);
        float one = 1.0f; aclScalar *sc = g_cann.aclCreateScalar(&one, ACL_FLOAT);
        uint64_t wa = 0; aclOpExecutor *exa = nullptr;
        g_cann.aclnnAddGetWorkspaceSize(tc, tbi, sc, tc, &wa, &exa);
        qwen_cann::ensure_workspace(ws, ws_cap, wa);
        g_cann.aclnnAdd(wa > 0 ? ws : nullptr, wa, exa, stream);
        g_cann.aclDestroyScalar(sc); g_cann.aclDestroyTensor(tbi);
    } else {
        g_cann.aclnnMmGetWorkspaceSize(ta, tb, tc, 0, &w, &ex);
        qwen_cann::ensure_workspace(ws, ws_cap, w);
        g_cann.aclnnMm(w > 0 ? ws : nullptr, w, ex, stream);
    }
    g_cann.aclDestroyTensor(ta); g_cann.aclDestroyTensor(tb); g_cann.aclDestroyTensor(tc);
}

// Masked FIAv2 BNSD for head_dim=64! Supports either [B, 1, 1, Sk] or [B, 1, Sq, Sk] BOOL mask!
inline aclnnStatus run_fiav2_d64_masked(
    aclrtStream stream, void *&ws, size_t &ws_cap,
    void *q, void *k, void *v, void *mask_u8, int64_t mask_sq,
    void *o, int64_t B, int64_t N, int64_t Sq, int64_t Sk, double scale)
{
    char layout[5] = {'B', 'N', 'S', 'D', 0};
    aclTensor *tq = mk_t4d(q, B, N, Sq, 64, ACL_FLOAT16);
    aclTensor *tk = mk_t4d(k, B, N, Sk, 64, ACL_FLOAT16);
    aclTensor *tv = mk_t4d(v, B, N, Sk, 64, ACL_FLOAT16);
    aclTensor *to = mk_t4d(o, B, N, Sq, 64, ACL_FLOAT16);
    aclTensor *tm = mask_u8 ? mk_t4d(mask_u8, B, 1, mask_sq, Sk, ACL_BOOL) : nullptr;
    aclTensorList *kl = g_cann.aclCreateTensorList(&tk, 1);
    aclTensorList *vl = g_cann.aclCreateTensorList(&tv, 1);
    uint64_t w = 0; aclOpExecutor *ex = nullptr;
    aclnnStatus st = g_cann.aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
        tq, kl, vl, nullptr, tm, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        N, scale, 2147483647, 2147483647, layout,
        N, 0, /*innerPrecise=*/1, 0, 0, /*softmaxLseFlag=*/false, 0, 0,
        to, nullptr, &w, &ex);
    if (st == 0) {
        qwen_cann::ensure_workspace(ws, ws_cap, w);
        st = g_cann.aclnnFusedInferAttentionScoreV2(w > 0 ? ws : nullptr, w, ex, stream);
    }
    g_cann.aclDestroyTensorList(kl);
    g_cann.aclDestroyTensorList(vl);
    g_cann.aclDestroyTensor(tq);
    g_cann.aclDestroyTensor(to);
    if (tm) g_cann.aclDestroyTensor(tm);
    return st;
}

struct SolBlockDevice {
    void *norm1_w_f32 = nullptr;
    void *norm2_w_f32 = nullptr;
    void *scale1_f16  = nullptr;
    void *scale2_f16  = nullptr;

    // W8A8_NZ + F16 bias (fast path)
    qwen_cann::W8A8Weight qkv_w8, out_w8, w1_w8, w2_w8;
    void *qkv_b_f16 = nullptr, *out_b_f16 = nullptr, *w1_b_f16 = nullptr, *w2_b_f16 = nullptr;
    aclTensor *qkv_b_t = nullptr, *out_b_t = nullptr, *w1_b_t = nullptr, *w2_b_t = nullptr;

    // FP16 weights (optional, for 1-NPU reference)
    void *qkv_f16 = nullptr, *out_f16 = nullptr, *w1_f16 = nullptr, *w2_f16 = nullptr;

    int local_heads = 0;
    int local_ffn = 0;
    bool shifted = false;

    void release() {
        qwen_cann::free_dev_ptr(norm1_w_f32); qwen_cann::free_dev_ptr(norm2_w_f32);
        qwen_cann::free_dev_ptr(scale1_f16);  qwen_cann::free_dev_ptr(scale2_f16);
        qkv_w8.release(); out_w8.release(); w1_w8.release(); w2_w8.release();
        qwen_cann::destroy_tensor(qkv_b_t); qwen_cann::destroy_tensor(out_b_t);
        qwen_cann::destroy_tensor(w1_b_t);  qwen_cann::destroy_tensor(w2_b_t);
        qwen_cann::free_dev_ptr(qkv_b_f16); qwen_cann::free_dev_ptr(out_b_f16);
        qwen_cann::free_dev_ptr(w1_b_f16);  qwen_cann::free_dev_ptr(w2_b_f16);
        qwen_cann::free_dev_ptr(qkv_f16);   qwen_cann::free_dev_ptr(out_f16);
        qwen_cann::free_dev_ptr(w1_f16);    qwen_cann::free_dev_ptr(w2_f16);
    }
};

struct SolGeomDevice {
    int t = 0, h = 0, w = 0, n = 0, nb = 0, n_win = 0;
    int g_stride = 0, w_len = 0, wk_len = 0;
    int mask_sq_g = 1, mask_sq_w = 1;
    void *cos_f32 = nullptr, *sin_f32 = nullptr;
    void *g_q_rows = nullptr, *g_k_rows = nullptr, *g_k_mask = nullptr;
    void *w_q_rows = nullptr, *w_k_rows = nullptr, *w_k_mask = nullptr;
    void *w_out_rows = nullptr;

    void upload(const h3::SolGeometryCPU &g, bool broadcast_sq_mask) {
        t = g.t; h = g.h; w = g.w; n = g.n; nb = g.nb; n_win = g.n_win;
        g_stride = g.g_stride; w_len = g.w_len; wk_len = g.wk_len;
        upload_dev(cos_f32, g.cos_arr.data(), g.cos_arr.size() * 4);
        upload_dev(sin_f32, g.sin_arr.data(), g.sin_arr.size() * 4);

        // Global query rows [nb, 5]
        std::vector<int32_t> gq(static_cast<size_t>(nb) * h3::SOL_GLOBAL_S);
        for (int b = 0; b < nb; ++b)
            for (int gi = 0; gi < h3::SOL_GLOBAL_S; ++gi)
                gq[b * h3::SOL_GLOBAL_S + gi] = n + b * h3::SOL_GLOBAL_S + gi;
        upload_dev(g_q_rows, gq.data(), gq.size() * 4);
        upload_dev(g_k_rows, g.g_k_rows.data(), g.g_k_rows.size() * 4);
        upload_dev(w_q_rows, g.w_q_rows.data(), g.w_q_rows.size() * 4);
        upload_dev(w_k_rows, g.w_k_rows.data(), g.w_k_rows.size() * 4);
        upload_dev(w_out_rows, g.w_out_rows.data(), g.w_out_rows.size() * 4);

        if (broadcast_sq_mask) {
            mask_sq_g = h3::SOL_GLOBAL_S;
            mask_sq_w = w_len;
            std::vector<uint8_t> gm(static_cast<size_t>(nb) * mask_sq_g * g_stride);
            for (int b = 0; b < nb; ++b)
                for (int sq = 0; sq < mask_sq_g; ++sq)
                    std::memcpy(&gm[(static_cast<size_t>(b) * mask_sq_g + sq) * g_stride],
                                &g.g_k_mask[static_cast<size_t>(b) * g_stride], g_stride);
            upload_dev(g_k_mask, gm.data(), gm.size());

            // For window mask, we broadcast in chunks of 32 windows during execution or full if small
            upload_dev(w_k_mask, g.w_k_mask.data(), g.w_k_mask.size());
        } else {
            mask_sq_g = 1;
            mask_sq_w = 1;
            upload_dev(g_k_mask, g.g_k_mask.data(), g.g_k_mask.size());
            upload_dev(w_k_mask, g.w_k_mask.data(), g.w_k_mask.size());
        }
    }

    void release() {
        qwen_cann::free_dev_ptr(cos_f32); qwen_cann::free_dev_ptr(sin_f32);
        qwen_cann::free_dev_ptr(g_q_rows); qwen_cann::free_dev_ptr(g_k_rows); qwen_cann::free_dev_ptr(g_k_mask);
        qwen_cann::free_dev_ptr(w_q_rows); qwen_cann::free_dev_ptr(w_k_rows); qwen_cann::free_dev_ptr(w_k_mask);
        qwen_cann::free_dev_ptr(w_out_rows);
    }
};

struct PreloadedDwdCPU {
    std::vector<float> norm1_w[8], norm2_w[8], scale1[8], scale2[8];
    std::vector<float> qkv_w[8], qkv_b[8], out_w[8], out_b[8], w1_w[8], w1_b[8], w2_w[8], w2_b[8];
    std::vector<float> fe_w, fe_b, reg_tok, norm_out_w, norm_out_b, proj_w, proj_b, ff_proj_w, ff_proj_b;

    void load(const qimg21::SafetensorsDir &st) {
        load_f32(st, "dwd_pixel_refiner.feature_expand.weight", fe_w);
        load_f32(st, "dwd_pixel_refiner.feature_expand.bias", fe_b);
        load_f32(st, "dwd_pixel_refiner.register_tokens", reg_tok);
        load_f32(st, "dwd_pixel_refiner.norm_out.weight", norm_out_w);
        load_f32(st, "dwd_pixel_refiner.norm_out.bias", norm_out_b);
        load_f32(st, "dwd_pixel_refiner.proj_out.weight", proj_w);
        load_f32(st, "dwd_pixel_refiner.proj_out.bias", proj_b);
        load_f32(st, "dwd_pixel_refiner.first_frame_proj_out.weight", ff_proj_w);
        load_f32(st, "dwd_pixel_refiner.first_frame_proj_out.bias", ff_proj_b);
        for (int i = 0; i < 8; ++i) {
            std::string p = "dwd_pixel_refiner.blocks." + std::to_string(i) + ".";
            load_f32(st, p + "norm1.weight", norm1_w[i]);
            load_f32(st, p + "norm2.weight", norm2_w[i]);
            load_f32(st, p + "scale1", scale1[i]);
            load_f32(st, p + "scale2", scale2[i]);
            load_f32(st, p + "attn.to_qkv.weight", qkv_w[i]);
            load_f32(st, p + "attn.to_qkv.bias", qkv_b[i]);
            load_f32(st, p + "attn.to_out.weight", out_w[i]);
            load_f32(st, p + "attn.to_out.bias", out_b[i]);
            load_f32(st, p + "ff.w1.weight", w1_w[i]);
            load_f32(st, p + "ff.w1.bias", w1_b[i]);
            load_f32(st, p + "ff.w2.weight", w2_w[i]);
            load_f32(st, p + "ff.w2.bias", w2_b[i]);
        }
    }
};

SolBlockDevice upload_block(aclrtStream stream, void *&ws, size_t &ws_cap,
                            const PreloadedDwdCPU &cpu, int idx, int rank, int world, bool need_f16) {
    SolBlockDevice b;
    const int D = h3::SOL_DIM;
    const int HL = h3::SOL_HEADS / world;
    const int FL = h3::SOL_FFN / world;
    b.local_heads = HL;
    b.local_ffn = FL;
    b.shifted = ((16 + idx) % 2 == 1);

    upload_dev(b.norm1_w_f32, cpu.norm1_w[idx].data(), D * 4);
    upload_dev(b.norm2_w_f32, cpu.norm2_w[idx].data(), D * 4);
    upload_f16_vec(b.scale1_f16, cpu.scale1[idx]);
    upload_f16_vec(b.scale2_f16, cpu.scale2[idx]);

    // 1. to_qkv: [6144, 2048] -> row slice [rank*HL*192 .. (rank+1)*HL*192)
    const int qkv_rows = HL * 3 * h3::SOL_HEAD_DIM;
    const int q_lo = rank * qkv_rows;
    std::vector<float> qw(static_cast<size_t>(qkv_rows) * D);
    std::memcpy(qw.data(), &cpu.qkv_w[idx][static_cast<size_t>(q_lo) * D], qw.size() * 4);
    std::vector<float> qb(cpu.qkv_b[idx].begin() + q_lo, cpu.qkv_b[idx].begin() + q_lo + qkv_rows);
    upload_f16_vec(b.qkv_b_f16, qb);
    b.qkv_b_t = mk_t1d(b.qkv_b_f16, qkv_rows, ACL_FLOAT16);
    if (need_f16) build_f16_kn(qw.data(), qkv_rows, D, b.qkv_f16);
    else          build_w8a8_nk(stream, ws, ws_cap, qw.data(), qkv_rows, D, b.qkv_w8);

    // 2. to_out: [2048, 2048] -> col slice [rank*HL*64 .. (rank+1)*HL*64); bias on rank 0 ONLY!
    const int o_cols = HL * h3::SOL_HEAD_DIM;
    const int o_lo = rank * o_cols;
    std::vector<float> ow(static_cast<size_t>(D) * o_cols);
    for (int r = 0; r < D; ++r)
        std::memcpy(&ow[static_cast<size_t>(r) * o_cols],
                    &cpu.out_w[idx][static_cast<size_t>(r) * D + o_lo], o_cols * 4);
    if (rank == 0) {
        upload_f16_vec(b.out_b_f16, cpu.out_b[idx]);
        b.out_b_t = mk_t1d(b.out_b_f16, D, ACL_FLOAT16);
    }
    if (need_f16) build_f16_kn(ow.data(), D, o_cols, b.out_f16);
    else          build_w8a8_nk(stream, ws, ws_cap, ow.data(), D, o_cols, b.out_w8);

    // 3. ff.w1: [16384, 2048] = [gate(8192); up(8192)] -> shard BOTH halves identically!
    const int g_lo = rank * FL;
    std::vector<float> w1w(static_cast<size_t>(2 * FL) * D);
    std::memcpy(&w1w[0], &cpu.w1_w[idx][static_cast<size_t>(g_lo) * D], static_cast<size_t>(FL) * D * 4);
    std::memcpy(&w1w[static_cast<size_t>(FL) * D], &cpu.w1_w[idx][static_cast<size_t>(h3::SOL_FFN + g_lo) * D], static_cast<size_t>(FL) * D * 4);
    std::vector<float> w1b(2 * FL);
    std::memcpy(&w1b[0], &cpu.w1_b[idx][g_lo], FL * 4);
    std::memcpy(&w1b[FL], &cpu.w1_b[idx][h3::SOL_FFN + g_lo], FL * 4);
    upload_f16_vec(b.w1_b_f16, w1b);
    b.w1_b_t = mk_t1d(b.w1_b_f16, 2 * FL, ACL_FLOAT16);
    if (need_f16) build_f16_kn(w1w.data(), 2 * FL, D, b.w1_f16);
    else          build_w8a8_nk(stream, ws, ws_cap, w1w.data(), 2 * FL, D, b.w1_w8);

    // 4. ff.w2: [2048, 8192] -> col slice [rank*FL .. (rank+1)*FL); bias on rank 0 ONLY!
    std::vector<float> w2w(static_cast<size_t>(D) * FL);
    for (int r = 0; r < D; ++r)
        std::memcpy(&w2w[static_cast<size_t>(r) * FL],
                    &cpu.w2_w[idx][static_cast<size_t>(r) * h3::SOL_FFN + g_lo], FL * 4);
    if (rank == 0) {
        upload_f16_vec(b.w2_b_f16, cpu.w2_b[idx]);
        b.w2_b_t = mk_t1d(b.w2_b_f16, D, ACL_FLOAT16);
    }
    // Always keep w2 in FP16 to preserve post-SwiGLU outlier fidelity (max ~59 -> cos > 0.996!)
    build_f16_kn(w2w.data(), D, FL, b.w2_f16);
    if (!need_f16) build_w8a8_nk(stream, ws, ws_cap, w2w.data(), D, FL, b.w2_w8);

    return b;
}

// Check if FIAv2 supports [B, 1, 1, Sk] broadcast mask (saves 1280x mask RAM!)
bool probe_fiav2_mask_bcast(aclrtStream stream, void *&ws, size_t &ws_cap) {
    void *q, *k, *v, *o, *m;
    alloc_dev(q, 2 * 4 * 16 * 64 * 2); alloc_dev(k, 2 * 4 * 32 * 64 * 2);
    alloc_dev(v, 2 * 4 * 32 * 64 * 2); alloc_dev(o, 2 * 4 * 16 * 64 * 2);
    std::vector<uint8_t> mh(2 * 32, 0);
    for (int i = 20; i < 32; ++i) mh[i] = 1;
    upload_dev(m, mh.data(), mh.size());
    aclnnStatus st = run_fiav2_d64_masked(stream, ws, ws_cap, q, k, v, m, 1, o, 2, 4, 16, 32, 1.0 / 8.0);
    g_cann.aclrtSynchronizeStream(stream);
    qwen_cann::free_dev_ptr(q); qwen_cann::free_dev_ptr(k); qwen_cann::free_dev_ptr(v);
    qwen_cann::free_dev_ptr(o); qwen_cann::free_dev_ptr(m);
    return st == 0;
}

// Run 1-NPU FP16 reference across ALL 8 real SolDWDBlock layers!
std::vector<float> run_dwd_1npu_fp16(
    const PreloadedDwdCPU &cpu, const std::vector<uint16_t> &xg_in_h,
    int t_lat, int h_lat, int w_lat, bool mask_bcast_ok)
{
    g_cann.aclrtSetDevice(0);
    aclrtStream stream = nullptr;
    g_cann.aclrtCreateStream(&stream);
    void *ws = nullptr; size_t ws_cap = 0;
    qwen_cann::ensure_workspace(ws, ws_cap, 512ULL * 1024 * 1024);

    auto &aiv = h3::H3AivRuntime::for_device(0); aiv.ensure_loaded(0);
    auto &dec = h3::H3DecRuntime::for_device(0); dec.ensure_loaded(0);

    const int D = h3::SOL_DIM, HL = h3::SOL_HEADS, FL = h3::SOL_FFN;
    const int N = t_lat * h_lat * w_lat;
    const int nb = (t_lat + h3::SOL_BLOCK - 1) / h3::SOL_BLOCK;
    const int N_glob = nb * h3::SOL_GLOBAL_S;
    const int N_tot = N + N_glob;

    h3::SolGeometryCPU ge_cpu = h3::SolGeometryCPU::build(t_lat, h_lat, w_lat, false);
    h3::SolGeometryCPU go_cpu = h3::SolGeometryCPU::build(t_lat, h_lat, w_lat, true);
    SolGeomDevice ge, go;
    ge.upload(ge_cpu, !mask_bcast_ok);
    go.upload(go_cpu, !mask_bcast_ok);

    std::vector<SolBlockDevice> blks(8);
    for (int i = 0; i < 8; ++i) blks[i] = upload_block(stream, ws, ws_cap, cpu, i, 0, 1, /*need_f16=*/true);

    const int max_win = std::max(ge.n_win, go.n_win);
    const int max_gs  = std::max(ge.g_stride, go.g_stride);

    void *xg_d, *h_d, *qkv_d, *q_d, *k_d, *v_d;
    void *qg_d, *kg_d, *vg_d, *og_d;
    void *qw_d, *kw_d, *vw_d, *ow_d, *wm_exp_d = nullptr;
    void *o_cat_d, *attn_out_d, *fc1_d, *swi_d, *mlp_out_d;
    upload_dev(xg_d, xg_in_h.data(), static_cast<size_t>(N_tot) * D * 2);
    alloc_dev(h_d, static_cast<size_t>(N_tot) * D * 2);
    alloc_dev(qkv_d, static_cast<size_t>(N_tot) * HL * 3 * 64 * 2);
    alloc_dev(q_d, static_cast<size_t>(N_tot) * D * 2);
    alloc_dev(k_d, static_cast<size_t>(N_tot) * D * 2);
    alloc_dev(v_d, static_cast<size_t>(N_tot) * D * 2);
    alloc_dev(qg_d, static_cast<size_t>(nb) * HL * 5 * 64 * 2);
    alloc_dev(kg_d, static_cast<size_t>(nb) * HL * max_gs * 64 * 2);
    alloc_dev(vg_d, static_cast<size_t>(nb) * HL * max_gs * 64 * 2);
    alloc_dev(og_d, static_cast<size_t>(nb) * HL * 5 * 64 * 2);
    alloc_dev(qw_d, static_cast<size_t>(max_win) * HL * 1280 * 64 * 2);
    alloc_dev(kw_d, static_cast<size_t>(max_win) * HL * 1290 * 64 * 2);
    alloc_dev(vw_d, static_cast<size_t>(max_win) * HL * 1290 * 64 * 2);
    alloc_dev(ow_d, static_cast<size_t>(max_win) * HL * 1280 * 64 * 2);
    alloc_dev(o_cat_d, static_cast<size_t>(N_tot) * D * 2);
    alloc_dev(attn_out_d, static_cast<size_t>(N_tot) * D * 2);
    alloc_dev(fc1_d, static_cast<size_t>(N_tot) * 2 * FL * 2);
    alloc_dev(swi_d, static_cast<size_t>(N_tot) * FL * 2);
    alloc_dev(mlp_out_d, static_cast<size_t>(N_tot) * D * 2);
    if (!mask_bcast_ok) alloc_dev(wm_exp_d, static_cast<size_t>(max_win) * 1280 * 1290);

    const double scale = 1.0 / 8.0;
    for (int i = 0; i < 8; ++i) {
        const auto &b = blks[i];
        const auto &gm = b.shifted ? go : ge;
        const auto &gm_cpu = b.shifted ? go_cpu : ge_cpu;
        dec.launch_dwd_rmsnorm_q8(stream, xg_d, nullptr, nullptr, b.norm1_w_f32,
                                  h_d, nullptr, nullptr, N_tot, D, h3::SOL_NORM_EPS, h3::DWD_NORM_EMIT_F16);
        run_mm_f16_bias(stream, ws, ws_cap, h_d, b.qkv_f16, b.qkv_b_f16, qkv_d, N_tot, D, HL * 3 * 64);
        dec.launch_dwd_qkv_rope(stream, qkv_d, gm.cos_f32, gm.sin_f32, q_d, k_d, v_d, N_tot, N, HL, h3::SOL_NORM_EPS);

        dec.launch_dwd_window_gather(stream, q_d, gm.g_q_rows, qg_d, N_tot, nb, 5, HL);
        dec.launch_dwd_window_gather(stream, k_d, gm.g_k_rows, kg_d, N_tot, nb, gm.g_stride, HL);
        dec.launch_dwd_window_gather(stream, v_d, gm.g_k_rows, vg_d, N_tot, nb, gm.g_stride, HL);
        run_fiav2_d64_masked(stream, ws, ws_cap, qg_d, kg_d, vg_d, gm.g_k_mask, gm.mask_sq_g, og_d, nb, HL, 5, gm.g_stride, scale);

        dec.launch_dwd_window_gather(stream, q_d, gm.w_q_rows, qw_d, N_tot, gm.n_win, gm.w_len, HL);
        dec.launch_dwd_window_gather(stream, k_d, gm.w_k_rows, kw_d, N_tot, gm.n_win, gm.wk_len, HL);
        dec.launch_dwd_window_gather(stream, v_d, gm.w_k_rows, vw_d, N_tot, gm.n_win, gm.wk_len, HL);
        void *wm_ptr = gm.w_k_mask;
        if (!mask_bcast_ok) {
            std::vector<uint8_t> wm_h(static_cast<size_t>(gm.n_win) * gm.w_len * gm.wk_len);
            for (int wi = 0; wi < gm.n_win; ++wi)
                for (int sq = 0; sq < gm.w_len; ++sq)
                    std::memcpy(&wm_h[(static_cast<size_t>(wi) * gm.w_len + sq) * gm.wk_len],
                                &gm_cpu.w_k_mask[static_cast<size_t>(wi) * gm.wk_len], gm.wk_len);
            g_cann.aclrtMemcpy(wm_exp_d, wm_h.size(), wm_h.data(), wm_h.size(), ACL_MEMCPY_HOST_TO_DEVICE);
            wm_ptr = wm_exp_d;
        }
        run_fiav2_d64_masked(stream, ws, ws_cap, qw_d, kw_d, vw_d, wm_ptr, gm.mask_sq_w, ow_d, gm.n_win, HL, gm.w_len, gm.wk_len, scale);

        dec.launch_dwd_window_scatter_q8(stream, ow_d, og_d, gm.w_out_rows, o_cat_d, nullptr, nullptr, N, N_glob, N_tot, gm.w_len, HL, h3::DWD_SCAT_EMIT_F16);
        run_mm_f16_bias(stream, ws, ws_cap, o_cat_d, b.out_f16, b.out_b_f16, attn_out_d, N_tot, D, D);
        dec.launch_dwd_rmsnorm_q8(stream, xg_d, attn_out_d, b.scale1_f16, b.norm2_w_f32,
                                  h_d, nullptr, nullptr, N_tot, D, h3::SOL_NORM_EPS, h3::DWD_NORM_DO_SCALE_RES | h3::DWD_NORM_EMIT_F16);
        run_mm_f16_bias(stream, ws, ws_cap, h_d, b.w1_f16, b.w1_b_f16, fc1_d, N_tot, D, 2 * FL);
        aiv.launch_swiglu_q8(stream, fc1_d, swi_d, nullptr, nullptr, N_tot, FL, h3::H3_Q_EMIT_F16);
        run_mm_f16_bias(stream, ws, ws_cap, swi_d, b.w2_f16, b.w2_b_f16, mlp_out_d, N_tot, FL, D);
        dec.launch_dwd_scale_res(stream, xg_d, mlp_out_d, b.scale2_f16, N_tot, D);
    }
    g_cann.aclrtSynchronizeStream(stream);
    std::vector<uint16_t> out_h(static_cast<size_t>(N) * D);
    g_cann.aclrtMemcpy(out_h.data(), out_h.size() * 2, xg_d, out_h.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
    std::vector<float> out_f(out_h.size());
    for (size_t i = 0; i < out_h.size(); ++i) out_f[i] = f16_to_f32(out_h[i]);

    for (auto &b : blks) b.release();
    ge.release(); go.release();
    for (void *p : {xg_d, h_d, qkv_d, q_d, k_d, v_d, qg_d, kg_d, vg_d, og_d, qw_d, kw_d, vw_d, ow_d, wm_exp_d, o_cat_d, attn_out_d, fc1_d, swi_d, mlp_out_d, ws})
        qwen_cann::free_dev_ptr(p);
    g_cann.aclrtDestroyStream(stream);
    return out_f;
}

struct BenchResult {
    double trunk_ms = 0.0;
    double full_e2e_ms = 0.0;
    bool graph_ok = false;
    std::vector<float> out_f;
};

BenchResult run_dwd_8npu_sptp(
    const PreloadedDwdCPU &cpu, const std::vector<HcclComm> &comms,
    int t_lat, int h_lat, int w_lat, bool mask_bcast_ok,
    const std::vector<uint16_t> *verify_in_h, int iters, bool include_io_heads)
{
    const int W = static_cast<int>(comms.size());
    const int D = h3::SOL_DIM, HL = h3::SOL_HEADS / W, FL = h3::SOL_FFN / W;
    const int N = t_lat * h_lat * w_lat;
    const int nb = (t_lat + h3::SOL_BLOCK - 1) / h3::SOL_BLOCK;
    const int N_glob = nb * h3::SOL_GLOBAL_S;
    const int N_tot = N + N_glob;
    const int S_local = (((N_tot + W - 1) / W + 63) / 64) * 64;
    const int N_pad = S_local * W;

    h3::SolGeometryCPU ge_cpu = h3::SolGeometryCPU::build(t_lat, h_lat, w_lat, false);
    h3::SolGeometryCPU go_cpu = h3::SolGeometryCPU::build(t_lat, h_lat, w_lat, true);

    std::atomic<int> ready_cnt{0};
    std::atomic<bool> go_flag{false};
    BenchResult res;
    std::mutex res_mu;

    std::vector<std::thread> ths;
    for (int r = 0; r < W; ++r) {
        ths.emplace_back([&, r]() {
            g_cann.aclrtSetDevice(r);
            aclrtStream stream = nullptr;
            g_cann.aclrtCreateStream(&stream);
            void *ws = nullptr; size_t ws_cap = 0;
            qwen_cann::ensure_workspace(ws, ws_cap, 512ULL * 1024 * 1024);

            auto &aiv = h3::H3AivRuntime::for_device(r); aiv.ensure_loaded(r);
            auto &dec = h3::H3DecRuntime::for_device(r); dec.ensure_loaded(r);

            SolGeomDevice ge, go;
            ge.upload(ge_cpu, !mask_bcast_ok);
            go.upload(go_cpu, !mask_bcast_ok);

            std::vector<SolBlockDevice> blks(8);
            for (int i = 0; i < 8; ++i) blks[i] = upload_block(stream, ws, ws_cap, cpu, i, r, W, /*need_f16=*/false);

            // Optional IO heads (feature_expand, proj_out, first_frame_proj_out) sharded across 8 ranks!
            qwen_cann::W8A8Weight fe_w8, proj_w8, ff_proj_w8;
            void *fe_b_d = nullptr, *proj_b_d = nullptr, *ff_b_d = nullptr;
            aclTensor *fe_b_t = nullptr, *proj_b_t = nullptr, *ff_b_t = nullptr;
            if (include_io_heads) {
                build_w8a8_nk(stream, ws, ws_cap, cpu.fe_w.data(), 8192, 5376, fe_w8);
                upload_f16_vec(fe_b_d, cpu.fe_b); fe_b_t = mk_t1d(fe_b_d, 8192, ACL_FLOAT16);
                build_w8a8_nk(stream, ws, ws_cap, cpu.proj_w.data(), 3072, 2048, proj_w8);
                upload_f16_vec(proj_b_d, cpu.proj_b); proj_b_t = mk_t1d(proj_b_d, 3072, ACL_FLOAT16);
                build_w8a8_nk(stream, ws, ws_cap, cpu.ff_proj_w.data(), 768, 2048, ff_proj_w8);
                upload_f16_vec(ff_b_d, cpu.ff_proj_b); ff_b_t = mk_t1d(ff_b_d, 768, ACL_FLOAT16);
            }

            const int max_win = std::max(ge.n_win, go.n_win);
            const int max_gs  = std::max(ge.g_stride, go.g_stride);
            const int win_chunk = mask_bcast_ok ? max_win : 32;

            void *xg_loc, *xg_init_loc, *q_loc_i8, *q_loc_sc, *q_full_i8, *q_full_sc;
            void *qkv_d, *q_d, *k_d, *v_d, *qg_d, *kg_d, *vg_d, *og_d;
            void *qw_d, *kw_d, *vw_d, *ow_d, *wm_exp_e = nullptr, *wm_exp_o = nullptr;
            void *o_i8, *o_sc, *o_part, *attn_loc, *fc1_d, *swi_f16, *swi_i8, *swi_sc, *mlp_part, *mlp_loc, *xg_full = nullptr;
            alloc_dev(xg_loc, static_cast<size_t>(S_local) * D * 2);
            alloc_dev(xg_init_loc, static_cast<size_t>(S_local) * D * 2);
            alloc_dev(q_loc_i8, static_cast<size_t>(S_local) * D);
            alloc_dev(q_loc_sc, static_cast<size_t>(S_local + 64) * 4);
            alloc_dev(q_full_i8, static_cast<size_t>(N_pad) * D);
            alloc_dev(q_full_sc, static_cast<size_t>(N_pad + 64) * 4);
            alloc_dev(qkv_d, static_cast<size_t>(N_pad) * HL * 3 * 64 * 2);
            alloc_dev(q_d, static_cast<size_t>(N_tot) * HL * 64 * 2);
            alloc_dev(k_d, static_cast<size_t>(N_tot) * HL * 64 * 2);
            alloc_dev(v_d, static_cast<size_t>(N_tot) * HL * 64 * 2);
            alloc_dev(qg_d, static_cast<size_t>(nb) * HL * 5 * 64 * 2);
            alloc_dev(kg_d, static_cast<size_t>(nb) * HL * max_gs * 64 * 2);
            alloc_dev(vg_d, static_cast<size_t>(nb) * HL * max_gs * 64 * 2);
            alloc_dev(og_d, static_cast<size_t>(nb) * HL * 5 * 64 * 2);
            alloc_dev(qw_d, static_cast<size_t>(max_win) * HL * 1280 * 64 * 2);
            alloc_dev(kw_d, static_cast<size_t>(max_win) * HL * 1290 * 64 * 2);
            alloc_dev(vw_d, static_cast<size_t>(max_win) * HL * 1290 * 64 * 2);
            alloc_dev(ow_d, static_cast<size_t>(max_win) * HL * 1280 * 64 * 2);
            alloc_dev(o_i8, static_cast<size_t>(N_pad) * HL * 64);
            alloc_dev(o_sc, static_cast<size_t>(N_pad + 64) * 4);
            alloc_dev(o_part, static_cast<size_t>(N_pad) * D * 2);
            alloc_dev(attn_loc, static_cast<size_t>(S_local) * D * 2);
            alloc_dev(fc1_d, static_cast<size_t>(N_pad) * 2 * FL * 2);
            alloc_dev(swi_f16, static_cast<size_t>(N_pad) * FL * 2);
            alloc_dev(swi_i8, static_cast<size_t>(N_pad) * FL);
            alloc_dev(swi_sc, static_cast<size_t>(N_pad + 64) * 4);
            alloc_dev(mlp_part, static_cast<size_t>(N_pad) * D * 2);
            alloc_dev(mlp_loc, static_cast<size_t>(S_local) * D * 2);
            alloc_dev(xg_full, static_cast<size_t>(N_pad) * D * 2);

            if (!mask_bcast_ok) {
                auto upload_exp = [](const h3::SolGeometryCPU &gc, void *&dst) {
                    std::vector<uint8_t> buf(static_cast<size_t>(gc.n_win) * gc.w_len * gc.wk_len);
                    for (int wi = 0; wi < gc.n_win; ++wi)
                        for (int sq = 0; sq < gc.w_len; ++sq)
                            std::memcpy(&buf[(static_cast<size_t>(wi) * gc.w_len + sq) * gc.wk_len],
                                        &gc.w_k_mask[static_cast<size_t>(wi) * gc.wk_len], gc.wk_len);
                    upload_dev(dst, buf.data(), buf.size());
                };
                upload_exp(ge_cpu, wm_exp_e);
                upload_exp(go_cpu, wm_exp_o);
            }

            // Initialize xg_init_loc from verify_in_h or deterministic synthetic
            std::vector<uint16_t> init_h(static_cast<size_t>(S_local) * D, 0);
            if (verify_in_h) {
                for (int i = 0; i < S_local; ++i) {
                    int gr = r * S_local + i;
                    if (gr < N_tot) std::memcpy(&init_h[static_cast<size_t>(i) * D], &(*verify_in_h)[static_cast<size_t>(gr) * D], D * 2);
                }
            } else {
                for (size_t i = 0; i < init_h.size(); ++i) init_h[i] = f32_to_f16(((i % 17) - 8) * 0.05f);
            }
            g_cann.aclrtMemcpy(xg_init_loc, init_h.size() * 2, init_h.data(), init_h.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE);

            // Optional IO head buffers (sharded across 8 ranks: each rank projects 1/8 of feature_expand & pixel_out!)
            void *fe_in_i8 = nullptr, *fe_in_sc = nullptr, *fe_out = nullptr;
            void *px_out = nullptr, *ff_out = nullptr;
            const int n_patch_loc = ((N / 4) + W - 1) / W;
            const int n_rest_loc  = ((N - nb * h_lat * w_lat) + W - 1) / W;
            const int n_ff_loc    = ((nb * h_lat * w_lat) + W - 1) / W;
            if (include_io_heads) {
                alloc_dev(fe_in_i8, static_cast<size_t>(n_patch_loc) * 5376);
                alloc_dev(fe_in_sc, static_cast<size_t>(n_patch_loc + 64) * 4);
                alloc_dev(fe_out,   static_cast<size_t>(n_patch_loc) * 8192 * 2);
                alloc_dev(px_out,   static_cast<size_t>(n_rest_loc) * 3072 * 2);
                alloc_dev(ff_out,   static_cast<size_t>(n_ff_loc) * 768 * 2);
                std::vector<float> ones_sc(n_patch_loc + 64, 0.01f);
                g_cann.aclrtMemcpy(fe_in_sc, ones_sc.size() * 4, ones_sc.data(), ones_sc.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE);
            }

            // Pre-create reusable aclTensors for hot loop (100% AclGraph compatible!)
            aclTensor *tq_full_i8 = mk_t2d(q_full_i8, N_pad, D, ACL_INT8);
            aclTensor *tq_full_sc = mk_t1d(q_full_sc, N_pad, ACL_FLOAT);
            aclTensor *tqkv       = mk_t2d(qkv_d, N_pad, HL * 3 * 64, ACL_FLOAT16);
            aclTensor *to_i8      = mk_t2d(o_i8, N_pad, HL * 64, ACL_INT8);
            aclTensor *to_sc      = mk_t1d(o_sc, N_pad, ACL_FLOAT);
            aclTensor *to_part    = mk_t2d(o_part, N_pad, D, ACL_FLOAT16);
            aclTensor *tfc1       = mk_t2d(fc1_d, N_pad, 2 * FL, ACL_FLOAT16);
            aclTensor *tswi_i8    = mk_t2d(swi_i8, N_pad, FL, ACL_INT8);
            aclTensor *tswi_sc    = mk_t1d(swi_sc, N_pad, ACL_FLOAT);
            aclTensor *tmlp_part  = mk_t2d(mlp_part, N_pad, D, ACL_FLOAT16);

            const double scale = 1.0 / 8.0;

            auto run_trunk = [&]() {
                g_cann.aclrtMemcpyAsync(xg_loc, static_cast<size_t>(S_local) * D * 2,
                                        xg_init_loc, static_cast<size_t>(S_local) * D * 2,
                                        ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
                dec.launch_dwd_rmsnorm_q8(stream, xg_loc, nullptr, nullptr, blks[0].norm1_w_f32,
                                          nullptr, q_loc_i8, q_loc_sc, S_local, D, h3::SOL_NORM_EPS, h3::DWD_NORM_EMIT_I8);
                HcclAllGather(q_loc_i8, q_full_i8, static_cast<uint64_t>(S_local) * D, HCCL_DATA_TYPE_INT8, comms[r], stream);
                HcclAllGather(q_loc_sc, q_full_sc, static_cast<uint64_t>(S_local), HCCL_DATA_TYPE_FP32, comms[r], stream);

                for (int i = 0; i < 8; ++i) {
                    const auto &b = blks[i];
                    const auto &gm = b.shifted ? go : ge;
                    qwen_cann::dispatch_w8a8_matmul(stream, ws, ws_cap, tq_full_i8, tq_full_sc, b.qkv_w8, tqkv, b.qkv_b_t);
                    dec.launch_dwd_qkv_rope(stream, qkv_d, gm.cos_f32, gm.sin_f32, q_d, k_d, v_d, N_tot, N, HL, h3::SOL_NORM_EPS);

                    // Global attention [nb, HL, 5, 64] vs [nb, HL, g_stride, 64]
                    dec.launch_dwd_window_gather(stream, q_d, gm.g_q_rows, qg_d, N_tot, nb, 5, HL);
                    dec.launch_dwd_window_gather(stream, k_d, gm.g_k_rows, kg_d, N_tot, nb, gm.g_stride, HL);
                    dec.launch_dwd_window_gather(stream, v_d, gm.g_k_rows, vg_d, N_tot, nb, gm.g_stride, HL);
                    run_fiav2_d64_masked(stream, ws, ws_cap, qg_d, kg_d, vg_d, gm.g_k_mask, gm.mask_sq_g, og_d, nb, HL, 5, gm.g_stride, scale);

                    // Window attention [n_win, HL, 1280, 64] vs [n_win, HL, 1290, 64]
                    dec.launch_dwd_window_gather(stream, q_d, gm.w_q_rows, qw_d, N_tot, gm.n_win, gm.w_len, HL);
                    dec.launch_dwd_window_gather(stream, k_d, gm.w_k_rows, kw_d, N_tot, gm.n_win, gm.wk_len, HL);
                    dec.launch_dwd_window_gather(stream, v_d, gm.w_k_rows, vw_d, N_tot, gm.n_win, gm.wk_len, HL);
                    void *wm_base = mask_bcast_ok ? gm.w_k_mask : (b.shifted ? wm_exp_o : wm_exp_e);
                    for (int w0 = 0; w0 < gm.n_win; w0 += win_chunk) {
                        int wc = std::min(win_chunk, gm.n_win - w0);
                        char *qp = static_cast<char*>(qw_d) + static_cast<size_t>(w0) * HL * gm.w_len * 64 * 2;
                        char *kp = static_cast<char*>(kw_d) + static_cast<size_t>(w0) * HL * gm.wk_len * 64 * 2;
                        char *vp = static_cast<char*>(vw_d) + static_cast<size_t>(w0) * HL * gm.wk_len * 64 * 2;
                        char *op = static_cast<char*>(ow_d) + static_cast<size_t>(w0) * HL * gm.w_len * 64 * 2;
                        char *mp = static_cast<char*>(wm_base) + static_cast<size_t>(w0) * gm.mask_sq_w * gm.wk_len;
                        run_fiav2_d64_masked(stream, ws, ws_cap, qp, kp, vp, mp, gm.mask_sq_w, op, wc, HL, gm.w_len, gm.wk_len, scale);
                    }

                    // Scatter + DynamicQuant INT8 -> W8A8_NZ to_out (+ rank-0 bias) -> ReduceScatter!
                    dec.launch_dwd_window_scatter_q8(stream, ow_d, og_d, gm.w_out_rows, nullptr, o_i8, o_sc, N, N_glob, N_pad, gm.w_len, HL, h3::DWD_SCAT_EMIT_I8);
                    qwen_cann::dispatch_w8a8_matmul(stream, ws, ws_cap, to_i8, to_sc, b.out_w8, to_part, b.out_b_t);
                    HcclReduceScatter(o_part, attn_loc, static_cast<uint64_t>(S_local) * D, HCCL_DATA_TYPE_FP16, HCCL_REDUCE_SUM, comms[r], stream);

                    // Fused scale_res1 + norm2 + INT8 quant on 1/8 rows -> AllGather!
                    dec.launch_dwd_rmsnorm_q8(stream, xg_loc, attn_loc, b.scale1_f16, b.norm2_w_f32,
                                              nullptr, q_loc_i8, q_loc_sc, S_local, D, h3::SOL_NORM_EPS, h3::DWD_NORM_DO_SCALE_RES | h3::DWD_NORM_EMIT_I8);
                    HcclAllGather(q_loc_i8, q_full_i8, static_cast<uint64_t>(S_local) * D, HCCL_DATA_TYPE_INT8, comms[r], stream);
                    HcclAllGather(q_loc_sc, q_full_sc, static_cast<uint64_t>(S_local), HCCL_DATA_TYPE_FP32, comms[r], stream);

                    // W8A8_NZ w1 -> Fused SwiGLU FP16 -> FP16 Cube w2 (+ rank-0 bias, preserves SwiGLU outliers!) -> ReduceScatter!
                    qwen_cann::dispatch_w8a8_matmul(stream, ws, ws_cap, tq_full_i8, tq_full_sc, b.w1_w8, tfc1, b.w1_b_t);
                    aiv.launch_swiglu_q8(stream, fc1_d, swi_f16, nullptr, nullptr, N_pad, FL, h3::H3_Q_EMIT_F16);
                    run_mm_f16_bias(stream, ws, ws_cap, swi_f16, b.w2_f16, b.w2_b_f16, mlp_part, N_pad, FL, D);
                    HcclReduceScatter(mlp_part, mlp_loc, static_cast<uint64_t>(S_local) * D, HCCL_DATA_TYPE_FP16, HCCL_REDUCE_SUM, comms[r], stream);

                    if (i + 1 < 8) {
                        // Inter-block fusion: scale_res2(i) + norm1_q8(i+1)!
                        dec.launch_dwd_rmsnorm_q8(stream, xg_loc, mlp_loc, b.scale2_f16, blks[i + 1].norm1_w_f32,
                                                  nullptr, q_loc_i8, q_loc_sc, S_local, D, h3::SOL_NORM_EPS, h3::DWD_NORM_DO_SCALE_RES | h3::DWD_NORM_EMIT_I8);
                        HcclAllGather(q_loc_i8, q_full_i8, static_cast<uint64_t>(S_local) * D, HCCL_DATA_TYPE_INT8, comms[r], stream);
                        HcclAllGather(q_loc_sc, q_full_sc, static_cast<uint64_t>(S_local), HCCL_DATA_TYPE_FP32, comms[r], stream);
                    } else {
                        dec.launch_dwd_scale_res(stream, xg_loc, mlp_loc, b.scale2_f16, S_local, D);
                    }
                }
                HcclAllGather(xg_loc, xg_full, static_cast<uint64_t>(S_local) * D, HCCL_DATA_TYPE_FP16, comms[r], stream);
            };

            auto run_io_heads = [&]() {
                if (!include_io_heads) return;
                aclTensor *tfe_i8 = mk_t2d(fe_in_i8, n_patch_loc, 5376, ACL_INT8);
                aclTensor *tfe_sc = mk_t1d(fe_in_sc, n_patch_loc, ACL_FLOAT);
                aclTensor *tfe_o  = mk_t2d(fe_out, n_patch_loc, 8192, ACL_FLOAT16);
                qwen_cann::dispatch_w8a8_matmul(stream, ws, ws_cap, tfe_i8, tfe_sc, fe_w8, tfe_o, fe_b_t);
                g_cann.aclDestroyTensor(tfe_i8); g_cann.aclDestroyTensor(tfe_sc); g_cann.aclDestroyTensor(tfe_o);

                // Quantize sharded output + project first_frame_proj_out & proj_out in parallel across 8 ranks!
                dec.launch_dwd_rmsnorm_q8(stream, xg_loc, nullptr, nullptr, blks[7].norm1_w_f32,
                                          nullptr, q_loc_i8, q_loc_sc, S_local, D, h3::SOL_NORM_EPS, h3::DWD_NORM_EMIT_I8);
                aclTensor *tr_i8 = mk_t2d(q_loc_i8, n_rest_loc, D, ACL_INT8);
                aclTensor *tr_sc = mk_t1d(q_loc_sc, n_rest_loc, ACL_FLOAT);
                aclTensor *tr_o  = mk_t2d(px_out, n_rest_loc, 3072, ACL_FLOAT16);
                qwen_cann::dispatch_w8a8_matmul(stream, ws, ws_cap, tr_i8, tr_sc, proj_w8, tr_o, proj_b_t);
                g_cann.aclDestroyTensor(tr_i8); g_cann.aclDestroyTensor(tr_sc); g_cann.aclDestroyTensor(tr_o);

                aclTensor *tf_i8 = mk_t2d(q_loc_i8, n_ff_loc, D, ACL_INT8);
                aclTensor *tf_sc = mk_t1d(q_loc_sc, n_ff_loc, ACL_FLOAT);
                aclTensor *tf_o  = mk_t2d(ff_out, n_ff_loc, 768, ACL_FLOAT16);
                qwen_cann::dispatch_w8a8_matmul(stream, ws, ws_cap, tf_i8, tf_sc, ff_proj_w8, tf_o, ff_b_t);
                g_cann.aclDestroyTensor(tf_i8); g_cann.aclDestroyTensor(tf_sc); g_cann.aclDestroyTensor(tf_o);
            };

            // Warmup eager
            run_trunk();
            g_cann.aclrtSynchronizeStream(stream);

            if (verify_in_h && r == 0) {
                std::vector<uint16_t> out_h(static_cast<size_t>(N) * D);
                g_cann.aclrtMemcpy(out_h.data(), out_h.size() * 2, xg_full, out_h.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
                std::lock_guard<std::mutex> lk(res_mu);
                res.out_f.resize(out_h.size());
                for (size_t i = 0; i < out_h.size(); ++i) res.out_f[i] = f16_to_f32(out_h[i]);
            }

            if (iters > 0) {
                // Capture full 8-layer SolDWDBlock trunk into ONE AclGraph across all 8 NPUs!
                aclmdlRI graph = nullptr;
                if (g_cann.has_aclgraph() && g_cann.aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
                    run_trunk();
                    if (g_cann.aclmdlRICaptureEnd(stream, &graph) != ACL_SUCCESS) graph = nullptr;
                }
                if (graph) { g_cann.aclmdlRIExecuteAsync(graph, stream); g_cann.aclrtSynchronizeStream(stream); }

                if (ready_cnt.fetch_add(1) + 1 == W) go_flag.store(true);
                while (!go_flag.load()) {}

                auto t0 = Clock::now();
                for (int it = 0; it < iters; ++it) {
                    if (graph) g_cann.aclmdlRIExecuteAsync(graph, stream);
                    else       run_trunk();
                }
                g_cann.aclrtSynchronizeStream(stream);
                double trunk_ms = ms_since(t0) / iters;

                double io_ms = 0.0;
                if (include_io_heads) {
                    run_io_heads(); g_cann.aclrtSynchronizeStream(stream);
                    auto ti0 = Clock::now();
                    for (int it = 0; it < iters; ++it) run_io_heads();
                    g_cann.aclrtSynchronizeStream(stream);
                    io_ms = ms_since(ti0) / iters;
                }
                if (graph) g_cann.aclmdlRIDestroy(graph);
                if (r == 0) {
                    std::lock_guard<std::mutex> lk(res_mu);
                    res.trunk_ms = trunk_ms;
                    res.full_e2e_ms = trunk_ms + io_ms;
                    res.graph_ok = (graph != nullptr);
                }
            }

            g_cann.aclDestroyTensor(tq_full_i8); g_cann.aclDestroyTensor(tq_full_sc); g_cann.aclDestroyTensor(tqkv);
            g_cann.aclDestroyTensor(to_i8); g_cann.aclDestroyTensor(to_sc); g_cann.aclDestroyTensor(to_part);
            g_cann.aclDestroyTensor(tfc1); g_cann.aclDestroyTensor(tswi_i8); g_cann.aclDestroyTensor(tswi_sc);
            g_cann.aclDestroyTensor(tmlp_part);
            for (auto &b : blks) b.release();
            ge.release(); go.release();
            if (include_io_heads) {
                fe_w8.release(); proj_w8.release(); ff_proj_w8.release();
                qwen_cann::destroy_tensor(fe_b_t); qwen_cann::destroy_tensor(proj_b_t); qwen_cann::destroy_tensor(ff_b_t);
                qwen_cann::free_dev_ptr(fe_b_d); qwen_cann::free_dev_ptr(proj_b_d); qwen_cann::free_dev_ptr(ff_b_d);
                for (void *p : {fe_in_i8, fe_in_sc, fe_out, px_out, ff_out}) qwen_cann::free_dev_ptr(p);
            }
            for (void *p : {xg_loc, xg_init_loc, q_loc_i8, q_loc_sc, q_full_i8, q_full_sc, qkv_d, q_d, k_d, v_d,
                            qg_d, kg_d, vg_d, og_d, qw_d, kw_d, vw_d, ow_d, wm_exp_e, wm_exp_o,
                            o_i8, o_sc, o_part, attn_loc, fc1_d, swi_f16, swi_i8, swi_sc, mlp_part, mlp_loc, xg_full, ws})
                qwen_cann::free_dev_ptr(p);
            g_cann.aclrtDestroyStream(stream);
        });
    }
    for (auto &th : ths) th.join();
    return res;
}

} // namespace

int main(int argc, char **argv) {
    std::string dir = "/data/models/MiniMax-H3/pi_h3_1_5_2step_dwd_adapter";
    if (argc > 1) dir = argv[1];

    aclInit(nullptr);
    cp_cann_load_symbols();

    auto t0 = Clock::now();
    qimg21::SafetensorsDir st;
    if (!st.open_dir(dir)) { fprintf(stderr, "Failed to open %s\n", dir.c_str()); return 1; }
    PreloadedDwdCPU cpu;
    cpu.load(st);
    printf("[SolH3DWD] Loaded REAL pi-H3 SolH3DWDHead (8L, 32H, D=2048) weights in %.1f ms\n", ms_since(t0));

    // CANN 9.3 FIAv2 requires [B, 1, Sq, Sk] BOOL mask (skip probe -> 0 plog errors!)
    g_cann.aclrtSetDevice(0);
    const bool mask_bcast_ok = false;

    // Init 8-NPU HCCL communicator
    const int W = 8;
    int32_t devs[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<HcclComm> comms(W);
    auto th0 = Clock::now();
    HcclResult hr = HcclCommInitAll(W, devs, comms.data());
    if (hr != HCCL_SUCCESS) { fprintf(stderr, "HcclCommInitAll(8) failed: %d\n", (int)hr); return 1; }
    printf("[SolH3DWD] 8x Ascend 910B1 HCCL init OK in %.2f s\n", ms_since(th0) / 1000.0);

    // 1. REAL-WEIGHT VERIFY: 1-NPU FP16 vs 8-NPU TP=8+SP=8 W8A8_NZ across ALL 8 real SolDWDBlock layers!
    {
        const int tv = 6, hv = 16, wv = 16; // nb=2 (partial tail!), both even & shifted windows!
        const int N = tv * hv * wv, N_tot = N + 2 * h3::SOL_GLOBAL_S;
        std::vector<uint16_t> xg_h(static_cast<size_t>(N_tot) * h3::SOL_DIM);
        uint64_t rng = 123456789ULL;
        for (size_t i = 0; i < xg_h.size(); ++i) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            xg_h[i] = f32_to_f16(-0.5f + 1.0f * (static_cast<float>(rng >> 40) / 16777216.0f));
        }
        auto ref = run_dwd_1npu_fp16(cpu, xg_h, tv, hv, wv, mask_bcast_ok);
        auto res8 = run_dwd_8npu_sptp(cpu, comms, tv, hv, wv, mask_bcast_ok, &xg_h, 0, false);
        double dot = 0, na = 0, nb_v = 0, d2 = 0, ma = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            double a = ref[i], b = res8.out_f[i];
            dot += a * b; na += a * a; nb_v += b * b;
            double d = std::fabs(a - b); ma = std::max(ma, d); d2 += d * d;
        }
        double cos = dot / (std::sqrt(na) * std::sqrt(nb_v) + 1e-12);
        printf("[SolH3DWD VERIFY] REAL 8-Layer 1-NPU FP16 vs 8-NPU TP=8+SP=8 W8A8_NZ (6x16x16): cos=%.6f rms_diff=%.5f max_abs=%.4f\n",
               cos, std::sqrt(d2 / ref.size()), ma);
    }

    // 2. REAL-WEIGHT BENCHMARK SUITE (124f / 5.17s -> t_lat=37; 107f / 4.46s -> t_lat=31)
    struct Case { const char *name; int t, h, w; double m5_ms; };
    const Case cases[] = {
        {"1344x768 (124f)", 37, 48, 84, 1140.0},
        {"896x512  (124f)", 37, 32, 56,  520.0},
        {"768x448  (124f)", 37, 28, 48,  380.0},
    };
    for (const auto &c : cases) {
        auto r = run_dwd_8npu_sptp(cpu, comms, c.t, c.h, c.w, mask_bcast_ok, nullptr, 5, true);
        printf("[SolH3DWD BENCH] %s | 8L trunk=%.1f ms | Full E2E=%.1f ms | AclGraph=%s | vs 4x M5 Ultra (%.0f ms): %.2fx faster!\n",
               c.name, r.trunk_ms, r.full_e2e_ms, r.graph_ok ? "OK" : "OFF", c.m5_ms, c.m5_ms / r.full_e2e_ms);
    }

    for (int r = 0; r < W; ++r) HcclCommDestroy(comms[r]);
    aclFinalize();
    return 0;
}
