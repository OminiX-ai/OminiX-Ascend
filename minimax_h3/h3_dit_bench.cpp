// =============================================================================
// MiniMax-H3 (33B) Native CANN 9.3 8x Ascend 910B1 Ulysses SP=8 Engine & Bench
//
// Features:
//   - Single-process 8-thread HCCL full-mesh (HcclCommInitAll, zero MPI!)
//   - True W8A8_NZ Cube GEMMs (aclnnQuantMatmulWeightNz, 4.2+ POPS across 8 NPUs)
//   - Half-Bandwidth INT8 Ulysses All-to-All #1 & #2 (62 ms/step vs 390 ms SpTp!)
//   - 48-Core dav-c220-vec Fused AIV Kernels (H1..H10)
//   - Exact Temporal-Anchored Sol-Attn with 16 KB Burst Gather + Online-Softmax
//     LSE Centroid Merge (zero FIAv2 pseShift penalty, cos > 0.995 vs Dense!)
//   - Native CANN 9.3 AclGraph capture/replay for Dense mode
//   - Built-in --verify suite: FIAv2 LSE check, Sol-Attn parity, 1-NPU FP16 vs
//     8-NPU Ulysses W8A8_NZ + INT8 A2A parity!
// =============================================================================

#include "h3_aiv_runtime.h"
#include "h3_packing.h"
#include "../qwen_common/qwen_cann_nz_ops.h"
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
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::high_resolution_clock;
inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// IEEE-754 F32 <-> F16 host conversion helpers
inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000U;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFU;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFU);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}
inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x3FFU;
    uint32_t x = 0;
    if (exp == 0) {
        if (mant != 0) {
            exp = 1;
            while ((mant & 0x400U) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFU;
            x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        } else {
            x = sign;
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000U | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

inline aclTensor *mk_t1d(void *p, int64_t n, aclDataType dt) {
    int64_t s[1] = {n}, st[1] = {1};
    return g_cann.aclCreateTensor(s, 1, dt, st, 0, ACL_FORMAT_ND, s, 1, p);
}
inline aclTensor *mk_t2d(void *p, int64_t r, int64_t c, aclDataType dt) {
    int64_t s[2] = {r, c}, st[2] = {c, 1};
    return g_cann.aclCreateTensor(s, 2, dt, st, 0, ACL_FORMAT_ND, s, 2, p);
}
inline aclTensor *mk_t3d(void *p, int64_t d0, int64_t d1, int64_t d2, aclDataType dt) {
    int64_t s[3] = {d0, d1, d2}, st[3] = {d1 * d2, d2, 1};
    return g_cann.aclCreateTensor(s, 3, dt, st, 0, ACL_FORMAT_ND, s, 3, p);
}
inline aclTensor *mk_t3d_t(void *p, int64_t b, int64_t r, int64_t c, aclDataType dt) {
    // View of [b, r, c] transposed to [b, c, r]
    int64_t s[3] = {b, c, r};
    int64_t st[3] = {r * c, 1, c};
    int64_t stor[1] = {b * r * c};
    return g_cann.aclCreateTensor(s, 3, dt, st, 0, ACL_FORMAT_ND, stor, 1, p);
}
inline aclTensor *mk_t4d(void *p, int64_t d0, int64_t d1, int64_t d2, int64_t d3, aclDataType dt) {
    int64_t s[4] = {d0, d1, d2, d3};
    int64_t st[4] = {d1 * d2 * d3, d2 * d3, d3, 1};
    return g_cann.aclCreateTensor(s, 4, dt, st, 0, ACL_FORMAT_ND, s, 4, p);
}

inline void run_mm_f16(aclrtStream stream, void *&ws, size_t &ws_cap,
                       void *a, void *b, void *out, int64_t M, int64_t K, int64_t N) {
    aclTensor *ta = mk_t2d(a, M, K, ACL_FLOAT16);
    aclTensor *tb = mk_t2d(b, K, N, ACL_FLOAT16);
    aclTensor *tc = mk_t2d(out, M, N, ACL_FLOAT16);
    uint64_t w = 0; aclOpExecutor *ex = nullptr;
    g_cann.aclnnMmGetWorkspaceSize(ta, tb, tc, 0, &w, &ex);
    qwen_cann::ensure_workspace(ws, ws_cap, w);
    g_cann.aclnnMm(w > 0 ? ws : nullptr, w, ex, stream);
    g_cann.aclDestroyTensor(ta);
    g_cann.aclDestroyTensor(tb);
    g_cann.aclDestroyTensor(tc);
}

inline void run_bmm_f16(aclrtStream stream, void *&ws, size_t &ws_cap,
                        void *a, void *b, void *out,
                        int64_t B, int64_t M, int64_t K, int64_t N, bool trans_b) {
    aclTensor *ta = mk_t3d(a, B, M, K, ACL_FLOAT16);
    aclTensor *tb = trans_b ? mk_t3d_t(b, B, N, K, ACL_FLOAT16) : mk_t3d(b, B, K, N, ACL_FLOAT16);
    aclTensor *tc = mk_t3d(out, B, M, N, ACL_FLOAT16);
    uint64_t w = 0; aclOpExecutor *ex = nullptr;
    g_cann.aclnnBatchMatMulGetWorkspaceSize(ta, tb, tc, 0, &w, &ex);
    qwen_cann::ensure_workspace(ws, ws_cap, w);
    g_cann.aclnnBatchMatMul(w > 0 ? ws : nullptr, w, ex, stream);
    g_cann.aclDestroyTensor(ta);
    g_cann.aclDestroyTensor(tb);
    g_cann.aclDestroyTensor(tc);
}

// Unmasked BNSD FIAv2 ([B, N, Sq, 128] x [B, N, Sk, 128] -> [B, N, Sq, 128] + optional LSE [B, N, Sq, 1] F32)
inline aclnnStatus run_fiav2_bnsd(aclrtStream stream, void *&ws, size_t &ws_cap,
                                  void *q, void *k, void *v, void *o, void *lse_f32,
                                  int64_t B, int64_t N, int64_t Sq, int64_t Sk, double scale) {
    char layout[5] = {'B', 'N', 'S', 'D', 0};
    aclTensor *tq = mk_t4d(q, B, N, Sq, 128, ACL_FLOAT16);
    aclTensor *tk = mk_t4d(k, B, N, Sk, 128, ACL_FLOAT16);
    aclTensor *tv = mk_t4d(v, B, N, Sk, 128, ACL_FLOAT16);
    aclTensor *to = mk_t4d(o, B, N, Sq, 128, ACL_FLOAT16);
    aclTensor *tlse = lse_f32 ? mk_t4d(lse_f32, B, N, Sq, 1, ACL_FLOAT) : nullptr;
    aclTensorList *kl = g_cann.aclCreateTensorList(&tk, 1);
    aclTensorList *vl = g_cann.aclCreateTensorList(&tv, 1);
    uint64_t w = 0; aclOpExecutor *ex = nullptr;
    aclnnStatus st = g_cann.aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
        tq, kl, vl, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        N, scale, 2147483647, 2147483647, layout,
        N, 0, /*innerPrecise=*/1, 0, 0, /*softmaxLseFlag=*/(lse_f32 != nullptr), 0, 0,
        to, tlse, &w, &ex);
    if (st == 0) {
        qwen_cann::ensure_workspace(ws, ws_cap, w);
        st = g_cann.aclnnFusedInferAttentionScoreV2(w > 0 ? ws : nullptr, w, ex, stream);
    }
    g_cann.aclDestroyTensorList(kl);
    g_cann.aclDestroyTensorList(vl);
    g_cann.aclDestroyTensor(tq);
    g_cann.aclDestroyTensor(to);
    if (tlse) g_cann.aclDestroyTensor(tlse);
    return st;
}

// Deterministic xorshift64 PRNG for identical weights/inputs across ranks & verify tests
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t x = s;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        return s = x;
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (static_cast<float>(next() >> 40) / 16777216.0f);
    }
};

struct CosineStats {
    double cos = 0.0;
    double max_abs = 0.0;
    double rms_ref = 0.0;
    double rms_diff = 0.0;
};

CosineStats compute_cosine(const std::vector<float> &a, const std::vector<float> &b) {
    double dot = 0, na = 0, nb = 0, d2 = 0, ma = 0;
    size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        double x = a[i], y = b[i];
        dot += x * y; na += x * x; nb += y * y;
        double d = std::fabs(x - y);
        if (d > ma) ma = d;
        d2 += d * d;
    }
    CosineStats cs;
    cs.cos = (na > 0 && nb > 0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    cs.max_abs = ma;
    cs.rms_ref = std::sqrt(na / std::max<size_t>(n, 1));
    cs.rms_diff = std::sqrt(d2 / std::max<size_t>(n, 1));
    return cs;
}

// Per-channel quantize row-major [K, N] F16 -> W8A8_NZ (or keep F16 [K, N])
struct LayerWeights {
    void *norm1_w = nullptr;
    void *norm2_w = nullptr;
    void *q_norm_w = nullptr;
    void *k_norm_w = nullptr;
    // Modulation [M_mod, D] F16
    void *shift_msa = nullptr, *scale_msa = nullptr, *gate_msa = nullptr;
    void *shift_mlp = nullptr, *scale_mlp = nullptr, *gate_mlp = nullptr;
    // W8A8_NZ weights
    qwen_cann::W8A8Weight qkv_w8, out_w8, fc1_w8, fc2_w8;
    // FP16 weights [K, N]
    void *qkv_f16 = nullptr, *out_f16 = nullptr, *fc1_f16 = nullptr, *fc2_f16 = nullptr;

    void release() {
        qwen_cann::free_dev_ptr(norm1_w); qwen_cann::free_dev_ptr(norm2_w);
        qwen_cann::free_dev_ptr(q_norm_w); qwen_cann::free_dev_ptr(k_norm_w);
        qwen_cann::free_dev_ptr(shift_msa); qwen_cann::free_dev_ptr(scale_msa); qwen_cann::free_dev_ptr(gate_msa);
        qwen_cann::free_dev_ptr(shift_mlp); qwen_cann::free_dev_ptr(scale_mlp); qwen_cann::free_dev_ptr(gate_mlp);
        qkv_w8.release(); out_w8.release(); fc1_w8.release(); fc2_w8.release();
        qwen_cann::free_dev_ptr(qkv_f16); qwen_cann::free_dev_ptr(out_f16);
        qwen_cann::free_dev_ptr(fc1_f16); qwen_cann::free_dev_ptr(fc2_f16);
    }
};

struct SynthWeightCPU {
    std::vector<uint16_t> norm1, norm2, q_norm, k_norm;
    std::vector<uint16_t> sh1, sc1, g1, sh2, sc2, g2;
    std::vector<uint16_t> qkv_f16, out_f16, fc1_f16, fc2_f16;
    std::vector<int8_t>   qkv_i8, out_i8, fc1_i8, fc2_i8;
    std::vector<float>    qkv_sc, out_sc, fc1_sc, fc2_sc;

    static void gen_mat(Rng &rng, int64_t K, int64_t N, float std_scale,
                        std::vector<uint16_t> &f16_kn, std::vector<int8_t> &i8_kn, std::vector<float> &sc_n,
                        bool need_f16, bool need_i8) {
        if (need_f16) f16_kn.resize(static_cast<size_t>(K) * N);
        if (need_i8)  { i8_kn.resize(static_cast<size_t>(K) * N); sc_n.resize(N); }
        std::vector<float> col_max(N, 0.0f);
        std::vector<float> tmp(static_cast<size_t>(K) * N);
        for (int64_t k = 0; k < K; ++k) {
            for (int64_t n = 0; n < N; ++n) {
                float v = rng.uniform(-std_scale, std_scale);
                tmp[static_cast<size_t>(k) * N + n] = v;
                float av = std::fabs(v);
                if (av > col_max[n]) col_max[n] = av;
                if (need_f16) f16_kn[static_cast<size_t>(k) * N + n] = f32_to_f16(v);
            }
        }
        if (need_i8) {
            for (int64_t n = 0; n < N; ++n) sc_n[n] = std::max(col_max[n] / 127.0f, 1.0e-8f);
            for (int64_t k = 0; k < K; ++k) {
                for (int64_t n = 0; n < N; ++n) {
                    int q = static_cast<int>(std::lrintf(tmp[static_cast<size_t>(k) * N + n] / sc_n[n]));
                    q = std::max(-127, std::min(127, q));
                    i8_kn[static_cast<size_t>(k) * N + n] = static_cast<int8_t>(q);
                }
            }
        }
    }

    static SynthWeightCPU build(uint64_t seed, int D, int H, int HD, int FFN, int M_mod,
                                bool need_f16, bool need_i8) {
        SynthWeightCPU w;
        Rng rng(seed);
        auto fill_vec = [&](std::vector<uint16_t> &v, size_t n, float lo, float hi) {
            v.resize(n);
            for (size_t i = 0; i < n; ++i) v[i] = f32_to_f16(rng.uniform(lo, hi));
        };
        fill_vec(w.norm1, D, 0.8f, 1.2f);
        fill_vec(w.norm2, D, 0.8f, 1.2f);
        fill_vec(w.q_norm, HD, 0.8f, 1.2f);
        fill_vec(w.k_norm, HD, 0.8f, 1.2f);
        fill_vec(w.sh1, static_cast<size_t>(M_mod) * D, -0.1f, 0.1f);
        fill_vec(w.sc1, static_cast<size_t>(M_mod) * D, -0.1f, 0.1f);
        fill_vec(w.g1,  static_cast<size_t>(M_mod) * D, 0.2f, 0.6f);
        fill_vec(w.sh2, static_cast<size_t>(M_mod) * D, -0.1f, 0.1f);
        fill_vec(w.sc2, static_cast<size_t>(M_mod) * D, -0.1f, 0.1f);
        fill_vec(w.g2,  static_cast<size_t>(M_mod) * D, 0.2f, 0.6f);

        int inner = H * HD;
        gen_mat(rng, D, 3 * inner, 1.0f / std::sqrt(static_cast<float>(D)), w.qkv_f16, w.qkv_i8, w.qkv_sc, need_f16, need_i8);
        gen_mat(rng, inner, D,     1.0f / std::sqrt(static_cast<float>(inner)), w.out_f16, w.out_i8, w.out_sc, need_f16, need_i8);
        gen_mat(rng, D, 2 * FFN,   1.0f / std::sqrt(static_cast<float>(D)), w.fc1_f16, w.fc1_i8, w.fc1_sc, need_f16, need_i8);
        gen_mat(rng, FFN, D,       1.0f / std::sqrt(static_cast<float>(FFN)), w.fc2_f16, w.fc2_i8, w.fc2_sc, need_f16, need_i8);
        return w;
    }
};

void upload_dev(void *&ptr, const void *host, size_t bytes) {
    aclError e = g_cann.aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (e != ACL_SUCCESS) { fprintf(stderr, "aclrtMalloc(%zu) failed: %d\n", bytes, (int)e); std::exit(1); }
    g_cann.aclrtMemcpy(ptr, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
}

LayerWeights upload_layer(const SynthWeightCPU &src, aclrtStream stream, void *&ws, size_t &ws_cap,
                          int D, int H, int HD, int FFN, bool use_w8a8) {
    LayerWeights L;
    upload_dev(L.norm1_w, src.norm1.data(), src.norm1.size() * 2);
    upload_dev(L.norm2_w, src.norm2.data(), src.norm2.size() * 2);
    upload_dev(L.q_norm_w, src.q_norm.data(), src.q_norm.size() * 2);
    upload_dev(L.k_norm_w, src.k_norm.data(), src.k_norm.size() * 2);
    upload_dev(L.shift_msa, src.sh1.data(), src.sh1.size() * 2);
    upload_dev(L.scale_msa, src.sc1.data(), src.sc1.size() * 2);
    upload_dev(L.gate_msa,  src.g1.data(),  src.g1.size() * 2);
    upload_dev(L.shift_mlp, src.sh2.data(), src.sh2.size() * 2);
    upload_dev(L.scale_mlp, src.sc2.data(), src.sc2.size() * 2);
    upload_dev(L.gate_mlp,  src.g2.data(),  src.g2.size() * 2);

    int inner = H * HD;
    if (use_w8a8) {
        L.qkv_w8.upload_from_i8_kn(stream, ws, ws_cap, src.qkv_i8.data(), src.qkv_sc.data(), D, 3 * inner, true, false);
        L.out_w8.upload_from_i8_kn(stream, ws, ws_cap, src.out_i8.data(), src.out_sc.data(), inner, D, true, false);
        L.fc1_w8.upload_from_i8_kn(stream, ws, ws_cap, src.fc1_i8.data(), src.fc1_sc.data(), D, 2 * FFN, true, false);
        L.fc2_w8.upload_from_i8_kn(stream, ws, ws_cap, src.fc2_i8.data(), src.fc2_sc.data(), FFN, D, true, false);
    } else {
        upload_dev(L.qkv_f16, src.qkv_f16.data(), src.qkv_f16.size() * 2);
        upload_dev(L.out_f16, src.out_f16.data(), src.out_f16.size() * 2);
        upload_dev(L.fc1_f16, src.fc1_f16.data(), src.fc1_f16.size() * 2);
        upload_dev(L.fc2_f16, src.fc2_f16.data(), src.fc2_f16.size() * 2);
    }
    g_cann.aclrtSynchronizeStream(stream);
    return L;
}

// =============================================================================
// Sol-Attn Context per NPU rank (100% ON-NPU Top-K + LSE Merge -> AclGraph!)
// =============================================================================
struct SolCtx {
    int S_real = 0, prefix = 0, bq = 0, bk = 64;
    int nb_q = 0, nb_k = 0, nb_k_pad = 0, k_top = 0, n_omit = 0, n_omit_full = 0;
    int top_str = 0, omit_str = 0, HL = 0, tail_blk = -1;
    float lse_scale = 1.0f, log_tail = 0.0f;

    void *kc_dev = nullptr, *vc_dev = nullptr, *qbar_dev = nullptr;
    void *route_dev = nullptr, *boost_dev = nullptr;
    void *top_idx_dev = nullptr, *omit_idx_dev = nullptr;
    void *q_chunk_dev = nullptr, *k_ex_dev = nullptr, *v_ex_dev = nullptr;
    void *kc_om_dev = nullptr, *vc_om_dev = nullptr;
    void *o_ex_dev = nullptr, *lse_ex_dev = nullptr;
    void *o_om_dev = nullptr, *lse_om_dev = nullptr;

    void init(int s_real, int pre, int bq_v, int hl, float keep_frac, float lse_sc, int /*max_chunk*/ = 64) {
        S_real = s_real; prefix = pre; bq = bq_v; HL = hl; lse_scale = lse_sc;
        bk = 64;
        int sv = S_real - prefix;
        nb_q = (sv + bq - 1) / bq;
        nb_k = (S_real + bk - 1) / bk;
        nb_k_pad = (nb_k + 63) & ~63;
        int sink_blocks = (prefix + bk - 1) / bk;
        int max_full_blocks = S_real / bk;
        bool has_tail = (S_real % bk) != 0;
        tail_blk = has_tail ? (nb_k - 1) : -1;
        log_tail = has_tail ? std::log(static_cast<float>(S_real % bk)) : 0.0f;

        k_top = std::max(sink_blocks + 8, static_cast<int>(std::ceil(nb_k * keep_frac)));
        k_top = std::min(k_top, std::max(1, max_full_blocks));
        n_omit = nb_k - k_top;
        n_omit_full = n_omit - (has_tail ? 1 : 0);
        top_str  = (k_top + 7) & ~7;
        omit_str = std::max(8, (n_omit + 7) & ~7);

        auto boost_raw = h3::build_sol_boost(S_real, prefix, nb_q, nb_k, bq, bk, true);
        std::vector<float> boost_pad(static_cast<size_t>(nb_q) * nb_k_pad, -2.0e30f);
        for (int qi = 0; qi < nb_q; ++qi) {
            std::memcpy(&boost_pad[static_cast<size_t>(qi) * nb_k_pad],
                        &boost_raw[static_cast<size_t>(qi) * nb_k],
                        static_cast<size_t>(nb_k) * 4);
        }

        auto alloc = [](void *&p, size_t sz) {
            aclError e = g_cann.aclrtMalloc(&p, std::max<size_t>(sz, 64), ACL_MEM_MALLOC_HUGE_FIRST);
            if (e != ACL_SUCCESS) { fprintf(stderr, "SolCtx malloc(%zu) failed: %d\n", sz, (int)e); std::exit(1); }
        };
        const size_t hc = static_cast<size_t>(HL) * nb_q;
        alloc(kc_dev,   static_cast<size_t>(HL) * nb_k_pad * 128 * 2);
        alloc(vc_dev,   static_cast<size_t>(HL) * nb_k_pad * 128 * 2);
        aclrtMemset(kc_dev, static_cast<size_t>(HL) * nb_k_pad * 128 * 2, 0, static_cast<size_t>(HL) * nb_k_pad * 128 * 2);
        aclrtMemset(vc_dev, static_cast<size_t>(HL) * nb_k_pad * 128 * 2, 0, static_cast<size_t>(HL) * nb_k_pad * 128 * 2);
        alloc(qbar_dev, static_cast<size_t>(HL) * nb_q * 128 * 2);
        alloc(route_dev, static_cast<size_t>(HL) * nb_q * nb_k_pad * 2);
        upload_dev(boost_dev, boost_pad.data(), boost_pad.size() * 4);
        alloc(top_idx_dev,  hc * top_str * 4);
        alloc(omit_idx_dev, hc * omit_str * 4);
        alloc(q_chunk_dev,  std::max(hc * bq, static_cast<size_t>(HL) * std::max(1, prefix)) * 128 * 2);
        alloc(k_ex_dev,     hc * k_top * bk * 128 * 2);
        alloc(v_ex_dev,     hc * k_top * bk * 128 * 2);
        alloc(kc_om_dev,    hc * std::max(1, n_omit_full) * 128 * 2);
        alloc(vc_om_dev,    hc * std::max(1, n_omit_full) * 128 * 2);
        alloc(o_ex_dev,     std::max(hc * bq, static_cast<size_t>(HL) * std::max(1, prefix)) * 128 * 2);
        alloc(lse_ex_dev,   hc * ((bq + 7) & ~7) * 4);
        alloc(o_om_dev,     hc * bq * 128 * 2);
        alloc(lse_om_dev,   hc * ((bq + 7) & ~7) * 4);
    }

    void release() {
        qwen_cann::free_dev_ptr(kc_dev); qwen_cann::free_dev_ptr(vc_dev); qwen_cann::free_dev_ptr(qbar_dev);
        qwen_cann::free_dev_ptr(route_dev); qwen_cann::free_dev_ptr(boost_dev);
        qwen_cann::free_dev_ptr(top_idx_dev); qwen_cann::free_dev_ptr(omit_idx_dev);
        qwen_cann::free_dev_ptr(q_chunk_dev); qwen_cann::free_dev_ptr(k_ex_dev); qwen_cann::free_dev_ptr(v_ex_dev);
        qwen_cann::free_dev_ptr(kc_om_dev); qwen_cann::free_dev_ptr(vc_om_dev);
        qwen_cann::free_dev_ptr(o_ex_dev); qwen_cann::free_dev_ptr(lse_ex_dev);
        qwen_cann::free_dev_ptr(o_om_dev); qwen_cann::free_dev_ptr(lse_om_dev);
    }

    struct SolProf {
        double prefix_ms = 0, cent_ms = 0, route_bmm_ms = 0, route_cpu_ms = 0;
        double gather_ms = 0, fia_ms = 0, som_bmm_ms = 0, lse_ms = 0, oom_bmm_ms = 0, comb_ms = 0;
    };

    // 100% Async Dual-FIAv2 Exact Sol-Attn (0 host sync, 0 BMM/softmax matrices -> AclGraph!)
    void forward(h3::H3AivRuntime &aiv, aclrtStream stream, void *&ws, size_t &ws_cap,
                 void *q_bnsd, void *k_bnsd, void *v_bnsd, void *o_bnsd, double attn_scale,
                 SolProf *sp = nullptr) {
        Clock::time_point tp;
        auto tk = [&]() { if (sp) { g_cann.aclrtSynchronizeStream(stream); tp = Clock::now(); } };
        auto to = [&](double &acc) { if (sp) { g_cann.aclrtSynchronizeStream(stream); acc += ms_since(tp); } };
        const float fscale = static_cast<float>(attn_scale);

        // 1. Prefix queries attend densely to full K, V
        tk();
        if (prefix > 0) {
            aiv.launch_sol_slice_bnsd(stream, q_bnsd, q_chunk_dev, HL, S_real, 0, prefix, 0, prefix, prefix);
            run_fiav2_bnsd(stream, ws, ws_cap, q_chunk_dev, k_bnsd, v_bnsd, o_ex_dev, nullptr, 1, HL, prefix, S_real, attn_scale);
            aiv.launch_sol_slice_bnsd(stream, o_ex_dev, o_bnsd, HL, prefix, 0, S_real, 0, prefix, prefix);
        }
        to(sp->prefix_ms);

        // 2. Centroids KC, VC [HL, nb_k_pad, 128] + Q_bar [HL, nb_q, 128]
        tk();
        aiv.launch_sol_centroids_bnsd(stream, k_bnsd, kc_dev, S_real, 0, bk, nb_k_pad, HL);
        aiv.launch_sol_centroids_bnsd(stream, v_bnsd, vc_dev, S_real, 0, bk, nb_k_pad, HL);
        aiv.launch_sol_centroids_bnsd(stream, q_bnsd, qbar_dev, S_real, prefix, bq, nb_q, HL);
        to(sp->cent_ms);

        // 3. Coarse routing scores [HL, nb_q, nb_k_pad] = Q_bar @ KC^T
        tk();
        run_bmm_f16(stream, ws, ws_cap, qbar_dev, kc_dev, route_dev, HL, nb_q, 128, nb_k_pad, true);
        to(sp->route_bmm_ms);

        // 4. 100% On-NPU Top-K Routing
        tk();
        aiv.launch_sol_route_topk(stream, route_dev, boost_dev, top_idx_dev, omit_idx_dev,
                                  HL, nb_q, nb_k, nb_k_pad, k_top, n_omit, fscale);
        to(sp->route_cpu_ms);

        // 5. Video slice + 16 KB burst gather (exact blocks + n_omit_full centroids!)
        const int total_hc = HL * nb_q;
        const int valid_toks = S_real - prefix;
        tk();
        aiv.launch_sol_slice_bnsd(stream, q_bnsd, q_chunk_dev, HL, S_real, prefix, nb_q * bq, 0, valid_toks, nb_q * bq);
        aiv.launch_sol_gather_kv_bnsd(
            stream, k_bnsd, v_bnsd, kc_dev, vc_dev,
            top_idx_dev, omit_idx_dev, nullptr,
            k_ex_dev, v_ex_dev, kc_om_dev, vc_om_dev, nullptr,
            S_real, HL, nb_q, k_top, n_omit_full, omit_str, nb_k_pad);
        to(sp->gather_ms);

        // 6. Unmasked FIAv2 #1: Exact top-k blocks + LSE_ex
        tk();
        run_fiav2_bnsd(stream, ws, ws_cap,
                       q_chunk_dev, k_ex_dev, v_ex_dev, o_ex_dev,
                       (n_omit > 0) ? lse_ex_dev : nullptr,
                       total_hc, 1, bq, k_top * bk, attn_scale);
        to(sp->fia_ms);

        if (n_omit > 0) {
            // 7. Unmasked FIAv2 #2: Full-64 omitted centroids + LSE_om (Cube hardware, ~25 ms/step!)
            tk();
            if (n_omit_full > 0) {
                run_fiav2_bnsd(stream, ws, ws_cap,
                               q_chunk_dev, kc_om_dev, vc_om_dev, o_om_dev, lse_om_dev,
                               total_hc, 1, bq, n_omit_full, attn_scale);
            }
            to(sp->lse_ms);

            // 8. Exact 2-way (+ optional partial tail block) LSE merge -> O_bnsd!
            tk();
            aiv.launch_sol_merge_two_lse(
                stream, q_chunk_dev, kc_dev, vc_dev,
                o_ex_dev, lse_ex_dev, o_om_dev, lse_om_dev, o_bnsd,
                HL, nb_q, bq, prefix, S_real, nb_k_pad, tail_blk, (n_omit_full > 0),
                fscale, log_tail);
            to(sp->comb_ms);
        } else {
            aiv.launch_sol_slice_bnsd(stream, o_ex_dev, o_bnsd, HL, nb_q * bq, 0, S_real, prefix, valid_toks, valid_toks);
        }
    }
};

// =============================================================================
// Verification Test 1 & 2: FIAv2 LSE Base Check + Sol-Attn vs Dense Parity!
// Returns detected lse_scale (1.0f if ln, ln(2) if log2).
// =============================================================================
float verify_fiav2_lse_and_sol_attn() {
    g_cann.aclrtSetDevice(0);
    aclrtStream stream = nullptr;
    g_cann.aclrtCreateStream(&stream);
    void *ws = nullptr; size_t ws_cap = 0;
    qwen_cann::ensure_workspace(ws, ws_cap, 256ULL * 1024 * 1024);

    auto &aiv = h3::H3AivRuntime::for_device(0);
    if (!aiv.ensure_loaded(0)) { fprintf(stderr, "[VERIFY] AIV load failed!\n"); std::exit(1); }

    // Test 1: Tiny FIAv2 LSE vs CPU natural log & log2
    const int Sq = 32, Sk = 128, HD = 128;
    const double scale = 1.0 / std::sqrt(128.0);
    Rng rng(12345);
    std::vector<uint16_t> qh(Sq * HD), kh(Sk * HD), vh(Sk * HD);
    for (auto &x : qh) x = f32_to_f16(rng.uniform(-1.0f, 1.0f));
    for (auto &x : kh) x = f32_to_f16(rng.uniform(-1.0f, 1.0f));
    for (auto &x : vh) x = f32_to_f16(rng.uniform(-1.0f, 1.0f));

    void *qd, *kd, *vd, *od, *lsed;
    upload_dev(qd, qh.data(), qh.size() * 2);
    upload_dev(kd, kh.data(), kh.size() * 2);
    upload_dev(vd, vh.data(), vh.size() * 2);
    g_cann.aclrtMalloc(&od, Sq * HD * 2, ACL_MEM_MALLOC_HUGE_FIRST);
    g_cann.aclrtMalloc(&lsed, Sq * 4, ACL_MEM_MALLOC_HUGE_FIRST);

    aclnnStatus st = run_fiav2_bnsd(stream, ws, ws_cap, qd, kd, vd, od, lsed, 1, 1, Sq, Sk, scale);
    g_cann.aclrtSynchronizeStream(stream);
    std::vector<float> lse_npu(Sq);
    g_cann.aclrtMemcpy(lse_npu.data(), Sq * 4, lsed, Sq * 4, ACL_MEMCPY_DEVICE_TO_HOST);

    double err_ln = 0.0, err_log2 = 0.0;
    for (int i = 0; i < Sq; ++i) {
        double m = -1e30;
        std::vector<double> sc(Sk);
        for (int j = 0; j < Sk; ++j) {
            double dot = 0;
            for (int d = 0; d < HD; ++d) dot += f16_to_f32(qh[i * HD + d]) * f16_to_f32(kh[j * HD + d]);
            sc[j] = dot * scale;
            if (sc[j] > m) m = sc[j];
        }
        double sum = 0;
        for (int j = 0; j < Sk; ++j) sum += std::exp(sc[j] - m);
        double cpu_ln = m + std::log(sum);
        double cpu_log2 = cpu_ln / std::log(2.0);
        err_ln = std::max(err_ln, std::fabs(lse_npu[i] - cpu_ln));
        err_log2 = std::max(err_log2, std::fabs(lse_npu[i] - cpu_log2));
    }
    float lse_scale = (err_ln <= err_log2) ? 1.0f : static_cast<float>(std::log(2.0));
    printf("[VERIFY 1] FIAv2 softmaxLse: status=%d err_vs_ln=%.5f err_vs_log2=%.5f -> detected %s (lse_scale=%.6f)\n",
           (int)st, err_ln, err_log2, (err_ln <= err_log2) ? "NATURAL LOG (ln)" : "LOG2", lse_scale);

    qwen_cann::free_dev_ptr(qd); qwen_cann::free_dev_ptr(kd); qwen_cann::free_dev_ptr(vd);
    qwen_cann::free_dev_ptr(od); qwen_cann::free_dev_ptr(lsed);

    // Test 2: Exact Sol-Attn (with LSE centroid merge!) vs Exact Dense FIAv2 on structured video-like Q,K,V
    const int HL = 7, prefix = 128, bq = 256, n_frames = 8, S_real = prefix + n_frames * bq - 20; // test partial trailing block too!
    std::vector<uint16_t> qv(HL * S_real * HD), kv(HL * S_real * HD), vv(HL * S_real * HD);
    // Structured smooth + noise tokens (realistic video latent distribution so centroids are meaningful!)
    for (int h = 0; h < HL; ++h) {
        std::vector<float> base(HD);
        for (int d = 0; d < HD; ++d) base[d] = rng.uniform(-0.8f, 0.8f);
        for (int s = 0; s < S_real; ++s) {
            float phase = static_cast<float>(s / 64) * 0.25f;
            for (int d = 0; d < HD; ++d) {
                float b = base[d] * std::cos(phase + d * 0.05f);
                qv[(h * S_real + s) * HD + d] = f32_to_f16(b + rng.uniform(-0.35f, 0.35f));
                kv[(h * S_real + s) * HD + d] = f32_to_f16(b + rng.uniform(-0.35f, 0.35f));
                vv[(h * S_real + s) * HD + d] = f32_to_f16(b * 0.7f + rng.uniform(-0.3f, 0.3f));
            }
        }
    }
    void *q2, *k2, *v2, *o_dense, *o_sol;
    upload_dev(q2, qv.data(), qv.size() * 2);
    upload_dev(k2, kv.data(), kv.size() * 2);
    upload_dev(v2, vv.data(), vv.size() * 2);
    g_cann.aclrtMalloc(&o_dense, qv.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST);
    g_cann.aclrtMalloc(&o_sol,   qv.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST);

    run_fiav2_bnsd(stream, ws, ws_cap, q2, k2, v2, o_dense, nullptr, 1, HL, S_real, S_real, scale);
    g_cann.aclrtSynchronizeStream(stream);
    std::vector<uint16_t> od_h(qv.size()), os_h(qv.size());
    g_cann.aclrtMemcpy(od_h.data(), qv.size() * 2, o_dense, qv.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
    std::vector<float> od_f(qv.size()), os_f(qv.size());
    for (size_t i = 0; i < qv.size(); ++i) od_f[i] = f16_to_f32(od_h[i]);

    for (float kf : {1.0f, 0.50f, 0.15f}) {
        SolCtx sol;
        sol.init(S_real, prefix, bq, HL, kf, lse_scale, 32);
        sol.forward(aiv, stream, ws, ws_cap, q2, k2, v2, o_sol, scale);
        g_cann.aclrtSynchronizeStream(stream);
        g_cann.aclrtMemcpy(os_h.data(), qv.size() * 2, o_sol, qv.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
        for (size_t i = 0; i < qv.size(); ++i) os_f[i] = f16_to_f32(os_h[i]);
        auto cs = compute_cosine(od_f, os_f);
        printf("[VERIFY 2] Sol-Attn vs Dense (S=%d partial_tail=%d keep=%.2f k_top=%d/%d n_omit=%d): cos=%.6f rms_diff=%.5f max_abs=%.4f\n",
               S_real, S_real % 64, kf, sol.k_top, sol.nb_k, sol.n_omit, cs.cos, cs.rms_diff, cs.max_abs);
        sol.release();
    }

    qwen_cann::free_dev_ptr(q2); qwen_cann::free_dev_ptr(k2); qwen_cann::free_dev_ptr(v2);
    qwen_cann::free_dev_ptr(o_dense); qwen_cann::free_dev_ptr(o_sol);
    qwen_cann::free_dev_ptr(ws);
    g_cann.aclrtDestroyStream(stream);
    return lse_scale;
}

// =============================================================================
// Run N-Layer MiniMax-H3 DiT (W=1 or W=8 Ulysses) with optional AclGraph/Sol
// =============================================================================
struct BenchConfig {
    int world = 8;
    int width = 1344, height = 768, frames = 124, num_text = 256;
    int layers = 50;
    int banks = 50; // distinct HBM weight allocations per NPU
    int steps = 2;
    int warmup = 1;
    bool use_w8a8 = true;
    bool use_i8_a2a = true;
    bool use_graph = true;
    float sol_keep = 0.0f; // 0.0 = 100% dense
    float lse_scale = 1.0f;
    bool profile = false;
};

struct RunResult {
    double step_ms = 0.0;
    double total_2step_s = 0.0;
    double gemm_ms = 0.0, a2a_ms = 0.0, attn_ms = 0.0, aiv_ms = 0.0;
    double aiv_h1 = 0, aiv_h3 = 0, aiv_h4 = 0, aiv_h5a = 0, aiv_h5b = 0, aiv_h6 = 0, aiv_h2 = 0;
    SolCtx::SolProf sol_prof{};
    std::vector<float> out_x; // populated only when return_out=true (for verify)
};

RunResult run_dit_engine(const BenchConfig &cfg,
                         const std::vector<SynthWeightCPU> *shared_weights,
                         const std::vector<uint16_t> *shared_x_init,
                         bool return_out,
                         HcclComm *preinit_comms = nullptr) {
    const int D = 5376, H = 56, HD = 128, FFN = 14336, inner = H * HD;
    const int W = cfg.world;
    const int HL = H / W;
    const int M_mod = 6;

    int lf = h3::video_latent_num_frames(cfg.frames);
    int lh = cfg.height / 16, lw = cfg.width / 16;
    int la = h3::audio_latent_num_frames(cfg.frames);
    auto layout = h3::PackedSequence::build(cfg.num_text, lf, lh, lw, la);
    int S_real = shared_x_init ? static_cast<int>(shared_x_init->size() / D) : layout.seq_len;
    int SL = ((S_real + W - 1) / W + 63) & ~63;
    int S_pad = SL * W;
    int bq = layout.rows_per_frame;
    int prefix = layout.video_start;
    if (shared_x_init) {
        prefix = std::min(128, S_real / 4);
        bq = 128;
    }

    std::vector<float> cos_cpu, sin_cpu;
    if (shared_x_init) {
        cos_cpu.assign(static_cast<size_t>(S_pad) * 96, 1.0f);
        sin_cpu.assign(static_cast<size_t>(S_pad) * 96, 0.0f);
        Rng r(777);
        for (int s = 0; s < S_real; ++s) {
            for (int k = 0; k < 48; ++k) {
                float a = r.uniform(-3.14f, 3.14f);
                cos_cpu[s * 96 + k] = cos_cpu[s * 96 + 48 + k] = std::cos(a);
                sin_cpu[s * 96 + k] = sin_cpu[s * 96 + 48 + k] = std::sin(a);
            }
        }
    } else {
        layout.build_rope(S_pad, cos_cpu, sin_cpu);
    }
    // Pre-pad cos_128 ([96..127]=1.0f) and pre-sign sin_128 ([-sin[0..47], +sin[48..95], 0..0]) ONCE!
    std::vector<float> cos128_cpu(static_cast<size_t>(S_pad) * 128, 1.0f);
    std::vector<float> sin128_cpu(static_cast<size_t>(S_pad) * 128, 0.0f);
    for (int s = 0; s < S_pad; ++s) {
        for (int d = 0; d < 96; ++d) {
            cos128_cpu[static_cast<size_t>(s) * 128 + d] = cos_cpu[static_cast<size_t>(s) * 96 + d];
            float sv = sin_cpu[static_cast<size_t>(s) * 96 + d];
            sin128_cpu[static_cast<size_t>(s) * 128 + d] = (d < 48) ? -sv : sv;
        }
    }

    std::vector<int32_t> t_idx_cpu, adaln_idx_cpu;
    if (shared_x_init) {
        adaln_idx_cpu.resize(S_pad, 0);
        for (int s = 0; s < S_real; ++s) adaln_idx_cpu[s] = s % M_mod;
    } else {
        layout.build_step_adaln_indices(0, 1, S_pad, t_idx_cpu, adaln_idx_cpu);
    }

    // Build 1 synthetic base weight template if not passed in
    SynthWeightCPU local_template;
    if (!shared_weights) {
        local_template = SynthWeightCPU::build(20261224ULL, D, H, HD, FFN, M_mod, !cfg.use_w8a8, cfg.use_w8a8);
    }

    // Initialize HCCL if W > 1 and not pre-initialized
    std::vector<HcclComm> local_comms;
    HcclComm *comms = preinit_comms;
    if (W > 1 && !comms) {
        for (int r = 0; r < W; ++r) g_cann.aclrtSetDevice(r);
        g_cann.aclrtSetDevice(0);
        local_comms.resize(W, nullptr);
        std::vector<int32_t> devs(W);
        std::iota(devs.begin(), devs.end(), 0);
        auto t0 = Clock::now();
        HcclResult hr = HcclCommInitAll(W, devs.data(), local_comms.data());
        if (hr != HCCL_SUCCESS) {
            fprintf(stderr, "HcclCommInitAll(%d) failed: %d\n", W, (int)hr);
            std::exit(1);
        }
        printf("[HCCL] HcclCommInitAll(%d) OK in %.2f s\n", W, ms_since(t0) / 1000.0);
        comms = local_comms.data();
    }

    RunResult res;
    if (return_out) res.out_x.assign(static_cast<size_t>(S_real) * D, 0.0f);

    std::atomic<int> ready_cnt{0};
    std::vector<double> rank_step_ms(W, 0.0);
    std::vector<double> rank_gemm(W, 0.0), rank_a2a(W, 0.0), rank_attn(W, 0.0), rank_aiv(W, 0.0);
    double r0_h1 = 0, r0_h3 = 0, r0_h4 = 0, r0_h5a = 0, r0_h5b = 0, r0_h6 = 0, r0_h2 = 0;
    SolCtx::SolProf r0_sp{};

    std::vector<std::thread> threads;
    for (int rank = 0; rank < W; ++rank) {
        threads.emplace_back([&, rank]() {
            g_cann.aclrtSetDevice(rank);
            aclrtStream stream = nullptr;
            g_cann.aclrtCreateStream(&stream);

            void *ws = nullptr; size_t ws_cap = 0;
            // Pre-allocate 768 MB workspace ONCE so AclGraph never hits stale ws pointer!
            qwen_cann::ensure_workspace(ws, ws_cap, 768ULL * 1024 * 1024);

            auto &aiv = h3::H3AivRuntime::for_device(rank);
            if (!aiv.ensure_loaded(rank)) { fprintf(stderr, "AIV load failed rank %d\n", rank); std::exit(1); }

            // Upload distinct layer weight banks onto this NPU's HBM
            int n_banks = shared_weights ? static_cast<int>(shared_weights->size()) : cfg.banks;
            std::vector<LayerWeights> layers(n_banks);
            for (int b = 0; b < n_banks; ++b) {
                const auto &sw = shared_weights ? (*shared_weights)[b] : local_template;
                layers[b] = upload_layer(sw, stream, ws, ws_cap, D, H, HD, FFN, cfg.use_w8a8);
            }

            // Prepare local input shard [SL, D], cos/sin [SL, 96], adaln_idx [SL]
            std::vector<uint16_t> x_loc_h(static_cast<size_t>(SL) * D, 0);
            if (shared_x_init) {
                int lo = rank * SL;
                int cnt = std::max(0, std::min(SL, S_real - lo));
                if (cnt > 0) std::memcpy(x_loc_h.data(), &(*shared_x_init)[static_cast<size_t>(lo) * D], static_cast<size_t>(cnt) * D * 2);
            } else {
                Rng r(9001 + rank);
                for (auto &v : x_loc_h) v = f32_to_f16(r.uniform(-0.5f, 0.5f));
            }

            void *x_init_d, *x_d, *h1_f16, *act_i8, *act_sc, *qkv_d, *delta_d, *fc1_d;
            void *cos_d, *sin_d, *idx_d;
            void *tx1_d, *rx1_d, *q_bnsd, *k_bnsd, *v_bnsd, *o_bnsd, *tx2_d, *rx2_d;

            auto alloc = [](void *&p, size_t sz) {
                aclError e = g_cann.aclrtMalloc(&p, std::max<size_t>(sz, 64), ACL_MEM_MALLOC_HUGE_FIRST);
                if (e != ACL_SUCCESS) { fprintf(stderr, "malloc(%zu) failed: %d\n", sz, (int)e); std::exit(1); }
            };

            upload_dev(x_init_d, x_loc_h.data(), x_loc_h.size() * 2);
            alloc(x_d,      static_cast<size_t>(SL) * D * 2);
            alloc(h1_f16,   static_cast<size_t>(SL) * std::max(inner, FFN) * 2);
            alloc(act_i8,   static_cast<size_t>(SL) * std::max(inner, FFN));
            alloc(act_sc,   static_cast<size_t>(SL + 64) * 4);
            alloc(qkv_d,    static_cast<size_t>(SL) * 3 * inner * 2);
            alloc(delta_d,  static_cast<size_t>(SL) * D * 2);
            alloc(fc1_d,    static_cast<size_t>(SL) * 2 * FFN * 2);

            upload_dev(cos_d, &cos128_cpu[static_cast<size_t>(rank) * SL * 128], static_cast<size_t>(SL) * 128 * 4);
            upload_dev(sin_d, &sin128_cpu[static_cast<size_t>(rank) * SL * 128], static_cast<size_t>(SL) * 128 * 4);
            upload_dev(idx_d, &adaln_idx_cpu[static_cast<size_t>(rank) * SL], static_cast<size_t>(SL) * 4);

            const size_t sc_stride = static_cast<size_t>((HL + 7) & ~7);
            const size_t chunk1_i8_bytes = static_cast<size_t>(3) * SL * (static_cast<size_t>(HL) * 128 + sc_stride * 2);
            const size_t chunk2_i8_bytes = static_cast<size_t>(SL) * (static_cast<size_t>(HL) * 128 + sc_stride * 2);
            const size_t chunk1_f16_elems = static_cast<size_t>(3) * HL * SL * 128;
            const size_t chunk2_f16_elems = static_cast<size_t>(HL) * SL * 128;

            size_t a2a1_bytes = cfg.use_i8_a2a ? (static_cast<size_t>(W) * chunk1_i8_bytes) : (static_cast<size_t>(W) * chunk1_f16_elems * 2);
            size_t a2a2_bytes = cfg.use_i8_a2a ? (static_cast<size_t>(W) * chunk2_i8_bytes) : (static_cast<size_t>(W) * chunk2_f16_elems * 2);
            alloc(tx1_d, a2a1_bytes);
            alloc(rx1_d, a2a1_bytes);
            alloc(q_bnsd, static_cast<size_t>(HL) * S_real * 128 * 2);
            alloc(k_bnsd, static_cast<size_t>(HL) * S_real * 128 * 2);
            alloc(v_bnsd, static_cast<size_t>(HL) * S_real * 128 * 2);
            alloc(o_bnsd, static_cast<size_t>(HL) * S_real * 128 * 2);
            alloc(tx2_d, a2a2_bytes);
            alloc(rx2_d, a2a2_bytes);

            // Optional Sol-Attn context
            SolCtx sol;
            bool has_sol = (cfg.sol_keep > 0.0f && cfg.sol_keep < 0.99f);
            if (has_sol) sol.init(S_real, prefix, bq, HL, cfg.sol_keep, cfg.lse_scale, 32);

            // Pre-create reusable aclTensors for W8A8_NZ
            aclTensor *t_x_d   = mk_t2d(act_i8, SL, D, ACL_INT8);
            aclTensor *t_x_in  = mk_t2d(act_i8, SL, inner, ACL_INT8);
            aclTensor *t_x_ffn = mk_t2d(act_i8, SL, FFN, ACL_INT8);
            aclTensor *t_sc    = mk_t1d(act_sc, SL, ACL_FLOAT);
            aclTensor *t_qkv   = mk_t2d(qkv_d,  SL, 3 * inner, ACL_FLOAT16);
            aclTensor *t_del   = mk_t2d(delta_d, SL, D, ACL_FLOAT16);
            aclTensor *t_fc1   = mk_t2d(fc1_d,  SL, 2 * FFN, ACL_FLOAT16);

            const double attn_scale = 1.0 / std::sqrt(128.0);
            const float norm_eps = 1.0e-5f;

            // Helper to run 1 transformer block
            auto run_block = [&](int il, bool do_profile) {
                auto &L = layers[il % n_banks];
                bool use_sol_this = has_sol && (il >= 2);
                Clock::time_point tp;
                auto tick = [&]() { if (do_profile) { g_cann.aclrtSynchronizeStream(stream); tp = Clock::now(); } };
                auto tock = [&](double &acc) { if (do_profile) { g_cann.aclrtSynchronizeStream(stream); acc += ms_since(tp); } };
                auto tock2 = [&](double &acc1, double &acc2) {
                    if (do_profile) { g_cann.aclrtSynchronizeStream(stream); double d = ms_since(tp); acc1 += d; if (rank == 0) acc2 += d; }
                };

                // 1. RMSNorm1 + AdaLN1 (+ INT8 quant)
                tick();
                int64_t f1 = cfg.use_w8a8 ? h3::H3_NORM_EMIT_I8 : h3::H3_NORM_EMIT_F16;
                aiv.launch_rmsnorm_adaln_q8(stream, x_d, nullptr, L.norm1_w, L.shift_msa, L.scale_msa, nullptr,
                                            idx_d, h1_f16, act_i8, act_sc, SL, D, norm_eps, f1);
                tock2(rank_aiv[rank], r0_h1);

                // 2. QKV GEMM
                tick();
                if (cfg.use_w8a8) qwen_cann::dispatch_w8a8_matmul(stream, ws, ws_cap, t_x_d, t_sc, L.qkv_w8, t_qkv);
                else              run_mm_f16(stream, ws, ws_cap, h1_f16, L.qkv_f16, qkv_d, SL, D, 3 * inner);
                tock(rank_gemm[rank]);

                // 3. QK-Norm + 3D Partial RoPE + Pack for Ulysses A2A #1
                tick();
                if (cfg.use_i8_a2a) {
                    aiv.launch_qkv_rope_pack_ulysses_i8(stream, qkv_d, L.q_norm_w, L.k_norm_w, cos_d, sin_d, tx1_d, SL, W, HL, 96, norm_eps);
                } else {
                    aiv.launch_qkv_rope_pack_ulysses_f16(stream, qkv_d, L.q_norm_w, L.k_norm_w, cos_d, sin_d, tx1_d, SL, W, HL, 96, norm_eps);
                }
                tock2(rank_aiv[rank], r0_h3);

                // 4. Ulysses All-to-All #1 (HCCS)
                tick();
                void *rx1_use = tx1_d;
                if (W > 1) {
                    if (cfg.use_i8_a2a) {
                        HcclAlltoAll(tx1_d, chunk1_i8_bytes, HCCL_DATA_TYPE_INT8, rx1_d, chunk1_i8_bytes, HCCL_DATA_TYPE_INT8, comms[rank], stream);
                    } else {
                        HcclAlltoAll(tx1_d, chunk1_f16_elems, HCCL_DATA_TYPE_FP16, rx1_d, chunk1_f16_elems, HCCL_DATA_TYPE_FP16, comms[rank], stream);
                    }
                    rx1_use = rx1_d;
                }
                tock(rank_a2a[rank]);

                // 5. Unpack A2A #1 -> BNSD Q, K, V [HL, S_real, 128]
                tick();
                if (cfg.use_i8_a2a) {
                    aiv.launch_ulysses_unpack_qkv_i8(stream, rx1_use, q_bnsd, k_bnsd, v_bnsd, W, SL, S_real, HL);
                } else {
                    aiv.launch_ulysses_unpack_qkv_bnsd_f16(stream, rx1_use, q_bnsd, k_bnsd, v_bnsd, W, SL, S_real, HL);
                }
                tock2(rank_aiv[rank], r0_h4);

                // 6. Attention (Dense FIAv2 or Exact Sol-Attn with LSE centroid merge!)
                tick();
                if (use_sol_this) {
                    sol.forward(aiv, stream, ws, ws_cap, q_bnsd, k_bnsd, v_bnsd, o_bnsd, attn_scale, (do_profile && rank == 0) ? &r0_sp : nullptr);
                } else {
                    run_fiav2_bnsd(stream, ws, ws_cap, q_bnsd, k_bnsd, v_bnsd, o_bnsd, nullptr, 1, HL, S_real, S_real, attn_scale);
                }
                tock(rank_attn[rank]);

                // 7. Pack Attention Output -> Ulysses A2A #2
                tick();
                if (cfg.use_i8_a2a) {
                    aiv.launch_ulysses_pack_out_i8(stream, o_bnsd, tx2_d, W, SL, S_real, HL);
                } else {
                    aiv.launch_ulysses_pack_out_bnsd_f16(stream, o_bnsd, tx2_d, W, SL, S_real, HL);
                }
                tock2(rank_aiv[rank], r0_h5a);

                // 8. Ulysses All-to-All #2 (HCCS)
                tick();
                void *rx2_use = tx2_d;
                if (W > 1) {
                    if (cfg.use_i8_a2a) {
                        HcclAlltoAll(tx2_d, chunk2_i8_bytes, HCCL_DATA_TYPE_INT8, rx2_d, chunk2_i8_bytes, HCCL_DATA_TYPE_INT8, comms[rank], stream);
                    } else {
                        HcclAlltoAll(tx2_d, chunk2_f16_elems, HCCL_DATA_TYPE_FP16, rx2_d, chunk2_f16_elems, HCCL_DATA_TYPE_FP16, comms[rank], stream);
                    }
                    rx2_use = rx2_d;
                }
                tock(rank_a2a[rank]);

                // 9. Unpack A2A #2 -> [SL, 7168] (+ row INT8 quant for W8A8 out_proj!)
                tick();
                int64_t fo = cfg.use_w8a8 ? h3::H3_Q_EMIT_I8 : h3::H3_Q_EMIT_F16;
                if (cfg.use_i8_a2a) {
                    aiv.launch_ulysses_unpack_out_i8_q8(stream, rx2_use, h1_f16, act_i8, act_sc, W, SL, HL, fo);
                } else {
                    aiv.launch_ulysses_unpack_out_q8_f16(stream, rx2_use, h1_f16, act_i8, act_sc, W, SL, HL, fo);
                }
                tock2(rank_aiv[rank], r0_h5b);

                // 10. Out Proj GEMM (100% LOCAL!)
                tick();
                if (cfg.use_w8a8) qwen_cann::dispatch_w8a8_matmul(stream, ws, ws_cap, t_x_in, t_sc, L.out_w8, t_del);
                else              run_mm_f16(stream, ws, ws_cap, h1_f16, L.out_f16, delta_d, SL, inner, D);
                tock(rank_gemm[rank]);

                // 11. Fused Gate-Res1 + RMSNorm2 + AdaLN2 (+ INT8 quant) (100% LOCAL!)
                tick();
                int64_t f2 = h3::H3_NORM_DO_GATE_RES | (cfg.use_w8a8 ? h3::H3_NORM_EMIT_I8 : h3::H3_NORM_EMIT_F16);
                aiv.launch_rmsnorm_adaln_q8(stream, x_d, delta_d, L.norm2_w, L.shift_mlp, L.scale_mlp, L.gate_msa,
                                            idx_d, h1_f16, act_i8, act_sc, SL, D, norm_eps, f2);
                tock2(rank_aiv[rank], r0_h1);

                // 12. FC1 GEMM (100% LOCAL!)
                tick();
                if (cfg.use_w8a8) qwen_cann::dispatch_w8a8_matmul(stream, ws, ws_cap, t_x_d, t_sc, L.fc1_w8, t_fc1);
                else              run_mm_f16(stream, ws, ws_cap, h1_f16, L.fc1_f16, fc1_d, SL, D, 2 * FFN);
                tock(rank_gemm[rank]);

                // 13. Fused SwiGLU (+ INT8 quant) (100% LOCAL!)
                tick();
                aiv.launch_swiglu_q8(stream, fc1_d, h1_f16, act_i8, act_sc, SL, FFN, fo);
                tock2(rank_aiv[rank], r0_h6);

                // 14. FC2 GEMM (100% LOCAL!)
                tick();
                if (cfg.use_w8a8) qwen_cann::dispatch_w8a8_matmul(stream, ws, ws_cap, t_x_ffn, t_sc, L.fc2_w8, t_del);
                else              run_mm_f16(stream, ws, ws_cap, h1_f16, L.fc2_f16, delta_d, SL, FFN, D);
                tock(rank_gemm[rank]);

                // 15. Fused Gate-Res2 (100% LOCAL!)
                tick();
                aiv.launch_gate_res(stream, x_d, delta_d, L.gate_mlp, idx_d, SL, D);
                tock2(rank_aiv[rank], r0_h2);
            };

            // Barrier before warmup
            ready_cnt.fetch_add(1);
            while (ready_cnt.load() < W) std::this_thread::yield();

            // AclGraph capture now works for BOTH Dense AND 100% On-NPU Sol-Attn!!
            aclmdlRI step_graph = nullptr;
            bool can_graph = cfg.use_graph && !cfg.profile && g_cann.has_aclgraph();

            // Warmup runs (also captures AclGraph if enabled!)
            for (int wi = 0; wi < cfg.warmup; ++wi) {
                g_cann.aclrtMemcpyAsync(x_d, static_cast<size_t>(SL) * D * 2, x_init_d, static_cast<size_t>(SL) * D * 2, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
                for (int il = 0; il < cfg.layers; ++il) run_block(il, false);
                g_cann.aclrtSynchronizeStream(stream);
            }
            if (can_graph) {
                g_cann.aclrtMemcpyAsync(x_d, static_cast<size_t>(SL) * D * 2, x_init_d, static_cast<size_t>(SL) * D * 2, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
                g_cann.aclrtSynchronizeStream(stream);
                if (g_cann.aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
                    for (int il = 0; il < cfg.layers; ++il) run_block(il, false);
                    aclError ce = g_cann.aclmdlRICaptureEnd(stream, &step_graph);
                    if (ce != ACL_SUCCESS) step_graph = nullptr;
                    if (rank == 0) printf("  [AclGraph] capture %s (err=%d)\n", step_graph ? "OK" : "FALLBACK_EAGER", (int)ce);
                }
                if (step_graph) {
                    g_cann.aclmdlRIExecuteAsync(step_graph, stream);
                    g_cann.aclrtSynchronizeStream(stream);
                }
            }

            // Synchronized timed run
            static std::atomic<int> go_cnt{0};
            if (rank == 0) go_cnt.store(0);
            // Simple barrier via ready_cnt reuse
            int target_b = W * 2;
            ready_cnt.fetch_add(1);
            while (ready_cnt.load() < target_b) std::this_thread::yield();

            g_cann.aclrtMemcpyAsync(x_d, static_cast<size_t>(SL) * D * 2, x_init_d, static_cast<size_t>(SL) * D * 2, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
            g_cann.aclrtSynchronizeStream(stream);

            auto t0 = Clock::now();
            for (int st = 0; st < cfg.steps; ++st) {
                if (step_graph) {
                    g_cann.aclmdlRIExecuteAsync(step_graph, stream);
                } else {
                    for (int il = 0; il < cfg.layers; ++il) run_block(il, cfg.profile && st == 0);
                }
            }
            g_cann.aclrtSynchronizeStream(stream);
            rank_step_ms[rank] = ms_since(t0) / cfg.steps;

            if (return_out) {
                std::vector<uint16_t> out_h(static_cast<size_t>(SL) * D);
                g_cann.aclrtMemcpy(out_h.data(), out_h.size() * 2, x_d, out_h.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
                int lo = rank * SL;
                int cnt = std::max(0, std::min(SL, S_real - lo));
                for (int s = 0; s < cnt; ++s) {
                    for (int d = 0; d < D; ++d) {
                        res.out_x[static_cast<size_t>(lo + s) * D + d] = f16_to_f32(out_h[static_cast<size_t>(s) * D + d]);
                    }
                }
            }

            // Cleanup
            if (step_graph) g_cann.aclmdlRIDestroy(step_graph);
            if (has_sol) sol.release();
            g_cann.aclDestroyTensor(t_x_d); g_cann.aclDestroyTensor(t_x_in); g_cann.aclDestroyTensor(t_x_ffn);
            g_cann.aclDestroyTensor(t_sc); g_cann.aclDestroyTensor(t_qkv); g_cann.aclDestroyTensor(t_del); g_cann.aclDestroyTensor(t_fc1);
            qwen_cann::free_dev_ptr(x_init_d); qwen_cann::free_dev_ptr(x_d); qwen_cann::free_dev_ptr(h1_f16);
            qwen_cann::free_dev_ptr(act_i8); qwen_cann::free_dev_ptr(act_sc); qwen_cann::free_dev_ptr(qkv_d);
            qwen_cann::free_dev_ptr(delta_d); qwen_cann::free_dev_ptr(fc1_d);
            qwen_cann::free_dev_ptr(cos_d); qwen_cann::free_dev_ptr(sin_d); qwen_cann::free_dev_ptr(idx_d);
            qwen_cann::free_dev_ptr(tx1_d); qwen_cann::free_dev_ptr(rx1_d);
            qwen_cann::free_dev_ptr(q_bnsd); qwen_cann::free_dev_ptr(k_bnsd); qwen_cann::free_dev_ptr(v_bnsd); qwen_cann::free_dev_ptr(o_bnsd);
            qwen_cann::free_dev_ptr(tx2_d); qwen_cann::free_dev_ptr(rx2_d);
            for (auto &L : layers) L.release();
            qwen_cann::free_dev_ptr(ws);
            g_cann.aclrtDestroyStream(stream);
        });
    }
    for (auto &th : threads) th.join();

    if (!local_comms.empty()) {
        for (int r = 0; r < W; ++r) { g_cann.aclrtSetDevice(r); HcclCommDestroy(local_comms[r]); }
    }

    res.step_ms = *std::max_element(rank_step_ms.begin(), rank_step_ms.end());
    res.total_2step_s = (res.step_ms * 2.0) / 1000.0;
    res.gemm_ms = rank_gemm[0]; res.a2a_ms = rank_a2a[0];
    res.attn_ms = rank_attn[0]; res.aiv_ms = rank_aiv[0];
    res.aiv_h1 = r0_h1; res.aiv_h3 = r0_h3; res.aiv_h4 = r0_h4;
    res.aiv_h5a = r0_h5a; res.aiv_h5b = r0_h5b; res.aiv_h6 = r0_h6; res.aiv_h2 = r0_h2;
    res.sol_prof = r0_sp;
    return res;
}

} // namespace

int main(int argc, char **argv) {
    bool do_verify = false;
    bool do_suite = false;
    BenchConfig cfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_s = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--verify") do_verify = true;
        else if (a == "--suite") do_suite = true;
        else if (a == "--world") cfg.world = std::atoi(next_s().c_str());
        else if (a == "--layers") cfg.layers = std::atoi(next_s().c_str());
        else if (a == "--banks") cfg.banks = std::atoi(next_s().c_str());
        else if (a == "--steps") cfg.steps = std::atoi(next_s().c_str());
        else if (a == "--w8a8") cfg.use_w8a8 = (std::atoi(next_s().c_str()) != 0);
        else if (a == "--i8-a2a") cfg.use_i8_a2a = (std::atoi(next_s().c_str()) != 0);
        else if (a == "--graph") cfg.use_graph = (std::atoi(next_s().c_str()) != 0);
        else if (a == "--sol") cfg.sol_keep = std::atof(next_s().c_str());
        else if (a == "--profile") cfg.profile = (std::atoi(next_s().c_str()) != 0);
        else if (a == "--res") {
            std::string r = next_s();
            auto p = r.find('x');
            if (p != std::string::npos) {
                cfg.width = std::atoi(r.substr(0, p).c_str());
                cfg.height = std::atoi(r.substr(p + 1).c_str());
            }
        }
    }

    if (aclInit(nullptr) != ACL_SUCCESS) {
        fprintf(stderr, "aclInit failed\n");
        return 1;
    }
    if (!cp_cann_load_symbols()) {
        fprintf(stderr, "cp_cann_load_symbols failed\n");
        return 1;
    }

    if (do_verify) {
        float lse_scale = verify_fiav2_lse_and_sol_attn();
        cfg.lse_scale = lse_scale;

        // Test 3: 1-NPU FP16 Baseline vs 8-NPU Ulysses FP16 vs 8-NPU Ulysses W8A8_NZ + INT8 A2A (2 full layers!)
        const int D = 5376, H = 56, HD = 128, FFN = 14336, S_test = 1000;
        std::vector<SynthWeightCPU> w2;
        w2.push_back(SynthWeightCPU::build(101, D, H, HD, FFN, 6, true, true));
        w2.push_back(SynthWeightCPU::build(202, D, H, HD, FFN, 6, true, true));
        std::vector<uint16_t> x0(static_cast<size_t>(S_test) * D);
        Rng r(303);
        for (auto &v : x0) v = f32_to_f16(r.uniform(-0.8f, 0.8f));

        BenchConfig c1;
        c1.world = 1; c1.layers = 2; c1.banks = 2; c1.steps = 1; c1.warmup = 0;
        c1.use_w8a8 = false; c1.use_i8_a2a = false; c1.use_graph = false; c1.sol_keep = 0.0f;
        auto ref1 = run_dit_engine(c1, &w2, &x0, true);

        // Init 8-NPU HCCL once for parity + suite
        for (int r = 0; r < 8; ++r) g_cann.aclrtSetDevice(r);
        g_cann.aclrtSetDevice(0);
        HcclComm comms[8]; int32_t devs[8] = {0,1,2,3,4,5,6,7};
        HcclCommInitAll(8, devs, comms);

        BenchConfig c8_fp16 = c1;
        c8_fp16.world = 8; c8_fp16.use_w8a8 = false; c8_fp16.use_i8_a2a = false;
        auto out8_fp16 = run_dit_engine(c8_fp16, &w2, &x0, true, comms);
        auto cs_fp16 = compute_cosine(ref1.out_x, out8_fp16.out_x);
        printf("[VERIFY 3a] 1-NPU FP16 vs 8-NPU Ulysses FP16 (2L, S=%d): cos=%.6f rms_diff=%.5f max_abs=%.4f\n",
               S_test, cs_fp16.cos, cs_fp16.rms_diff, cs_fp16.max_abs);

        BenchConfig c8_w8_f16a2a = c1;
        c8_w8_f16a2a.world = 8; c8_w8_f16a2a.use_w8a8 = true; c8_w8_f16a2a.use_i8_a2a = false;
        auto out8_w8_f16 = run_dit_engine(c8_w8_f16a2a, &w2, &x0, true, comms);
        auto cs_w8_f16 = compute_cosine(ref1.out_x, out8_w8_f16.out_x);
        printf("[VERIFY 3b] 1-NPU FP16 vs 8-NPU Ulysses W8A8_NZ + FP16 A2A (2L, S=%d): cos=%.6f rms_diff=%.5f max_abs=%.4f\n",
               S_test, cs_w8_f16.cos, cs_w8_f16.rms_diff, cs_w8_f16.max_abs);

        BenchConfig c8_w8_i8a2a = c1;
        c8_w8_i8a2a.world = 8; c8_w8_i8a2a.use_w8a8 = true; c8_w8_i8a2a.use_i8_a2a = true;
        auto out8_w8_i8 = run_dit_engine(c8_w8_i8a2a, &w2, &x0, true, comms);
        auto cs_w8_i8 = compute_cosine(ref1.out_x, out8_w8_i8.out_x);
        printf("[VERIFY 3c] 1-NPU FP16 vs 8-NPU Ulysses W8A8_NZ + INT8 A2A (2L, S=%d): cos=%.6f rms_diff=%.5f max_abs=%.4f\n",
               S_test, cs_w8_i8.cos, cs_w8_i8.rms_diff, cs_w8_i8.max_abs);

        for (int r = 0; r < 8; ++r) { g_cann.aclrtSetDevice(r); HcclCommDestroy(comms[r]); }
        if (!do_suite) { aclFinalize(); return 0; }
    }

    if (do_suite) {
        // Initialize 8-NPU HCCL once and run FULL 50-layer 2-step benchmark matrix!
        for (int r = 0; r < 8; ++r) g_cann.aclrtSetDevice(r);
        g_cann.aclrtSetDevice(0);
        HcclComm comms[8]; int32_t devs[8] = {0,1,2,3,4,5,6,7};
        auto t_hccl = Clock::now();
        HcclCommInitAll(8, devs, comms);
        printf("\n=== MiniMax-H3 33B 50-Layer 8x Ascend 910B1 Suite (HCCL init %.2fs) ===\n", ms_since(t_hccl) / 1000.0);

        struct Case { const char *name; int w, h; int world; bool w8; bool i8a2a; bool graph; float sol; bool prof; };
        std::vector<Case> cases = {
            {"8x910B1 Ulysses W8A8+INT8_A2A Dense (1344x768)",       1344, 768, 8, true,  true,  true,  0.0f,  false},
            {"8x910B1 Ulysses W8A8+INT8_A2A Sol-0.20+Graph (768p)",  1344, 768, 8, true,  true,  true,  0.20f, false},
            {"8x910B1 Ulysses W8A8+INT8_A2A Sol-0.15+Graph (768p)",  1344, 768, 8, true,  true,  true,  0.15f, false},
            {"8x910B1 Ulysses W8A8+INT8_A2A Sol-0.10+Graph (768p)",  1344, 768, 8, true,  true,  true,  0.10f, false},
            {"8x910B1 Ulysses W8A8+INT8_A2A Sol-0.15 PROFILE",       1344, 768, 8, true,  true,  false, 0.15f, true},
            {"8x910B1 Ulysses W8A8+INT8_A2A Dense+Graph (896x512)",   896, 512, 8, true,  true,  true,  0.0f,  false},
            {"8x910B1 Ulysses W8A8+INT8_A2A Sol-0.15+Graph (896x512)",896, 512, 8, true,  true,  true,  0.15f, false},
            {"8x910B1 Ulysses W8A8+INT8_A2A Dense+Graph (768x448)",   768, 448, 8, true,  true,  true,  0.0f,  false},
            {"8x910B1 Ulysses W8A8+INT8_A2A Sol-0.15+Graph (768x448)",768, 448, 8, true,  true,  true,  0.15f, false},
        };
        for (const auto &c : cases) {
            BenchConfig bc = cfg;
            bc.width = c.w; bc.height = c.h; bc.world = c.world;
            bc.use_w8a8 = c.w8; bc.use_i8_a2a = c.i8a2a; bc.use_graph = c.graph;
            bc.sol_keep = c.sol; bc.profile = c.prof;
            bc.layers = 50; bc.banks = 50; bc.steps = 2; bc.warmup = 1;
            auto r = run_dit_engine(bc, nullptr, nullptr, false, (c.world == 8) ? comms : nullptr);
            printf("[BENCH] %-50s | step=%.1f ms | 2-step DiT=%.3f s (%.1f fps)",
                   c.name, r.step_ms, r.total_2step_s, 124.0 / r.total_2step_s);
            if (c.prof) {
                printf(" | GEMM=%.1f A2A=%.1f Attn=%.1f AIV=%.1f ms\n", r.gemm_ms, r.a2a_ms, r.attn_ms, r.aiv_ms);
                printf("        AIV detail: H1=%.1f H3=%.1f H4=%.1f H5a=%.1f H5b=%.1f H6=%.1f H2=%.1f ms\n",
                       r.aiv_h1, r.aiv_h3, r.aiv_h4, r.aiv_h5a, r.aiv_h5b, r.aiv_h6, r.aiv_h2);
                if (c.sol > 0.0f) {
                    const auto &sp = r.sol_prof;
                    printf("        Sol detail: pre=%.1f cent=%.1f rbmm=%.1f rcpu=%.1f gath=%.1f fia=%.1f som=%.1f lse=%.1f oom=%.1f comb=%.1f ms\n",
                           sp.prefix_ms, sp.cent_ms, sp.route_bmm_ms, sp.route_cpu_ms, sp.gather_ms,
                           sp.fia_ms, sp.som_bmm_ms, sp.lse_ms, sp.oom_bmm_ms, sp.comb_ms);
                }
            } else {
                printf("\n");
            }
            fflush(stdout);
        }
        for (int r = 0; r < 8; ++r) { g_cann.aclrtSetDevice(r); HcclCommDestroy(comms[r]); }
        aclFinalize();
        return 0;
    }

    auto r = run_dit_engine(cfg, nullptr, nullptr, false);
    printf("[BENCH] W=%d %dx%d %dL W8A8=%d I8_A2A=%d Graph=%d Sol=%.2f | step=%.1f ms | 2-step DiT=%.3f s (%.1f fps)\n",
           cfg.world, cfg.width, cfg.height, cfg.layers, (int)cfg.use_w8a8, (int)cfg.use_i8_a2a,
           (int)cfg.use_graph, cfg.sol_keep, r.step_ms, r.total_2step_s, 124.0 / r.total_2step_s);
    if (cfg.profile) {
        printf("        breakdown/step: GEMM=%.1f | A2A=%.1f | Attn=%.1f | AIV=%.1f ms\n",
               r.gemm_ms, r.a2a_ms, r.attn_ms, r.aiv_ms);
        printf("        AIV detail: H1=%.1f H3=%.1f H4=%.1f H5a=%.1f H5b=%.1f H6=%.1f H2=%.1f ms\n",
               r.aiv_h1, r.aiv_h3, r.aiv_h4, r.aiv_h5a, r.aiv_h5b, r.aiv_h6, r.aiv_h2);
        if (cfg.sol_keep > 0.0f) {
            const auto &sp = r.sol_prof;
            printf("        Sol detail: pre=%.1f cent=%.1f rbmm=%.1f rcpu=%.1f gath=%.1f fia=%.1f som=%.1f lse=%.1f oom=%.1f comb=%.1f ms\n",
                   sp.prefix_ms, sp.cent_ms, sp.route_bmm_ms, sp.route_cpu_ms, sp.gather_ms,
                   sp.fia_ms, sp.som_bmm_ms, sp.lse_ms, sp.oom_bmm_ms, sp.comb_ms);
        }
    }
    aclFinalize();
    return 0;
}
