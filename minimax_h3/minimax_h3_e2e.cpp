// =============================================================================
// MiniMax-H3 (33B Joint Video + 32 kHz Stereo Audio)
// 100% REAL-WEIGHT Native CANN 9.3 8x Ascend 910B End-to-End Pipeline!
//
// Combines ALL verified components:
//   Phase 1: Qwen3-VL-32B (50L TP=8 on 8x 910B) OR --text-embeds safetensors
//   Phase 2: 33B MiniMax-H3 DiT (50L Ulysses SP=8 W8A8_NZ + pi-H3 Algebraic LoRA
//            Folding + Pruned Rank-8 AdaLN + INT8 A2A + Dual-FIAv2 Sol-Attn +
//            Single 50-Layer AclGraph!)
//   Phase 3: Real-Weight 8L TP=8+SP=8 SolH3DWDHead (+ Lanczos-3+CAS 2x SR) +
//            Real-Weight BigVGAN 32 kHz Stereo AudioVAE (51.1x RT AclGraph) +
//            ffmpeg MP4 + 4x2 Storyboard PNG!
// =============================================================================

#include "h3_aiv_runtime.h"
#include "h3_cpu_linear.h"
#include "h3_cpu_weights.h"
#include "h3_quant_cache.h"
#include "h3_device_quant.h"
#include "h3_dit_upload.h"
#include "h3_audio_vae_engine.h"
#include "h3_dec_runtime.h"
#include "h3_dwd_engine.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "h3_lanczos_sr.h"
#include "h3_packing.h"
#include "h3_text_encoder.h"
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
#include <cerrno>
#include <sys/stat.h>
#include <fstream>
#include <future>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::high_resolution_clock;
inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline uint16_t f32_to_f16(float f) { return h3::SolDwdEngine::f32_to_f16(f); }
inline float    f16_to_f32(uint16_t h) { return h3::SolDwdEngine::f16_to_f32(h); }
inline uint16_t f32_to_bf16(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    u += 0x7FFFU + ((u >> 16) & 1U);
    return static_cast<uint16_t>(u >> 16);
}
inline float bf16_to_f32(uint16_t b) { return qimg21::bf16_to_f32(b); }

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
    int64_t s[3] = {b, c, r}, st[3] = {r * c, 1, c}, stor[1] = {b * r * c};
    return g_cann.aclCreateTensor(s, 3, dt, st, 0, ACL_FORMAT_ND, stor, 1, p);
}
inline aclTensor *mk_t4d(void *p, int64_t d0, int64_t d1, int64_t d2, int64_t d3, aclDataType dt) {
    int64_t s[4] = {d0, d1, d2, d3}, st[4] = {d1 * d2 * d3, d2 * d3, d3, 1};
    return g_cann.aclCreateTensor(s, 4, dt, st, 0, ACL_FORMAT_ND, s, 4, p);
}

void alloc_dev(void *&p, size_t sz) {
    aclError e = g_cann.aclrtMalloc(&p, std::max<size_t>(sz, 64), ACL_MEM_MALLOC_HUGE_FIRST);
    if (e != ACL_SUCCESS) { fprintf(stderr, "aclrtMalloc(%zu) failed: %d\n", sz, (int)e); std::exit(1); }
}
void upload_dev(void *&p, const void *h, size_t sz) {
    alloc_dev(p, sz);
    if (g_cann.aclrtMemcpy(p, sz, h, sz, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        fprintf(stderr, "H3 host upload of %zu bytes failed\n", sz);
        std::exit(1);
    }
}

void load_tensor_f32(const qimg21::SafetensorsDir &st, const std::string &name, std::vector<float> &out) {
    const auto *ti = st.info(name);
    if (!ti) { fprintf(stderr, "[MiniMaxH3] missing tensor: %s\n", name.c_str()); std::exit(1); }
    size_t n = 1; for (auto d : ti->shape) n *= static_cast<size_t>(d);
    out.resize(n);
    const uint8_t *p = st.raw_ptr(name);
    if (ti->dtype == "F32") {
        std::memcpy(out.data(), p, n * 4);
    } else if (ti->dtype == "BF16") {
        const uint16_t *u = reinterpret_cast<const uint16_t*>(p);
        #pragma omp parallel for schedule(static) if (n >= 65536)
        for (size_t i = 0; i < n; ++i) out[i] = qimg21::bf16_to_f32(u[i]);
    } else if (ti->dtype == "F16") {
        const uint16_t *u = reinterpret_cast<const uint16_t*>(p);
        #pragma omp parallel for schedule(static) if (n >= 65536)
        for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(u[i]);
    }
}

void swap_swiglu_halves(std::vector<float> &w, int64_t N, int64_t K) {
    const size_t half = static_cast<size_t>(N / 2) * K;
    std::vector<float> tmp(half);
    std::memcpy(tmp.data(), w.data(), half * 4);
    std::memcpy(w.data(), w.data() + half, half * 4);
    std::memcpy(w.data() + half, tmp.data(), half * 4);
}

// Quantize row-major FP32 [N, K] -> INT8 [K, N] + per-channel scale [N] on multi-core CPU
void quantize_nk_to_i8_kn(const std::vector<float> &w_nk, int64_t N, int64_t K,
                          std::vector<int8_t> &w_kn, std::vector<float> &sc) {
    h3::pack_int8(N, K, [&](int64_t row) { return w_nk.data() + row * K; }, w_kn, sc, true);
}

// Algebraic LoRA merge: W_nk [N, K] += B [N, R] @ A [R, K] in FP32!
void merge_lora_fp32(std::vector<float> &w_nk, const std::vector<float> &B_nr, const std::vector<float> &A_rk,
                     int64_t N, int64_t K, int64_t R) {
    #pragma omp parallel for schedule(static)
    for (int64_t n = 0; n < N; ++n) {
        float *wrow = &w_nk[static_cast<size_t>(n) * K];
        const float *brow = &B_nr[static_cast<size_t>(n) * R];
        for (int64_t r = 0; r < R; ++r) {
            float bv = brow[r];
            const float *arow = &A_rk[static_cast<size_t>(r) * K];
            for (int64_t k = 0; k < K; ++k) wrow[k] += bv * arow[k];
        }
    }
}

inline void run_bmm_f16(aclrtStream stream, void *&ws, size_t &ws_cap,
                        void *a, void *b, void *out, int64_t B, int64_t M, int64_t K, int64_t N, bool trans_b) {
    aclTensor *ta = mk_t3d(a, B, M, K, ACL_FLOAT16);
    aclTensor *tb = trans_b ? mk_t3d_t(b, B, N, K, ACL_FLOAT16) : mk_t3d(b, B, K, N, ACL_FLOAT16);
    aclTensor *tc = mk_t3d(out, B, M, N, ACL_FLOAT16);
    uint64_t w = 0; aclOpExecutor *ex = nullptr;
    g_cann.aclnnBatchMatMulGetWorkspaceSize(ta, tb, tc, 0, &w, &ex);
    qwen_cann::ensure_workspace(ws, ws_cap, w);
    g_cann.aclnnBatchMatMul(w > 0 ? ws : nullptr, w, ex, stream);
    g_cann.aclDestroyTensor(ta); g_cann.aclDestroyTensor(tb); g_cann.aclDestroyTensor(tc);
}

inline aclnnStatus run_fiav2_bnsd(aclrtStream stream, void *&ws, size_t &ws_cap,
                                  void *q, void *k, void *v, void *o, void *lse_f32,
                                  int64_t B, int64_t N, int64_t Sq, int64_t Sk, double scale) {
    char layout[5] = {'B', 'N', 'S', 'D', 0};
    aclTensor *tq = mk_t4d(q, B, N, Sq, 128, ACL_FLOAT16), *tk = mk_t4d(k, B, N, Sk, 128, ACL_FLOAT16);
    aclTensor *tv = mk_t4d(v, B, N, Sk, 128, ACL_FLOAT16), *to = mk_t4d(o, B, N, Sq, 128, ACL_FLOAT16);
    aclTensor *tlse = lse_f32 ? mk_t4d(lse_f32, B, N, Sq, 1, ACL_FLOAT) : nullptr;
    aclTensorList *kl = g_cann.aclCreateTensorList(&tk, 1), *vl = g_cann.aclCreateTensorList(&tv, 1);
    uint64_t w = 0; aclOpExecutor *ex = nullptr;
    aclnnStatus st = g_cann.aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
        tq, kl, vl, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        N, scale, 2147483647, 2147483647, layout, N, 0, 1, 0, 0, (lse_f32 != nullptr), 0, 0, to, tlse, &w, &ex);
    if (st == 0) { qwen_cann::ensure_workspace(ws, ws_cap, w); st = g_cann.aclnnFusedInferAttentionScoreV2(w > 0 ? ws : nullptr, w, ex, stream); }
    g_cann.aclDestroyTensorList(kl); g_cann.aclDestroyTensorList(vl);
    g_cann.aclDestroyTensor(tq); g_cann.aclDestroyTensor(to);
    if (tlse) g_cann.aclDestroyTensor(tlse);
    return st;
}

using h3::cpu_linear_f32;

void cpu_rmsnorm_f32(const std::vector<float> &x, const std::vector<float> &w, int M, int D, float eps, std::vector<float> &out) {
    out.resize(static_cast<size_t>(M) * D);
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const float *xp = &x[static_cast<size_t>(m) * D];
        double sq = 0; for (int d = 0; d < D; ++d) sq += static_cast<double>(xp[d]) * xp[d];
        float inv = static_cast<float>(1.0 / std::sqrt(sq / D + eps));
        float *op = &out[static_cast<size_t>(m) * D];
        for (int d = 0; d < D; ++d) op[d] = xp[d] * inv * w[d];
    }
}

// Two-layer TokenRefiner runs once per prompt on the CPU.
std::vector<float> run_token_refiner_f32(const qimg21::SafetensorsDir &st, const std::vector<float> &text_embeds, int L) {
    constexpr int D = 5376, H = 56, HD = 128, FFN = 14336;
    constexpr float EPS = 1.0e-5f;
    std::vector<float> cw, cb, x;
    load_tensor_f32(st, "context_embedder.weight", cw);
    load_tensor_f32(st, "context_embedder.bias", cb);
    cpu_linear_f32(text_embeds, cw, &cb, L, 5120, D, x);

    for (int il = 0; il < 2; ++il) {
        std::string p = "token_refiner.refiner_blocks." + std::to_string(il) + ".";
        std::vector<float> n1, n2, nq, nk, wq, wk, wv, wo, w1, w2;
        load_tensor_f32(st, p + "norm1.weight", n1);
        load_tensor_f32(st, p + "norm2.weight", n2);
        load_tensor_f32(st, p + "attn.norm_q.weight", nq);
        load_tensor_f32(st, p + "attn.norm_k.weight", nk);
        load_tensor_f32(st, p + "attn.to_q.weight", wq);
        load_tensor_f32(st, p + "attn.to_k.weight", wk);
        load_tensor_f32(st, p + "attn.to_v.weight", wv);
        load_tensor_f32(st, p + "attn.to_out.0.weight", wo);
        load_tensor_f32(st, p + "ff.net.0.proj.weight", w1);
        swap_swiglu_halves(w1, 2 * FFN, D);
        load_tensor_f32(st, p + "ff.net.2.weight", w2);

        std::vector<float> h1, q, k, v, ao(L * H * HD, 0.0f), o;
        cpu_rmsnorm_f32(x, n1, L, D, EPS, h1);
        cpu_linear_f32(h1, wq, nullptr, L, D, H * HD, q);
        cpu_linear_f32(h1, wk, nullptr, L, D, H * HD, k);
        cpu_linear_f32(h1, wv, nullptr, L, D, H * HD, v);
        cpu_rmsnorm_f32(q, nq, L * H, HD, EPS, q);
        cpu_rmsnorm_f32(k, nk, L * H, HD, EPS, k);

        const float sc = 1.0f / std::sqrt(static_cast<float>(HD));
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < L; ++t) {
            for (int h = 0; h < H; ++h) {
                const float *qp = &q[(t * H + h) * HD];
                std::vector<float> s(L); float mx = -1e30f;
                for (int j = 0; j < L; ++j) {
                    const float *kp = &k[(j * H + h) * HD];
                    float dot = 0; for (int d = 0; d < HD; ++d) dot += qp[d] * kp[d];
                    s[j] = dot * sc; if (s[j] > mx) mx = s[j];
                }
                float sum = 0; for (int j = 0; j < L; ++j) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
                float *dp = &ao[(t * H + h) * HD];
                for (int j = 0; j < L; ++j) {
                    float w = s[j] / sum;
                    const float *vp = &v[(j * H + h) * HD];
                    for (int d = 0; d < HD; ++d) dp[d] += w * vp[d];
                }
            }
        }
        cpu_linear_f32(ao, wo, nullptr, L, H * HD, D, o);
        for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];

        std::vector<float> h2, fc1, swi(L * FFN), mlp;
        cpu_rmsnorm_f32(x, n2, L, D, EPS, h2);
        cpu_linear_f32(h2, w1, nullptr, L, D, 2 * FFN, fc1);
        for (int t = 0; t < L; ++t) {
            for (int f = 0; f < FFN; ++f) {
                float g = fc1[t * 2 * FFN + f];
                float u = fc1[t * 2 * FFN + FFN + f];
                swi[t * FFN + f] = (g / (1.0f + std::exp(-g))) * u;
            }
        }
        cpu_linear_f32(swi, w2, nullptr, L, FFN, D, mlp);
        for (size_t i = 0; i < x.size(); ++i) x[i] += mlp[i];
    }
    std::vector<float> fn, out;
    load_tensor_f32(st, "token_refiner.final_norm.weight", fn);
    cpu_rmsnorm_f32(x, fn, L, D, EPS, out);
    return out;
}

// Dual-FIAv2 Sol-Attn Context (exact V4 engine!)
struct SolCtx {
    int S_real = 0, prefix = 0, bq = 0, bk = 64, nb_q = 0, nb_k = 0, nb_k_pad = 0;
    int k_top = 0, n_omit = 0, n_omit_full = 0, top_str = 0, omit_str = 0, HL = 0, tail_blk = -1;
    float log_tail = 0.0f;
    void *kc_dev = nullptr, *vc_dev = nullptr, *qbar_dev = nullptr, *route_dev = nullptr, *boost_dev = nullptr;
    void *top_idx_dev = nullptr, *omit_idx_dev = nullptr, *q_chunk_dev = nullptr;
    void *k_ex_dev = nullptr, *v_ex_dev = nullptr, *kc_om_dev = nullptr, *vc_om_dev = nullptr;
    void *o_ex_dev = nullptr, *lse_ex_dev = nullptr, *o_om_dev = nullptr, *lse_om_dev = nullptr;

    void init(int s_real, int pre, int bq_v, int hl, float keep_frac) {
        S_real = s_real; prefix = pre; bq = bq_v; HL = hl; bk = 64;
        int sv = S_real - prefix;
        nb_q = (sv + bq - 1) / bq;
        nb_k = (S_real + bk - 1) / bk;
        nb_k_pad = (nb_k + 63) & ~63;
        int sink_blocks = (prefix + bk - 1) / bk;
        int max_full = S_real / bk;
        bool has_tail = (S_real % bk) != 0;
        tail_blk = has_tail ? (nb_k - 1) : -1;
        log_tail = has_tail ? std::log(static_cast<float>(S_real % bk)) : 0.0f;
        k_top = std::min(std::max(sink_blocks + 8, static_cast<int>(std::ceil(nb_k * keep_frac))), std::max(1, max_full));
        n_omit = nb_k - k_top;
        n_omit_full = n_omit - (has_tail ? 1 : 0);
        top_str = (k_top + 7) & ~7;
        omit_str = std::max(8, (n_omit + 7) & ~7);

        auto boost_raw = h3::build_sol_boost(S_real, prefix, nb_q, nb_k, bq, bk, true);
        std::vector<float> boost_pad(static_cast<size_t>(nb_q) * nb_k_pad, -2.0e30f);
        for (int qi = 0; qi < nb_q; ++qi)
            std::memcpy(&boost_pad[static_cast<size_t>(qi) * nb_k_pad], &boost_raw[static_cast<size_t>(qi) * nb_k], static_cast<size_t>(nb_k) * 4);

        const size_t hc = static_cast<size_t>(HL) * nb_q;
        alloc_dev(kc_dev,   static_cast<size_t>(HL) * nb_k_pad * 256);
        alloc_dev(vc_dev,   static_cast<size_t>(HL) * nb_k_pad * 256);
        aclrtMemset(kc_dev, static_cast<size_t>(HL) * nb_k_pad * 256, 0, static_cast<size_t>(HL) * nb_k_pad * 256);
        aclrtMemset(vc_dev, static_cast<size_t>(HL) * nb_k_pad * 256, 0, static_cast<size_t>(HL) * nb_k_pad * 256);
        alloc_dev(qbar_dev, static_cast<size_t>(HL) * nb_q * 256);
        alloc_dev(route_dev, static_cast<size_t>(HL) * nb_q * nb_k_pad * 2);
        upload_dev(boost_dev, boost_pad.data(), boost_pad.size() * 4);
        alloc_dev(top_idx_dev,  hc * top_str * 4);
        alloc_dev(omit_idx_dev, hc * omit_str * 4);
        alloc_dev(q_chunk_dev,  std::max(hc * bq, static_cast<size_t>(HL) * std::max(1, prefix)) * 256);
        alloc_dev(k_ex_dev,     hc * k_top * bk * 256);
        alloc_dev(v_ex_dev,     hc * k_top * bk * 256);
        alloc_dev(kc_om_dev,    hc * std::max(1, n_omit_full) * 256);
        alloc_dev(vc_om_dev,    hc * std::max(1, n_omit_full) * 256);
        alloc_dev(o_ex_dev,     std::max(hc * bq, static_cast<size_t>(HL) * std::max(1, prefix)) * 256);
        alloc_dev(lse_ex_dev,   hc * ((bq + 7) & ~7) * 4);
        alloc_dev(o_om_dev,     hc * bq * 256);
        alloc_dev(lse_om_dev,   hc * ((bq + 7) & ~7) * 4);
    }

    void release() {
        for (void *p : {kc_dev, vc_dev, qbar_dev, route_dev, boost_dev, top_idx_dev, omit_idx_dev, q_chunk_dev,
                        k_ex_dev, v_ex_dev, kc_om_dev, vc_om_dev, o_ex_dev, lse_ex_dev, o_om_dev, lse_om_dev})
            qwen_cann::free_dev_ptr(p);
    }

    void forward(h3::H3AivRuntime &aiv, aclrtStream stream, void *&ws, size_t &ws_cap,
                 void *q_bnsd, void *k_bnsd, void *v_bnsd, void *o_bnsd, double attn_scale) {
        const float fscale = static_cast<float>(attn_scale);
        if (prefix > 0) {
            aiv.launch_sol_slice_bnsd(stream, q_bnsd, q_chunk_dev, HL, S_real, 0, prefix, 0, prefix, prefix);
            run_fiav2_bnsd(stream, ws, ws_cap, q_chunk_dev, k_bnsd, v_bnsd, o_ex_dev, nullptr, 1, HL, prefix, S_real, attn_scale);
            aiv.launch_sol_slice_bnsd(stream, o_ex_dev, o_bnsd, HL, prefix, 0, S_real, 0, prefix, prefix);
        }
        aiv.launch_sol_centroids_bnsd(stream, k_bnsd, kc_dev, S_real, 0, bk, nb_k_pad, HL);
        aiv.launch_sol_centroids_bnsd(stream, v_bnsd, vc_dev, S_real, 0, bk, nb_k_pad, HL);
        aiv.launch_sol_centroids_bnsd(stream, q_bnsd, qbar_dev, S_real, prefix, bq, nb_q, HL);
        run_bmm_f16(stream, ws, ws_cap, qbar_dev, kc_dev, route_dev, HL, nb_q, 128, nb_k_pad, true);
        aiv.launch_sol_route_topk(stream, route_dev, boost_dev, top_idx_dev, omit_idx_dev,
                                  HL, nb_q, nb_k, nb_k_pad, k_top, n_omit, fscale);
        const int total_hc = HL * nb_q, valid_toks = S_real - prefix;
        aiv.launch_sol_slice_bnsd(stream, q_bnsd, q_chunk_dev, HL, S_real, prefix, nb_q * bq, 0, valid_toks, nb_q * bq);
        aiv.launch_sol_gather_kv_bnsd(stream, k_bnsd, v_bnsd, kc_dev, vc_dev, top_idx_dev, omit_idx_dev, nullptr,
                                      k_ex_dev, v_ex_dev, kc_om_dev, vc_om_dev, nullptr,
                                      S_real, HL, nb_q, k_top, n_omit_full, omit_str, nb_k_pad);
        run_fiav2_bnsd(stream, ws, ws_cap, q_chunk_dev, k_ex_dev, v_ex_dev, o_ex_dev,
                       (n_omit > 0) ? lse_ex_dev : nullptr, total_hc, 1, bq, k_top * bk, attn_scale);
        if (n_omit > 0) {
            if (n_omit_full > 0)
                run_fiav2_bnsd(stream, ws, ws_cap, q_chunk_dev, kc_om_dev, vc_om_dev, o_om_dev, lse_om_dev,
                               total_hc, 1, bq, n_omit_full, attn_scale);
            aiv.launch_sol_merge_two_lse(stream, q_chunk_dev, kc_dev, vc_dev, o_ex_dev, lse_ex_dev, o_om_dev, lse_om_dev, o_bnsd,
                                         HL, nb_q, bq, prefix, S_real, nb_k_pad, tail_blk, (n_omit_full > 0), fscale, log_tail);
        } else {
            aiv.launch_sol_slice_bnsd(stream, o_ex_dev, o_bnsd, HL, nb_q * bq, 0, S_real, prefix, valid_toks, valid_toks);
        }
    }
};

struct BlockDev {
    void *norm1 = nullptr, *norm2 = nullptr, *qn = nullptr, *kn = nullptr;
    void *sh1 = nullptr, *sc1 = nullptr, *g1 = nullptr, *sh2 = nullptr, *sc2 = nullptr, *g2 = nullptr;
    qwen_cann::W8A8Weight qkv, out, fc1, fc2;
    void *parameters = nullptr;

    // All ten parameter vectors live as long as this transformer block.
    // Keep 512-byte offsets so each view has the same DMA alignment.
    void upload_parameters(const h3::BlockCPUQuant &source) {
        std::vector<uint16_t> packed;
        const auto parts = {&source.norm1, &source.norm2, &source.qn, &source.kn,
                            &source.sh1, &source.sc1, &source.g1, &source.sh2, &source.sc2, &source.g2};
        auto padded = [](size_t size) { return (size + 255) & ~size_t(255); };
        size_t total = 0;
        for (auto *part : parts) total += padded(part->size());
        packed.reserve(total);
        for (auto *part : parts) {
            packed.insert(packed.end(), part->begin(), part->end());
            packed.resize(padded(packed.size()));
        }
        upload_dev(parameters, packed.data(), packed.size() * sizeof(uint16_t));
        auto *p = static_cast<uint16_t *>(parameters);
        auto it = parts.begin();
        for (auto **view : {&norm1, &norm2, &qn, &kn, &sh1, &sc1, &g1, &sh2, &sc2, &g2}) {
            *view = p;
            p += padded((*it++)->size());
        }
    }

    void release() {
        qwen_cann::free_dev_ptr(parameters);
        qkv.release(); out.release(); fc1.release(); fc2.release();
    }
};

} // namespace

int main(int argc, char **argv) {
    std::string model_dir = "/data/models/MiniMax-H3";
    std::string out_dir   = "/tmp/h3_e2e_out";
    std::string text_embeds_path;
    std::string save_text_embeds_path;
    std::string load_text_embeds_path;
    std::string quant_cache_path;
    std::string input_ids_csv;
    bool trace_layers = false;
    int width = 1344, height = 768, upscale_w = 0, upscale_h = 0;
    double seconds = 5.0;
    int steps = 2;
    float sol_keep = 0.15f;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--width" && i + 1 < argc) width = std::atoi(argv[++i]);
        else if (a == "--height" && i + 1 < argc) height = std::atoi(argv[++i]);
        else if (a == "--upscale-w" && i + 1 < argc) upscale_w = std::atoi(argv[++i]);
        else if (a == "--upscale-h" && i + 1 < argc) upscale_h = std::atoi(argv[++i]);
        else if (a == "--seconds" && i + 1 < argc) seconds = std::atof(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (a == "--sol-keep" && i + 1 < argc) sol_keep = std::atof(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--text-embeds" && i + 1 < argc) text_embeds_path = argv[++i];
        else if (a == "--save-text-embeds" && i + 1 < argc) save_text_embeds_path = argv[++i];
        else if (a == "--load-text-embeds" && i + 1 < argc) load_text_embeds_path = argv[++i];
        else if (a == "--quant-cache" && i + 1 < argc) quant_cache_path = argv[++i];
        else if (a == "--trace") trace_layers = true;
        else if (a == "--input-ids" && i + 1 < argc) input_ids_csv = argv[++i];
    }
    setvbuf(stdout, nullptr, _IONBF, 0);

    const int num_frames = h3::align_num_frames(static_cast<int>(std::llround(seconds * 24.0)));
    const int lf = h3::video_latent_num_frames(num_frames);
    const int lh = height / 16, lw = width / 16;
    const int la = h3::audio_latent_num_frames(num_frames);
    printf("=== MiniMax-H3 Real-Weight 8x910B E2E ===\n");
    printf("Resolution: %dx%d (SR -> %dx%d) | frames=%d (lf=%d lh=%d lw=%d la=%d) | steps=%d | sol_keep=%.2f\n",
           width, height, upscale_w ? upscale_w : width, upscale_h ? upscale_h : height,
           num_frames, lf, lh, lw, la, steps, sol_keep);

    constexpr int D = 5376, H = 56, HD = 128, FFN = 14336, NL = 50;
    std::vector<h3::BlockCPUQuant> blocks_cpu(NL);
    h3::QuantCache cache;
    // The map owns the borrowed matrices. Join mapping before touching
    // blocks_cpu, and finish the independent hints before unmapping.
    std::future<void> prefetch;
    std::future<bool> cached;
    if (!quant_cache_path.empty()) {
        cached = std::async(std::launch::async, [&] {
            if (!cache.load(quant_cache_path, blocks_cpu, D, H * HD, HD, FFN)) return false;
            prefetch = std::async(std::launch::async, [&cache] {
                cache.prefetch();
            });
            return true;
        });
    }

    aclInit(nullptr);
    cp_cann_load_symbols();
    g_cann.aclrtSetDevice(0);

    const int W = 8;
    int32_t devs[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<HcclComm> comms(W);
    auto th0 = Clock::now();
    if (HcclCommInitAll(W, devs, comms.data()) != HCCL_SUCCESS) { fprintf(stderr, "HcclCommInitAll failed\n"); return 1; }
    printf("[Init] 8x Ascend 910B HCCL init OK in %.2f s\n", ms_since(th0) / 1000.0);

    // =========================================================================
    // Phase 1: Text Embeddings (Qwen3-VL-32B 50L TP=8 OR pre-saved safetensors)
    // =========================================================================
    auto t_te0 = Clock::now();
    std::vector<float> text_embeds;
    int L_text = 0;
    if (!load_text_embeds_path.empty()) {
        std::ifstream ifs(load_text_embeds_path, std::ios::binary);
        if (!ifs) { fprintf(stderr, "open %s failed\n", load_text_embeds_path.c_str()); return 1; }
        ifs.read(reinterpret_cast<char*>(&L_text), 4);
        text_embeds.resize(static_cast<size_t>(L_text) * 5120);
        ifs.read(reinterpret_cast<char*>(text_embeds.data()), text_embeds.size() * 4);
        printf("[Phase 1] Loaded cached Qwen3-VL text_embeds [%d, 5120] from %s in %.1f ms\n",
               L_text, load_text_embeds_path.c_str(), ms_since(t_te0));
    } else if (!text_embeds_path.empty()) {
        qimg21::SafetensorsDir ts_dir;
        if (!ts_dir.open_dir(text_embeds_path)) { fprintf(stderr, "open %s failed\n", text_embeds_path.c_str()); return 1; }
        const auto *ti = ts_dir.info("text_embeds");
        if (!ti) { fprintf(stderr, "missing text_embeds key\n"); return 1; }
        L_text = static_cast<int>(ti->shape[0]);
        load_tensor_f32(ts_dir, "text_embeds", text_embeds);
        printf("[Phase 1] Loaded text_embeds [%d, 5120] from %s in %.1f ms\n", L_text, text_embeds_path.c_str(), ms_since(t_te0));
    } else {
        std::vector<int32_t> ids;
        std::stringstream ss(input_ids_csv);
        std::string tok;
        while (std::getline(ss, tok, ',')) if (!tok.empty()) ids.push_back(std::atoi(tok.c_str()));
        if (ids.empty()) { fprintf(stderr, "Provide --input-ids or --text-embeds!\n"); return 1; }
        L_text = static_cast<int>(ids.size());
        text_embeds = h3::encode_qwen3_vl_50l_tp(model_dir + "/text_encoder", ids, comms);
        printf("[Phase 1] Qwen3-VL-32B 50L TP=8 encoded %d tokens in %.2f s\n", L_text, ms_since(t_te0) / 1000.0);
        if (!save_text_embeds_path.empty()) {
            std::ofstream ofs(save_text_embeds_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(&L_text), 4);
            ofs.write(reinterpret_cast<const char*>(text_embeds.data()), text_embeds.size() * 4);
        }
    }

    // =========================================================================
    // Phase 2A: Load REAL MiniMax-H3 DiT + pi-H3 + folded_biases + TokenRefiner!
    // =========================================================================
    auto t_load0 = Clock::now();
    qimg21::SafetensorsDir st_base, st_pi, st_fb;
    if (!st_base.open_dir(model_dir + "/transformer") ||
        !st_pi.open_dir(model_dir + "/pi_h3_1_5_2step_dwd_adapter") ||
        !st_fb.open_dir(model_dir + "/pruned_adaln")) {
        fprintf(stderr, "Failed to open transformer / pi-H3 / folded_biases!\n"); return 1;
    }

    h3::PackedSequence layout = h3::PackedSequence::build(L_text, lf, lh, lw, la, 2, 2);
    const int SL = (((layout.seq_len + W - 1) / W + 63) / 64) * 64;
    const int S_pad = SL * W;
    std::vector<float> rope_cos_96, rope_sin_96;
    layout.build_rope(S_pad, rope_cos_96, rope_sin_96, 16, 10000.0);
    // Pre-pad & pre-sign RoPE to [S_pad, 128] for H3b_v3!
    std::vector<float> rope_cos_128(static_cast<size_t>(S_pad) * 128, 1.0f);
    std::vector<float> rope_sin_128(static_cast<size_t>(S_pad) * 128, 0.0f);
    for (int s = 0; s < S_pad; ++s) {
        std::memcpy(&rope_cos_128[static_cast<size_t>(s) * 128], &rope_cos_96[static_cast<size_t>(s) * 96], 96 * 4);
        for (int d = 0; d < 48; ++d) rope_sin_128[static_cast<size_t>(s) * 128 + d] = -rope_sin_96[static_cast<size_t>(s) * 96 + d];
        for (int d = 48; d < 96; ++d) rope_sin_128[static_cast<size_t>(s) * 128 + d] = rope_sin_96[static_cast<size_t>(s) * 96 + d];
    }

    // Build pi-Flow schedule & unique timestep table
    auto v_sched = h3::PiFlowScheduler::build(12.0f, steps);
    auto a_sched = h3::PiFlowScheduler::build(3.0f, steps);
    std::vector<float> ts;
    for (float v : v_sched.timesteps) if (std::find(ts.begin(), ts.end(), v) == ts.end()) ts.push_back(v);
    for (float a : a_sched.timesteps) if (std::find(ts.begin(), ts.end(), a) == ts.end()) ts.push_back(a);
    std::sort(ts.begin(), ts.end());
    const int T_uniq = static_cast<int>(ts.size());
    const int M_mod  = T_uniq * h3::MODALITY_NUM;

    // Evaluate pruned temb [T_uniq, 8] from time_embedder.table [1025, 8]
    std::vector<float> tbl; load_tensor_f32(st_fb, "time_embedder.table", tbl);
    std::vector<float> temb(T_uniq * 8), temb_silu(T_uniq * 8);
    for (int ti = 0; ti < T_uniq; ++ti) {
        float pos = std::max(0.0f, std::min(1.0f, ts[ti])) * 1024.0f;
        int lo = std::min(1023, static_cast<int>(std::floor(pos)));
        float frac = pos - lo;
        for (int r = 0; r < 8; ++r) {
            float v = tbl[lo * 8 + r] + (tbl[(lo + 1) * 8 + r] - tbl[lo * 8 + r]) * frac;
            temb[ti * 8 + r] = v;
            temb_silu[ti * 8 + r] = v / (1.0f + std::exp(-v));
        }
    }

    // Compute final_shift/scale & dwd_scale/shift!
    std::vector<float> fn_w, fn_b, fn_h, dwd_w, dwd_b, dwd_h;
    load_tensor_f32(st_pi, "norm_out.linear.weight", fn_w);
    load_tensor_f32(st_pi, "norm_out.linear.bias", fn_b);
    cpu_linear_f32(temb, fn_w, &fn_b, T_uniq, 8, 2 * D, fn_h);
    load_tensor_f32(st_pi, "dwd_norm_out.linear.weight", dwd_w);
    load_tensor_f32(st_pi, "dwd_norm_out.linear.bias", dwd_b);
    cpu_linear_f32(temb_silu, dwd_w, &dwd_b, T_uniq, 8, 2 * D, dwd_h);

    // Input/output projections & TokenRefiner
    std::vector<float> v_in_w, v_in_b, a_in_w, a_in_b, fn_norm_w, v_out_w, v_out_b, a_out_w, a_out_b;
    load_tensor_f32(st_base, "proj_in.weight", v_in_w);
    load_tensor_f32(st_base, "proj_in.bias",   v_in_b);
    load_tensor_f32(st_base, "audio_proj_in.weight", a_in_w);
    load_tensor_f32(st_base, "audio_proj_in.bias",   a_in_b);
    load_tensor_f32(st_pi, "norm_out.norm.weight", fn_norm_w);
    load_tensor_f32(st_pi, "proj_out.weight", v_out_w);
    load_tensor_f32(st_pi, "proj_out.bias",   v_out_b);
    load_tensor_f32(st_pi, "audio_proj_out.weight", a_out_w);
    load_tensor_f32(st_pi, "audio_proj_out.bias",   a_out_b);

    // Load the INT8 cache or quantize all 50 blocks.
    const bool loaded_qcache = cached.valid() && cached.get();
    // Keep the host path for checkpoints with other adapter ranks or storage types.
    const bool device_weights = !loaded_qcache &&
        h3::quantize_dit_blocks(st_base, st_pi, blocks_cpu, W, D, H * HD, FFN);
    for (int i = 0; i < NL; ++i) {
        auto &bc = blocks_cpu[i];
        std::string p = "transformer_blocks." + std::to_string(i) + ".";
        // Always compute rank-8 AdaLN modulation + norm1/norm2 in BF16 (avoids FP16 65504 overflow on real H3 weights!)
        auto load_bf16_v = [&](const qimg21::SafetensorsDir &s, const std::string &k, std::vector<uint16_t> &dst) {
            std::vector<float> tmp; load_tensor_f32(s, k, tmp);
            dst.resize(tmp.size()); for (size_t j = 0; j < tmp.size(); ++j) dst[j] = f32_to_bf16(tmp[j]);
        };
        load_bf16_v(st_base, p + "norm1.weight", bc.norm1);
        load_bf16_v(st_base, p + "norm2.weight", bc.norm2);
        std::vector<float> aw, ab, mod_h;
        load_tensor_f32(st_pi, p + "adaln_proj.linear.weight", aw);
        if (st_pi.info(p + "adaln_proj.linear.bias")) load_tensor_f32(st_pi, p + "adaln_proj.linear.bias", ab);
        else load_tensor_f32(st_fb, "blocks." + std::to_string(i) + ".adaln_proj.folded_bias", ab);
        cpu_linear_f32(temb, aw, &ab, T_uniq, 8, 6 * D * h3::MODALITY_NUM, mod_h);
        bc.sh1.resize(M_mod * D); bc.sc1.resize(M_mod * D); bc.g1.resize(M_mod * D);
        bc.sh2.resize(M_mod * D); bc.sc2.resize(M_mod * D); bc.g2.resize(M_mod * D);
        for (int m = 0; m < M_mod; ++m) {
            const float *row = &mod_h[static_cast<size_t>(m) * 6 * D];
            for (int d = 0; d < D; ++d) {
                bc.sh1[m * D + d] = f32_to_bf16(row[0 * D + d]);
                bc.sc1[m * D + d] = f32_to_bf16(row[1 * D + d]);
                bc.g1 [m * D + d] = f32_to_bf16(row[2 * D + d]);
                bc.sh2[m * D + d] = f32_to_bf16(row[3 * D + d]);
                bc.sc2[m * D + d] = f32_to_bf16(row[4 * D + d]);
                bc.g2 [m * D + d] = f32_to_bf16(row[5 * D + d]);
            }
        }
        if (loaded_qcache) continue;
        auto load_f16_v = [&](const qimg21::SafetensorsDir &s, const std::string &k, std::vector<uint16_t> &dst) {
            std::vector<float> tmp; load_tensor_f32(s, k, tmp);
            dst.resize(tmp.size()); for (size_t j = 0; j < tmp.size(); ++j) dst[j] = f32_to_f16(tmp[j]);
        };
        load_f16_v(st_base, p + "attn.norm_q.weight", bc.qn);
        load_f16_v(st_base, p + "attn.norm_k.weight", bc.kn);
        if (device_weights) continue;

        // QKV = [to_q; to_k; to_v]
        std::vector<float> wq, wk, wv, qkv(static_cast<size_t>(3 * H * HD) * D);
        load_tensor_f32(st_base, p + "attn.to_q.weight", wq);
        load_tensor_f32(st_base, p + "attn.to_k.weight", wk);
        load_tensor_f32(st_base, p + "attn.to_v.weight", wv);
        std::memcpy(&qkv[0], wq.data(), wq.size() * 4);
        std::memcpy(&qkv[wq.size()], wk.data(), wk.size() * 4);
        std::memcpy(&qkv[wq.size() + wk.size()], wv.data(), wv.size() * 4);
        quantize_nk_to_i8_kn(qkv, 3 * H * HD, D, bc.qkv_i8.owned, bc.qkv_sc);

        // out_proj, fc1, fc2 (blocks 46..49 full override from pi-H3; 0..45 base + algebraic LoRA!)
        std::vector<float> wo, w1, w2;
        if (st_pi.info(p + "attn.to_out.0.weight")) {
            load_tensor_f32(st_pi, p + "attn.to_out.0.weight", wo);
            load_tensor_f32(st_pi, p + "ff.net.0.proj.weight", w1);
            load_tensor_f32(st_pi, p + "ff.net.2.weight", w2);
        } else {
            load_tensor_f32(st_base, p + "attn.to_out.0.weight", wo);
            load_tensor_f32(st_base, p + "ff.net.0.proj.weight", w1);
            load_tensor_f32(st_base, p + "ff.net.2.weight", w2);
            auto try_fold = [&](const std::string &sub, std::vector<float> &w_mat, int64_t N_d, int64_t K_d) {
                const auto *ta = st_pi.info(p + sub + ".lora_A.weight");
                if (!ta) return;
                int64_t R = ta->shape[0];
                std::vector<float> lA, lB;
                load_tensor_f32(st_pi, p + sub + ".lora_A.weight", lA);
                load_tensor_f32(st_pi, p + sub + ".lora_B.weight", lB);
                merge_lora_fp32(w_mat, lB, lA, N_d, K_d, R);
            };
            try_fold("attn.to_out.0", wo, D, H * HD);
            try_fold("ff.net.0.proj", w1, 2 * FFN, D);
            try_fold("ff.net.2",      w2, D, FFN);
        }
        swap_swiglu_halves(w1, 2 * FFN, D);
        quantize_nk_to_i8_kn(wo, D, H * HD, bc.out_i8.owned, bc.out_sc);
        quantize_nk_to_i8_kn(w1, 2 * FFN, D, bc.fc1_i8.owned, bc.fc1_sc);
        quantize_nk_to_i8_kn(w2, D, FFN, bc.fc2_i8.owned, bc.fc2_sc);
    }
    // The uploader and cache writer only read these finished arrays.
    // Wait for both before freeing any of the host weights.
    std::future<bool> saved;
    if (!loaded_qcache && !quant_cache_path.empty()) {
        saved = std::async(std::launch::async, [&] {
            return h3::QuantCache::save(quant_cache_path, blocks_cpu);
        });
    }
    printf("[Phase 2] Loaded & folded REAL 50L DiT + pi-H3 weights (%s) in %.2f s\n",
           loaded_qcache ? "from quant cache" : (device_weights ? "device fold+quant" : "fresh fold+quant"), ms_since(t_load0) / 1000.0);

    // Deterministic Box-Muller N(0, 1) noise matching seed
    std::vector<float> video_rows(static_cast<size_t>(layout.num_target_video) * 96);
    std::vector<float> audio_rows(static_cast<size_t>(layout.num_audio) * 32);
    {
        uint64_t s = seed ? seed : 0x9e3779b97f4a7c15ULL;
        auto next_u = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (static_cast<double>(s >> 11) + 0.5) / 9007199254740992.0; };
        auto fill_n = [&](std::vector<float> &v) {
            for (size_t i = 0; i < v.size(); i += 2) {
                double u1 = std::max(1e-12, next_u()), u2 = next_u();
                double r = std::sqrt(-2.0 * std::log(u1)), th = 2.0 * M_PI * u2;
                v[i] = static_cast<float>(r * std::cos(th));
                if (i + 1 < v.size()) v[i + 1] = static_cast<float>(r * std::sin(th));
            }
        };
        fill_n(video_rows);
        fill_n(audio_rows);
    }

    // =========================================================================
    // Phase 2B: Upload to 8x 910B, Capture 50L AclGraph, Run Denoise!
    // =========================================================================
    struct RankCtx {
        aclrtStream stream = nullptr;
        void *ws = nullptr; size_t ws_cap = 0;
        std::vector<BlockDev> blks;
        void *x_loc = nullptr, *adaln_loc = nullptr, *cos_loc = nullptr, *sin_loc = nullptr;
        void *act_i8 = nullptr, *act_sc = nullptr, *qkv_d = nullptr, *tx_i8 = nullptr, *rx_i8 = nullptr;
        void *q_bnsd = nullptr, *k_bnsd = nullptr, *v_bnsd = nullptr, *o_bnsd = nullptr;
        void *otx_i8 = nullptr, *orx_i8 = nullptr, *out_i8 = nullptr, *out_sc = nullptr, *attn_out = nullptr;
        void *fc1_d = nullptr, *swi_i8 = nullptr, *swi_sc = nullptr, *mlp_out = nullptr;
        SolCtx sol;
        aclmdlRI graph = nullptr;
    };
    std::vector<RankCtx> rctx(W);
    const int HL = H / W; // 7
    const double attn_scale = 1.0 / std::sqrt(static_cast<double>(HD));

    // Initial projection and graph capture have disjoint storage. Use
    // the host while rank workers transfer weights and warm up the graph.
    std::vector<float> refined_text, video_hidden, audio_hidden;
    std::vector<uint16_t> x_host;
    auto prepare_inputs = [&] {
        // Project video & audio rows -> pack [refined_text | a_emb | v_emb] into BF16 [S_pad, D]
        cpu_linear_f32(video_rows, v_in_w, &v_in_b, layout.num_target_video, 96, D, video_hidden);
        cpu_linear_f32(audio_rows, a_in_w, &a_in_b, layout.num_audio, 32, D, audio_hidden);
        auto pack_bf16 = [&](const std::vector<float> &src, int dst_row0) {
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < src.size(); ++i) x_host[static_cast<size_t>(dst_row0) * D + i] = f32_to_bf16(src[i]);
        };
        pack_bf16(refined_text, 0);
        pack_bf16(audio_hidden, layout.audio_start);
        pack_bf16(video_hidden, layout.video_start);
    };

    auto t_up0 = Clock::now();
    {
        std::vector<std::thread> ths;
        for (int r = 0; r < W; ++r) {
            ths.emplace_back([&, r]() {
                g_cann.aclrtSetDevice(r);
                auto &c = rctx[r];
                g_cann.aclrtCreateStream(&c.stream);
                qwen_cann::ensure_workspace(c.ws, c.ws_cap, 512ULL * 1024 * 1024);
                auto &aiv = h3::H3AivRuntime::for_device(r); aiv.ensure_loaded(r);

                h3::DiTUpload dit(c.stream, comms[r], r, W, c.ws, c.ws_cap);
                auto replicate = [&](qwen_cann::W8A8Weight &out, const h3::Int8Matrix &w,
                                     const std::vector<float> &sc, int k, int n, int layer) {
                    if (!dit.add(out, w, sc, k, n)) {
                        fprintf(stderr, "DiT weight upload failed on rank %d layer %d (%d x %d)\n", r, layer, k, n);
                        std::exit(1);
                    }
                };
                c.blks.resize(NL);
                for (int i = 0; i < NL; ++i) {
                    const auto &bc = blocks_cpu[i];
                    auto &bd = c.blks[i];
                    bd.upload_parameters(bc);
                    replicate(bd.qkv, bc.qkv_i8, bc.qkv_sc, D, 3 * H * HD, i);
                    replicate(bd.out, bc.out_i8, bc.out_sc, H * HD, D, i);
                    replicate(bd.fc1, bc.fc1_i8, bc.fc1_sc, D, 2 * FFN, i);
                    replicate(bd.fc2, bc.fc2_i8, bc.fc2_sc, FFN, D, i);
                    if (!dit.finish()) {
                        fprintf(stderr, "Failed to synchronize DiT layer %d on device %d\n", i, r);
                        std::exit(1);
                    }
                }
                alloc_dev(c.x_loc, static_cast<size_t>(SL) * D * 2);
                aclrtMemset(c.x_loc, static_cast<size_t>(SL) * D * 2, 0, static_cast<size_t>(SL) * D * 2);
                alloc_dev(c.adaln_loc, static_cast<size_t>(SL) * 4);
                aclrtMemset(c.adaln_loc, static_cast<size_t>(SL) * 4, 0, static_cast<size_t>(SL) * 4);
                upload_dev(c.cos_loc, &rope_cos_128[static_cast<size_t>(r) * SL * 128], static_cast<size_t>(SL) * 128 * 4);
                upload_dev(c.sin_loc, &rope_sin_128[static_cast<size_t>(r) * SL * 128], static_cast<size_t>(SL) * 128 * 4);
                alloc_dev(c.act_i8, static_cast<size_t>(SL) * D);
                alloc_dev(c.act_sc, static_cast<size_t>(SL + 64) * 4);
                alloc_dev(c.qkv_d,  static_cast<size_t>(SL) * 3 * H * HD * 2);
                const size_t sc_stride = static_cast<size_t>((HL + 7) & ~7);
                const size_t qkv_pkt = static_cast<size_t>(W) * 3 * SL * (static_cast<size_t>(HL) * 128 + sc_stride * 2);
                alloc_dev(c.tx_i8, qkv_pkt); alloc_dev(c.rx_i8, qkv_pkt);
                alloc_dev(c.q_bnsd, static_cast<size_t>(HL) * layout.seq_len * 128 * 2);
                alloc_dev(c.k_bnsd, static_cast<size_t>(HL) * layout.seq_len * 128 * 2);
                alloc_dev(c.v_bnsd, static_cast<size_t>(HL) * layout.seq_len * 128 * 2);
                alloc_dev(c.o_bnsd, static_cast<size_t>(HL) * layout.seq_len * 128 * 2);
                const size_t out_pkt = static_cast<size_t>(W) * SL * (static_cast<size_t>(HL) * 128 + sc_stride * 2);
                alloc_dev(c.otx_i8, out_pkt); alloc_dev(c.orx_i8, out_pkt);
                alloc_dev(c.out_i8, static_cast<size_t>(SL) * H * HD);
                alloc_dev(c.out_sc, static_cast<size_t>(SL + 64) * 4);
                alloc_dev(c.attn_out, static_cast<size_t>(SL) * D * 2);
                alloc_dev(c.fc1_d, static_cast<size_t>(SL) * 2 * FFN * 2);
                alloc_dev(c.swi_i8, static_cast<size_t>(SL) * FFN);
                alloc_dev(c.swi_sc, static_cast<size_t>(SL + 64) * 4);
                alloc_dev(c.mlp_out, static_cast<size_t>(SL) * D * 2);
                if (sol_keep > 0.0f) c.sol.init(layout.seq_len, layout.video_start, layout.rows_per_frame, HL, sol_keep);
                g_cann.aclrtSynchronizeStream(c.stream);

                // Capture all 50 DiT layers in one graph.
                // Residual stream (x_loc), attn_out, fc1_d, mlp_out use native hardware ACL_BF16 (±3.4e38 range)!
                aclTensor *ta_i8 = mk_t2d(c.act_i8, SL, D, ACL_INT8), *ta_sc = mk_t1d(c.act_sc, SL, ACL_FLOAT);
                aclTensor *tqkv  = mk_t2d(c.qkv_d, SL, 3 * H * HD, ACL_FLOAT16);
                aclTensor *to_i8 = mk_t2d(c.out_i8, SL, H * HD, ACL_INT8), *to_sc = mk_t1d(c.out_sc, SL, ACL_FLOAT);
                aclTensor *tao   = mk_t2d(c.attn_out, SL, D, ACL_BF16);
                aclTensor *tfc1  = mk_t2d(c.fc1_d, SL, 2 * FFN, ACL_BF16);
                aclTensor *tsw_i = mk_t2d(c.swi_i8, SL, FFN, ACL_INT8), *tsw_s = mk_t1d(c.swi_sc, SL, ACL_FLOAT);
                aclTensor *tmlp  = mk_t2d(c.mlp_out, SL, D, ACL_BF16);

                auto run_layers = [&](int layers) {
                    const uint64_t qkv_cnt = static_cast<uint64_t>(3) * SL * (static_cast<uint64_t>(HL) * 128 + static_cast<uint64_t>((HL + 7) & ~7) * 2);
                    const uint64_t out_cnt = static_cast<uint64_t>(SL) * (static_cast<uint64_t>(HL) * 128 + static_cast<uint64_t>((HL + 7) & ~7) * 2);
                    for (int i = 0; i < layers; ++i) {
                        const auto &b = c.blks[i];
                        aiv.launch_rmsnorm_adaln_q8_bf16(c.stream, c.x_loc, nullptr, b.norm1, b.sh1, b.sc1, nullptr, c.adaln_loc,
                                                         nullptr, c.act_i8, c.act_sc, SL, D, 1.0e-5f, h3::H3_NORM_EMIT_I8);
                        qwen_cann::dispatch_w8a8_matmul(c.stream, c.ws, c.ws_cap, ta_i8, ta_sc, b.qkv, tqkv);
                        aiv.launch_qkv_rope_pack_ulysses_i8(c.stream, c.qkv_d, b.qn, b.kn, c.cos_loc, c.sin_loc, c.tx_i8, SL, W, HL, 96, 1.0e-5f);
                        HcclAlltoAll(c.tx_i8, qkv_cnt, HCCL_DATA_TYPE_INT8, c.rx_i8, qkv_cnt, HCCL_DATA_TYPE_INT8, comms[r], c.stream);
                        aiv.launch_ulysses_unpack_qkv_i8(c.stream, c.rx_i8, c.q_bnsd, c.k_bnsd, c.v_bnsd, W, SL, layout.seq_len, HL);
                        if (sol_keep > 0.0f && i >= 2) {
                            c.sol.forward(aiv, c.stream, c.ws, c.ws_cap, c.q_bnsd, c.k_bnsd, c.v_bnsd, c.o_bnsd, attn_scale);
                        } else {
                            run_fiav2_bnsd(c.stream, c.ws, c.ws_cap, c.q_bnsd, c.k_bnsd, c.v_bnsd, c.o_bnsd, nullptr, 1, HL, layout.seq_len, layout.seq_len, attn_scale);
                        }
                        aiv.launch_ulysses_pack_out_i8(c.stream, c.o_bnsd, c.otx_i8, W, SL, layout.seq_len, HL);
                        HcclAlltoAll(c.otx_i8, out_cnt, HCCL_DATA_TYPE_INT8, c.orx_i8, out_cnt, HCCL_DATA_TYPE_INT8, comms[r], c.stream);
                        aiv.launch_ulysses_unpack_out_i8_q8(c.stream, c.orx_i8, nullptr, c.out_i8, c.out_sc, W, SL, HL, h3::H3_Q_EMIT_I8);
                        qwen_cann::dispatch_w8a8_matmul(c.stream, c.ws, c.ws_cap, to_i8, to_sc, b.out, tao);
                        aiv.launch_rmsnorm_adaln_q8_bf16(c.stream, c.x_loc, c.attn_out, b.norm2, b.sh2, b.sc2, b.g1, c.adaln_loc,
                                                         nullptr, c.act_i8, c.act_sc, SL, D, 1.0e-5f, h3::H3_NORM_DO_GATE_RES | h3::H3_NORM_EMIT_I8);
                        qwen_cann::dispatch_w8a8_matmul(c.stream, c.ws, c.ws_cap, ta_i8, ta_sc, b.fc1, tfc1);
                        aiv.launch_swiglu_q8_bf16(c.stream, c.fc1_d, nullptr, c.swi_i8, c.swi_sc, SL, FFN, h3::H3_Q_EMIT_I8);
                        qwen_cann::dispatch_w8a8_matmul(c.stream, c.ws, c.ws_cap, tsw_i, tsw_s, b.fc2, tmlp);
                        aiv.launch_gate_res_bf16(c.stream, c.x_loc, c.mlp_out, b.g2, c.adaln_loc, SL, D);
                    }
                };

                // Initialize every operator shape before capture. Blocks have
                // identical shapes. Sparse attention first appears at layer 2.
                if (!trace_layers && g_cann.has_aclgraph()) {
                    run_layers(sol_keep > 0.0f ? 3 : 1);
                    if (g_cann.aclrtSynchronizeStream(c.stream) != ACL_SUCCESS) {
                        fprintf(stderr, "DiT warmup failed on rank %d\n", r);
                        std::exit(1);
                    }
                    if (g_cann.aclmdlRICaptureBegin(c.stream, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
                        run_layers(NL);
                        if (g_cann.aclmdlRICaptureEnd(c.stream, &c.graph) != ACL_SUCCESS) c.graph = nullptr;
                    }
                }
                for (auto *t : {ta_i8, ta_sc, tqkv, to_i8, to_sc, tao, tfc1, tsw_i, tsw_s, tmlp}) g_cann.aclDestroyTensor(t);
            });
        }
        // Text refinement is independent of weight upload and graph capture.
        refined_text = run_token_refiner_f32(st_base, text_embeds, L_text);
        {
            double sq = 0, ma = 0; int nn = 0;
            for (float v : refined_text) { if (!std::isfinite(v)) ++nn; else { sq += v*v; ma = std::max(ma, (double)std::fabs(v)); } }
            printf("[Phase 2] TokenRefiner [%d, 5376]: rms=%.3f max=%.3f nan=%d\n", L_text, std::sqrt(sq/refined_text.size()), ma, nn);
        }
        x_host.resize(static_cast<size_t>(S_pad) * D);
        prepare_inputs();
        for (auto &th : ths) th.join();
    }
    if (saved.valid()) {
        if (saved.get())
            printf("[Phase 2] Saved quantized 50L DiT cache to %s\n", quant_cache_path.c_str());
        else
            fprintf(stderr, "Could not write quantization cache to %s\n", quant_cache_path.c_str());
    }
    if (prefetch.valid()) prefetch.get();
    if (!loaded_qcache) blocks_cpu.clear();
    printf("[Phase 2] Uploaded 50L W8A8_NZ to 8x 910B + captured AclGraph(%s) in %.2f s\n",
           rctx[0].graph ? "OK" : "OFF", ms_since(t_up0) / 1000.0);

    // The decoder converts its projection weights into owned host buffers.
    h3::SolDwdEngine dwd;
    auto dwd_ready = std::async(std::launch::async, [&] { return dwd.load_cpu(st_pi); });

    // Run rectified-flow Euler denoising.
    auto t_den0 = Clock::now();
    int final_vt_idx = 0;

    for (int s = 0; s < steps; ++s) {
        auto ts0 = Clock::now();
        int vt_idx = static_cast<int>(std::find(ts.begin(), ts.end(), v_sched.timesteps[s]) - ts.begin());
        int at_idx = static_cast<int>(std::find(ts.begin(), ts.end(), a_sched.timesteps[s]) - ts.begin());
        std::vector<int32_t> t_idx, adaln_idx;
        layout.build_step_adaln_indices(vt_idx, at_idx, S_pad, t_idx, adaln_idx);

        if (s != 0) prepare_inputs();

        // Execute 50L DiT AclGraph across all 8 NPUs!
        auto tg0 = Clock::now();
        std::vector<std::thread> ths;
        for (int r = 0; r < W; ++r) {
            ths.emplace_back([&, r]() {
                g_cann.aclrtSetDevice(r);
                auto &c = rctx[r];
                if (g_cann.aclrtMemcpyAsync(c.x_loc, static_cast<size_t>(SL) * D * 2,
                                        &x_host[static_cast<size_t>(r) * SL * D], static_cast<size_t>(SL) * D * 2,
                                        ACL_MEMCPY_HOST_TO_DEVICE, c.stream) != ACL_SUCCESS ||
                    g_cann.aclrtMemcpyAsync(c.adaln_loc, static_cast<size_t>(SL) * 4,
                                        &adaln_idx[static_cast<size_t>(r) * SL], static_cast<size_t>(SL) * 4,
                                        ACL_MEMCPY_HOST_TO_DEVICE, c.stream) != ACL_SUCCESS) {
                    fprintf(stderr, "DiT input transfer failed on rank %d\n", r);
                    std::exit(1);
                }
                if (trace_layers || !c.graph) {
                    auto &aiv = h3::H3AivRuntime::for_device(r);
                    aclTensor *ta_i8 = mk_t2d(c.act_i8, SL, D, ACL_INT8), *ta_sc = mk_t1d(c.act_sc, SL, ACL_FLOAT);
                    aclTensor *tqkv  = mk_t2d(c.qkv_d, SL, 3 * H * HD, ACL_FLOAT16);
                    aclTensor *to_i8 = mk_t2d(c.out_i8, SL, H * HD, ACL_INT8), *to_sc = mk_t1d(c.out_sc, SL, ACL_FLOAT);
                    aclTensor *tao   = mk_t2d(c.attn_out, SL, D, ACL_BF16);
                    aclTensor *tfc1  = mk_t2d(c.fc1_d, SL, 2 * FFN, ACL_BF16);
                    aclTensor *tsw_i = mk_t2d(c.swi_i8, SL, FFN, ACL_INT8), *tsw_s = mk_t1d(c.swi_sc, SL, ACL_FLOAT);
                    aclTensor *tmlp  = mk_t2d(c.mlp_out, SL, D, ACL_BF16);
                    const uint64_t qkv_cnt = static_cast<uint64_t>(3) * SL * (static_cast<uint64_t>(HL) * 128 + static_cast<uint64_t>((HL + 7) & ~7) * 2);
                    const uint64_t out_cnt = static_cast<uint64_t>(SL) * (static_cast<uint64_t>(HL) * 128 + static_cast<uint64_t>((HL + 7) & ~7) * 2);
                    auto chk = [&](const char *tag, int bi, void *p, size_t n, bool is_bf16) {
                        if (!trace_layers || r != 0 || s != 0) return;
                        g_cann.aclrtSynchronizeStream(c.stream);
                        std::vector<uint16_t> h(n); g_cann.aclrtMemcpy(h.data(), n*2, p, n*2, ACL_MEMCPY_DEVICE_TO_HOST);
                        double ma = 0, sq = 0; int nn = 0, infc = 0;
                        for (auto u : h) {
                            float v = is_bf16 ? bf16_to_f32(u) : f16_to_f32(u);
                            if (std::isnan(v)) ++nn; else if (std::isinf(v)) ++infc;
                            else { double av = std::fabs(v); if (av > ma) ma = av; sq += v*v; }
                        }
                        if (bi < 4 || bi % 10 == 0 || bi == 49 || nn > 0 || infc > 0)
                            printf("  [TRACE L%02d %s] rms=%.2f max=%.2f nan=%d inf=%d\n", bi, tag, std::sqrt(sq/std::max<size_t>(1,n-nn-infc)), ma, nn, infc);
                    };
                    chk("x_in", -1, c.x_loc, (size_t)SL * D, true);
                    for (int i = 0; i < NL; ++i) {
                        const auto &b = c.blks[i];
                        aiv.launch_rmsnorm_adaln_q8_bf16(c.stream, c.x_loc, nullptr, b.norm1, b.sh1, b.sc1, nullptr, c.adaln_loc,
                                                         nullptr, c.act_i8, c.act_sc, SL, D, 1.0e-5f, h3::H3_NORM_EMIT_I8);
                        qwen_cann::dispatch_w8a8_matmul(c.stream, c.ws, c.ws_cap, ta_i8, ta_sc, b.qkv, tqkv);
                        chk("qkv", i, c.qkv_d, (size_t)SL * 3 * H * HD, false);
                        aiv.launch_qkv_rope_pack_ulysses_i8(c.stream, c.qkv_d, b.qn, b.kn, c.cos_loc, c.sin_loc, c.tx_i8, SL, W, HL, 96, 1.0e-5f);
                        HcclAlltoAll(c.tx_i8, qkv_cnt, HCCL_DATA_TYPE_INT8, c.rx_i8, qkv_cnt, HCCL_DATA_TYPE_INT8, comms[r], c.stream);
                        aiv.launch_ulysses_unpack_qkv_i8(c.stream, c.rx_i8, c.q_bnsd, c.k_bnsd, c.v_bnsd, W, SL, layout.seq_len, HL);
                        if (sol_keep > 0.0f && i >= 2) {
                            c.sol.forward(aiv, c.stream, c.ws, c.ws_cap, c.q_bnsd, c.k_bnsd, c.v_bnsd, c.o_bnsd, attn_scale);
                        } else {
                            run_fiav2_bnsd(c.stream, c.ws, c.ws_cap, c.q_bnsd, c.k_bnsd, c.v_bnsd, c.o_bnsd, nullptr, 1, HL, layout.seq_len, layout.seq_len, attn_scale);
                        }
                        chk("o_bnsd", i, c.o_bnsd, (size_t)HL * layout.seq_len * 128, false);
                        aiv.launch_ulysses_pack_out_i8(c.stream, c.o_bnsd, c.otx_i8, W, SL, layout.seq_len, HL);
                        HcclAlltoAll(c.otx_i8, out_cnt, HCCL_DATA_TYPE_INT8, c.orx_i8, out_cnt, HCCL_DATA_TYPE_INT8, comms[r], c.stream);
                        aiv.launch_ulysses_unpack_out_i8_q8(c.stream, c.orx_i8, nullptr, c.out_i8, c.out_sc, W, SL, HL, h3::H3_Q_EMIT_I8);
                        qwen_cann::dispatch_w8a8_matmul(c.stream, c.ws, c.ws_cap, to_i8, to_sc, b.out, tao);
                        chk("attn_out", i, c.attn_out, (size_t)SL * D, true);
                        aiv.launch_rmsnorm_adaln_q8_bf16(c.stream, c.x_loc, c.attn_out, b.norm2, b.sh2, b.sc2, b.g1, c.adaln_loc,
                                                         nullptr, c.act_i8, c.act_sc, SL, D, 1.0e-5f, h3::H3_NORM_DO_GATE_RES | h3::H3_NORM_EMIT_I8);
                        qwen_cann::dispatch_w8a8_matmul(c.stream, c.ws, c.ws_cap, ta_i8, ta_sc, b.fc1, tfc1);
                        chk("fc1", i, c.fc1_d, (size_t)SL * 2 * FFN, true);
                        aiv.launch_swiglu_q8_bf16(c.stream, c.fc1_d, nullptr, c.swi_i8, c.swi_sc, SL, FFN, h3::H3_Q_EMIT_I8);
                        qwen_cann::dispatch_w8a8_matmul(c.stream, c.ws, c.ws_cap, tsw_i, tsw_s, b.fc2, tmlp);
                        chk("mlp_out", i, c.mlp_out, (size_t)SL * D, true);
                        aiv.launch_gate_res_bf16(c.stream, c.x_loc, c.mlp_out, b.g2, c.adaln_loc, SL, D);
                        chk("x_end", i, c.x_loc, (size_t)SL * D, true);
                    }
                    for (auto *t : {ta_i8, ta_sc, tqkv, to_i8, to_sc, tao, tfc1, tsw_i, tsw_s, tmlp}) g_cann.aclDestroyTensor(t);
                } else {
                    if (g_cann.aclmdlRIExecuteAsync(c.graph, c.stream) != ACL_SUCCESS) {
                        fprintf(stderr, "DiT graph launch failed on rank %d\n", r);
                        std::exit(1);
                    }
                }
                // Sequence-parallel ranks own disjoint contiguous rows. Read each
                // rank back directly once its H2D and graph work have completed.
                // The host needs one copy, and no NPU needs a gathered buffer.
                const int rows = std::min(SL, layout.seq_len - r * SL);
                const size_t bytes = static_cast<size_t>(std::max(0, rows)) * D * sizeof(uint16_t);
                if (g_cann.aclrtSynchronizeStream(c.stream) != ACL_SUCCESS ||
                    (bytes && g_cann.aclrtMemcpy(x_host.data() + static_cast<size_t>(r) * SL * D, bytes,
                                                 c.x_loc, bytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)) {
                    fprintf(stderr, "DiT execution or readback failed on rank %d\n", r);
                    std::exit(1);
                }
            });
        }
        for (auto &th : ths) th.join();
        double npu_ms = ms_since(tg0);

        // Apply final modulation only where a velocity needs to be projected.
        auto apply_final = [&](int row0, int n_rows, int ti_mod, std::vector<float> &hidden) {
            const float *sh = &fn_h[static_cast<size_t>(ti_mod) * 2 * D];
            const float *sc = sh + D;
            #pragma omp parallel for schedule(static)
            for (int m = 0; m < n_rows; ++m) {
                const uint16_t *sp = &x_host[static_cast<size_t>(row0 + m) * D];
                float *hm = &hidden[static_cast<size_t>(m) * D];
                double sq = 0;
                for (int d = 0; d < D; ++d) {
                    float v = bf16_to_f32(sp[d]);
                    hm[d] = v;
                    sq += static_cast<double>(v) * v;
                }
                float inv = static_cast<float>(1.0 / std::sqrt(sq / D + 1.0e-5));
                for (int d = 0; d < D; ++d) hm[d] = (hm[d] * inv * fn_norm_w[d]) * (1.0f + sc[d]) + sh[d];
            }
        };

        std::vector<float> a_vel;
        apply_final(layout.audio_start, layout.num_audio, at_idx, audio_hidden);
        cpu_linear_f32(audio_hidden, a_out_w, &a_out_b, layout.num_audio, D, 32, a_vel);
        float ca = a_sched.coeff_v(s);
        for (size_t i = 0; i < audio_rows.size(); ++i) audio_rows[i] += ca * a_vel[i];

        if (s + 1 < steps) {
            apply_final(layout.video_start, layout.num_target_video, vt_idx, video_hidden);
            std::vector<float> v_vel;
            cpu_linear_f32(video_hidden, v_out_w, &v_out_b, layout.num_target_video, D, 96, v_vel);
            float cv = v_sched.coeff_v(s);
            for (size_t i = 0; i < video_rows.size(); ++i) video_rows[i] += cv * v_vel[i];
        } else {
            // DWD takes the unmodulated hidden state on the final step.
            const auto *src = x_host.data() + static_cast<size_t>(layout.video_start) * D;
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < video_hidden.size(); ++i) video_hidden[i] = bf16_to_f32(src[i]);
            final_vt_idx = vt_idx;
        }
        double v_rms = 0, a_rms = 0; int v_nan = 0, a_nan = 0;
        const auto &video_check = s + 1 < steps ? video_rows : video_hidden;
        #pragma omp parallel for schedule(static) reduction(+:v_rms,v_nan) if(video_check.size() >= 262144)
        for (size_t i = 0; i < video_check.size(); ++i) {
            const float v = video_check[i];
            if (!std::isfinite(v)) ++v_nan;
            else v_rms += v * v;
        }
        for (float v : audio_rows) { if (!std::isfinite(v)) ++a_nan; else a_rms += v * v; }
        v_rms = std::sqrt(v_rms / std::max<size_t>(1, video_check.size()));
        a_rms = std::sqrt(a_rms / std::max<size_t>(1, audio_rows.size()));
        printf("  [DiT] step %d/%d: 8x910B_graph_io=%.1f ms | total_step=%.1f ms | vid_rms=%.3f(nan=%d) aud_rms=%.3f(nan=%d)\n",
               s + 1, steps, npu_ms, ms_since(ts0), v_rms, v_nan, a_rms, a_nan);
    }
    double dit_s = ms_since(t_den0) / 1000.0;

    // Release DiT device memory before SolH3DWDHead + AudioVAE
    // All denoising streams have joined. Each rank owns its graph,
    // weights and stream and can release them independently.
    std::vector<std::thread> release_threads;
    for (int r = 0; r < W; ++r) {
        release_threads.emplace_back([&, r] {
            g_cann.aclrtSetDevice(r);
            auto &c = rctx[r];
            if (c.graph) g_cann.aclmdlRIDestroy(c.graph);
            c.sol.release();
            for (auto &b : c.blks) b.release();
            for (void *p : {c.x_loc, c.adaln_loc, c.cos_loc, c.sin_loc, c.act_i8, c.act_sc, c.qkv_d,
                            c.tx_i8, c.rx_i8, c.q_bnsd, c.k_bnsd, c.v_bnsd, c.o_bnsd, c.otx_i8, c.orx_i8,
                            c.out_i8, c.out_sc, c.attn_out, c.fc1_d, c.swi_i8, c.swi_sc, c.mlp_out, c.ws})
                qwen_cann::free_dev_ptr(p);
            g_cann.aclrtDestroyStream(c.stream);
        });
    }
    for (auto &worker : release_threads) worker.join();

    // =========================================================================
    // Phase 3: Real-Weight 8L SolH3DWDHead + Real-Weight BigVGAN AudioVAE!
    // =========================================================================
    auto t_dec0 = Clock::now();
    if (!dwd_ready.get()) return 1;
    std::vector<float> dwd_sc(&dwd_h[static_cast<size_t>(final_vt_idx) * 2 * D],
                              &dwd_h[static_cast<size_t>(final_vt_idx) * 2 * D + D]);
    std::vector<float> dwd_sh(&dwd_h[static_cast<size_t>(final_vt_idx) * 2 * D + D],
                              &dwd_h[static_cast<size_t>(final_vt_idx) * 2 * D + 2 * D]);

    // The audio decoder owns a separate stream. Use the last device
    // while rank zero prepares the video projections.
    std::vector<float> wav_l, wav_r;
    double audio_ms = 0;
    auto audio_ready = std::async(std::launch::async, [&] {
        // Unpack audio_rows [2*la, 32] -> [2, 32, la] & decode via real BigVGAN AudioVAE!
        std::vector<float> a_lat(static_cast<size_t>(2) * 32 * la);
        for (int ch = 0; ch < 2; ++ch)
            for (int t = 0; t < la; ++t)
                for (int c = 0; c < 32; ++c)
                    a_lat[(ch * 32 + c) * la + t] = audio_rows[(ch * la + t) * 32 + c];

        auto tad0 = Clock::now();
        h3::AudioVaeEngine avae;
        if (!avae.load(model_dir + "/audio_vae", W - 1)) {
            avae.release();
            return false;
        }
        avae.decode(a_lat, la, wav_l, wav_r);
        audio_ms = ms_since(tad0);
        avae.release();
        return true;
    });

    auto tvd0 = Clock::now();
    std::vector<uint8_t> rgb = dwd.decode_from_dit_hidden(video_hidden, dwd_sc, dwd_sh, lf, lh / 2, lw / 2, num_frames, comms);
    double dwd_ms = ms_since(tvd0);
    int out_w = width, out_h = height;
    if (upscale_w > 0 && upscale_h > 0 && (upscale_w != width || upscale_h != height)) {
        auto tsr0 = Clock::now();
        rgb = h3::upscale_lanczos3_cas_rgb8(rgb, num_frames, height, width, upscale_h, upscale_w);
        out_w = upscale_w; out_h = upscale_h;
        printf("[Phase 3] Lanczos-3+CAS 2x SR (%dx%d -> %dx%d): %.1f ms\n", width, height, out_w, out_h, ms_since(tsr0));
    }

    if (!audio_ready.get()) return 1;

    // Each rank has stopped using its communicator. Release the group
    // while the CPU prepares the media files.
    std::vector<std::future<bool>> teardown;
    for (int r = 0; r < W; ++r) {
        teardown.emplace_back(std::async(std::launch::async, [&, r] {
            if (g_cann.aclrtSetDevice(r) != ACL_SUCCESS) return false;
            return HcclCommDestroy(comms[r]) == HCCL_SUCCESS;
        }));
    }

    auto unmap = std::async(std::launch::async, [&] {
        blocks_cpu.clear();
        cache.release();
    });
    double rms = 0; int nans = 0;
    for (size_t i = 0; i < wav_l.size(); ++i) {
        if (!std::isfinite(wav_l[i]) || !std::isfinite(wav_r[i])) ++nans;
        else rms += 0.5 * (wav_l[i] * wav_l[i] + wav_r[i] * wav_r[i]);
    }
    rms = std::sqrt(rms / std::max<size_t>(1, wav_l.size()));

    // This runner also builds on installations with GCC 7.
    for (size_t end = 0; end < out_dir.size();) {
        end = out_dir.find('/', end + 1);
        const std::string part = out_dir.substr(0, end);
        struct stat st{};
        if (mkdir(part.c_str(), 0777) != 0 &&
            (errno != EEXIST || stat(part.c_str(), &st) != 0 || !S_ISDIR(st.st_mode))) {
            fprintf(stderr, "Could not create output directory %s\n", part.c_str());
            return 1;
        }
    }
    std::string wav_path = out_dir + "/audio.wav";
    std::string mp4_path = out_dir + "/video.mp4";
    std::string png_path = out_dir + "/storyboard.png";
    std::string f0_path  = out_dir + "/frame0.png";
    std::string fm_path  = out_dir + "/frame_mid.png";
    if (!h3::write_wav_stereo_pcm16(wav_path, wav_l.data(), wav_r.data(), wav_l.size(), 32000)) {
        std::fprintf(stderr, "Failed to write %s\n", wav_path.c_str());
        return 1;
    }
    bool output_ok = h3::write_png_and_storyboard(rgb, num_frames, out_h, out_w, wav_path, mp4_path, png_path, f0_path, fm_path);

    printf("[Phase 3] SolH3DWDHead=%.1f ms | AudioVAE=%.1f ms (rms=%.4f nans=%d) | Output=%s\n",
           dwd_ms, audio_ms, rms, nans, output_ok ? "OK" : "FAIL");
    if (output_ok) printf("=== DONE! DiT(%d-step)=%.2fs | Decode=%.2fs | Out: %s + %s + %s ===\n",
           steps, dit_s, ms_since(t_dec0) / 1000.0, png_path.c_str(), f0_path.c_str(), wav_path.c_str());

    for (auto &rank : teardown) {
        if (!rank.get()) {
            fprintf(stderr, "[H3] Failed to destroy HCCL communicator\n");
            output_ok = false;
        }
    }
    unmap.get();
    aclFinalize();
    return output_ok ? 0 : 1;
}
