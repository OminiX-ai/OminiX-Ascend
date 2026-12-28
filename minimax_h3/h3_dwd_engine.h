#pragma once
// =============================================================================
// Reusable Real-Weight 8x Ascend 910B1 SolH3DWDHead Engine (TP=8 + SP=8)
// Matches /tmp/Ominix-H3-MLX/minimax-h3-mlx/src/pi_h3.rs bit-for-bit!
// =============================================================================

#include "h3_aiv_runtime.h"
#include "h3_dec_runtime.h"
#include "h3_dwd_head.h"
#include "../qwen_common/qwen_cann_nz_ops.h"
#include "../qwen_image21/safetensors_loader.h"
#include "../qwen_tts/cp_cann_symbols.h"

#include <acl/acl.h>
#include <hccl/hccl.h>

#include "h3_cpu_weights.h"

#include <algorithm>
#include <future>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace h3 {

class SolDwdEngine {
public:
    static inline uint16_t f32_to_f16(float f) {
        uint32_t x; std::memcpy(&x, &f, 4);
        uint32_t sign = (x >> 16) & 0x8000U;
        int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFU) - 127 + 15;
        uint32_t mant = x & 0x7FFFFFU;
        if (exp <= 0) return static_cast<uint16_t>(sign);
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFU);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
    }
    static inline float f16_to_f32(uint16_t h) {
        uint32_t sign = (static_cast<uint32_t>(h) & 0x8000U) << 16;
        uint32_t exp = (h >> 10) & 0x1FU, mant = h & 0x3FFU, x = 0;
        if (exp == 0) {
            if (mant != 0) { exp = 1; while ((mant & 0x400U) == 0) { mant <<= 1; --exp; } mant &= 0x3FFU; x = sign | ((exp + 112) << 23) | (mant << 13); }
            else x = sign;
        } else if (exp == 31) x = sign | 0x7F800000U | (mant << 13);
        else x = sign | ((exp + 112) << 23) | (mant << 13);
        float f; std::memcpy(&f, &x, 4); return f;
    }

    bool load_cpu(const qimg21::SafetensorsDir &st) {
        auto ld = [&](const std::string &k, std::vector<float> &out) {
            const auto *ti = st.info(k);
            if (!ti) { fprintf(stderr, "[SolDwdEngine] missing %s\n", k.c_str()); return false; }
            size_t n = 1; for (auto d : ti->shape) n *= static_cast<size_t>(d);
            out.resize(n);
            const uint8_t *p = st.raw_ptr(k);
            if (ti->dtype == "F32") std::memcpy(out.data(), p, n * 4);
            else if (ti->dtype == "F16" || ti->dtype == "BF16") {
                const auto *u = reinterpret_cast<const uint16_t*>(p);
                const bool bf16 = ti->dtype == "BF16";
                #pragma omp parallel for schedule(static) if(n >= 65536)
                for (size_t i = 0; i < n; ++i)
                    out[i] = bf16 ? qimg21::bf16_to_f32(u[i]) : f16_to_f32(u[i]);
            } else {
                fprintf(stderr, "[SolDwdEngine] unsupported dtype for %s\n", k.c_str());
                return false;
            }
            return true;
        };
        if (!ld("dwd_pixel_refiner.feature_expand.weight", fe_w_) ||
            !ld("dwd_pixel_refiner.feature_expand.bias", fe_b_) ||
            !ld("dwd_pixel_refiner.register_tokens", reg_tok_) ||
            !ld("dwd_pixel_refiner.norm_out.weight", norm_out_w_) ||
            !ld("dwd_pixel_refiner.norm_out.bias", norm_out_b_) ||
            !ld("dwd_pixel_refiner.proj_out.weight", proj_w_) ||
            !ld("dwd_pixel_refiner.proj_out.bias", proj_b_) ||
            !ld("dwd_pixel_refiner.first_frame_proj_out.weight", ff_proj_w_) ||
            !ld("dwd_pixel_refiner.first_frame_proj_out.bias", ff_proj_b_)) return false;
        for (int i = 0; i < 8; ++i) {
            std::string p = "dwd_pixel_refiner.blocks." + std::to_string(i) + ".";
            if (!ld(p + "norm1.weight", norm1_w_[i]) || !ld(p + "norm2.weight", norm2_w_[i]) ||
                !ld(p + "scale1", scale1_[i]) || !ld(p + "scale2", scale2_[i]) ||
                !ld(p + "attn.to_qkv.weight", qkv_w_[i]) || !ld(p + "attn.to_qkv.bias", qkv_b_[i]) ||
                !ld(p + "attn.to_out.weight", out_w_[i]) || !ld(p + "attn.to_out.bias", out_b_[i]) ||
                !ld(p + "ff.w1.weight", w1_w_[i]) || !ld(p + "ff.w1.bias", w1_b_[i]) ||
                !ld(p + "ff.w2.weight", w2_w_[i]) || !ld(p + "ff.w2.bias", w2_b_[i])) return false;
        }
        return true;
    }

    // Decode DiT post-block target video hidden states x_vid [t_lat*ph*pw, 5376] FP32
    // into RGB uint8 [num_frames, h_lat*16, w_lat*16, 3] across W NPUs (TP=W + SP=W)!
    std::vector<uint8_t> decode_from_dit_hidden(
        const std::vector<float> &x_vid,      // [t_lat * ph * pw, 5376]
        const std::vector<float> &dwd_scale,  // [5376]
        const std::vector<float> &dwd_shift,  // [5376]
        int t_lat, int patch_h, int patch_w, int num_frames,
        const std::vector<HcclComm> &comms) const
    {
        const int W = static_cast<int>(comms.size());
        const int D = SOL_DIM; // 2048
        const int HL = SOL_HEADS / W;
        const int FL = SOL_FFN / W;
        const int h_lat = patch_h * 2;
        const int w_lat = patch_w * 2;
        const int N_patch = t_lat * patch_h * patch_w;
        const int N = t_lat * h_lat * w_lat;
        const int nb = (t_lat + SOL_BLOCK - 1) / SOL_BLOCK;
        const int N_glob = nb * SOL_GLOBAL_S;
        const int N_tot = N + N_glob;
        const int S_local = (((N_tot + W - 1) / W + 63) / 64) * 64;
        const int N_pad = S_local * W;

        auto check = [](bool ok) {
            if (!ok) {
                std::fprintf(stderr, "H3 decoder device operation failed\n");
                std::exit(1);
            }
        };
        auto copy = [](void *dst, const void *src, size_t bytes, aclrtMemcpyKind kind) {
            if (g_cann.aclrtMemcpy(dst, bytes, src, bytes, kind) != ACL_SUCCESS) {
                std::fprintf(stderr, "H3 decoder transfer failed (%zu bytes)\n", bytes);
                std::exit(1);
            }
        };
        // Skip the serial zero pass. The projection writes all spatial rows.
        std::unique_ptr<uint16_t[]> xg_h(new uint16_t[static_cast<size_t>(N_pad) * D]);
        // Input expansion and rank preparation use separate streams and
        // disjoint storage. Each rank waits before reading its host slice.
        auto inputs = std::async(std::launch::async, [&] {
            // 1. MiniMaxH3DWDAdaLayerNormOut: LayerNorm(no affine, eps=1e-5) * (1 + scale) + shift
            const size_t feat_size = static_cast<size_t>(N_patch) * 5376;
            std::unique_ptr<uint16_t[]> feat_h(new uint16_t[feat_size]);
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < N_patch; ++r) {
                const float *src = &x_vid[static_cast<size_t>(r) * 5376];
                double sum = 0.0;
                for (int d = 0; d < 5376; ++d) sum += src[d];
                double mean = sum / 5376.0;
                double var = 0.0;
                for (int d = 0; d < 5376; ++d) { double v = src[d] - mean; var += v * v; }
                float inv = static_cast<float>(1.0 / std::sqrt(var / 5376.0 + SOL_NORM_EPS));
                uint16_t *dst = &feat_h[static_cast<size_t>(r) * 5376];
                for (int d = 0; d < 5376; ++d) {
                    float y = (static_cast<float>(src[d] - mean) * inv) * (1.0f + dwd_scale[d]) + dwd_shift[d];
                    dst[d] = f32_to_f16(y);
                }
            }

            // 2. feature_expand on NPU 0 (FP16 Cube GEMM: [N_patch, 5376] x [5376, 8192] + bias -> ~5 ms!)
            // The register, class and padding rows do not all have explicit writers.
            std::fill_n(xg_h.get() + static_cast<size_t>(N) * D, static_cast<size_t>(N_pad - N) * D, 0);
            {
                check(g_cann.aclrtSetDevice(0) == ACL_SUCCESS);
                aclrtStream s0 = nullptr;
                check(g_cann.aclrtCreateStream(&s0) == ACL_SUCCESS);
                void *ws0 = nullptr; size_t ws0_cap = 0;
                check(qwen_cann::ensure_workspace(ws0, ws0_cap, 256ULL * 1024 * 1024));

                void *in_d, *w_d, *b_d, *out_d;
                upload_dev(in_d, feat_h.get(), feat_size * 2);
                feat_h.reset();
                build_f16_kn(fe_w_.data(), 8192, 5376, w_d);
                upload_f16_vec(b_d, fe_b_);
                alloc_dev(out_d, static_cast<size_t>(N_patch) * 8192 * 2);
                run_mm_f16_bias(s0, ws0, ws0_cap, in_d, w_d, b_d, out_d, N_patch, 5376, 8192);
                check(g_cann.aclrtSynchronizeStream(s0) == ACL_SUCCESS);

                const size_t expanded = static_cast<size_t>(N_patch) * 8192;
                std::unique_ptr<uint16_t[]> exp_h(new uint16_t[expanded]);
                copy(exp_h.get(), out_d, expanded * 2, ACL_MEMCPY_DEVICE_TO_HOST);
                for (void *p : {in_d, w_d, b_d, out_d, ws0}) qwen_cann::free_dev_ptr(p);
                check(g_cann.aclrtDestroyStream(s0) == ACL_SUCCESS);

                // Spatial 2x2 unpack: [t, ph, pw, 2, 2, 2048] -> [t, ph*2, pw*2, 2048]
                #pragma omp parallel for schedule(static)
                for (int y = 0; y < t_lat * patch_h; ++y) {
                    for (int x = 0; x < patch_w; ++x) {
                        const size_t patch = (static_cast<size_t>(y) * patch_w + x) * 4;
                        const size_t top = (static_cast<size_t>(y) * w_lat + x) * 2;
                        std::memcpy(&xg_h[top * D], &exp_h[patch * D], 2 * D * sizeof(uint16_t));
                        std::memcpy(&xg_h[(top + w_lat) * D], &exp_h[(patch + 2) * D], 2 * D * sizeof(uint16_t));
                    }
                }
                // Append nb * 5 global tokens (4 register_tokens + 1 zero cls)
                for (int b = 0; b < nb; ++b) {
                    for (int gi = 0; gi < 4; ++gi) {
                        size_t dst_tok = static_cast<size_t>(N + b * SOL_GLOBAL_S + gi);
                        for (int d = 0; d < D; ++d) xg_h[dst_tok * D + d] = f32_to_f16(reg_tok_[gi * D + d]);
                    }
                }
            }
        }).share();

        // CANN 9.3 FIAv2 requires a [B, 1, Sq, Sk] boolean mask.
        SolGeometryCPU ge_cpu = SolGeometryCPU::build(t_lat, h_lat, w_lat, false);
        SolGeometryCPU go_cpu = SolGeometryCPU::build(t_lat, h_lat, w_lat, true);

        // 4. Run 8-layer SolDWDBlock TP=8 + SP=8 W8A8_NZ across all 8 NPUs!
        std::vector<std::thread> ths;
        for (int r = 0; r < W; ++r) {
            ths.emplace_back([&, r]() {
                check(g_cann.aclrtSetDevice(r) == ACL_SUCCESS);
                aclrtStream stream = nullptr;
                check(g_cann.aclrtCreateStream(&stream) == ACL_SUCCESS);
                void *ws = nullptr; size_t ws_cap = 0;
                check(qwen_cann::ensure_workspace(ws, ws_cap, 512ULL * 1024 * 1024));
                auto &aiv = H3AivRuntime::for_device(r); check(aiv.ensure_loaded(r));
                auto &dec = H3DecRuntime::for_device(r); check(dec.ensure_loaded(r));

                auto upload_geom = [&](const SolGeometryCPU &g) {
                    struct GDev {
                        int n_win, g_stride, w_len, wk_len, mask_sq_g, mask_sq_w;
                        void *cos, *sin, *gq, *gk, *gm, *wq, *wk, *wm, *wo;
                        void *global_keys, *window_keys;
                    } gd{};
                    gd.n_win = g.n_win; gd.g_stride = g.g_stride; gd.w_len = g.w_len; gd.wk_len = g.wk_len;
                    upload_dev(gd.cos, g.cos_arr.data(), g.cos_arr.size() * 4);
                    upload_dev(gd.sin, g.sin_arr.data(), g.sin_arr.size() * 4);
                    std::vector<int32_t> gq(nb * SOL_GLOBAL_S);
                    for (int b = 0; b < nb; ++b)
                        for (int gi = 0; gi < SOL_GLOBAL_S; ++gi) gq[b * SOL_GLOBAL_S + gi] = N + b * SOL_GLOBAL_S + gi;
                    upload_dev(gd.gq, gq.data(), gq.size() * 4);
                    upload_dev(gd.gk, g.g_k_rows.data(), g.g_k_rows.size() * 4);
                    upload_dev(gd.wq, g.w_q_rows.data(), g.w_q_rows.size() * 4);
                    upload_dev(gd.wk, g.w_k_rows.data(), g.w_k_rows.size() * 4);
                    upload_dev(gd.wo, g.w_out_rows.data(), g.w_out_rows.size() * 4);
                    // The CPU mask has one row per window. Upload it once.
                    // FIAv2 consumes the expansion later on the same stream.
                    auto expand = [&](void *&keys, void *&out, const std::vector<uint8_t> &mask,
                                      int batches, int repeats, int width) {
                        if (static_cast<size_t>(batches) * width != mask.size()) {
                            std::fprintf(stderr, "H3 mask shape mismatch\n");
                            std::exit(1);
                        }
                        upload_dev(keys, mask.data(), mask.size());
                        alloc_dev(out, mask.size() * repeats);
                        if (!dec.launch_dwd_expand_mask(stream, keys, out, batches, repeats, width)) {
                            std::fprintf(stderr, "H3 mask expansion failed on rank %d\n", r);
                            std::exit(1);
                        }
                    };
                    gd.mask_sq_g = SOL_GLOBAL_S;
                    gd.mask_sq_w = g.w_len;
                    expand(gd.global_keys, gd.gm, g.g_k_mask, nb, gd.mask_sq_g, g.g_stride);
                    expand(gd.window_keys, gd.wm, g.w_k_mask, g.n_win, gd.mask_sq_w, g.wk_len);
                    return gd;
                };
                auto ge = upload_geom(ge_cpu), go = upload_geom(go_cpu);

                // Upload 8 TP-sharded blocks
                struct Blk {
                    void *n1, *n2, *s1, *s2, *qb, *ob, *w1b, *w2b, *w2_f16;
                    aclTensor *qbt, *obt, *w1bt, *w2bt;
                    qwen_cann::W8A8Weight qkv, out, w1;
                    bool shifted;
                };
                std::vector<Blk> blks(8);
                for (int i = 0; i < 8; ++i) {
                    auto &b = blks[i];
                    b.shifted = ((16 + i) % 2 == 1);
                    upload_dev(b.n1, norm1_w_[i].data(), D * 4);
                    upload_dev(b.n2, norm2_w_[i].data(), D * 4);
                    upload_f16_vec(b.s1, scale1_[i]);
                    upload_f16_vec(b.s2, scale2_[i]);

                    int qkv_r = HL * 3 * 64, q_lo = r * qkv_r;
                    std::vector<float> qb(qkv_b_[i].begin() + q_lo, qkv_b_[i].begin() + q_lo + qkv_r);
                    upload_f16_vec(b.qb, qb); b.qbt = mk1(b.qb, qkv_r, ACL_FLOAT16);
                    build_w8a8_nk(stream, ws, ws_cap, &qkv_w_[i][static_cast<size_t>(q_lo) * D], qkv_r, D, b.qkv);

                    int oc = HL * 64, o_lo = r * oc;
                    b.ob = nullptr; b.obt = nullptr;
                    if (r == 0) { upload_f16_vec(b.ob, out_b_[i]); b.obt = mk1(b.ob, D, ACL_FLOAT16); }
                    build_w8a8_nk(stream, ws, ws_cap, out_w_[i].data() + o_lo, D, oc, b.out, D);

                    int g_lo = r * FL;
                    std::vector<float> w1b(2 * FL);
                    std::memcpy(&w1b[0], &w1_b_[i][g_lo], FL * 4);
                    std::memcpy(&w1b[FL], &w1_b_[i][SOL_FFN + g_lo], FL * 4);
                    upload_f16_vec(b.w1b, w1b); b.w1bt = mk1(b.w1b, 2 * FL, ACL_FLOAT16);
                    // Gate and up rows live in separate halves of the same matrix.
                    const float *gate = w1_w_[i].data() + int64_t(g_lo) * D;
                    build_w8a8_nk(stream, ws, ws_cap, gate, 2 * FL, D, b.w1, D, gate + int64_t(SOL_FFN) * D);

                    b.w2b = nullptr; b.w2bt = nullptr;
                    if (r == 0) { upload_f16_vec(b.w2b, w2_b_[i]); b.w2bt = mk1(b.w2b, D, ACL_FLOAT16); }
                    build_f16_kn(w2_w_[i].data() + g_lo, D, FL, b.w2_f16, SOL_FFN);
                }

                const int max_win = std::max(ge.n_win, go.n_win);
                const int max_gs  = std::max(ge.g_stride, go.g_stride);
                constexpr int win_chunk = 32;

                void *xg_loc, *ql_i8, *ql_sc, *qf_i8, *qf_sc, *qkv_d, *q_d, *k_d, *v_d;
                void *qg_d, *kg_d, *vg_d, *og_d, *qw_d, *kw_d, *vw_d, *ow_d;
                void *o_i8, *o_sc, *o_part, *attn_loc, *fc1_d, *swi_f16, *mlp_part, *mlp_loc;
                alloc_dev(xg_loc, static_cast<size_t>(S_local) * D * 2);
                alloc_dev(ql_i8, static_cast<size_t>(S_local) * D);
                alloc_dev(ql_sc, static_cast<size_t>(S_local + 64) * 4);
                alloc_dev(qf_i8, static_cast<size_t>(N_pad) * D);
                alloc_dev(qf_sc, static_cast<size_t>(N_pad + 64) * 4);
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
                alloc_dev(mlp_part, static_cast<size_t>(N_pad) * D * 2);
                alloc_dev(mlp_loc, static_cast<size_t>(S_local) * D * 2);
                // Each rank exclusively owns its padded row range on the host.
                inputs.get();
                uint16_t *local = xg_h.get() + static_cast<size_t>(r) * S_local * D;
                copy(xg_loc, local, static_cast<size_t>(S_local) * D * 2, ACL_MEMCPY_HOST_TO_DEVICE);

                aclTensor *tqf_i8 = mk2(qf_i8, N_pad, D, ACL_INT8), *tqf_sc = mk1(qf_sc, N_pad, ACL_FLOAT);
                aclTensor *tqkv = mk2(qkv_d, N_pad, HL * 3 * 64, ACL_FLOAT16);
                aclTensor *to_i8 = mk2(o_i8, N_pad, HL * 64, ACL_INT8), *to_sc = mk1(o_sc, N_pad, ACL_FLOAT);
                aclTensor *to_p = mk2(o_part, N_pad, D, ACL_FLOAT16);
                aclTensor *tfc1 = mk2(fc1_d, N_pad, 2 * FL, ACL_FLOAT16);

                dec.launch_dwd_rmsnorm_q8(stream, xg_loc, nullptr, nullptr, blks[0].n1, nullptr, ql_i8, ql_sc, S_local, D, SOL_NORM_EPS, DWD_NORM_EMIT_I8);
                HcclAllGather(ql_i8, qf_i8, static_cast<uint64_t>(S_local) * D, HCCL_DATA_TYPE_INT8, comms[r], stream);
                HcclAllGather(ql_sc, qf_sc, static_cast<uint64_t>(S_local), HCCL_DATA_TYPE_FP32, comms[r], stream);

                for (int i = 0; i < 8; ++i) {
                    const auto &b = blks[i];
                    const auto &gm = b.shifted ? go : ge;
                    qwen_cann::dispatch_w8a8_matmul(stream, ws, ws_cap, tqf_i8, tqf_sc, b.qkv, tqkv, b.qbt);
                    dec.launch_dwd_qkv_rope(stream, qkv_d, gm.cos, gm.sin, q_d, k_d, v_d, N_tot, N, HL, SOL_NORM_EPS);
                    dec.launch_dwd_window_gather(stream, q_d, gm.gq, qg_d, N_tot, nb, 5, HL);
                    dec.launch_dwd_window_gather(stream, k_d, gm.gk, kg_d, N_tot, nb, gm.g_stride, HL);
                    dec.launch_dwd_window_gather(stream, v_d, gm.gk, vg_d, N_tot, nb, gm.g_stride, HL);
                    run_fiav2_d64_masked(stream, ws, ws_cap, qg_d, kg_d, vg_d, gm.gm, gm.mask_sq_g, og_d, nb, HL, 5, gm.g_stride, 0.125);

                    dec.launch_dwd_window_gather(stream, q_d, gm.wq, qw_d, N_tot, gm.n_win, gm.w_len, HL);
                    dec.launch_dwd_window_gather(stream, k_d, gm.wk, kw_d, N_tot, gm.n_win, gm.wk_len, HL);
                    dec.launch_dwd_window_gather(stream, v_d, gm.wk, vw_d, N_tot, gm.n_win, gm.wk_len, HL);
                    for (int w0 = 0; w0 < gm.n_win; w0 += win_chunk) {
                        int wc = std::min(win_chunk, gm.n_win - w0);
                        run_fiav2_d64_masked(stream, ws, ws_cap,
                            static_cast<char*>(qw_d) + static_cast<size_t>(w0) * HL * gm.w_len * 128,
                            static_cast<char*>(kw_d) + static_cast<size_t>(w0) * HL * gm.wk_len * 128,
                            static_cast<char*>(vw_d) + static_cast<size_t>(w0) * HL * gm.wk_len * 128,
                            static_cast<char*>(gm.wm) + static_cast<size_t>(w0) * gm.mask_sq_w * gm.wk_len,
                            gm.mask_sq_w,
                            static_cast<char*>(ow_d) + static_cast<size_t>(w0) * HL * gm.w_len * 128,
                            wc, HL, gm.w_len, gm.wk_len, 0.125);
                    }
                    dec.launch_dwd_window_scatter_q8(stream, ow_d, og_d, gm.wo, nullptr, o_i8, o_sc, N, N_glob, N_pad, gm.w_len, HL, DWD_SCAT_EMIT_I8);
                    qwen_cann::dispatch_w8a8_matmul(stream, ws, ws_cap, to_i8, to_sc, b.out, to_p, b.obt);
                    HcclReduceScatter(o_part, attn_loc, static_cast<uint64_t>(S_local) * D, HCCL_DATA_TYPE_FP16, HCCL_REDUCE_SUM, comms[r], stream);

                    dec.launch_dwd_rmsnorm_q8(stream, xg_loc, attn_loc, b.s1, b.n2, nullptr, ql_i8, ql_sc, S_local, D, SOL_NORM_EPS, DWD_NORM_DO_SCALE_RES | DWD_NORM_EMIT_I8);
                    HcclAllGather(ql_i8, qf_i8, static_cast<uint64_t>(S_local) * D, HCCL_DATA_TYPE_INT8, comms[r], stream);
                    HcclAllGather(ql_sc, qf_sc, static_cast<uint64_t>(S_local), HCCL_DATA_TYPE_FP32, comms[r], stream);

                    qwen_cann::dispatch_w8a8_matmul(stream, ws, ws_cap, tqf_i8, tqf_sc, b.w1, tfc1, b.w1bt);
                    aiv.launch_swiglu_q8(stream, fc1_d, swi_f16, nullptr, nullptr, N_pad, FL, H3_Q_EMIT_F16);
                    run_mm_f16_bias(stream, ws, ws_cap, swi_f16, b.w2_f16, b.w2b, mlp_part, N_pad, FL, D);
                    HcclReduceScatter(mlp_part, mlp_loc, static_cast<uint64_t>(S_local) * D, HCCL_DATA_TYPE_FP16, HCCL_REDUCE_SUM, comms[r], stream);

                    if (i + 1 < 8) {
                        dec.launch_dwd_rmsnorm_q8(stream, xg_loc, mlp_loc, b.s2, blks[i + 1].n1, nullptr, ql_i8, ql_sc, S_local, D, SOL_NORM_EPS, DWD_NORM_DO_SCALE_RES | DWD_NORM_EMIT_I8);
                        HcclAllGather(ql_i8, qf_i8, static_cast<uint64_t>(S_local) * D, HCCL_DATA_TYPE_INT8, comms[r], stream);
                        HcclAllGather(ql_sc, qf_sc, static_cast<uint64_t>(S_local), HCCL_DATA_TYPE_FP32, comms[r], stream);
                    } else {
                        dec.launch_dwd_scale_res(stream, xg_loc, mlp_loc, b.s2, S_local, D);
                    }
                }
                // The CPU consumes all rows next. Read directly into disjoint
                // host slices after the final residual, without an all-gather.
                if (g_cann.aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
                    std::fprintf(stderr, "H3 decoder failed on rank %d\n", r);
                    std::exit(1);
                }
                const int rows = std::min(S_local, N - r * S_local);
                if (rows > 0) copy(local, xg_loc, static_cast<size_t>(rows) * D * 2, ACL_MEMCPY_DEVICE_TO_HOST);

                for (auto *t : {tqf_i8, tqf_sc, tqkv, to_i8, to_sc, to_p, tfc1}) g_cann.aclDestroyTensor(t);
                for (auto &b : blks) {
                    for (void *p : {b.n1, b.n2, b.s1, b.s2, b.qb, b.ob, b.w1b, b.w2b, b.w2_f16}) qwen_cann::free_dev_ptr(p);
                    qwen_cann::destroy_tensor(b.qbt); qwen_cann::destroy_tensor(b.obt);
                    qwen_cann::destroy_tensor(b.w1bt); qwen_cann::destroy_tensor(b.w2bt);
                    b.qkv.release(); b.out.release(); b.w1.release();
                }
                for (void *p : {ge.cos, ge.sin, ge.gq, ge.gk, ge.gm, ge.wq, ge.wk, ge.wm, ge.wo, ge.global_keys, ge.window_keys,
                                go.cos, go.sin, go.gq, go.gk, go.gm, go.wq, go.wk, go.wm, go.wo, go.global_keys, go.window_keys,
                                xg_loc, ql_i8, ql_sc, qf_i8, qf_sc, qkv_d, q_d, k_d, v_d,
                                qg_d, kg_d, vg_d, og_d, qw_d, kw_d, vw_d, ow_d,
                                o_i8, o_sc, o_part, attn_loc, fc1_d, swi_f16, mlp_part, mlp_loc, ws})
                    qwen_cann::free_dev_ptr(p);
                check(g_cann.aclrtDestroyStream(stream) == ACL_SUCCESS);
            });
        }
        for (auto &th : ths) th.join();

        // 5. Final LayerNorm(norm_out) + batched FP16 first_frame_proj_out & proj_out + RGB affine decode!
        const int hw = h_lat * w_lat;
        std::vector<int> first_t, rest_t;
        for (int ti = 0; ti < t_lat; ++ti) { if (ti % SOL_BLOCK == 0) first_t.push_back(ti); else rest_t.push_back(ti); }

        std::unique_ptr<uint16_t[]> norm(new uint16_t[static_cast<size_t>(N) * D]);
        uint16_t *xf_h = norm.get(), *xr_h = xf_h + first_t.size() * hw * D;
        auto ln_rows = [&](const std::vector<int> &tlist, uint16_t *dst_h) {
            #pragma omp parallel for schedule(static)
            for (size_t idx = 0; idx < tlist.size() * static_cast<size_t>(hw); ++idx) {
                int gi = static_cast<int>(idx / hw), p = static_cast<int>(idx % hw);
                const uint16_t *src = &xg_h[(static_cast<size_t>(tlist[gi]) * hw + p) * D];
                float row[SOL_DIM];
                double sum = 0.0;
                for (int d = 0; d < D; ++d) {
                    row[d] = f16_to_f32(src[d]);
                    sum += row[d];
                }
                double mean = sum / D, var = 0.0;
                for (int d = 0; d < D; ++d) { double v = row[d] - mean; var += v * v; }
                float inv = static_cast<float>(1.0 / std::sqrt(var / D + SOL_NORM_EPS));
                uint16_t *dst = &dst_h[idx * D];
                for (int d = 0; d < D; ++d) dst[d] = f32_to_f16((static_cast<float>(row[d] - mean) * inv) * norm_out_w_[d] + norm_out_b_[d]);
            }
        };
        ln_rows(first_t, xf_h);
        ln_rows(rest_t, xr_h);

        xg_h.reset();
        // Convert on the projection device before downloading. Integer RGB
        // values through 255 are exactly representable as half. The signed
        // lookup index is also exact for every one of the 65,536 FP16 codes.
        const int H_px = h_lat * 16, W_px = w_lat * 16;
        auto storage = std::async(std::launch::async, [=] {
            return std::vector<uint8_t>(static_cast<size_t>(num_frames) * H_px * W_px * 3);
        });
        const float half_std[3]  = {0.229f, 0.224f, 0.225f};
        const float half_bias[3] = {0.485f, 0.456f, 0.406f};
        std::vector<uint16_t> lut(3 * 65536);
        for (int i = 0; i < 65536; ++i) {
            const float v = f16_to_f32(static_cast<uint16_t>(i));
            for (int c = 0; c < 3; ++c) {
                float y = std::max(0.0f, std::min(1.0f, v * half_std[c] + half_bias[c]));
                const auto byte = static_cast<uint8_t>(std::lrintf(y * 255.0f));
                lut[c * 65536 + (i ^ 0x8000)] = f32_to_f16(static_cast<float>(byte));
            }
        }
        const size_t ff_size = first_t.size() * hw * 768;
        const size_t rr_size = rest_t.size() * hw * 3072;
        std::unique_ptr<uint8_t[]> ff_out_h(new uint8_t[ff_size]), rr_out_h(new uint8_t[rr_size]);
        {
            check(g_cann.aclrtSetDevice(0) == ACL_SUCCESS);
            auto &dec = H3DecRuntime::for_device(0);
            check(dec.ensure_loaded(0));
            aclrtStream s0 = nullptr;
            check(g_cann.aclrtCreateStream(&s0) == ACL_SUCCESS);
            void *ws = nullptr, *table = nullptr;
            size_t ws_cap = 0;
            check(qwen_cann::ensure_workspace(ws, ws_cap, 256ULL * 1024 * 1024));
            upload_dev(table, lut.data(), lut.size() * sizeof(uint16_t));
            auto project = [&](const uint16_t *in, uint8_t *out, const std::vector<float> &weight,
                               const std::vector<float> &bias, int rows, int frames) {
                if (!rows) return;
                const int width = frames * 768;
                const size_t bytes = static_cast<size_t>(rows) * width;
                void *x, *w, *b, *o, *pixels;
                upload_dev(x, in, static_cast<size_t>(rows) * D * sizeof(uint16_t));
                build_f16_kn(weight.data(), width, D, w);
                upload_f16_vec(b, bias);
                alloc_dev(o, bytes * sizeof(uint16_t));
                alloc_dev(pixels, bytes);
                run_mm_f16_bias(s0, ws, ws_cap, x, w, b, o, rows, D, width);
                check(dec.launch_dwd_pixels(s0, o, table, pixels, rows, frames));
                check(g_cann.aclrtSynchronizeStream(s0) == ACL_SUCCESS);
                copy(out, pixels, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
                for (void *p : {x, w, b, o, pixels}) qwen_cann::free_dev_ptr(p);
            };
            project(xf_h, ff_out_h.get(), ff_proj_w_, ff_proj_b_, first_t.size() * hw, 1);
            project(xr_h, rr_out_h.get(), proj_w_, proj_b_, rest_t.size() * hw, 4);
            for (void *p : {ws, table}) qwen_cann::free_dev_ptr(p);
            check(g_cann.aclrtDestroyStream(s0) == ACL_SUCCESS);
        }
        norm.reset();

        struct Frame {
            const uint8_t *base;
            int channel_stride;
        };
        std::vector<Frame> frames;
        size_t fi = 0, ri = 0;
        for (int ti = 0; ti < t_lat; ++ti) {
            const bool first = ti % SOL_BLOCK == 0;
            const int n = first ? 1 : 4;
            const uint8_t *src = first ? ff_out_h.get() + fi++ * hw * 768
                                       : rr_out_h.get() + ri++ * hw * 3072;
            for (int dt = 0; dt < n && frames.size() < static_cast<size_t>(num_frames); ++dt)
                frames.push_back({src + dt * 256, n * 256});
        }
        auto rgb = storage.get();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < frames.size() * h_lat; ++i) {
            const Frame &frame = frames[i / h_lat];
            const int stride = frame.channel_stride;
            const uint8_t *in = frame.base + (i % h_lat) * w_lat * 3 * stride;
            uint8_t *out = rgb.data() + i * 16 * W_px * 3;
            for (int wx = 0; wx < w_lat; ++wx) {
                for (int py = 0; py < 16; ++py) {
                    const uint8_t *src = in + wx * 3 * stride + py * 16;
                    uint8_t *dst = out + (py * W_px + wx * 16) * 3;
#if defined(__aarch64__)
                    uint8x16x3_t triplet;
                    triplet.val[0] = vld1q_u8(src);
                    triplet.val[1] = vld1q_u8(src + stride);
                    triplet.val[2] = vld1q_u8(src + 2 * stride);
                    vst3q_u8(dst, triplet);
#else
                    for (int px = 0; px < 16; ++px)
                        for (int c = 0; c < 3; ++c) dst[px * 3 + c] = src[c * stride + px];
#endif
                }
            }
        }
        return rgb;
    }

private:
    static inline aclTensor *mk1(void *p, int64_t n, aclDataType dt) {
        int64_t s[1] = {n}, st[1] = {1};
        return g_cann.aclCreateTensor(s, 1, dt, st, 0, ACL_FORMAT_ND, s, 1, p);
    }
    static inline aclTensor *mk2(void *p, int64_t r, int64_t c, aclDataType dt) {
        int64_t s[2] = {r, c}, st[2] = {c, 1};
        return g_cann.aclCreateTensor(s, 2, dt, st, 0, ACL_FORMAT_ND, s, 2, p);
    }
    static inline aclTensor *mk4(void *p, int64_t d0, int64_t d1, int64_t d2, int64_t d3, aclDataType dt) {
        int64_t s[4] = {d0, d1, d2, d3}, st[4] = {d1 * d2 * d3, d2 * d3, d3, 1};
        return g_cann.aclCreateTensor(s, 4, dt, st, 0, ACL_FORMAT_ND, s, 4, p);
    }
    static void alloc_dev(void *&p, size_t sz) {
        if (g_cann.aclrtMalloc(&p, std::max<size_t>(sz, 64), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            std::fprintf(stderr, "H3 decoder allocation failed (%zu bytes)\n", sz);
            std::exit(1);
        }
    }
    static void upload_dev(void *&p, const void *h, size_t sz) {
        alloc_dev(p, sz);
        if (g_cann.aclrtMemcpy(p, sz, h, sz, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            std::fprintf(stderr, "H3 decoder upload failed (%zu bytes)\n", sz);
            std::exit(1);
        }
    }
    static void upload_f16_vec(void *&p, const std::vector<float> &v) {
        std::vector<uint16_t> h(v.size()); for (size_t i = 0; i < v.size(); ++i) h[i] = f32_to_f16(v[i]);
        upload_dev(p, h.data(), h.size() * 2);
    }
    static void build_f16_kn(const float *w, int64_t N, int64_t K, void *&out_d, int64_t stride = 0) {
        std::vector<uint16_t> kn(static_cast<size_t>(K) * N);
        // The feature expansion and the output projections use a single
        // device. The sharded FFN already has one CPU worker per rank.
        pack_nk_to_kn(N, K, kn.data(),
                      [&](int64_t n) { return w + n * (stride ? stride : K); },
                      [](float x, int64_t) { return f32_to_f16(x); }, stride == 0);
        upload_dev(out_d, kn.data(), kn.size() * 2);
    }
    static bool build_w8a8_nk(aclrtStream st, void *&ws, size_t &wsc, const float *w, int64_t N, int64_t K,
                               qwen_cann::W8A8Weight &out, int64_t stride = 0, const float *up = nullptr) {
        std::vector<int8_t> kn;
        std::vector<float> sc;
        pack_int8(N, K, [&](int64_t n) {
            if (up && n >= N / 2) return up + (n - N / 2) * K;
            return w + n * (stride ? stride : K);
        }, kn, sc, false);
        return out.upload_from_i8_kn(st, ws, wsc, kn.data(), sc.data(), K, N, true, false);
    }
    static void run_mm_f16_bias(aclrtStream st, void *&ws, size_t &wsc, void *a, void *b, void *bias, void *o, int64_t M, int64_t K, int64_t N) {
        aclTensor *ta = mk2(a, M, K, ACL_FLOAT16), *tb = mk2(b, K, N, ACL_FLOAT16), *tc = mk2(o, M, N, ACL_FLOAT16);
        uint64_t w = 0; aclOpExecutor *ex = nullptr;
        if (!ta || !tb || !tc || g_cann.aclnnMmGetWorkspaceSize(ta, tb, tc, 0, &w, &ex) != 0 ||
            !qwen_cann::ensure_workspace(ws, wsc, w) || g_cann.aclnnMm(w ? ws : nullptr, w, ex, st) != 0) {
            std::fprintf(stderr, "H3 decoder matrix multiply failed\n");
            std::exit(1);
        }
        if (bias) {
            aclTensor *tbi = mk2(bias, 1, N, ACL_FLOAT16);
            float one = 1.0f; aclScalar *sc = g_cann.aclCreateScalar(&one, ACL_FLOAT);
            uint64_t wa = 0; aclOpExecutor *exa = nullptr;
            if (!tbi || !sc || g_cann.aclnnAddGetWorkspaceSize(tc, tbi, sc, tc, &wa, &exa) != 0 ||
                !qwen_cann::ensure_workspace(ws, wsc, wa) || g_cann.aclnnAdd(wa ? ws : nullptr, wa, exa, st) != 0) {
                std::fprintf(stderr, "H3 decoder bias addition failed\n");
                std::exit(1);
            }
            g_cann.aclDestroyScalar(sc); g_cann.aclDestroyTensor(tbi);
        }
        g_cann.aclDestroyTensor(ta); g_cann.aclDestroyTensor(tb); g_cann.aclDestroyTensor(tc);
    }
    static aclnnStatus run_fiav2_d64_masked(aclrtStream st, void *&ws, size_t &wsc,
                                            void *q, void *k, void *v, void *m, int64_t m_sq,
                                            void *o, int64_t B, int64_t N, int64_t Sq, int64_t Sk, double scale) {
        char layout[5] = {'B', 'N', 'S', 'D', 0};
        aclTensor *tq = mk4(q, B, N, Sq, 64, ACL_FLOAT16), *tk = mk4(k, B, N, Sk, 64, ACL_FLOAT16);
        aclTensor *tv = mk4(v, B, N, Sk, 64, ACL_FLOAT16), *to = mk4(o, B, N, Sq, 64, ACL_FLOAT16);
        aclTensor *tm = m ? mk4(m, B, 1, m_sq, Sk, ACL_BOOL) : nullptr;
        aclTensorList *kl = g_cann.aclCreateTensorList(&tk, 1), *vl = g_cann.aclCreateTensorList(&tv, 1);
        uint64_t w = 0; aclOpExecutor *ex = nullptr;
        aclnnStatus rc = g_cann.aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
            tq, kl, vl, nullptr, tm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            N, scale, 2147483647, 2147483647, layout, N, 0, 1, 0, 0, false, 0, 0, to, nullptr, &w, &ex);
        if (rc == 0) { qwen_cann::ensure_workspace(ws, wsc, w); rc = g_cann.aclnnFusedInferAttentionScoreV2(w > 0 ? ws : nullptr, w, ex, st); }
        g_cann.aclDestroyTensorList(kl); g_cann.aclDestroyTensorList(vl);
        g_cann.aclDestroyTensor(tq); g_cann.aclDestroyTensor(to);
        if (tm) g_cann.aclDestroyTensor(tm);
        return rc;
    }

    std::vector<float> norm1_w_[8], norm2_w_[8], scale1_[8], scale2_[8];
    std::vector<float> qkv_w_[8], qkv_b_[8], out_w_[8], out_b_[8], w1_w_[8], w1_b_[8], w2_w_[8], w2_b_[8];
    std::vector<float> fe_w_, fe_b_, reg_tok_, norm_out_w_, norm_out_b_, proj_w_, proj_b_, ff_proj_w_, ff_proj_b_;
};

} // namespace h3
