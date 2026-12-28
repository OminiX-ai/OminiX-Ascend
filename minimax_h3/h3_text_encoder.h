#pragma once
// =============================================================================
// Native CANN 9.3 8x Ascend 910B1 TP=8 Qwen3-VL-32B Text Encoder (50 Layers)
// Matches /tmp/Ominix-H3-MLX/minimax-h3-mlx/src/text_encoder.rs bit-for-bit!
// Outputs unnormalized hidden_states[50] [L, 5120] FP32!
// =============================================================================

#include "h3_dec_runtime.h"
#include "../qwen_common/qwen_cann_nz_ops.h"
#include "../qwen_image21/safetensors_loader.h"
#include "../qwen_tts/cp_cann_symbols.h"

#include <acl/acl.h>
#include <hccl/hccl.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace h3 {

// Encode token IDs via 50-layer Qwen3-VL-32B (TP=W across 8x 910B1, FP16 exact!)
// Returns [L * 5120] FP32 unnormalized hidden_states[50].
inline std::vector<float> encode_qwen3_vl_50l_tp(
    const std::string &text_encoder_dir,
    const std::vector<int32_t> &input_ids,
    const std::vector<HcclComm> &comms)
{
    const int W = static_cast<int>(comms.size());
    const int L = static_cast<int>(input_ids.size());
    constexpr int D = 5120;
    constexpr int Q_HEADS = 64;
    constexpr int KV_HEADS = 8;
    constexpr int HD = 128;
    constexpr int INTER = 25600;
    constexpr int NLAYERS = 50;
    constexpr float EPS = 1.0e-6f;
    constexpr double THETA = 5000000.0;

    if (W <= 0 || KV_HEADS % W || L <= 0) {
        std::fprintf(stderr, "[Qwen3VL] invalid tensor parallelism or empty input\n");
        std::exit(1);
    }
    const int LQ = Q_HEADS / W;   // 8
    const int LKV = KV_HEADS / W; // 1
    const int LI = INTER / W;     // 3200

    auto f32_to_f16 = [](float f) -> uint16_t {
        uint32_t x; std::memcpy(&x, &f, 4);
        uint32_t sign = (x >> 16) & 0x8000U;
        int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFU) - 127 + 15;
        uint32_t mant = x & 0x7FFFFFU;
        if (exp <= 0) return static_cast<uint16_t>(sign);
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFU);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
    };
    auto f16_to_f32 = [](uint16_t h) -> float {
        uint32_t sign = (static_cast<uint32_t>(h) & 0x8000U) << 16;
        uint32_t exp = (h >> 10) & 0x1FU, mant = h & 0x3FFU, x = 0;
        if (exp == 0) {
            if (mant != 0) { exp = 1; while ((mant & 0x400U) == 0) { mant <<= 1; --exp; } mant &= 0x3FFU; x = sign | ((exp + 112) << 23) | (mant << 13); }
            else x = sign;
        } else if (exp == 31) x = sign | 0x7F800000U | (mant << 13);
        else x = sign | ((exp + 112) << 23) | (mant << 13);
        float f; std::memcpy(&f, &x, 4); return f;
    };

    qimg21::SafetensorsDir st;
    if (!st.open_dir(text_encoder_dir)) {
        fprintf(stderr, "[Qwen3VL] Failed to open %s\n", text_encoder_dir.c_str());
        std::exit(1);
    }

    auto read_row_f32 = [&](const std::string &name, int64_t row_lo, int64_t n_rows, int64_t cols, std::vector<float> &out) {
        const auto *ti = st.info(name);
        if (!ti || row_lo < 0 || cols <= 0 || n_rows <= 0 ||
            (ti->dtype != "F32" && ti->dtype != "BF16" && ti->dtype != "F16") ||
            row_lo + n_rows > static_cast<int64_t>(ti->nbytes / (ti->dtype == "F32" ? 4 : 2)) / cols) {
            std::fprintf(stderr, "[Qwen3VL] invalid tensor or row for %s\n", name.c_str());
            std::exit(1);
        }
        out.resize(static_cast<size_t>(n_rows) * cols);
        const uint8_t *base = st.raw_ptr(name);
        if (ti->dtype == "BF16") {
            const uint16_t *u = reinterpret_cast<const uint16_t*>(base) + row_lo * cols;
            for (size_t i = 0; i < out.size(); ++i) out[i] = qimg21::bf16_to_f32(u[i]);
        } else if (ti->dtype == "F16") {
            const uint16_t *u = reinterpret_cast<const uint16_t*>(base) + row_lo * cols;
            for (size_t i = 0; i < out.size(); ++i) out[i] = f16_to_f32(u[i]);
        } else {
            std::memcpy(out.data(), reinterpret_cast<const float*>(base) + row_lo * cols, out.size() * 4);
        }
    };
    // Index with the signed payload shifted by 32768. Preserve the old
    // truncation, signed zero and saturation rules for both source types.
    constexpr size_t codes = 65536;
    std::vector<uint16_t> mapping(2 * codes);
    for (size_t i = 0; i < codes; ++i) {
        mapping[i ^ 0x8000] = f32_to_f16(qimg21::bf16_to_f32(static_cast<uint16_t>(i)));
        mapping[codes + (i ^ 0x8000)] = f32_to_f16(f16_to_f32(static_cast<uint16_t>(i)));
    }
    std::vector<uint32_t> order(64 * 64);
    for (int y = 0; y < 64; ++y)
        for (int x = 0; x < 64; ++x) order[y * 64 + x] = (x * 64 + y) * sizeof(uint16_t);

    // 1. Lookup embed_tokens [L, 5120] on CPU
    std::vector<float> h_init(static_cast<size_t>(L) * D);
    {
        const std::string ek = st.info("model.language_model.embed_tokens.weight")
            ? "model.language_model.embed_tokens.weight" : "model.embed_tokens.weight";
        for (int t = 0; t < L; ++t) {
            std::vector<float> row;
            read_row_f32(ek, input_ids[t], 1, D, row);
            std::memcpy(&h_init[static_cast<size_t>(t) * D], row.data(), D * 4);
        }
    }
    const std::string lpfx = st.info("model.language_model.layers.0.input_layernorm.weight")
        ? "model.language_model.layers." : "model.layers.";

    // Precompute 1D RoPE cos/sin [L, 64]
    std::vector<float> rope_cos(L * (HD / 2)), rope_sin(L * (HD / 2));
    for (int t = 0; t < L; ++t) {
        for (int d = 0; d < HD / 2; ++d) {
            double inv_f = 1.0 / std::pow(THETA, static_cast<double>(2 * d) / HD);
            double a = static_cast<double>(t) * inv_f;
            rope_cos[t * (HD / 2) + d] = static_cast<float>(std::cos(a));
            rope_sin[t * (HD / 2) + d] = static_cast<float>(std::sin(a));
        }
    }

    // The reader and consumer follow the forward pass in the same order.
    // The consumer checks the projection ID before using each slot.
    enum Projection { Query, Key, Value, Output, Gate, Up, Down, Count };
    struct Shape { const char *name; int k, n; bool split_k; };
    const Shape shapes[Count] = {
        {"self_attn.q_proj.weight", D, LQ * HD, false},
        {"self_attn.k_proj.weight", D, LKV * HD, false},
        {"self_attn.v_proj.weight", D, LKV * HD, false},
        {"self_attn.o_proj.weight", LQ * HD, D, true},
        {"mlp.gate_proj.weight", D, LI, false},
        {"mlp.up_proj.weight", D, LI, false},
        {"mlp.down_proj.weight", LI, D, true},
    };
    std::vector<float> out_f32(static_cast<size_t>(L) * D);
    std::vector<std::thread> ths;
    for (int r = 0; r < W; ++r) {
        ths.emplace_back([&, r]() {
            g_cann.aclrtSetDevice(r);
            aclrtStream stream = nullptr; g_cann.aclrtCreateStream(&stream);
            void *ws = nullptr; size_t ws_cap = 0;
            qwen_cann::ensure_workspace(ws, ws_cap, 128ULL * 1024 * 1024);

            auto mk2 = [](void *p, int64_t R, int64_t C, aclDataType dt) {
                int64_t s[2] = {R, C}, st[2] = {C, 1};
                return g_cann.aclCreateTensor(s, 2, dt, st, 0, ACL_FORMAT_ND, s, 2, p);
            };
            auto check = [&](bool ok, const char *operation) {
                if (!ok) {
                    std::fprintf(stderr, "[Qwen3VL] rank %d failed to %s\n", r, operation);
                    std::exit(1);
                }
            };
            auto alloc = [&](void *&p, size_t sz) {
                check(g_cann.aclrtMalloc(&p, std::max<size_t>(sz, 64), ACL_MEM_MALLOC_HUGE_FIRST)
                      == ACL_SUCCESS, "allocate projection buffers");
            };
            auto upload = [&](void *p, const void *src, size_t bytes) {
                check(g_cann.aclrtMemcpy(p, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE)
                      == ACL_SUCCESS, "upload tensor");
            };
            auto &aiv = H3DecRuntime::for_device(r);
            check(aiv.ensure_loaded(r), "load the AIV weight converter");
            // Read one host slice ahead of the active projection. The NPU
            // buffers can be overwritten after the previous GEMM completes.
            const size_t capacity = static_cast<size_t>(D) * std::max({LI, LQ * HD, LKV * HD});
            void *raw = nullptr, *wd = nullptr, *table = nullptr, *perm = nullptr;
            alloc(raw, capacity * 2);
            alloc(wd, capacity * 2);
            alloc(table, mapping.size() * sizeof(uint16_t));
            alloc(perm, order.size() * sizeof(uint32_t));
            upload(table, mapping.data(), mapping.size() * sizeof(uint16_t));
            upload(perm, order.data(), order.size() * sizeof(uint32_t));
            void *pinned = nullptr;
            std::vector<uint16_t> host;
            if (aclrtMallocHost(&pinned, 2 * capacity * sizeof(uint16_t)) != ACL_SUCCESS) {
                pinned = nullptr;
                host.resize(2 * capacity);
            }
            uint16_t *stage = pinned ? static_cast<uint16_t *>(pinned) : host.data();
            struct Slot {
                bool bf16 = false;
                bool split = false;
            } slots[2];
            std::mutex lock;
            std::condition_variable changed;
            int produced = 0, consumed = 0;
            auto read_projection = [&](int job) {
                const auto &shape = shapes[job % Count];
                const auto name = lpfx + std::to_string(job / Count) + "." + shape.name;
                const int64_t K = shape.k, N = shape.n;
                const bool split_k = shape.split_k;
                auto *target = stage + (job % 2) * capacity;
                const auto *ti = st.info(name);
                const int64_t pitch = split_k ? K * W : K;
                const int64_t rows = split_k ? N : N * W;
                const size_t size = static_cast<size_t>(N) * K;
                check(ti && ti->shape.size() == 2 && ti->shape[0] == rows &&
                      ti->shape[1] == pitch && size <= capacity, name.c_str());
                const auto *src = st.raw_ptr(name);
                const bool f32 = ti->dtype == "F32";
                const bool bf16 = ti->dtype == "BF16";
                check(src && (bf16 || f32 || ti->dtype == "F16") &&
                      ti->nbytes == static_cast<size_t>(rows * pitch) * (f32 ? 4 : 2), name.c_str());
                if (f32) {
                    // F32 has no 16-bit lookup key. Use the original conversion
                    // first. Its results are fixed points of the half table.
                    const float *base = reinterpret_cast<const float *>(src) + (split_k ? r*K : r*N*K);
                    for (int64_t n = 0; n < N; ++n)
                        for (int64_t k = 0; k < K; ++k)
                            target[n * K + k] = f32_to_f16(base[n * pitch + k]);
                } else {
                    check(st.read_bytes(*ti, r * size * 2, size * 2, target), "read projection rows");
                }
                slots[job % 2] = {bf16, split_k && !f32 && W > 1};
            };
            std::thread reader([&] {
                for (int job = 0; job < NLAYERS * Count; ++job) {
                    {
                        std::unique_lock<std::mutex> guard(lock);
                        changed.wait(guard, [&] { return job - consumed < 2; });
                    }
                    read_projection(job);
                    {
                        std::lock_guard<std::mutex> guard(lock);
                        ++produced;
                    }
                    changed.notify_one();
                }
            });
            auto mm_f16 = [&](void *a_d, Projection id, void *o_d) {
                {
                    std::unique_lock<std::mutex> guard(lock);
                    changed.wait(guard, [&] { return produced > consumed; });
                }
                check(id == consumed % Count, "projection order");
                const auto &shape = shapes[id];
                const int64_t K = shape.k, N = shape.n;
                const size_t size = static_cast<size_t>(K) * N;
                const Slot slot = slots[consumed % 2];
                upload(raw, stage + (consumed % 2) * capacity, size * 2);
                // Synchronous H2D has stopped reading the pinned slot.
                {
                    std::lock_guard<std::mutex> guard(lock);
                    ++consumed;
                }
                changed.notify_one();
                if (slot.split) {
                    // Each rank has read a disjoint row range. Split its
                    // columns into packets. Received rows are ordered by
                    // sending rank, so the result is exactly [N,K] again.
                    check(N % W == 0 && aiv.launch_text_split_k(stream, raw, wd, N / W, K, W),
                          "partition input channels");
                    const uint64_t part = size * sizeof(uint16_t) / W;
                    check(HcclAlltoAll(wd, part, HCCL_DATA_TYPE_INT8, raw, part, HCCL_DATA_TYPE_INT8,
                                       comms[r], stream) == HCCL_SUCCESS, "exchange projection strips");
                }
                auto *lut = static_cast<uint16_t *>(table) + (slot.bf16 ? 0 : codes);
                check(aiv.launch_text_weight_kn(stream, raw, lut, perm, wd, N, K), shape.name);
                aclTensor *ta = mk2(a_d, L, K, ACL_FLOAT16);
                aclTensor *tb = mk2(wd, K, N, ACL_FLOAT16);
                aclTensor *tc = mk2(o_d, L, N, ACL_FLOAT16);
                uint64_t need = 0;
                aclOpExecutor *ex = nullptr;
                check(ta && tb && tc &&
                      g_cann.aclnnMmGetWorkspaceSize(ta, tb, tc, 0, &need, &ex) == 0 &&
                      qwen_cann::ensure_workspace(ws, ws_cap, need) &&
                      g_cann.aclnnMm(need ? ws : nullptr, need, ex, stream) == 0 &&
                      g_cann.aclrtSynchronizeStream(stream) == ACL_SUCCESS, shape.name);
                g_cann.aclDestroyTensor(ta);
                g_cann.aclDestroyTensor(tb);
                g_cann.aclDestroyTensor(tc);
            };

            void *x_d = nullptr, *q_d = nullptr, *k_d = nullptr, *v_d = nullptr, *ao_d = nullptr, *o_d = nullptr;
            void *g_d = nullptr, *u_d = nullptr, *swi_d = nullptr, *dn_d = nullptr, *red_d = nullptr;
            alloc(x_d, L * D * 2); alloc(q_d, L * LQ * HD * 2); alloc(k_d, L * LKV * HD * 2); alloc(v_d, L * LKV * HD * 2);
            alloc(ao_d, L * LQ * HD * 2); alloc(o_d, L * D * 2); alloc(g_d, L * LI * 2); alloc(u_d, L * LI * 2);
            alloc(swi_d, L * LI * 2); alloc(dn_d, L * D * 2); alloc(red_d, L * D * 2);

            std::vector<float> x_cur = h_init; // [L, D] FP32
            std::vector<uint16_t> h16(L * D), q16(L * LQ * HD), k16(L * LKV * HD), v16(L * LKV * HD);
            std::vector<uint16_t> ao16(L * LQ * HD), g16(L * LI), u16(L * LI), s16(L * LI), r16(L * D);
            std::vector<float> qf(L * LQ * HD), kf(L * LKV * HD), vf(L * LKV * HD);

            auto rms_norm_rows = [&](const std::vector<float> &in, const std::vector<float> &nw, int rows, int dim, std::vector<uint16_t> &dst16) {
                for (int t = 0; t < rows; ++t) {
                    const float *sp = &in[t * dim];
                    double sq = 0; for (int d = 0; d < dim; ++d) sq += static_cast<double>(sp[d]) * sp[d];
                    float inv = static_cast<float>(1.0 / std::sqrt(sq / dim + EPS));
                    for (int d = 0; d < dim; ++d) dst16[t * dim + d] = f32_to_f16(sp[d] * inv * nw[d]);
                }
            };

            for (int il = 0; il < NLAYERS; ++il) {
                std::string p = lpfx + std::to_string(il) + ".";
                std::vector<float> ln1, ln2, qn, kn;
                read_row_f32(p + "input_layernorm.weight", 0, 1, D, ln1);
                read_row_f32(p + "post_attention_layernorm.weight", 0, 1, D, ln2);
                read_row_f32(p + "self_attn.q_norm.weight", 0, 1, HD, qn);
                read_row_f32(p + "self_attn.k_norm.weight", 0, 1, HD, kn);

                // 1. RMSNorm1 -> Q, K, V projections on NPU
                rms_norm_rows(x_cur, ln1, L, D, h16);
                g_cann.aclrtMemcpy(x_d, h16.size() * 2, h16.data(), h16.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE);
                mm_f16(x_d, Query, q_d);
                mm_f16(x_d, Key, k_d);
                mm_f16(x_d, Value, v_d);
                g_cann.aclrtMemcpy(q16.data(), q16.size() * 2, q_d, q16.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
                g_cann.aclrtMemcpy(k16.data(), k16.size() * 2, k_d, k16.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
                g_cann.aclrtMemcpy(v16.data(), v16.size() * 2, v_d, v16.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);

                // 2. QK-Norm + 1D split-half RoPE + Causal GQA attention (tiny L~80 -> <0.2 ms FP32 exact!)
                auto qk_norm_rope = [&](const std::vector<uint16_t> &src, const std::vector<float> &nw, int nh, std::vector<float> &dst) {
                    for (int t = 0; t < L; ++t) {
                        const float *cp = &rope_cos[t * (HD / 2)], *sp = &rope_sin[t * (HD / 2)];
                        for (int h = 0; h < nh; ++h) {
                            float tmp[HD];
                            double sq = 0;
                            for (int d = 0; d < HD; ++d) { float v = f16_to_f32(src[(t * nh + h) * HD + d]); tmp[d] = v; sq += v * v; }
                            float inv = static_cast<float>(1.0 / std::sqrt(sq / HD + EPS));
                            for (int d = 0; d < HD; ++d) tmp[d] = tmp[d] * inv * nw[d];
                            float *dp = &dst[(t * nh + h) * HD];
                            for (int d = 0; d < HD / 2; ++d) {
                                float x1 = tmp[d], x2 = tmp[d + HD / 2];
                                dp[d]          = x1 * cp[d] - x2 * sp[d];
                                dp[d + HD / 2] = x2 * cp[d] + x1 * sp[d];
                            }
                        }
                    }
                };
                qk_norm_rope(q16, qn, LQ, qf);
                qk_norm_rope(k16, kn, LKV, kf);
                for (size_t i = 0; i < vf.size(); ++i) vf[i] = f16_to_f32(v16[i]);

                const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
                const int gqa = LQ / LKV;
                for (int t = 0; t < L; ++t) {
                    for (int h = 0; h < LQ; ++h) {
                        int kvh = h / gqa;
                        const float *qp = &qf[(t * LQ + h) * HD];
                        std::vector<float> sc(t + 1);
                        float mx = -1e30f;
                        for (int s = 0; s <= t; ++s) {
                            const float *kp = &kf[(s * LKV + kvh) * HD];
                            float dot = 0; for (int d = 0; d < HD; ++d) dot += qp[d] * kp[d];
                            sc[s] = dot * scale; if (sc[s] > mx) mx = sc[s];
                        }
                        float sum = 0; for (int s = 0; s <= t; ++s) { sc[s] = std::exp(sc[s] - mx); sum += sc[s]; }
                        float inv_s = 1.0f / sum;
                        float acc[HD] = {0};
                        for (int s = 0; s <= t; ++s) {
                            float w = sc[s] * inv_s;
                            const float *vp = &vf[(s * LKV + kvh) * HD];
                            for (int d = 0; d < HD; ++d) acc[d] += w * vp[d];
                        }
                        for (int d = 0; d < HD; ++d) ao16[(t * LQ + h) * HD + d] = f32_to_f16(acc[d]);
                    }
                }

                // 3. O_proj + HcclAllReduce(SUM) + residual
                g_cann.aclrtMemcpy(ao_d, ao16.size() * 2, ao16.data(), ao16.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE);
                mm_f16(ao_d, Output, o_d);
                HcclAllReduce(o_d, red_d, static_cast<uint64_t>(L) * D, HCCL_DATA_TYPE_FP16, HCCL_REDUCE_SUM, comms[r], stream);
                g_cann.aclrtSynchronizeStream(stream);
                g_cann.aclrtMemcpy(r16.data(), r16.size() * 2, red_d, r16.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
                for (size_t i = 0; i < x_cur.size(); ++i) x_cur[i] += f16_to_f32(r16[i]);

                // 4. RMSNorm2 + SwiGLU MLP + HcclAllReduce(SUM) + residual
                rms_norm_rows(x_cur, ln2, L, D, h16);
                g_cann.aclrtMemcpy(x_d, h16.size() * 2, h16.data(), h16.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE);
                mm_f16(x_d, Gate, g_d);
                mm_f16(x_d, Up, u_d);
                g_cann.aclrtMemcpy(g16.data(), g16.size() * 2, g_d, g16.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
                g_cann.aclrtMemcpy(u16.data(), u16.size() * 2, u_d, u16.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
                for (size_t i = 0; i < g16.size(); ++i) {
                    float gv = f16_to_f32(g16[i]), uv = f16_to_f32(u16[i]);
                    s16[i] = f32_to_f16((gv / (1.0f + std::exp(-gv))) * uv);
                }
                g_cann.aclrtMemcpy(swi_d, s16.size() * 2, s16.data(), s16.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE);
                mm_f16(swi_d, Down, dn_d);
                HcclAllReduce(dn_d, red_d, static_cast<uint64_t>(L) * D, HCCL_DATA_TYPE_FP16, HCCL_REDUCE_SUM, comms[r], stream);
                g_cann.aclrtSynchronizeStream(stream);
                g_cann.aclrtMemcpy(r16.data(), r16.size() * 2, red_d, r16.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
                for (size_t i = 0; i < x_cur.size(); ++i) x_cur[i] += f16_to_f32(r16[i]);
            }
            reader.join();
            if (pinned) aclrtFreeHost(pinned);
            for (void *buf : {raw, wd, table, perm}) qwen_cann::free_dev_ptr(buf);
            if (r == 0) out_f32 = x_cur;
            for (void *p : {x_d, q_d, k_d, v_d, ao_d, o_d, g_d, u_d, swi_d, dn_d, red_d, ws}) qwen_cann::free_dev_ptr(p);
            g_cann.aclrtDestroyStream(stream);
        });
    }
    for (auto &th : ths) th.join();
    st.close();
    return out_f32;
}

} // namespace h3
