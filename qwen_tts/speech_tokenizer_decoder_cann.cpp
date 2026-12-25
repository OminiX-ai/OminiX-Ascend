#include <thread>
#include "speech_tokenizer_decoder_cann.h"
#include "../qwen_common/ascend_kernels/qwen_aiv_runtime.h"
#include "../qwen_common/qwen_cann_nz_ops.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

inline aclTensor *v_nchw(void *ptr, const std::vector<int64_t> &dims, aclDataType dt) {
    std::vector<int64_t> strides(dims.size(), 1);
    for (int i = (int)dims.size() - 2; i >= 0; --i) strides[i] = strides[i + 1] * dims[i + 1];
    return g_cann.aclCreateTensor(
        dims.data(), static_cast<uint64_t>(dims.size()), dt,
        strides.data(), 0, ACL_FORMAT_NCHW,
        dims.data(), static_cast<uint64_t>(dims.size()), ptr);
}

inline aclTensor *v_nd(void *ptr, const std::vector<int64_t> &dims, aclDataType dt) {
    return qwen_cann::create_nd_tensor(ptr, dt, dims);
}

inline aclTensor *v_strided(void *ptr, const std::vector<int64_t> &dims,
                            const std::vector<int64_t> &strides, aclDataType dt) {
    int64_t storage_len = 0;
    if (!dims.empty()) {
        int64_t max_off = 0;
        for (size_t i = 0; i < dims.size(); ++i) {
            if (dims[i] > 0) max_off += (dims[i] - 1) * strides[i];
        }
        storage_len = max_off + 1;
    }
    return g_cann.aclCreateTensor(
        dims.data(), static_cast<uint64_t>(dims.size()), dt,
        strides.data(), 0, ACL_FORMAT_ND,
        &storage_len, 1, ptr);
}

static bool extract_f32_tensor(ggml_context *ctx, const char *name, std::vector<float> &out) {
    ggml_tensor *t = ggml_get_tensor(ctx, name);
    if (!t || !t->data) {
        fprintf(stderr, "[voc_cann] missing tensor: %s\n", name);
        return false;
    }
    const int64_t n = ggml_nelements(t);
    out.resize(static_cast<size_t>(n));
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), t->data, static_cast<size_t>(n) * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        const auto *src = reinterpret_cast<const uint16_t *>(t->data);
        for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = qwen_quant::f16_to_f32(src[i]);
    } else {
        fprintf(stderr, "[voc_cann] unsupported dtype %d for %s\n", (int)t->type, name);
        return false;
    }
    return true;
}

static bool upload_f32(void *&dev, const float *host, size_t n) {
    const size_t bytes = n * sizeof(float);
    if (g_cann.aclrtMalloc(&dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return false;
    return g_cann.aclrtMemcpy(dev, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
}

static bool upload_f32_transposed(void *&dev, const float *src_nk, int N, int K) {
    std::vector<float> t(static_cast<size_t>(K) * N);
    for (int n = 0; n < N; ++n) {
        const float *row = src_nk + static_cast<size_t>(n) * K;
        for (int k = 0; k < K; ++k) t[static_cast<size_t>(k) * N + n] = row[k];
    }
    return upload_f32(dev, t.data(), t.size());
}

} // namespace

SpeechTokenizerDecoderCann::~SpeechTokenizerDecoderCann() {
    release_all_();
}

void SpeechTokenizerDecoderCann::invalidate_graphs_() {
    if (g_cann.aclmdlRIDestroy) {
        for (auto &kv : graphs_) {
            if (kv.second) g_cann.aclmdlRIDestroy(kv.second);
        }
    }
    graphs_.clear();
}

void SpeechTokenizerDecoderCann::release_all_() {
    if (!ready_) return;
    invalidate_graphs_();
    for (auto &kv : mask_cache_) qwen_cann::free_dev_ptr(kv.second);
    mask_cache_.clear();

    auto F = [](void *&p) { qwen_cann::free_dev_ptr(p); };
    F(pre_conv_w_); F(pre_conv_b_);
    F(pt_in_wt_); F(pt_in_b_); F(pt_out_wt_); F(pt_out_b_); F(pt_norm_w_);
    F(rope_cos_f16_); F(rope_sin_f16_);
    for (auto &l : pt_layers_) {
        F(l.in_ln_w); F(l.post_ln_w); F(l.attn_scale); F(l.mlp_scale);
        F(l.qkv_wt); F(l.o_wt); F(l.gate_wt); F(l.up_wt); F(l.down_wt);
    }
    for (auto &u : ups_) {
        F(u.tconv_w); F(u.tconv_b); F(u.dw_w); F(u.dw_b);
        F(u.ln_w); F(u.ln_b); F(u.pw1_wt); F(u.pw1_b); F(u.pw2_wt); F(u.pw2_b); F(u.gamma);
    }
    F(voc_init_w_); F(voc_init_b_);
    for (auto &b : voc_blocks_) {
        F(b.snake.a_dev); F(b.snake.inv_b_dev);
        F(b.tc_w); F(b.tc_b);
        for (auto &r : b.res) {
            F(r.act1.a_dev); F(r.act1.inv_b_dev); F(r.c1_w); F(r.c1_b);
            F(r.act2.a_dev); F(r.act2.inv_b_dev); F(r.c2_w); F(r.c2_b);
        }
    }
    F(voc_final_snake_.a_dev); F(voc_final_snake_.inv_b_dev);
    F(voc_final_w_); F(voc_final_b_);

    F(in_rvq_dev_); F(buf_a_); F(buf_b_); F(buf_c_); F(buf_d_);
    F(pt_cur_); F(pt_norm_); F(pt_qkv_);
    F(pt_q32_); F(pt_k32_); F(pt_v32_);
    F(pt_q16_); F(pt_k16_); F(pt_v16_);
    F(pt_attn16_); F(pt_attn32_); F(pt_tmp512_);
    F(pt_gate_); F(pt_up_); F(pt_silu_); F(pt_rstd_);
    F(up_ln_mean_); F(up_ln_rstd_); F(up_pw_);
    F(out_audio_dev_); F(ws_dev_);
    ws_cap_ = 0; cur_cap_T_ = 0;
    if (stream_) { g_cann.aclrtDestroyStream(stream_); stream_ = nullptr; }
    ready_ = false;
}

bool SpeechTokenizerDecoderCann::ensure_ws_(uint64_t need) {
    if (need == 0) return true;
    return qwen_cann::ensure_workspace(ws_dev_, ws_cap_, need);
}

bool SpeechTokenizerDecoderCann::load(const std::string &gguf_path, int device_id) {
    release_all_();
    if (!cp_cann_load_symbols() || !g_cann.has_convolution() || !g_cann.has_layer_norm() ||
        !g_cann.aclnnTanh || !g_cann.aclnnConstantPadNd || !g_cann.aclnnPermute || !g_cann.aclnnSlice ||
        !g_cann.has_rope_v2() || !g_cann.has_addmm()) {
        fprintf(stderr, "[voc_cann] missing required CANN 9.3 symbols\n");
        return false;
    }
    device_id_ = device_id;
    g_cann.aclrtSetDevice(device_id_);
    if (!qwen_aiv::QwenAivRuntime::instance().init()) {
        fprintf(stderr, "[voc_cann] AIV runtime init failed\n");
        return false;
    }
    if (g_cann.aclrtCreateStream(&stream_) != ACL_SUCCESS) return false;

    ggml_context *ctx = nullptr;
    gguf_init_params params{};
    params.no_alloc = false;
    params.ctx = &ctx;
    gguf_context *gg = gguf_init_from_file(gguf_path.c_str(), params);
    if (!gg || !ctx) {
        fprintf(stderr, "[voc_cann] failed to open %s\n", gguf_path.c_str());
        return false;
    }

    auto load_upload = [&](const char *name, void *&dev) -> bool {
        std::vector<float> h;
        return extract_f32_tensor(ctx, name, h) && upload_f32(dev, h.data(), h.size());
    };
    auto load_upload_t = [&](const char *name, int N, int K, void *&dev) -> bool {
        std::vector<float> h;
        return extract_f32_tensor(ctx, name, h) && (int)h.size() == N * K &&
               upload_f32_transposed(dev, h.data(), N, K);
    };
    auto load_snake = [&](const std::string &prefix, SnakeDev &s) -> bool {
        std::vector<float> a, b;
        if (!extract_f32_tensor(ctx, (prefix + ".alpha").c_str(), a) ||
            !extract_f32_tensor(ctx, (prefix + ".beta").c_str(), b) || a.size() != b.size()) {
            return false;
        }
        std::vector<float> ea(a.size()), invb(b.size());
        for (size_t i = 0; i < a.size(); ++i) {
            ea[i]   = std::exp(a[i]);
            invb[i] = std::exp(-b[i]);
        }
        return upload_f32(s.a_dev, ea.data(), ea.size()) &&
               upload_f32(s.inv_b_dev, invb.data(), invb.size());
    };

    rvq_proj_.assign(16, std::vector<float>(2048 * 512, 0.0f));
    auto precompute_rvq = [&](const std::string &prefix, int q_start, int n_q) -> bool {
        std::vector<float> proj;
        if (!extract_f32_tensor(ctx, (prefix + ".output_proj.weight").c_str(), proj)) return false;
        for (int i = 0; i < n_q; ++i) {
            std::vector<float> esum, usage;
            std::string lp = prefix + ".vq.layers." + std::to_string(i) + "._codebook.";
            if (!extract_f32_tensor(ctx, (lp + "embedding_sum").c_str(), esum) ||
                !extract_f32_tensor(ctx, (lp + "cluster_usage").c_str(), usage)) return false;
            float *dst = rvq_proj_[static_cast<size_t>(q_start + i)].data();
            const int n_thr = 16;
            std::vector<std::thread> ts;
            ts.reserve(n_thr);
            for (int tid = 0; tid < n_thr; ++tid) {
                ts.emplace_back([&, tid]() {
                    const int c0 = (2048 * tid) / n_thr;
                    const int c1 = (2048 * (tid + 1)) / n_thr;
                    for (int c = c0; c < c1; ++c) {
                        const float inv_u = 1.0f / usage[static_cast<size_t>(c)];
                        const float *erow = esum.data() + static_cast<size_t>(c) * 256;
                        float *orow = dst + static_cast<size_t>(c) * 512;
                        for (int o = 0; o < 512; ++o) {
                            const float *prow = proj.data() + static_cast<size_t>(o) * 256;
                            float acc = 0.0f;
                            for (int d = 0; d < 256; ++d) acc += prow[d] * erow[d];
                            orow[o] = acc * inv_u;
                        }
                    }
                });
            }
            for (auto &th : ts) th.join();
        }
        return true;
    };
    bool ok = precompute_rvq("quantizer.rvq_first", 0, 1) &&
              precompute_rvq("quantizer.rvq_rest",  1, 15);

    ok = ok && load_upload("pre_conv.conv.weight", pre_conv_w_) &&
               load_upload("pre_conv.conv.bias",   pre_conv_b_) &&
               load_upload_t("pre_transformer.input_proj.weight",  512, 1024, pt_in_wt_) &&
               load_upload("pre_transformer.input_proj.bias",      pt_in_b_) &&
               load_upload_t("pre_transformer.output_proj.weight", 1024, 512, pt_out_wt_) &&
               load_upload("pre_transformer.output_proj.bias",     pt_out_b_) &&
               load_upload("pre_transformer.norm.weight",          pt_norm_w_);

    for (int il = 0; ok && il < 8; ++il) {
        std::string lp = "pre_transformer.layers." + std::to_string(il) + ".";
        auto &L = pt_layers_[il];
        std::vector<float> wq, wk, wv;
        ok = extract_f32_tensor(ctx, (lp + "self_attn.q_proj.weight").c_str(), wq) &&
             extract_f32_tensor(ctx, (lp + "self_attn.k_proj.weight").c_str(), wk) &&
             extract_f32_tensor(ctx, (lp + "self_attn.v_proj.weight").c_str(), wv);
        if (ok) {
            std::vector<float> qkv_t(static_cast<size_t>(512) * 3072);
            for (int r = 0; r < 1024; ++r) {
                for (int k = 0; k < 512; ++k) {
                    qkv_t[static_cast<size_t>(k) * 3072 + r]        = wq[static_cast<size_t>(r) * 512 + k];
                    qkv_t[static_cast<size_t>(k) * 3072 + 1024 + r] = wk[static_cast<size_t>(r) * 512 + k];
                    qkv_t[static_cast<size_t>(k) * 3072 + 2048 + r] = wv[static_cast<size_t>(r) * 512 + k];
                }
            }
            ok = upload_f32(L.qkv_wt, qkv_t.data(), qkv_t.size());
        }
        ok = ok &&
             load_upload_t((lp + "self_attn.o_proj.weight").c_str(), 512, 1024, L.o_wt) &&
             load_upload_t((lp + "mlp.gate_proj.weight").c_str(),    1024, 512, L.gate_wt) &&
             load_upload_t((lp + "mlp.up_proj.weight").c_str(),      1024, 512, L.up_wt) &&
             load_upload_t((lp + "mlp.down_proj.weight").c_str(),    512, 1024, L.down_wt) &&
             load_upload((lp + "input_layernorm.weight").c_str(),          L.in_ln_w) &&
             load_upload((lp + "post_attention_layernorm.weight").c_str(), L.post_ln_w) &&
             load_upload((lp + "self_attn_layer_scale.scale").c_str(),     L.attn_scale) &&
             load_upload((lp + "mlp_layer_scale.scale").c_str(),           L.mlp_scale);
    }

    if (ok) {
        std::vector<uint16_t> hcos(MAX_T * 64), hsin(MAX_T * 64);
        for (int p = 0; p < MAX_T; ++p) {
            for (int i = 0; i < 32; ++i) {
                double inv_f = 1.0 / std::pow(10000.0, (2.0 * i) / 64.0);
                double ang = p * inv_f;
                uint16_t ch = qwen_quant::f32_to_f16(static_cast<float>(std::cos(ang)));
                uint16_t sh = qwen_quant::f32_to_f16(static_cast<float>(std::sin(ang)));
                hcos[p * 64 + i]      = ch;
                hcos[p * 64 + i + 32] = ch;
                hsin[p * 64 + i]      = sh;
                hsin[p * 64 + i + 32] = sh;
            }
        }
        const size_t rb = hcos.size() * sizeof(uint16_t);
        ok = (g_cann.aclrtMalloc(&rope_cos_f16_, rb, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) &&
             (g_cann.aclrtMalloc(&rope_sin_f16_, rb, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) &&
             (g_cann.aclrtMemcpy(rope_cos_f16_, rb, hcos.data(), rb, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
             (g_cann.aclrtMemcpy(rope_sin_f16_, rb, hsin.data(), rb, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
    }

    for (int i = 0; ok && i < 2; ++i) {
        std::string bp = "upsample." + std::to_string(i) + ".";
        auto &u = ups_[i];
        ok = load_upload((bp + "0.conv.weight").c_str(),        u.tconv_w) &&
             load_upload((bp + "0.conv.bias").c_str(),          u.tconv_b) &&
             load_upload((bp + "1.dwconv.conv.weight").c_str(), u.dw_w) &&
             load_upload((bp + "1.dwconv.conv.bias").c_str(),   u.dw_b) &&
             load_upload((bp + "1.norm.weight").c_str(),        u.ln_w) &&
             load_upload((bp + "1.norm.bias").c_str(),          u.ln_b) &&
             load_upload_t((bp + "1.pwconv1.weight").c_str(), 4096, 1024, u.pw1_wt) &&
             load_upload((bp + "1.pwconv1.bias").c_str(),       u.pw1_b) &&
             load_upload_t((bp + "1.pwconv2.weight").c_str(), 1024, 4096, u.pw2_wt) &&
             load_upload((bp + "1.pwconv2.bias").c_str(),       u.pw2_b) &&
             load_upload((bp + "1.gamma").c_str(),              u.gamma);
    }

    ok = ok && load_upload("decoder.0.conv.weight", voc_init_w_) &&
               load_upload("decoder.0.conv.bias",   voc_init_b_);

    const int v_cin[4]    = {1536, 768, 384, 192};
    const int v_cout[4]   = {768,  384, 192, 96};
    const int v_k[4]      = {16,   10,  8,   6};
    const int v_stride[4] = {8,    5,   4,   3};
    for (int i = 0; ok && i < 4; ++i) {
        std::string bp = "decoder." + std::to_string(i + 1) + ".block.";
        auto &B = voc_blocks_[i];
        B.cin = v_cin[i]; B.cout_c = v_cout[i]; B.k = v_k[i]; B.stride = v_stride[i];
        ok = load_snake(bp + "0", B.snake) &&
             load_upload((bp + "1.conv.weight").c_str(), B.tc_w) &&
             load_upload((bp + "1.conv.bias").c_str(),   B.tc_b);
        for (int j = 0; ok && j < 3; ++j) {
            std::string rp = bp + std::to_string(j + 2) + ".";
            auto &R = B.res[j];
            ok = load_snake(rp + "act1", R.act1) &&
                 load_upload((rp + "conv1.conv.weight").c_str(), R.c1_w) &&
                 load_upload((rp + "conv1.conv.bias").c_str(),   R.c1_b) &&
                 load_snake(rp + "act2", R.act2) &&
                 load_upload((rp + "conv2.conv.weight").c_str(), R.c2_w) &&
                 load_upload((rp + "conv2.conv.bias").c_str(),   R.c2_b);
        }
    }
    ok = ok && load_snake("decoder.5", voc_final_snake_) &&
               load_upload("decoder.6.conv.weight", voc_final_w_) &&
               load_upload("decoder.6.conv.bias",   voc_final_b_);

    gguf_free(gg);
    ggml_free(ctx);

    if (!ok) {
        release_all_();
        return false;
    }

    ready_ = true;
    if (!ensure_capacity_(96)) {
        release_all_();
        return false;
    }
    printf("[voc_cann] Native CANN 9.3 AclGraph Neural Vocoder ENABLED (271 tensors + 48c SnakeBeta + precomputed RVQ)\n");
    return true;
}

bool SpeechTokenizerDecoderCann::ensure_capacity_(int T) {
    if (T <= cur_cap_T_) return true;
    invalidate_graphs_();
    auto F = [](void *&p) { qwen_cann::free_dev_ptr(p); };
    F(in_rvq_dev_); F(buf_a_); F(buf_b_); F(buf_c_); F(buf_d_);
    F(pt_cur_); F(pt_norm_); F(pt_qkv_);
    F(pt_q32_); F(pt_k32_); F(pt_v32_);
    F(pt_q16_); F(pt_k16_); F(pt_v16_);
    F(pt_attn16_); F(pt_attn32_); F(pt_tmp512_);
    F(pt_gate_); F(pt_up_); F(pt_silu_); F(pt_rstd_);
    F(up_ln_mean_); F(up_ln_rstd_); F(up_pw_);
    F(out_audio_dev_);

    const int cap = std::max(T, 96);
    const size_t peak_elems = static_cast<size_t>(96) * (static_cast<size_t>(1920) * cap + 128);
    const size_t peak_bytes = peak_elems * sizeof(float);

    auto A = [&](void *&p, size_t bytes) -> bool {
        return g_cann.aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    };
    bool ok =
        A(in_rvq_dev_,    static_cast<size_t>(512) * cap * sizeof(float)) &&
        A(buf_a_,         peak_bytes) &&
        A(buf_b_,         peak_bytes) &&
        A(buf_c_,         peak_bytes) &&
        A(buf_d_,         peak_bytes) &&
        A(pt_cur_,        static_cast<size_t>(cap) * 512 * sizeof(float)) &&
        A(pt_norm_,       static_cast<size_t>(cap) * 512 * sizeof(float)) &&
        A(pt_qkv_,        static_cast<size_t>(cap) * 3072 * sizeof(float)) &&
        A(pt_q32_,        static_cast<size_t>(cap) * 1024 * sizeof(float)) &&
        A(pt_k32_,        static_cast<size_t>(cap) * 1024 * sizeof(float)) &&
        A(pt_v32_,        static_cast<size_t>(cap) * 1024 * sizeof(float)) &&
        A(pt_q16_,        static_cast<size_t>(cap) * 1024 * sizeof(uint16_t)) &&
        A(pt_k16_,        static_cast<size_t>(cap) * 1024 * sizeof(uint16_t)) &&
        A(pt_v16_,        static_cast<size_t>(cap) * 1024 * sizeof(uint16_t)) &&
        A(pt_attn16_,     static_cast<size_t>(cap) * 1024 * sizeof(uint16_t)) &&
        A(pt_attn32_,     static_cast<size_t>(cap) * 1024 * sizeof(float)) &&
        A(pt_tmp512_,     static_cast<size_t>(cap) * 512 * sizeof(float)) &&
        A(pt_gate_,       static_cast<size_t>(cap) * 1024 * sizeof(float)) &&
        A(pt_up_,         static_cast<size_t>(cap) * 1024 * sizeof(float)) &&
        A(pt_silu_,       static_cast<size_t>(cap) * 1024 * sizeof(float)) &&
        A(pt_rstd_,       static_cast<size_t>(cap) * sizeof(float)) &&
        A(up_ln_mean_,    static_cast<size_t>(4) * cap * sizeof(float)) &&
        A(up_ln_rstd_,    static_cast<size_t>(4) * cap * sizeof(float)) &&
        A(up_pw_,         static_cast<size_t>(4) * cap * 4096 * sizeof(float)) &&
        A(out_audio_dev_, static_cast<size_t>(1920) * cap * sizeof(float));
    if (ok) cur_cap_T_ = cap;
    return ok;
}

void *SpeechTokenizerDecoderCann::get_mask_f16_(int T) {
    auto it = mask_cache_.find(T);
    if (it != mask_cache_.end()) return it->second;
    std::vector<uint16_t> m(static_cast<size_t>(T) * T, 0xFC00U);
    for (int i = 0; i < T; ++i) {
        int j0 = std::max(0, i - SLIDING_WINDOW + 1);
        for (int j = j0; j <= i; ++j) m[static_cast<size_t>(i) * T + j] = 0x0000U;
    }
    void *dev = nullptr;
    const size_t bytes = m.size() * sizeof(uint16_t);
    if (g_cann.aclrtMalloc(&dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return nullptr;
    g_cann.aclrtMemcpy(dev, bytes, m.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    mask_cache_[T] = dev;
    return dev;
}



bool SpeechTokenizerDecoderCann::run_forward_ops_(int T) {
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    const int8_t cube_math = 1;
    float zero_f = 0.0f, one_f = 1.0f;
    aclScalar *sc_zero = g_cann.aclCreateScalar(&zero_f, ACL_FLOAT);
    aclScalar *sc_one  = g_cann.aclCreateScalar(&one_f,  ACL_FLOAT);

    auto do_pad_left = [&](void *in_dev, int C, int L, int pad_l, void *out_dev) -> bool {
        if (pad_l == 0) {
            return g_cann.aclrtMemcpyAsync(out_dev, (size_t)C * L * 4, in_dev, (size_t)C * L * 4,
                                           ACL_MEMCPY_DEVICE_TO_DEVICE, stream_) == ACL_SUCCESS;
        }
        aclTensor *ti = v_nd(in_dev,  {1, C, 1, L}, ACL_FLOAT);
        aclTensor *to = v_nd(out_dev, {1, C, 1, L + pad_l}, ACL_FLOAT);
        int64_t p_arr[2] = {pad_l, 0};
        aclIntArray *pad = g_cann.aclCreateIntArray(p_arr, 2);
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        aclnnStatus st = g_cann.aclnnConstantPadNdGetWorkspaceSize(ti, pad, sc_zero, to, &ws, &ex);
        if (st != 0) fprintf(stderr, "[voc_cann] FAIL line=%d st=%d\n", __LINE__, (int)st);
        bool ok = (st == 0) && ensure_ws_(ws) &&
                  (g_cann.aclnnConstantPadNd(ws ? ws_dev_ : nullptr, ws, ex, stream_) == 0);
        g_cann.aclDestroyIntArray(pad);
        g_cann.aclDestroyTensor(ti); g_cann.aclDestroyTensor(to);
        return ok;
    };

    auto do_conv1d = [&](void *in_dev, int Cin, int L_in,
                         void *w_dev, void *b_dev, int Cout, int K, int dil, int groups,
                         void *out_dev, int L_out) -> bool {
        aclTensor *ti = v_nchw(in_dev,  {1, Cin, 1, L_in}, ACL_FLOAT);
        aclTensor *tw = v_nchw(w_dev,   {Cout, Cin / groups, 1, K}, ACL_FLOAT);
        aclTensor *tb = b_dev ? v_nd(b_dev, {Cout}, ACL_FLOAT) : nullptr;
        aclTensor *to = v_nchw(out_dev, {1, Cout, 1, L_out}, ACL_FLOAT);
        int64_t st_a[2] = {1, 1}, pa_a[2] = {0, 0}, di_a[2] = {1, dil}, op_a[2] = {0, 0};
        aclIntArray *a_s = g_cann.aclCreateIntArray(st_a, 2);
        aclIntArray *a_p = g_cann.aclCreateIntArray(pa_a, 2);
        aclIntArray *a_d = g_cann.aclCreateIntArray(di_a, 2);
        aclIntArray *a_o = g_cann.aclCreateIntArray(op_a, 2);
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        aclnnStatus st = g_cann.aclnnConvolutionGetWorkspaceSize(
            ti, tw, tb, a_s, a_p, a_d, false, a_o, groups, to, cube_math, &ws, &ex);
        if (st != 0) fprintf(stderr, "[voc_cann] FAIL line=%d st=%d\n", __LINE__, (int)st);
        bool ok = (st == 0) && ensure_ws_(ws) &&
                  (g_cann.aclnnConvolution(ws ? ws_dev_ : nullptr, ws, ex, stream_) == 0);
        g_cann.aclDestroyIntArray(a_s); g_cann.aclDestroyIntArray(a_p);
        g_cann.aclDestroyIntArray(a_d); g_cann.aclDestroyIntArray(a_o);
        g_cann.aclDestroyTensor(ti); g_cann.aclDestroyTensor(tw);
        if (tb) g_cann.aclDestroyTensor(tb);
        g_cann.aclDestroyTensor(to);
        return ok;
    };

    auto do_causal_conv1d = [&](void *in_dev, int Cin, int L,
                                void *w_dev, void *b_dev, int Cout, int K, int dil, int groups,
                                void *pad_scratch, void *out_dev) -> bool {
        int pad_l = (K - 1) * dil;
        if (pad_l > 0) {
            if (!do_pad_left(in_dev, Cin, L, pad_l, pad_scratch)) return false;
            return do_conv1d(pad_scratch, Cin, L + pad_l, w_dev, b_dev, Cout, K, dil, groups, out_dev, L);
        }
        return do_conv1d(in_dev, Cin, L, w_dev, b_dev, Cout, K, dil, groups, out_dev, L);
    };

    auto do_causal_tconv1d = [&](void *in_dev, int Cin, int L,
                                 void *w_dev, void *b_dev, int Cout, int K, int stride,
                                 void *raw_scratch, void *out_dev) -> bool {
        int L_raw = (L - 1) * stride + K;
        int L_out = L * stride;
        void *dst = (L_raw == L_out) ? out_dev : raw_scratch;
        aclTensor *ti = v_nchw(in_dev, {1, Cin, 1, L}, ACL_FLOAT);
        aclTensor *tw = v_nchw(w_dev,  {Cin, Cout, 1, K}, ACL_FLOAT);
        aclTensor *tb = b_dev ? v_nd(b_dev, {Cout}, ACL_FLOAT) : nullptr;
        aclTensor *to = v_nchw(dst,    {1, Cout, 1, L_raw}, ACL_FLOAT);
        int64_t st_a[2] = {1, stride}, pa_a[2] = {0, 0}, di_a[2] = {1, 1}, op_a[2] = {0, 0};
        aclIntArray *a_s = g_cann.aclCreateIntArray(st_a, 2);
        aclIntArray *a_p = g_cann.aclCreateIntArray(pa_a, 2);
        aclIntArray *a_d = g_cann.aclCreateIntArray(di_a, 2);
        aclIntArray *a_o = g_cann.aclCreateIntArray(op_a, 2);
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        aclnnStatus st = g_cann.aclnnConvolutionGetWorkspaceSize(
            ti, tw, tb, a_s, a_p, a_d, true, a_o, 1, to, cube_math, &ws, &ex);
        if (st != 0) fprintf(stderr, "[voc_cann] FAIL line=%d st=%d\n", __LINE__, (int)st);
        bool ok = (st == 0) && ensure_ws_(ws) &&
                  (g_cann.aclnnConvolution(ws ? ws_dev_ : nullptr, ws, ex, stream_) == 0);
        g_cann.aclDestroyIntArray(a_s); g_cann.aclDestroyIntArray(a_p);
        g_cann.aclDestroyIntArray(a_d); g_cann.aclDestroyIntArray(a_o);
        g_cann.aclDestroyTensor(ti); g_cann.aclDestroyTensor(tw);
        if (tb) g_cann.aclDestroyTensor(tb);
        g_cann.aclDestroyTensor(to);
        if (!ok) return false;
        if (L_raw != L_out) {
            aclTensor *tr = v_nd(raw_scratch, {1, Cout, 1, L_raw}, ACL_FLOAT);
            aclTensor *ts = v_nd(out_dev,     {1, Cout, 1, L_out}, ACL_FLOAT);
            uint64_t sws = 0; aclOpExecutor *sex = nullptr;
            aclnnStatus sst = g_cann.aclnnSliceGetWorkspaceSize(tr, 3, 0, L_out, 1, ts, &sws, &sex);
            if (sst != 0) fprintf(stderr, "[voc_cann] FAIL slice line=%d st=%d\n", __LINE__, (int)sst);
            ok = (sst == 0) && ensure_ws_(sws) &&
                 (g_cann.aclnnSlice(sws ? ws_dev_ : nullptr, sws, sex, stream_) == 0);
            g_cann.aclDestroyTensor(tr); g_cann.aclDestroyTensor(ts);
        }
        return ok;
    };

    auto do_transpose2d = [&](void *in_dev, int R, int C, void *out_dev) -> bool {
        aclTensor *ti = v_nd(in_dev,  {R, C}, ACL_FLOAT);
        aclTensor *to = v_nd(out_dev, {C, R}, ACL_FLOAT);
        int64_t dm[2] = {1, 0};
        aclIntArray *da = g_cann.aclCreateIntArray(dm, 2);
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        aclnnStatus st = g_cann.aclnnPermuteGetWorkspaceSize(ti, da, to, &ws, &ex);
        if (st != 0) fprintf(stderr, "[voc_cann] FAIL line=%d st=%d\n", __LINE__, (int)st);
        bool ok = (st == 0) && ensure_ws_(ws) &&
                  (g_cann.aclnnPermute(ws ? ws_dev_ : nullptr, ws, ex, stream_) == 0);
        g_cann.aclDestroyIntArray(da);
        g_cann.aclDestroyTensor(ti); g_cann.aclDestroyTensor(to);
        return ok;
    };

    auto do_mm = [&](void *a_dev, int M, int K, void *b_dev, int N, void *c_dev) -> bool {
        aclTensor *ta = v_nd(a_dev, {M, K}, ACL_FLOAT);
        aclTensor *tb = v_nd(b_dev, {K, N}, ACL_FLOAT);
        aclTensor *tc = v_nd(c_dev, {M, N}, ACL_FLOAT);
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        aclnnStatus st = g_cann.aclnnMmGetWorkspaceSize(ta, tb, tc, cube_math, &ws, &ex);
        if (st != 0) fprintf(stderr, "[voc_cann] FAIL line=%d st=%d\n", __LINE__, (int)st);
        bool ok = (st == 0) && ensure_ws_(ws) &&
                  (g_cann.aclnnMm(ws ? ws_dev_ : nullptr, ws, ex, stream_) == 0);
        g_cann.aclDestroyTensor(ta); g_cann.aclDestroyTensor(tb); g_cann.aclDestroyTensor(tc);
        return ok;
    };

    auto do_addmm = [&](void *bias_dev, void *a_dev, int M, int K, void *b_dev, int N, void *c_dev) -> bool {
        aclTensor *tbi = v_nd(bias_dev, {N}, ACL_FLOAT);
        aclTensor *ta  = v_nd(a_dev, {M, K}, ACL_FLOAT);
        aclTensor *tb  = v_nd(b_dev, {K, N}, ACL_FLOAT);
        aclTensor *tc  = v_nd(c_dev, {M, N}, ACL_FLOAT);
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        aclnnStatus st = g_cann.aclnnAddmmGetWorkspaceSize(tbi, ta, tb, sc_one, sc_one, tc, cube_math, &ws, &ex);
        if (st != 0) fprintf(stderr, "[voc_cann] FAIL line=%d st=%d\n", __LINE__, (int)st);
        bool ok = (st == 0) && ensure_ws_(ws) &&
                  (g_cann.aclnnAddmm(ws ? ws_dev_ : nullptr, ws, ex, stream_) == 0);
        g_cann.aclDestroyTensor(tbi); g_cann.aclDestroyTensor(ta);
        g_cann.aclDestroyTensor(tb);  g_cann.aclDestroyTensor(tc);
        return ok;
    };

    auto do_rmsnorm = [&](void *x_dev, void *w_dev, int M, int D, void *y_dev) -> bool {
        aclTensor *tx = v_nd(x_dev, {M, D}, ACL_FLOAT);
        aclTensor *tw = v_nd(w_dev, {D},    ACL_FLOAT);
        aclTensor *ty = v_nd(y_dev, {M, D}, ACL_FLOAT);
        aclTensor *tr = v_nd(pt_rstd_, {M, 1}, ACL_FLOAT);
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        aclnnStatus st = g_cann.aclnnRmsNormGetWorkspaceSize(tx, tw, 1e-5, ty, tr, &ws, &ex);
        if (st != 0) fprintf(stderr, "[voc_cann] FAIL line=%d st=%d\n", __LINE__, (int)st);
        bool ok = (st == 0) && ensure_ws_(ws) &&
                  (g_cann.aclnnRmsNorm(ws ? ws_dev_ : nullptr, ws, ex, stream_) == 0);
        g_cann.aclDestroyTensor(tx); g_cann.aclDestroyTensor(tw);
        g_cann.aclDestroyTensor(ty); g_cann.aclDestroyTensor(tr);
        return ok;
    };

    auto do_inplace_add = [&](void *a_dev, void *b_dev, int64_t n) -> bool {
        aclTensor *ta = v_nd(a_dev, {n}, ACL_FLOAT);
        aclTensor *tb = v_nd(b_dev, {n}, ACL_FLOAT);
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        aclnnStatus st = g_cann.aclnnInplaceAddGetWorkspaceSize(ta, tb, sc_one, &ws, &ex);
        if (st != 0) fprintf(stderr, "[voc_cann] FAIL line=%d st=%d\n", __LINE__, (int)st);
        bool ok = (st == 0) && ensure_ws_(ws) &&
                  (g_cann.aclnnInplaceAdd(ws ? ws_dev_ : nullptr, ws, ex, stream_) == 0);
        g_cann.aclDestroyTensor(ta); g_cann.aclDestroyTensor(tb);
        return ok;
    };

    auto do_inplace_mul_row = [&](void *a_dev, void *row_dev, int M, int D) -> bool {
        aclTensor *ta = v_nd(a_dev,   {M, D}, ACL_FLOAT);
        aclTensor *tb = v_nd(row_dev, {1, D}, ACL_FLOAT);
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        aclnnStatus st = g_cann.aclnnInplaceMulGetWorkspaceSize(ta, tb, &ws, &ex);
        if (st != 0) fprintf(stderr, "[voc_cann] FAIL line=%d st=%d\n", __LINE__, (int)st);
        bool ok = (st == 0) && ensure_ws_(ws) &&
                  (g_cann.aclnnInplaceMul(ws ? ws_dev_ : nullptr, ws, ex, stream_) == 0);
        g_cann.aclDestroyTensor(ta); g_cann.aclDestroyTensor(tb);
        return ok;
    };

    auto do_cast = [&](void *src, aclDataType sdt, void *dst, aclDataType ddt, int64_t n) -> bool {
        aclTensor *ts = v_nd(src, {n}, sdt);
        aclTensor *td = v_nd(dst, {n}, ddt);
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        aclnnStatus st = g_cann.aclnnCastGetWorkspaceSize(ts, ddt, td, &ws, &ex);
        if (st != 0) fprintf(stderr, "[voc_cann] FAIL line=%d st=%d\n", __LINE__, (int)st);
        bool ok = (st == 0) && ensure_ws_(ws) &&
                  (g_cann.aclnnCast(ws ? ws_dev_ : nullptr, ws, ex, stream_) == 0);
        g_cann.aclDestroyTensor(ts); g_cann.aclDestroyTensor(td);
        return ok;
    };

    bool ok = true;
    ok = ok && do_causal_conv1d(in_rvq_dev_, 512, T, pre_conv_w_, pre_conv_b_, 1024, 3, 1, 1, buf_c_, buf_a_);
    ok = ok && do_transpose2d(buf_a_, 1024, T, buf_b_);
    ok = ok && do_addmm(pt_in_b_, buf_b_, T, 1024, pt_in_wt_, 512, pt_cur_);

    void *mask_dev = get_mask_f16_(T);
    ok = ok && (mask_dev != nullptr);
    char layout[5] = {'B', 'S', 'N', 'D', 0};

    for (int il = 0; ok && il < 8; ++il) {
        const auto &L = pt_layers_[il];
        ok = ok && do_rmsnorm(pt_cur_, L.in_ln_w, T, 512, pt_norm_);
        ok = ok && do_mm(pt_norm_, T, 512, L.qkv_wt, 3072, pt_qkv_);

        auto slice_cast = [&](int c0, void *d32, void *d16) -> bool {
            aclTensor *tq = v_nd(pt_qkv_, {T, 3072}, ACL_FLOAT);
            aclTensor *ts = v_nd(d32,     {T, 1024}, ACL_FLOAT);
            uint64_t ws = 0; aclOpExecutor *ex = nullptr;
            aclnnStatus st = g_cann.aclnnSliceGetWorkspaceSize(tq, 1, c0, c0 + 1024, 1, ts, &ws, &ex);
            if (st != 0) fprintf(stderr, "[voc_cann] FAIL line=%d st=%d\n", __LINE__, (int)st);
            bool rok = (st == 0) && ensure_ws_(ws) &&
                       (g_cann.aclnnSlice(ws ? ws_dev_ : nullptr, ws, ex, stream_) == 0);
            g_cann.aclDestroyTensor(tq); g_cann.aclDestroyTensor(ts);
            return rok && do_cast(d32, ACL_FLOAT, d16, ACL_FLOAT16, (int64_t)T * 1024);
        };
        ok = ok && slice_cast(0,    pt_q32_, pt_q16_) &&
                   slice_cast(1024, pt_k32_, pt_k16_) &&
                   slice_cast(2048, pt_v32_, pt_v16_);

        if (ok) {
            aclTensor *tq = v_nd(pt_q16_, {1, T, 16, 64}, ACL_FLOAT16);
            aclTensor *tk = v_nd(pt_k16_, {1, T, 16, 64}, ACL_FLOAT16);
            aclTensor *tc = v_nd(rope_cos_f16_, {1, T, 1, 64}, ACL_FLOAT16);
            aclTensor *ts = v_nd(rope_sin_f16_, {1, T, 1, 64}, ACL_FLOAT16);
            uint64_t ws = 0; aclOpExecutor *ex = nullptr;
            char rmode[5] = {'h','a','l','f',0};
            aclnnStatus st = g_cann.aclnnApplyRotaryPosEmbV2GetWorkspaceSize(tq, tk, tc, ts, 1, rmode, &ws, &ex);
            if (st != 0) fprintf(stderr, "[voc_cann] FAIL line=%d st=%d\n", __LINE__, (int)st);
            ok = (st == 0) && ensure_ws_(ws) &&
                 (g_cann.aclnnApplyRotaryPosEmbV2(ws ? ws_dev_ : nullptr, ws, ex, stream_) == 0);
            g_cann.aclDestroyTensor(tq); g_cann.aclDestroyTensor(tk);
            g_cann.aclDestroyTensor(tc); g_cann.aclDestroyTensor(ts);
        }

        if (ok) {
            aclTensor *tq = v_nd(pt_q16_, {1, T, 16, 64}, ACL_FLOAT16);
            aclTensor *tk = v_nd(pt_k16_, {1, T, 16, 64}, ACL_FLOAT16);
            aclTensor *tv = v_nd(pt_v16_, {1, T, 16, 64}, ACL_FLOAT16);
            aclTensor *to = v_nd(pt_attn16_, {1, T, 16, 64}, ACL_FLOAT16);
            aclTensor *tp = v_strided(mask_dev, {1, 16, T, T}, {(int64_t)T * T, 0, T, 1}, ACL_FLOAT16);
            aclTensorList *kl = g_cann.aclCreateTensorList(&tk, 1);
            aclTensorList *vl = g_cann.aclCreateTensorList(&tv, 1);
            uint64_t ws = 0; aclOpExecutor *ex = nullptr;
            aclnnStatus st = g_cann.aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
                tq, kl, vl, tp, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, 16, 0.125, 65535, 65535, layout, 16, 0, 2,
                0, 0, false, 0, 0, to, nullptr, &ws, &ex);
            if (st != 0) fprintf(stderr, "[voc_cann] FAIL line=%d st=%d\n", __LINE__, (int)st);
            ok = (st == 0) && ensure_ws_(ws) &&
                 (g_cann.aclnnFusedInferAttentionScoreV2(ws ? ws_dev_ : nullptr, ws, ex, stream_) == 0);
            g_cann.aclDestroyTensorList(kl); g_cann.aclDestroyTensorList(vl);
            g_cann.aclDestroyTensor(tq); g_cann.aclDestroyTensor(to); g_cann.aclDestroyTensor(tp);
        }

        ok = ok && do_cast(pt_attn16_, ACL_FLOAT16, pt_attn32_, ACL_FLOAT, (int64_t)T * 1024);
        ok = ok && do_mm(pt_attn32_, T, 1024, L.o_wt, 512, pt_tmp512_);
        ok = ok && do_inplace_mul_row(pt_tmp512_, L.attn_scale, T, 512);
        ok = ok && do_inplace_add(pt_cur_, pt_tmp512_, (int64_t)T * 512);

        ok = ok && do_rmsnorm(pt_cur_, L.post_ln_w, T, 512, pt_norm_);
        ok = ok && do_mm(pt_norm_, T, 512, L.gate_wt, 1024, pt_gate_);
        ok = ok && do_mm(pt_norm_, T, 512, L.up_wt,   1024, pt_up_);
        if (ok) {
            aclTensor *tg = v_nd(pt_gate_, {T, 1024}, ACL_FLOAT);
            aclTensor *ts = v_nd(pt_silu_, {T, 1024}, ACL_FLOAT);
            uint64_t ws = 0; aclOpExecutor *ex = nullptr;
            aclnnStatus st = g_cann.aclnnSiluGetWorkspaceSize(tg, ts, &ws, &ex);
            if (st != 0) fprintf(stderr, "[voc_cann] FAIL line=%d st=%d\n", __LINE__, (int)st);
            ok = (st == 0) && ensure_ws_(ws) &&
                 (g_cann.aclnnSilu(ws ? ws_dev_ : nullptr, ws, ex, stream_) == 0);
            g_cann.aclDestroyTensor(tg); g_cann.aclDestroyTensor(ts);
        }
        if (ok) {
            aclTensor *ts = v_nd(pt_silu_, {T, 1024}, ACL_FLOAT);
            aclTensor *tu = v_nd(pt_up_,   {T, 1024}, ACL_FLOAT);
            uint64_t ws = 0; aclOpExecutor *ex = nullptr;
            aclnnStatus st = g_cann.aclnnInplaceMulGetWorkspaceSize(ts, tu, &ws, &ex);
            if (st != 0) fprintf(stderr, "[voc_cann] FAIL line=%d st=%d\n", __LINE__, (int)st);
            ok = (st == 0) && ensure_ws_(ws) &&
                 (g_cann.aclnnInplaceMul(ws ? ws_dev_ : nullptr, ws, ex, stream_) == 0);
            g_cann.aclDestroyTensor(ts); g_cann.aclDestroyTensor(tu);
        }
        ok = ok && do_mm(pt_silu_, T, 1024, L.down_wt, 512, pt_tmp512_);
        ok = ok && do_inplace_mul_row(pt_tmp512_, L.mlp_scale, T, 512);
        ok = ok && do_inplace_add(pt_cur_, pt_tmp512_, (int64_t)T * 512);
    }

    ok = ok && do_rmsnorm(pt_cur_, pt_norm_w_, T, 512, pt_norm_);
    ok = ok && do_addmm(pt_out_b_, pt_norm_, T, 512, pt_out_wt_, 1024, buf_b_);
    ok = ok && do_transpose2d(buf_b_, T, 1024, buf_a_);

    int cur_L = T;
    void *cur = buf_a_, *nxt = buf_b_;
    for (int i = 0; ok && i < 2; ++i) {
        const auto &u = ups_[i];
        int L2 = cur_L * 2;
        ok = ok && do_causal_tconv1d(cur, 1024, cur_L, u.tconv_w, u.tconv_b, 1024, 2, 2, buf_c_, nxt);
        std::swap(cur, nxt); cur_L = L2;
        ok = ok && do_causal_conv1d(cur, 1024, cur_L, u.dw_w, u.dw_b, 1024, 7, 1, 1024, buf_c_, buf_d_);
        ok = ok && do_transpose2d(buf_d_, 1024, cur_L, nxt);
        if (ok) {
            aclTensor *tx = v_nd(nxt,       {cur_L, 1024}, ACL_FLOAT);
            aclTensor *tw = v_nd(u.ln_w,    {1024}, ACL_FLOAT);
            aclTensor *tb = v_nd(u.ln_b,    {1024}, ACL_FLOAT);
            aclTensor *ty = v_nd(buf_d_,    {cur_L, 1024}, ACL_FLOAT);
            aclTensor *tm = v_nd(up_ln_mean_, {cur_L, 1}, ACL_FLOAT);
            aclTensor *tr = v_nd(up_ln_rstd_, {cur_L, 1}, ACL_FLOAT);
            int64_t ns[1] = {1024};
            aclIntArray *na = g_cann.aclCreateIntArray(ns, 1);
            uint64_t ws = 0; aclOpExecutor *ex = nullptr;
            aclnnStatus st = g_cann.aclnnLayerNormGetWorkspaceSize(tx, na, tw, tb, 1e-5, ty, tm, tr, &ws, &ex);
            if (st != 0) fprintf(stderr, "[voc_cann] FAIL line=%d st=%d\n", __LINE__, (int)st);
            ok = (st == 0) && ensure_ws_(ws) &&
                 (g_cann.aclnnLayerNorm(ws ? ws_dev_ : nullptr, ws, ex, stream_) == 0);
            g_cann.aclDestroyIntArray(na);
            g_cann.aclDestroyTensor(tx); g_cann.aclDestroyTensor(tw); g_cann.aclDestroyTensor(tb);
            g_cann.aclDestroyTensor(ty); g_cann.aclDestroyTensor(tm); g_cann.aclDestroyTensor(tr);
        }
        ok = ok && do_addmm(u.pw1_b, buf_d_, cur_L, 1024, u.pw1_wt, 4096, up_pw_);
        if (ok) {
            aclTensor *ti = v_nd(up_pw_, {cur_L, 4096}, ACL_FLOAT);
            aclTensor *to = v_nd(buf_c_, {cur_L, 4096}, ACL_FLOAT);
            uint64_t ws = 0; aclOpExecutor *ex = nullptr;
            aclnnStatus st = g_cann.aclnnGeluGetWorkspaceSize(ti, to, &ws, &ex);
            if (st != 0) fprintf(stderr, "[voc_cann] FAIL line=%d st=%d\n", __LINE__, (int)st);
            ok = (st == 0) && ensure_ws_(ws) &&
                 (g_cann.aclnnGelu(ws ? ws_dev_ : nullptr, ws, ex, stream_) == 0);
            g_cann.aclDestroyTensor(ti); g_cann.aclDestroyTensor(to);
        }
        ok = ok && do_addmm(u.pw2_b, buf_c_, cur_L, 4096, u.pw2_wt, 1024, buf_d_);
        ok = ok && do_inplace_mul_row(buf_d_, u.gamma, cur_L, 1024);
        ok = ok && do_transpose2d(buf_d_, cur_L, 1024, nxt);
        ok = ok && do_inplace_add(cur, nxt, (int64_t)1024 * cur_L);
    }
    ok = ok && do_causal_conv1d(cur, 1024, cur_L, voc_init_w_, voc_init_b_, 1536, 7, 1, 1, buf_c_, nxt);
    std::swap(cur, nxt);

    const int dils[3] = {1, 3, 9};
    for (int i = 0; ok && i < 4; ++i) {
        const auto &B = voc_blocks_[i];
        ok = ok && aiv.launch_snake_beta_f32(stream_, cur, B.snake.a_dev, B.snake.inv_b_dev, nxt, B.cin, cur_L);
        ok = ok && do_causal_tconv1d(nxt, B.cin, cur_L, B.tc_w, B.tc_b, B.cout_c, B.k, B.stride, buf_c_, cur);
        cur_L *= B.stride;
        for (int j = 0; ok && j < 3; ++j) {
            const auto &R = B.res[j];
            ok = ok && aiv.launch_snake_beta_f32(stream_, cur, R.act1.a_dev, R.act1.inv_b_dev, nxt, B.cout_c, cur_L);
            ok = ok && do_causal_conv1d(nxt, B.cout_c, cur_L, R.c1_w, R.c1_b, B.cout_c, 7, dils[j], 1, buf_c_, buf_d_);
            ok = ok && aiv.launch_snake_beta_f32(stream_, buf_d_, R.act2.a_dev, R.act2.inv_b_dev, nxt, B.cout_c, cur_L);
            ok = ok && do_conv1d(nxt, B.cout_c, cur_L, R.c2_w, R.c2_b, B.cout_c, 1, 1, 1, buf_d_, cur_L);
            ok = ok && do_inplace_add(cur, buf_d_, (int64_t)B.cout_c * cur_L);
        }
        char btag[32]; snprintf(btag, sizeof(btag), "voc_blk%d", i);
    }

    ok = ok && aiv.launch_snake_beta_f32(stream_, cur, voc_final_snake_.a_dev, voc_final_snake_.inv_b_dev, nxt, 96, cur_L);
    ok = ok && do_causal_conv1d(nxt, 96, cur_L, voc_final_w_, voc_final_b_, 1, 7, 1, 1, buf_c_, buf_d_);
    if (ok) {
        aclTensor *ti = v_nd(buf_d_,        {cur_L}, ACL_FLOAT);
        aclTensor *to = v_nd(out_audio_dev_, {cur_L}, ACL_FLOAT);
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        aclnnStatus st = g_cann.aclnnTanhGetWorkspaceSize(ti, to, &ws, &ex);
        if (st != 0) fprintf(stderr, "[voc_cann] FAIL line=%d st=%d\n", __LINE__, (int)st);
            ok = (st == 0) && ensure_ws_(ws) &&
             (g_cann.aclnnTanh(ws ? ws_dev_ : nullptr, ws, ex, stream_) == 0);
        g_cann.aclDestroyTensor(ti); g_cann.aclDestroyTensor(to);
    }

    g_cann.aclDestroyScalar(sc_zero);
    g_cann.aclDestroyScalar(sc_one);
    return ok;
}

bool SpeechTokenizerDecoderCann::decode(const std::vector<std::vector<int>> &codes,
                                        std::vector<float> &audio_out) {
    if (!ready_ || codes.size() != 16 || codes[0].empty()) return false;
    const int T = static_cast<int>(codes[0].size());
    if (T > MAX_T) return false;
    if (!ensure_capacity_(T)) return false;

    std::vector<float> rvq_h(static_cast<size_t>(512) * T, 0.0f);
    for (int q = 0; q < 16; ++q) {
        const float *tab = rvq_proj_[static_cast<size_t>(q)].data();
        const auto &cq = codes[static_cast<size_t>(q)];
        for (int t = 0; t < T; ++t) {
            int c = cq[static_cast<size_t>(t)];
            if (c < 0 || c >= 2048) c = 0;
            const float *src = tab + static_cast<size_t>(c) * 512;
            for (int ch = 0; ch < 512; ++ch) {
                rvq_h[static_cast<size_t>(ch) * T + t] += src[ch];
            }
        }
    }

    const size_t in_bytes = rvq_h.size() * sizeof(float);
    if (g_cann.aclrtMemcpyAsync(in_rvq_dev_, in_bytes, rvq_h.data(), in_bytes,
                                ACL_MEMCPY_HOST_TO_DEVICE, stream_) != ACL_SUCCESS) {
        return false;
    }

    const bool use_graph = (getenv("VOC_CANN_NO_GRAPH") == nullptr) && g_cann.has_aclgraph();
    bool executed = false;
    if (use_graph) {
        auto it = graphs_.find(T);
        if (it != graphs_.end() && it->second != nullptr) {
            if (g_cann.aclmdlRIExecuteAsync(it->second, stream_) == ACL_SUCCESS) {
                executed = true;
            } else {
                g_cann.aclmdlRIDestroy(it->second);
                graphs_.erase(it);
            }
        }
        if (!executed) {
            if (!run_forward_ops_(T)) return false;
            g_cann.aclrtSynchronizeStream(stream_);
            if (g_cann.aclmdlRICaptureBegin(stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
                bool cok = run_forward_ops_(T);
                aclmdlRI g = nullptr;
                if (cok && g_cann.aclmdlRICaptureEnd(stream_, &g) == ACL_SUCCESS && g != nullptr) {
                    graphs_[T] = g;
                } else if (g) {
                    g_cann.aclmdlRIDestroy(g);
                }
            }
            executed = true;
        }
    } else {
        if (!run_forward_ops_(T)) return false;
    }

    const size_t n_samp = static_cast<size_t>(T) * 1920;
    audio_out.resize(n_samp);
    g_cann.aclrtSynchronizeStream(stream_);
    if (g_cann.aclrtMemcpy(audio_out.data(), n_samp * sizeof(float),
                           out_audio_dev_, n_samp * sizeof(float),
                           ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        return false;
    }
    return true;
}
