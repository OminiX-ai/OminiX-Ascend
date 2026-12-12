// ============================================================================
// AudioEncoderCann — Native CANN 9.3+ Qwen3-ASR Audio Encoder on Ascend NPU.
// ============================================================================

#include "audio_encoder_cann.h"
#include "../../qwen_tts/cp_cann_symbols.h"
#include "../../qwen_common/ascend_kernels/qwen_aiv_runtime.h"
#include "../../qwen_common/qwen_cann_nz_ops.h"
#include "../../qwen_common/qwen_cann_quant.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

inline int py_floordiv_ae(int a, int b) {
    return (a / b) - (a % b != 0 && (a ^ b) < 0);
}

inline aclTensor *ae_make_tensor(void *buf, int64_t rank,
                                 const int64_t *shape, const int64_t *strides,
                                 aclDataType dt,
                                 aclFormat fmt = ACL_FORMAT_ND) {
    int64_t storage_len = 0;
    if (rank > 0) {
        int64_t max_off = 0;
        for (int64_t i = 0; i < rank; ++i) {
            if (shape[i] > 0) max_off += (shape[i] - 1) * strides[i];
        }
        storage_len = max_off + 1;
    }
    return g_cann.aclCreateTensor(shape, rank, dt, strides, 0,
                                   fmt, &storage_len, 1, buf);
}

inline aclTensor *ae_t1d(void *buf, int64_t n, aclDataType dt) {
    int64_t s[1] = {n}, st[1] = {1};
    return ae_make_tensor(buf, 1, s, st, dt);
}

inline aclTensor *ae_t2d(void *buf, int64_t r, int64_t c, aclDataType dt) {
    int64_t s[2] = {r, c}, st[2] = {c, 1};
    return ae_make_tensor(buf, 2, s, st, dt);
}

inline aclTensor *ae_t4d(void *buf, int64_t n, int64_t c, int64_t h, int64_t w,
                         aclDataType dt) {
    int64_t s[4] = {n, c, h, w};
    int64_t st[4] = {c * h * w, h * w, w, 1};
    return ae_make_tensor(buf, 4, s, st, dt, ACL_FORMAT_NCHW);
}

std::vector<float> ae_read_gguf_f32(ggml_context *ctx, const std::string &name,
                                    size_t expected = 0) {
    ggml_tensor *t = ggml_get_tensor(ctx, name.c_str());
    if (!t) {
        fprintf(stderr, "[audio_enc_cann] missing tensor: %s\n", name.c_str());
        return {};
    }
    size_t n = ggml_nelements(t);
    if (expected > 0 && n != expected) {
        fprintf(stderr, "[audio_enc_cann] %s: expected %zu elems, got %zu\n",
                name.c_str(), expected, n);
        return {};
    }
    std::vector<float> out(n);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), t->data, n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        const auto *src = reinterpret_cast<const ggml_fp16_t *>(t->data);
        for (size_t i = 0; i < n; ++i) out[i] = ggml_fp16_to_fp32(src[i]);
    } else {
        const auto *tr = ggml_get_type_traits(t->type);
        if (!tr || !tr->to_float) return {};
        tr->to_float(t->data, out.data(), static_cast<int64_t>(n));
    }
    return out;
}

bool ae_upload_f16(const float *src, size_t n, void *&dev) {
    std::vector<uint16_t> h16(n);
    for (size_t i = 0; i < n; ++i) h16[i] = qwen_quant::f32_to_f16(src[i]);
    const size_t bytes = n * sizeof(uint16_t);
    if (g_cann.aclrtMalloc(&dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    if (g_cann.aclrtMemcpy(dev, bytes, h16.data(), bytes,
                           ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        g_cann.aclrtFree(dev);
        dev = nullptr;
        return false;
    }
    return true;
}

int read_gguf_u32_or(gguf_context *gg, const char *key, int fallback) {
    int64_t id = gguf_find_key(gg, key);
    if (id < 0) return fallback;
    switch (gguf_get_kv_type(gg, id)) {
        case GGUF_TYPE_UINT32: return static_cast<int>(gguf_get_val_u32(gg, id));
        case GGUF_TYPE_INT32:  return static_cast<int>(gguf_get_val_i32(gg, id));
        default: return fallback;
    }
}

} // namespace

AudioEncoderCann::~AudioEncoderCann() {
    release();
}

void AudioEncoderCann::release() {
    if (!cp_cann_load_symbols()) return;

    qwen_cann::free_dev_ptr(conv1_w_f16_);
    qwen_cann::free_dev_ptr(conv1_b_f16_);
    qwen_cann::free_dev_ptr(conv2_w_f16_);
    qwen_cann::free_dev_ptr(conv2_b_f16_);
    qwen_cann::free_dev_ptr(conv3_w_f16_);
    qwen_cann::free_dev_ptr(conv3_b_f16_);
    conv_out_w8a8_.release();

    for (auto &L : layers_) {
        qwen_cann::free_dev_ptr(L.ln1_w_f16);
        qwen_cann::free_dev_ptr(L.ln1_b_f16);
        L.qkv_w8a8.release();
        qwen_cann::destroy_tensor(L.qkv_b_t);
        qwen_cann::free_dev_ptr(L.qkv_b_f16);
        L.o_w8a8.release();
        qwen_cann::destroy_tensor(L.o_b_t);
        qwen_cann::free_dev_ptr(L.o_b_f16);
        qwen_cann::free_dev_ptr(L.ln2_w_f16);
        qwen_cann::free_dev_ptr(L.ln2_b_f16);
        L.fc1_w8a8.release();
        qwen_cann::free_dev_ptr(L.fc1_b_f16);
        L.fc2_w8a8.release();
        qwen_cann::destroy_tensor(L.fc2_b_t);
        qwen_cann::free_dev_ptr(L.fc2_b_f16);
    }
    layers_.clear();

    qwen_cann::free_dev_ptr(ln_post_w_f16_);
    qwen_cann::free_dev_ptr(ln_post_b_f16_);
    proj1_w8a8_.release();
    qwen_cann::free_dev_ptr(proj1_b_f16_);
    proj2_w8a8_.release();
    qwen_cann::destroy_tensor(proj2_b_t_);
    qwen_cann::free_dev_ptr(proj2_b_f16_);

    qwen_cann::free_dev_ptr(workspace_dev_); workspace_size_ = 0;
    qwen_cann::free_dev_ptr(conv_in_dev_);   conv_in_cap_ = 0;
    qwen_cann::free_dev_ptr(conv_b1_dev_);   conv_b1_cap_ = 0;
    qwen_cann::free_dev_ptr(conv_b2_dev_);   conv_b2_cap_ = 0;
    qwen_cann::free_dev_ptr(x_dev_);         x_cap_ = 0;
    qwen_cann::free_dev_ptr(norm_dev_);      norm_cap_ = 0;
    qwen_cann::free_dev_ptr(qkv_dev_);       qkv_cap_ = 0;
    qwen_cann::free_dev_ptr(q_dev_);         q_cap_ = 0;
    qwen_cann::free_dev_ptr(k_dev_);         k_cap_ = 0;
    qwen_cann::free_dev_ptr(v_dev_);         v_cap_ = 0;
    qwen_cann::free_dev_ptr(attn_dev_);      attn_cap_ = 0;
    qwen_cann::free_dev_ptr(ffn_dev_);       ffn_cap_ = 0;
    qwen_cann::free_dev_ptr(act_i8_dev_);    act_i8_cap_ = 0;
    qwen_cann::free_dev_ptr(act_sc_dev_);    act_sc_cap_ = 0;
    qwen_cann::free_dev_ptr(out_f16_dev_);   out_f16_cap_ = 0;
    qwen_cann::free_dev_ptr(ln_mean_dev_);   ln_mean_cap_ = 0;
    qwen_cann::free_dev_ptr(ln_rstd_dev_);   ln_rstd_cap_ = 0;
    qwen_cann::free_dev_ptr(pse_mask_dev_);  pse_mask_cap_ = 0;

    if (one_scalar_f16_ && g_cann.aclDestroyScalar) {
        g_cann.aclDestroyScalar(one_scalar_f16_);
        one_scalar_f16_ = nullptr;
    }
    if (owns_stream_ && stream_ && g_cann.aclrtDestroyStream) {
        g_cann.aclrtDestroyStream(stream_);
    }
    stream_ = nullptr;
    owns_stream_ = false;
    ready_ = false;
}

bool AudioEncoderCann::ensure_buf_(void *&ptr, size_t &cap, size_t need) {
    if (need <= cap) return true;
    size_t alloc_sz = (need + 65535ULL) & ~65535ULL;
    qwen_cann::free_dev_ptr(ptr);
    cap = 0;
    if (g_cann.aclrtMalloc(&ptr, alloc_sz, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    cap = alloc_sz;
    return true;
}

void AudioEncoderCann::compute_sinusoidal_pos_emb_() {
    const int half = d_model_ / 2;
    pos_emb_host_.resize(static_cast<size_t>(max_source_positions_) * d_model_);
    const float log_inc = std::log(10000.0f) / static_cast<float>(half - 1);
    std::vector<float> inv_ts(half);
    for (int i = 0; i < half; ++i) {
        inv_ts[i] = std::exp(-log_inc * static_cast<float>(i));
    }
    for (int pos = 0; pos < max_source_positions_; ++pos) {
        for (int i = 0; i < half; ++i) {
            float t = static_cast<float>(pos) * inv_ts[i];
            pos_emb_host_[static_cast<size_t>(pos) * d_model_ + i]        = std::sin(t);
            pos_emb_host_[static_cast<size_t>(pos) * d_model_ + half + i] = std::cos(t);
        }
    }
}

int AudioEncoderCann::get_feat_extract_output_lengths_(int input_lengths) const {
    const int n_window_double = n_window_ * 2;
    const int leave = input_lengths % n_window_double;
    const int feat  = py_floordiv_ae(leave - 1, 2) + 1;
    return py_floordiv_ae(py_floordiv_ae(feat - 1, 2) + 1 - 1, 2) + 1 +
           py_floordiv_ae(input_lengths, n_window_double) * 13;
}

// ============================================================================
// init — load all Conv2d + 24L Transformer + Output MLP weights to Ascend NPU
// ============================================================================

bool AudioEncoderCann::init(const std::string &gguf_path, int device,
                            aclrtStream shared_stream) {
    release();

    if (!cp_cann_load_symbols() ||
        !g_cann.has_convolution() ||
        !g_cann.has_layer_norm() ||
        !(g_cann.has_quant_matmul_nz() || g_cann.has_quant_matmul_v5())) {
        fprintf(stderr, "[audio_enc_cann] missing CANN 9.3 ops "
                        "(conv=%d ln=%d qmm=%d)\n",
                g_cann.has_convolution() ? 1 : 0,
                g_cann.has_layer_norm() ? 1 : 0,
                (g_cann.has_quant_matmul_nz() || g_cann.has_quant_matmul_v5()) ? 1 : 0);
        return false;
    }
    if (!qwen_aiv::QwenAivRuntime::instance().init()) {
        fprintf(stderr, "[audio_enc_cann] custom AIV init failed\n");
        return false;
    }

    device_ = device;
    g_cann.aclrtSetDevice(device_);
    if (shared_stream) {
        stream_ = shared_stream;
        owns_stream_ = false;
    } else {
        if (g_cann.aclrtCreateStream(&stream_) != ACL_SUCCESS) return false;
        owns_stream_ = true;
    }

    uint16_t one_bits = qwen_quant::f32_to_f16(1.0f);
    one_scalar_f16_ = g_cann.aclCreateScalar(&one_bits, ACL_FLOAT16);

    ggml_context *ggml_ctx = nullptr;
    gguf_init_params params{};
    params.no_alloc = false;
    params.ctx = &ggml_ctx;
    gguf_context *gg = gguf_init_from_file(gguf_path.c_str(), params);
    if (!gg || !ggml_ctx) {
        fprintf(stderr, "[audio_enc_cann] failed to open %s\n", gguf_path.c_str());
        release();
        return false;
    }

    d_model_                 = read_gguf_u32_or(gg, "d_model", d_model_);
    encoder_layers_          = read_gguf_u32_or(gg, "encoder_layers", encoder_layers_);
    encoder_attention_heads_ = read_gguf_u32_or(gg, "encoder_attention_heads", encoder_attention_heads_);
    encoder_ffn_dim_         = read_gguf_u32_or(gg, "encoder_ffn_dim", encoder_ffn_dim_);
    num_mel_bins_            = read_gguf_u32_or(gg, "num_mel_bins", num_mel_bins_);
    downsample_hidden_size_  = read_gguf_u32_or(gg, "downsample_hidden_size", downsample_hidden_size_);
    output_dim_              = read_gguf_u32_or(gg, "output_dim", output_dim_);
    max_source_positions_    = read_gguf_u32_or(gg, "max_source_positions", max_source_positions_);
    n_window_                = read_gguf_u32_or(gg, "n_window", n_window_);
    mel_reduced_             = read_gguf_u32_or(gg, "mel_reduced", mel_reduced_);
    conv_out_dim_            = read_gguf_u32_or(gg, "conv_out_dim", conv_out_dim_);

    auto fail = [&]() {
        gguf_free(gg);
        ggml_free(ggml_ctx);
        release();
        return false;
    };

    // 1. Conv2d1/2/3 weights + biases (GGML stores [KW, KH, IC, OC] which in
    //    memory layout is identically NCHW row-major [OC, IC, KH, KW]!)
    {
        const size_t C = static_cast<size_t>(downsample_hidden_size_);
        auto w1 = ae_read_gguf_f32(ggml_ctx, "conv2d1.weight", C * 1 * 3 * 3);
        auto b1 = ae_read_gguf_f32(ggml_ctx, "conv2d1.bias",   C);
        auto w2 = ae_read_gguf_f32(ggml_ctx, "conv2d2.weight", C * C * 3 * 3);
        auto b2 = ae_read_gguf_f32(ggml_ctx, "conv2d2.bias",   C);
        auto w3 = ae_read_gguf_f32(ggml_ctx, "conv2d3.weight", C * C * 3 * 3);
        auto b3 = ae_read_gguf_f32(ggml_ctx, "conv2d3.bias",   C);
        auto co = ae_read_gguf_f32(ggml_ctx, "conv_out.weight",
                                   static_cast<size_t>(d_model_) * conv_out_dim_);
        if (w1.empty() || b1.empty() || w2.empty() || b2.empty() ||
            w3.empty() || b3.empty() || co.empty()) return fail();

        if (!ae_upload_f16(w1.data(), w1.size(), conv1_w_f16_) ||
            !ae_upload_f16(b1.data(), b1.size(), conv1_b_f16_) ||
            !ae_upload_f16(w2.data(), w2.size(), conv2_w_f16_) ||
            !ae_upload_f16(b2.data(), b2.size(), conv2_b_f16_) ||
            !ae_upload_f16(w3.data(), w3.size(), conv3_w_f16_) ||
            !ae_upload_f16(b3.data(), b3.size(), conv3_b_f16_)) return fail();

        if (!conv_out_w8a8_.upload_from_f32_nk(
                stream_, workspace_dev_, workspace_size_,
                co.data(), d_model_, conv_out_dim_, true)) return fail();
    }

    // 2. 24 Transformer layers: fused QKV + O + FC1 + FC2 in W8A8 FRACTAL_NZ
    layers_.resize(encoder_layers_);
    int nz_count = 0;
    for (int il = 0; il < encoder_layers_; ++il) {
        auto &L = layers_[il];
        std::string pfx = "layers." + std::to_string(il) + ".";

        auto ln1_w = ae_read_gguf_f32(ggml_ctx, pfx + "self_attn_layer_norm.weight", d_model_);
        auto ln1_b = ae_read_gguf_f32(ggml_ctx, pfx + "self_attn_layer_norm.bias",   d_model_);
        auto qw = ae_read_gguf_f32(ggml_ctx, pfx + "self_attn.q_proj.weight", static_cast<size_t>(d_model_) * d_model_);
        auto qb = ae_read_gguf_f32(ggml_ctx, pfx + "self_attn.q_proj.bias",   d_model_);
        auto kw = ae_read_gguf_f32(ggml_ctx, pfx + "self_attn.k_proj.weight", static_cast<size_t>(d_model_) * d_model_);
        auto kb = ae_read_gguf_f32(ggml_ctx, pfx + "self_attn.k_proj.bias",   d_model_);
        auto vw = ae_read_gguf_f32(ggml_ctx, pfx + "self_attn.v_proj.weight", static_cast<size_t>(d_model_) * d_model_);
        auto vb = ae_read_gguf_f32(ggml_ctx, pfx + "self_attn.v_proj.bias",   d_model_);
        auto ow = ae_read_gguf_f32(ggml_ctx, pfx + "self_attn.out_proj.weight", static_cast<size_t>(d_model_) * d_model_);
        auto ob = ae_read_gguf_f32(ggml_ctx, pfx + "self_attn.out_proj.bias",   d_model_);

        auto ln2_w = ae_read_gguf_f32(ggml_ctx, pfx + "final_layer_norm.weight", d_model_);
        auto ln2_b = ae_read_gguf_f32(ggml_ctx, pfx + "final_layer_norm.bias",   d_model_);
        auto f1w = ae_read_gguf_f32(ggml_ctx, pfx + "fc1.weight", static_cast<size_t>(encoder_ffn_dim_) * d_model_);
        auto f1b = ae_read_gguf_f32(ggml_ctx, pfx + "fc1.bias",   encoder_ffn_dim_);
        auto f2w = ae_read_gguf_f32(ggml_ctx, pfx + "fc2.weight", static_cast<size_t>(d_model_) * encoder_ffn_dim_);
        auto f2b = ae_read_gguf_f32(ggml_ctx, pfx + "fc2.bias",   d_model_);

        if (ln1_w.empty() || qw.empty() || kw.empty() || vw.empty() ||
            ow.empty() || ln2_w.empty() || f1w.empty() || f2w.empty()) {
            return fail();
        }

        if (!ae_upload_f16(ln1_w.data(), ln1_w.size(), L.ln1_w_f16) ||
            !ae_upload_f16(ln1_b.data(), ln1_b.size(), L.ln1_b_f16) ||
            !ae_upload_f16(ob.data(),    ob.size(),    L.o_b_f16) ||
            !ae_upload_f16(ln2_w.data(), ln2_w.size(), L.ln2_w_f16) ||
            !ae_upload_f16(ln2_b.data(), ln2_b.size(), L.ln2_b_f16) ||
            !ae_upload_f16(f1b.data(),   f1b.size(),   L.fc1_b_f16) ||
            !ae_upload_f16(f2b.data(),   f2b.size(),   L.fc2_b_f16)) {
            return fail();
        }

        // Fuse Q/K/V weights & biases into one [d_model, 3*d_model] W8A8 NZ matmul
        std::vector<int8_t> iq, ik, iv, iqkv;
        std::vector<float>  sq, sk, sv, sqkv;
        qwen_quant::quantize_f32_nk_to_i8_kn(qw.data(), d_model_, d_model_, iq, sq);
        qwen_quant::quantize_f32_nk_to_i8_kn(kw.data(), d_model_, d_model_, ik, sk);
        qwen_quant::quantize_f32_nk_to_i8_kn(vw.data(), d_model_, d_model_, iv, sv);
        qwen_quant::concat_i8_kn_along_n(
            d_model_,
            {{iq.data(), sq.data(), d_model_},
             {ik.data(), sk.data(), d_model_},
             {iv.data(), sv.data(), d_model_}},
            iqkv, sqkv);
        if (!L.qkv_w8a8.upload_from_i8_kn(stream_, workspace_dev_, workspace_size_,
                                          iqkv.data(), sqkv.data(),
                                          d_model_, 3 * d_model_, true)) {
            return fail();
        }

        std::vector<float> qkv_b(static_cast<size_t>(3) * d_model_);
        std::memcpy(qkv_b.data(),               qb.data(), d_model_ * sizeof(float));
        std::memcpy(qkv_b.data() + d_model_,    kb.data(), d_model_ * sizeof(float));
        std::memcpy(qkv_b.data() + 2 * d_model_, vb.data(), d_model_ * sizeof(float));
        if (!ae_upload_f16(qkv_b.data(), qkv_b.size(), L.qkv_b_f16)) return fail();
        L.qkv_b_t = ae_t1d(L.qkv_b_f16, 3 * d_model_, ACL_FLOAT16);
        L.o_b_t   = ae_t1d(L.o_b_f16,   d_model_,     ACL_FLOAT16);
        L.fc2_b_t = ae_t1d(L.fc2_b_f16, d_model_,     ACL_FLOAT16);

        if (!L.o_w8a8.upload_from_f32_nk(stream_, workspace_dev_, workspace_size_,
                                         ow.data(), d_model_, d_model_, true) ||
            !L.fc1_w8a8.upload_from_f32_nk(stream_, workspace_dev_, workspace_size_,
                                           f1w.data(), encoder_ffn_dim_, d_model_, true) ||
            !L.fc2_w8a8.upload_from_f32_nk(stream_, workspace_dev_, workspace_size_,
                                           f2w.data(), d_model_, encoder_ffn_dim_, true)) {
            return fail();
        }
        nz_count += (L.qkv_w8a8.is_nz ? 1 : 0) + (L.o_w8a8.is_nz ? 1 : 0) +
                    (L.fc1_w8a8.is_nz ? 1 : 0) + (L.fc2_w8a8.is_nz ? 1 : 0);
    }

    // 3. Output MLP
    {
        auto lnw = ae_read_gguf_f32(ggml_ctx, "ln_post.weight", d_model_);
        auto lnb = ae_read_gguf_f32(ggml_ctx, "ln_post.bias",   d_model_);
        auto p1w = ae_read_gguf_f32(ggml_ctx, "proj1.weight", static_cast<size_t>(d_model_) * d_model_);
        auto p1b = ae_read_gguf_f32(ggml_ctx, "proj1.bias",   d_model_);
        auto p2w = ae_read_gguf_f32(ggml_ctx, "proj2.weight", static_cast<size_t>(output_dim_) * d_model_);
        auto p2b = ae_read_gguf_f32(ggml_ctx, "proj2.bias",   output_dim_);
        if (lnw.empty() || p1w.empty() || p2w.empty()) return fail();

        if (!ae_upload_f16(lnw.data(), lnw.size(), ln_post_w_f16_) ||
            !ae_upload_f16(lnb.data(), lnb.size(), ln_post_b_f16_) ||
            !ae_upload_f16(p1b.data(), p1b.size(), proj1_b_f16_) ||
            !ae_upload_f16(p2b.data(), p2b.size(), proj2_b_f16_)) return fail();

        if (!proj1_w8a8_.upload_from_f32_nk(stream_, workspace_dev_, workspace_size_,
                                            p1w.data(), d_model_, d_model_, true) ||
            !proj2_w8a8_.upload_from_f32_nk(stream_, workspace_dev_, workspace_size_,
                                            p2w.data(), output_dim_, d_model_, true)) {
            return fail();
        }
        proj2_b_t_ = ae_t1d(proj2_b_f16_, output_dim_, ACL_FLOAT16);
    }

    gguf_free(gg);
    ggml_free(ggml_ctx);

    compute_sinusoidal_pos_emb_();

    ready_ = true;
    printf("[audio_enc_cann] Initialized native CANN 9.3 AudioEncoder (%dL, "
           "d=%d, ffn=%d, out=%d, %d/%d layer mats FRACTAL_NZ)\n",
           encoder_layers_, d_model_, encoder_ffn_dim_, output_dim_,
           nz_count, encoder_layers_ * 4);
    return true;
}

// ============================================================================
// Native Conv2d stack (3x aclnnConvolution + AIV GELU_erf + W8A8 conv_out)
// ============================================================================

bool AudioEncoderCann::run_conv2d_stack_(const std::vector<float> &padded_mel,
                                         int batch_size, int mel_h, int mel_w,
                                         std::vector<float> &conv_out_host) {
    auto conv_out_dim = [](int x) { return (x + 2 - 3) / 2 + 1; };
    const int h1 = conv_out_dim(mel_h), w1 = conv_out_dim(mel_w);
    const int h2 = conv_out_dim(h1),    w2 = conv_out_dim(w1);
    const int h3 = conv_out_dim(h2),    w3 = conv_out_dim(w2);
    const int C  = downsample_hidden_size_;

    const size_t E = sizeof(uint16_t);
    const size_t in_elems = static_cast<size_t>(batch_size) * 1 * mel_h * mel_w;
    const size_t b1_elems = static_cast<size_t>(batch_size) * C * h1 * w1;
    const size_t b2_elems = static_cast<size_t>(batch_size) * C * h2 * w2;
    const size_t b3_elems = static_cast<size_t>(batch_size) * C * h3 * w3;

    if (!ensure_buf_(conv_in_dev_, conv_in_cap_, in_elems * E) ||
        !ensure_buf_(conv_b1_dev_, conv_b1_cap_, std::max(b1_elems, b3_elems) * E) ||
        !ensure_buf_(conv_b2_dev_, conv_b2_cap_, b2_elems * E)) {
        return false;
    }

    std::vector<uint16_t> in_f16(in_elems);
    for (size_t i = 0; i < in_elems; ++i) in_f16[i] = qwen_quant::f32_to_f16(padded_mel[i]);
    g_cann.aclrtMemcpyAsync(conv_in_dev_, in_elems * E,
                            in_f16.data(), in_elems * E,
                            ACL_MEMCPY_HOST_TO_DEVICE, stream_);

    int64_t s2[2] = {2, 2}, p1[2] = {1, 1}, d1[2] = {1, 1}, op0[2] = {0, 0};
    aclIntArray *a_stride = g_cann.aclCreateIntArray(s2, 2);
    aclIntArray *a_pad    = g_cann.aclCreateIntArray(p1, 2);
    aclIntArray *a_dil    = g_cann.aclCreateIntArray(d1, 2);
    aclIntArray *a_opad   = g_cann.aclCreateIntArray(op0, 2);

    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    auto run_conv_gelu = [&](void *in_buf, int ic, int ih, int iw,
                             void *w_buf, void *b_buf,
                             void *out_buf, int oc, int oh, int ow) -> bool {
        aclTensor *t_in  = ae_t4d(in_buf,  batch_size, ic, ih, iw, ACL_FLOAT16);
        aclTensor *t_w   = ae_t4d(w_buf,   oc, ic, 3, 3, ACL_FLOAT16);
        aclTensor *t_b   = ae_t1d(b_buf,   oc, ACL_FLOAT16);
        aclTensor *t_out = ae_t4d(out_buf, batch_size, oc, oh, ow, ACL_FLOAT16);
        uint64_t ws_n = 0;
        aclOpExecutor *ex = nullptr;
        aclnnStatus st = g_cann.aclnnConvolutionGetWorkspaceSize(
            t_in, t_w, t_b, a_stride, a_pad, a_dil, false, a_opad,
            /*groups=*/1, t_out, /*cubeMathType=*/0, &ws_n, &ex);
        bool ok = (st == 0) && qwen_cann::ensure_workspace(workspace_dev_, workspace_size_, ws_n);
        if (ok) {
            ok = (g_cann.aclnnConvolution(
                      ws_n > 0 ? workspace_dev_ : nullptr, ws_n, ex, stream_) == 0);
        }
        g_cann.aclDestroyTensor(t_in);
        g_cann.aclDestroyTensor(t_w);
        g_cann.aclDestroyTensor(t_b);
        g_cann.aclDestroyTensor(t_out);
        if (!ok) return false;

        // In-place GELU_erf via custom AIV kernel.
        // Flatten contiguous 4D output into (rows, cols) where cols <= 2048 is
        // a power-of-2 multiple of 16 (32B aligned) dividing total_elems so
        // Ascend C DataCopy processes every element without alignment truncation
        // (for Qwen3-ASR oc=480, oh>=16 -> oc*oh=7680 is always divisible by 512).
        const int64_t total_elems = static_cast<int64_t>(batch_size) * oc * oh * ow;
        int64_t cols = 2048;
        while (cols > 16 && (total_elems % cols) != 0) cols /= 2;
        const int64_t rows = total_elems / cols;
        return aiv.launch_bias_gelu(
            stream_, out_buf, nullptr,
            static_cast<int>(rows), static_cast<int>(cols), qwen_aiv::BIAS_GELU_FLAG_ERF);
    };

    bool ok = run_conv_gelu(conv_in_dev_, 1, mel_h, mel_w,
                            conv1_w_f16_, conv1_b_f16_, conv_b1_dev_, C, h1, w1) &&
              run_conv_gelu(conv_b1_dev_, C, h1, w1,
                            conv2_w_f16_, conv2_b_f16_, conv_b2_dev_, C, h2, w2) &&
              run_conv_gelu(conv_b2_dev_, C, h2, w2,
                            conv3_w_f16_, conv3_b_f16_, conv_b1_dev_, C, h3, w3);

    g_cann.aclDestroyIntArray(a_stride);
    g_cann.aclDestroyIntArray(a_pad);
    g_cann.aclDestroyIntArray(a_dil);
    g_cann.aclDestroyIntArray(a_opad);
    if (!ok) return false;

    // Permute (N, C, H3, W3) -> (N, W3, C*H3) and run W8A8 conv_out -> (N*W3, d_model).
    // Tiny buffer (~1 MB for 10s clip); host permute + upload takes <0.3 ms and
    // guarantees bit-exact ordering match with Python permute(0, 3, 1, 2).view(b, t, c*f).
    g_cann.aclrtSynchronizeStream(stream_);
    std::vector<uint16_t> c3_h(b3_elems);
    g_cann.aclrtMemcpy(c3_h.data(), b3_elems * E, conv_b1_dev_, b3_elems * E,
                       ACL_MEMCPY_DEVICE_TO_HOST);

    const int flat_dim = C * h3; // 7680
    const int n_rows   = batch_size * w3;
    std::vector<uint16_t> perm_f16(static_cast<size_t>(n_rows) * flat_dim);
#pragma omp parallel for schedule(static) if (batch_size >= 4)
    for (int n = 0; n < batch_size; ++n) {
        for (int t = 0; t < w3; ++t) {
            uint16_t *dst = perm_f16.data() + (static_cast<size_t>(n) * w3 + t) * flat_dim;
            for (int c = 0; c < C; ++c) {
                const uint16_t *ch_base =
                    c3_h.data() + (static_cast<size_t>(n) * C + c) * h3 * w3;
                for (int h = 0; h < h3; ++h) {
                    dst[c * h3 + h] = ch_base[h * w3 + t];
                }
            }
        }
    }

    if (!ensure_buf_(conv_b2_dev_, conv_b2_cap_, perm_f16.size() * E) ||
        !ensure_buf_(act_i8_dev_,  act_i8_cap_,  static_cast<size_t>(n_rows) * flat_dim) ||
        !ensure_buf_(act_sc_dev_,  act_sc_cap_,  static_cast<size_t>(n_rows) * sizeof(float)) ||
        !ensure_buf_(x_dev_,       x_cap_,       static_cast<size_t>(n_rows) * d_model_ * E)) {
        return false;
    }
    g_cann.aclrtMemcpyAsync(conv_b2_dev_, perm_f16.size() * E,
                            perm_f16.data(), perm_f16.size() * E,
                            ACL_MEMCPY_HOST_TO_DEVICE, stream_);

    // Dynamic quantize [n_rows, 7680] -> INT8 + F32 scale via aclnnDynamicQuant
    // (7680 > 6144 UB limit of our single-pass AIV kernel, so use CANN DynamicQuant).
    {
        aclTensor *t_x  = ae_t2d(conv_b2_dev_, n_rows, flat_dim, ACL_FLOAT16);
        aclTensor *t_yi = ae_t2d(act_i8_dev_,  n_rows, flat_dim, ACL_INT8);
        aclTensor *t_ys = ae_t1d(act_sc_dev_,  n_rows, ACL_FLOAT);
        if (g_cann.has_dynamic_quant()) {
            uint64_t ws_n = 0;
            aclOpExecutor *ex = nullptr;
            aclnnStatus st = g_cann.aclnnDynamicQuantGetWorkspaceSize(t_x, nullptr, t_yi, t_ys, &ws_n, &ex);
            if (st != 0) {
                fprintf(stderr, "[audio_enc_cann] aclnnDynamicQuantGetWorkspaceSize failed st=%d\n", (int)st);
            } else {
                qwen_cann::ensure_workspace(workspace_dev_, workspace_size_, ws_n);
                st = g_cann.aclnnDynamicQuant(ws_n > 0 ? workspace_dev_ : nullptr, ws_n, ex, stream_);
                if (st != 0) fprintf(stderr, "[audio_enc_cann] aclnnDynamicQuant failed st=%d\n", (int)st);
            }
        }
        aclTensor *t_out = ae_t2d(x_dev_, n_rows, d_model_, ACL_FLOAT16);
        if (!qwen_cann::dispatch_w8a8_matmul(
                stream_, workspace_dev_, workspace_size_,
                t_yi, t_ys, conv_out_w8a8_, t_out)) {
            fprintf(stderr, "[audio_enc_cann] conv_out dispatch_w8a8_matmul failed\n");
        }
        g_cann.aclDestroyTensor(t_x);
        g_cann.aclDestroyTensor(t_yi);
        g_cann.aclDestroyTensor(t_ys);
        g_cann.aclDestroyTensor(t_out);
    }

    g_cann.aclrtSynchronizeStream(stream_);
    std::vector<uint16_t> out_h(static_cast<size_t>(n_rows) * d_model_);
    g_cann.aclrtMemcpy(out_h.data(), out_h.size() * E, x_dev_, out_h.size() * E,
                       ACL_MEMCPY_DEVICE_TO_HOST);
    conv_out_host.resize(out_h.size());
    for (size_t i = 0; i < out_h.size(); ++i) {
        conv_out_host[i] = qwen_quant::f16_to_f32(out_h[i]);
    }
    return true;
}

// ============================================================================
// Native 24-Layer Bidirectional W8A8 FRACTAL_NZ Transformer + Output MLP
// Leaves F16 [total_frames, output_dim_] in `out_f16_dev_` on NPU!
// ============================================================================

bool AudioEncoderCann::run_transformer_on_device_(
    const std::vector<uint16_t> &hidden_f16_host,
    int batch_size, int seq_len,
    const std::vector<int> *valid_lens) {
    const size_t E = sizeof(uint16_t);
    const int B = batch_size;
    const int S = seq_len;
    const int T = B * S;
    const int D = d_model_;
    const int F = encoder_ffn_dim_;
    const int H = encoder_attention_heads_;
    const int HD = D / H;
    const double fa_scale = 1.0 / std::sqrt(static_cast<double>(HD));
    char layout[5] = {'B', 'S', 'N', 'D', 0};

    if (!ensure_buf_(x_dev_,       x_cap_,       static_cast<size_t>(T) * D * E) ||
        !ensure_buf_(norm_dev_,    norm_cap_,    static_cast<size_t>(T) * D * E) ||
        !ensure_buf_(qkv_dev_,     qkv_cap_,     static_cast<size_t>(T) * 3 * D * E) ||
        !ensure_buf_(q_dev_,       q_cap_,       static_cast<size_t>(T) * D * E) ||
        !ensure_buf_(k_dev_,       k_cap_,       static_cast<size_t>(T) * D * E) ||
        !ensure_buf_(v_dev_,       v_cap_,       static_cast<size_t>(T) * D * E) ||
        !ensure_buf_(attn_dev_,    attn_cap_,    static_cast<size_t>(T) * D * E) ||
        !ensure_buf_(ffn_dev_,     ffn_cap_,     static_cast<size_t>(T) * F * E) ||
        !ensure_buf_(act_i8_dev_,  act_i8_cap_,  static_cast<size_t>(T) * std::max(D, F)) ||
        !ensure_buf_(act_sc_dev_,  act_sc_cap_,  static_cast<size_t>(T) * sizeof(float)) ||
        !ensure_buf_(out_f16_dev_, out_f16_cap_, static_cast<size_t>(T) * output_dim_ * E) ||
        !ensure_buf_(ln_mean_dev_, ln_mean_cap_, static_cast<size_t>(T) * sizeof(float)) ||
        !ensure_buf_(ln_rstd_dev_, ln_rstd_cap_, static_cast<size_t>(T) * sizeof(float))) {
        return false;
    }

    g_cann.aclrtMemcpyAsync(x_dev_, hidden_f16_host.size() * E,
                            hidden_f16_host.data(), hidden_f16_host.size() * E,
                            ACL_MEMCPY_HOST_TO_DEVICE, stream_);

    // Optional per-clip bidirectional padding mask [B, H, S, S] when B > 1
    // (valid queries attend strictly to [0..valid_b); pad queries attend to col 0 to avoid NaN).
    aclTensor *t_pse = nullptr;
    if (B > 1 && valid_lens != nullptr) {
        const size_t mask_elems = static_cast<size_t>(B) * S * S;
        if (!ensure_buf_(pse_mask_dev_, pse_mask_cap_, mask_elems * E)) return false;
        std::vector<uint16_t> mask_h(mask_elems, 0xFC00U); // F16 -INF
        for (int b = 0; b < B; ++b) {
            const int vb = std::max(1, std::min((*valid_lens)[static_cast<size_t>(b)], S));
            uint16_t *bm = mask_h.data() + static_cast<size_t>(b) * S * S;
            for (int i = 0; i < vb; ++i) {
                std::fill(bm + static_cast<size_t>(i) * S,
                          bm + static_cast<size_t>(i) * S + vb,
                          static_cast<uint16_t>(0x0000U));
            }
            for (int i = vb; i < S; ++i) {
                bm[static_cast<size_t>(i) * S] = 0x0000U;
            }
        }
        g_cann.aclrtMemcpyAsync(pse_mask_dev_, mask_elems * E,
                                mask_h.data(), mask_elems * E,
                                ACL_MEMCPY_HOST_TO_DEVICE, stream_);
        int64_t pse_s[4]  = {B, H, S, S};
        int64_t pse_st[4] = {static_cast<int64_t>(S) * S, 0, S, 1};
        t_pse = ae_make_tensor(pse_mask_dev_, 4, pse_s, pse_st, ACL_FLOAT16);
    }

    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    int64_t norm_dim = D;
    aclIntArray *a_norm = g_cann.aclCreateIntArray(&norm_dim, 1);

    aclTensor *t_x_2d     = ae_t2d(x_dev_, T, D, ACL_FLOAT16);
    aclTensor *t_x_1d     = ae_t1d(x_dev_, static_cast<int64_t>(T) * D, ACL_FLOAT16);
    aclTensor *t_norm_2d  = ae_t2d(norm_dev_, T, D, ACL_FLOAT16);
    aclTensor *t_norm_1d  = ae_t1d(norm_dev_, static_cast<int64_t>(T) * D, ACL_FLOAT16);
    aclTensor *t_mean     = ae_t2d(ln_mean_dev_, T, 1, ACL_FLOAT);
    aclTensor *t_rstd     = ae_t2d(ln_rstd_dev_, T, 1, ACL_FLOAT);
    aclTensor *t_i8_d     = ae_t2d(act_i8_dev_, T, D, ACL_INT8);
    aclTensor *t_i8_f     = ae_t2d(act_i8_dev_, T, F, ACL_INT8);
    aclTensor *t_sc       = ae_t1d(act_sc_dev_, T, ACL_FLOAT);
    aclTensor *t_qkv      = ae_t2d(qkv_dev_, T, 3 * D, ACL_FLOAT16);
    aclTensor *t_ffn      = ae_t2d(ffn_dev_, T, F, ACL_FLOAT16);

    int64_t bsnd_s[4]  = {B, S, H, HD};
    int64_t bsnd_st[4] = {static_cast<int64_t>(S) * D, D, HD, 1};
    aclTensor *t_q_bsnd    = ae_make_tensor(q_dev_,    4, bsnd_s, bsnd_st, ACL_FLOAT16);
    aclTensor *t_k_bsnd    = ae_make_tensor(k_dev_,    4, bsnd_s, bsnd_st, ACL_FLOAT16);
    aclTensor *t_v_bsnd    = ae_make_tensor(v_dev_,    4, bsnd_s, bsnd_st, ACL_FLOAT16);
    aclTensor *t_attn_bsnd = ae_make_tensor(attn_dev_, 4, bsnd_s, bsnd_st, ACL_FLOAT16);

    // Strided views into fused [T, 3*D] QKV buffer for InplaceCopy split into Q, K, V
    int64_t slice_s[2]  = {T, D};
    int64_t slice_st[2] = {3 * D, 1};
    auto *qkv_u16 = reinterpret_cast<uint16_t *>(qkv_dev_);
    aclTensor *t_q_src = ae_make_tensor(qkv_u16,         2, slice_s, slice_st, ACL_FLOAT16);
    aclTensor *t_k_src = ae_make_tensor(qkv_u16 + D,     2, slice_s, slice_st, ACL_FLOAT16);
    aclTensor *t_v_src = ae_make_tensor(qkv_u16 + 2 * D, 2, slice_s, slice_st, ACL_FLOAT16);
    aclTensor *t_q_dst = ae_t2d(q_dev_, T, D, ACL_FLOAT16);
    aclTensor *t_k_dst = ae_t2d(k_dev_, T, D, ACL_FLOAT16);
    aclTensor *t_v_dst = ae_t2d(v_dev_, T, D, ACL_FLOAT16);

    auto run_ln = [&](void *w_buf, void *b_buf) {
        aclTensor *tw = ae_t1d(w_buf, D, ACL_FLOAT16);
        aclTensor *tb = ae_t1d(b_buf, D, ACL_FLOAT16);
        uint64_t ws_n = 0;
        aclOpExecutor *ex = nullptr;
        aclnnStatus st = g_cann.aclnnLayerNormGetWorkspaceSize(
            t_x_2d, a_norm, tw, tb, 1e-5, t_norm_2d, t_mean, t_rstd, &ws_n, &ex);
        if (st != 0) {
            fprintf(stderr, "[audio_enc_cann] aclnnLayerNormGetWorkspaceSize failed st=%d\n", (int)st);
        } else {
            qwen_cann::ensure_workspace(workspace_dev_, workspace_size_, ws_n);
            st = g_cann.aclnnLayerNorm(ws_n > 0 ? workspace_dev_ : nullptr, ws_n, ex, stream_);
            if (st != 0) fprintf(stderr, "[audio_enc_cann] aclnnLayerNorm failed st=%d\n", (int)st);
        }
        g_cann.aclDestroyTensor(tw);
        g_cann.aclDestroyTensor(tb);
    };

    auto run_copy = [&](aclTensor *dst, aclTensor *src) {
        uint64_t ws_n = 0;
        aclOpExecutor *ex = nullptr;
        aclnnStatus st = g_cann.aclnnInplaceCopyGetWorkspaceSize(dst, src, &ws_n, &ex);
        if (st != 0) {
            fprintf(stderr, "[audio_enc_cann] aclnnInplaceCopyGetWorkspaceSize failed st=%d\n", (int)st);
        } else {
            qwen_cann::ensure_workspace(workspace_dev_, workspace_size_, ws_n);
            st = g_cann.aclnnInplaceCopy(ws_n > 0 ? workspace_dev_ : nullptr, ws_n, ex, stream_);
            if (st != 0) fprintf(stderr, "[audio_enc_cann] aclnnInplaceCopy failed st=%d\n", (int)st);
        }
    };

    auto run_inplace_add = [&](aclTensor *self, aclTensor *other) {
        uint64_t ws_n = 0;
        aclOpExecutor *ex = nullptr;
        aclnnStatus st = g_cann.aclnnInplaceAddGetWorkspaceSize(self, other, one_scalar_f16_, &ws_n, &ex);
        if (st != 0) {
            fprintf(stderr, "[audio_enc_cann] aclnnInplaceAddGetWorkspaceSize failed st=%d\n", (int)st);
        } else {
            qwen_cann::ensure_workspace(workspace_dev_, workspace_size_, ws_n);
            st = g_cann.aclnnInplaceAdd(ws_n > 0 ? workspace_dev_ : nullptr, ws_n, ex, stream_);
            if (st != 0) fprintf(stderr, "[audio_enc_cann] aclnnInplaceAdd failed st=%d\n", (int)st);
        }
    };

    for (int il = 0; il < encoder_layers_; ++il) {
        const auto &L = layers_[il];

        // 1. Pre-LN + Dynamic INT8 Quant + Fused W8A8 NZ QKV (native F16 bias, bit-exact!)
        run_ln(L.ln1_w_f16, L.ln1_b_f16);
        aiv.launch_dynamic_quant_f16_i8(stream_, norm_dev_, act_i8_dev_, act_sc_dev_, T, D);
        qwen_cann::dispatch_w8a8_matmul(stream_, workspace_dev_, workspace_size_,
                                        t_i8_d, t_sc, L.qkv_w8a8, t_qkv, L.qkv_b_t);

        // 2. Split Q, K, V -> contiguous BSND + Full Bidirectional FIAv2
        run_copy(t_q_dst, t_q_src);
        run_copy(t_k_dst, t_k_src);
        run_copy(t_v_dst, t_v_src);
        {
            aclTensorList *t_kl = g_cann.aclCreateTensorList(&t_k_bsnd, 1);
            aclTensorList *t_vl = g_cann.aclCreateTensorList(&t_v_bsnd, 1);
            uint64_t fa_ws = 0;
            aclOpExecutor *fa_ex = nullptr;
            aclnnStatus st = g_cann.aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
                t_q_bsnd, t_kl, t_vl,
                t_pse, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                H, fa_scale, 65535, 65535, layout,
                H, 0, /*innerPrecise=*/2, 0, 0, false, 0, 0,
                t_attn_bsnd, nullptr, &fa_ws, &fa_ex);
            if (st != 0) {
                fprintf(stderr, "[audio_enc_cann] FIAv2 GetWorkspaceSize failed st=%d\n", (int)st);
            } else {
                qwen_cann::ensure_workspace(workspace_dev_, workspace_size_, fa_ws);
                st = g_cann.aclnnFusedInferAttentionScoreV2(
                    fa_ws > 0 ? workspace_dev_ : nullptr, fa_ws, fa_ex, stream_);
                if (st != 0) fprintf(stderr, "[audio_enc_cann] FIAv2 failed st=%d\n", (int)st);
            }
            g_cann.aclDestroyTensorList(t_kl);
            g_cann.aclDestroyTensorList(t_vl);
            // Re-create t_k_bsnd / t_v_bsnd because aclDestroyTensorList destroys elements.
            t_k_bsnd = ae_make_tensor(k_dev_, 4, bsnd_s, bsnd_st, ACL_FLOAT16);
            t_v_bsnd = ae_make_tensor(v_dev_, 4, bsnd_s, bsnd_st, ACL_FLOAT16);
        }

        // 3. O-proj W8A8 NZ (native F16 bias) + Residual Add
        aiv.launch_dynamic_quant_f16_i8(stream_, attn_dev_, act_i8_dev_, act_sc_dev_, T, D);
        qwen_cann::dispatch_w8a8_matmul(stream_, workspace_dev_, workspace_size_,
                                        t_i8_d, t_sc, L.o_w8a8, t_norm_2d, L.o_b_t);
        run_inplace_add(t_x_1d, t_norm_1d);

        // 4. FFN: Pre-LN -> fc1 W8A8 NZ -> Bias+GELU_erf -> fc2 W8A8 NZ (native F16 bias) -> Residual Add
        run_ln(L.ln2_w_f16, L.ln2_b_f16);
        aiv.launch_dynamic_quant_f16_i8(stream_, norm_dev_, act_i8_dev_, act_sc_dev_, T, D);
        qwen_cann::dispatch_w8a8_matmul(stream_, workspace_dev_, workspace_size_,
                                        t_i8_d, t_sc, L.fc1_w8a8, t_ffn);
        aiv.launch_bias_gelu(stream_, ffn_dev_, L.fc1_b_f16,
                             T, F, qwen_aiv::BIAS_GELU_FLAG_ADD_BIAS | qwen_aiv::BIAS_GELU_FLAG_ERF);
        aiv.launch_dynamic_quant_f16_i8(stream_, ffn_dev_, act_i8_dev_, act_sc_dev_, T, F);
        qwen_cann::dispatch_w8a8_matmul(stream_, workspace_dev_, workspace_size_,
                                        t_i8_f, t_sc, L.fc2_w8a8, t_norm_2d, L.fc2_b_t);
        run_inplace_add(t_x_1d, t_norm_1d);
    }

    // 5. Output MLP: ln_post -> proj1 W8A8 NZ + Bias + GELU_erf -> proj2 W8A8 NZ (native F16 bias) -> out_f16_dev_
    run_ln(ln_post_w_f16_, ln_post_b_f16_);
    aiv.launch_dynamic_quant_f16_i8(stream_, norm_dev_, act_i8_dev_, act_sc_dev_, T, D);
    qwen_cann::dispatch_w8a8_matmul(stream_, workspace_dev_, workspace_size_,
                                    t_i8_d, t_sc, proj1_w8a8_, t_x_2d);
    aiv.launch_bias_gelu(stream_, x_dev_, proj1_b_f16_,
                         T, D, qwen_aiv::BIAS_GELU_FLAG_ADD_BIAS | qwen_aiv::BIAS_GELU_FLAG_ERF);
    aiv.launch_dynamic_quant_f16_i8(stream_, x_dev_, act_i8_dev_, act_sc_dev_, T, D);
    {
        aclTensor *t_out = ae_t2d(out_f16_dev_, T, output_dim_, ACL_FLOAT16);
        qwen_cann::dispatch_w8a8_matmul(stream_, workspace_dev_, workspace_size_,
                                        t_i8_d, t_sc, proj2_w8a8_, t_out, proj2_b_t_);
        g_cann.aclDestroyTensor(t_out);
    }

    if (t_pse) g_cann.aclDestroyTensor(t_pse);
    g_cann.aclDestroyIntArray(a_norm);
    g_cann.aclDestroyTensor(t_x_2d);
    g_cann.aclDestroyTensor(t_x_1d);
    g_cann.aclDestroyTensor(t_norm_2d);
    g_cann.aclDestroyTensor(t_norm_1d);
    g_cann.aclDestroyTensor(t_mean);
    g_cann.aclDestroyTensor(t_rstd);
    g_cann.aclDestroyTensor(t_i8_d);
    g_cann.aclDestroyTensor(t_i8_f);
    g_cann.aclDestroyTensor(t_sc);
    g_cann.aclDestroyTensor(t_qkv);
    g_cann.aclDestroyTensor(t_ffn);
    g_cann.aclDestroyTensor(t_q_bsnd);
    g_cann.aclDestroyTensor(t_k_bsnd);
    g_cann.aclDestroyTensor(t_v_bsnd);
    g_cann.aclDestroyTensor(t_attn_bsnd);
    g_cann.aclDestroyTensor(t_q_src);
    g_cann.aclDestroyTensor(t_k_src);
    g_cann.aclDestroyTensor(t_v_src);
    g_cann.aclDestroyTensor(t_q_dst);
    g_cann.aclDestroyTensor(t_k_dst);
    g_cann.aclDestroyTensor(t_v_dst);
    return true;
}

// ============================================================================
// Public encode APIs
// ============================================================================

bool AudioEncoderCann::encode_to_dev_f16(const std::vector<float> &mel, int mel_T,
                                         void **out_dev_f16, int &num_frames) {
    if (!ready_ || static_cast<int>(mel.size()) != num_mel_bins_ * mel_T) {
        return false;
    }

    const int n_window_double = n_window_ * 2;
    const int chunk_num = (mel_T + n_window_double - 1) / n_window_double;
    std::vector<int> chunk_lengths(chunk_num, n_window_double);
    int rem = mel_T % n_window_double;
    if (rem != 0) chunk_lengths[chunk_num - 1] = rem;
    const int max_chunk_len = *std::max_element(chunk_lengths.begin(), chunk_lengths.end());

    std::vector<float> padded_mel(
        static_cast<size_t>(chunk_num) * num_mel_bins_ * max_chunk_len, 0.0f);
    int col_off = 0;
    for (int c = 0; c < chunk_num; ++c) {
        const int clen = chunk_lengths[c];
        for (int m = 0; m < num_mel_bins_; ++m) {
            std::memcpy(
                padded_mel.data() + (static_cast<size_t>(c) * num_mel_bins_ + m) * max_chunk_len,
                mel.data() + static_cast<size_t>(m) * mel_T + col_off,
                static_cast<size_t>(clen) * sizeof(float));
        }
        col_off += clen;
    }

    std::vector<float> conv_out;
    if (!run_conv2d_stack_(padded_mel, chunk_num, num_mel_bins_, max_chunk_len, conv_out)) {
        return false;
    }

    auto conv_sz = [](int x) { return (x + 2 - 3) / 2 + 1; };
    const int frames_per_chunk = conv_sz(conv_sz(conv_sz(max_chunk_len)));

    std::vector<int> valid_lens(chunk_num);
    int total_valid = 0;
    for (int c = 0; c < chunk_num; ++c) {
        valid_lens[c] = get_feat_extract_output_lengths_(chunk_lengths[c]);
        total_valid += valid_lens[c];
    }

    std::vector<uint16_t> concat_f16(static_cast<size_t>(total_valid) * d_model_);
    int f_off = 0;
    for (int c = 0; c < chunk_num; ++c) {
        const int valid = valid_lens[c];
        for (int f = 0; f < valid; ++f) {
            const int pos = std::min(f, max_source_positions_ - 1);
            const float *src = conv_out.data() + (static_cast<size_t>(c) * frames_per_chunk + f) * d_model_;
            const float *pe  = pos_emb_host_.data() + static_cast<size_t>(pos) * d_model_;
            uint16_t *dst    = concat_f16.data() + static_cast<size_t>(f_off + f) * d_model_;
            for (int d = 0; d < d_model_; ++d) {
                dst[d] = qwen_quant::f32_to_f16(src[d] + pe[d]);
            }
        }
        f_off += valid;
    }

    if (!run_transformer_on_device_(concat_f16, /*batch_size=*/1, total_valid, nullptr)) {
        return false;
    }

    num_frames = total_valid;
    if (out_dev_f16) *out_dev_f16 = out_f16_dev_;
    return true;
}

bool AudioEncoderCann::encode_batch_to_dev_f16(
    const std::vector<const std::vector<float> *> &mels,
    const std::vector<int> &mel_Ts,
    void **out_dev_f16,
    int &stride_frames_out,
    std::vector<int> &num_frames_out) {
    const int B = static_cast<int>(mels.size());
    if (!ready_ || B <= 0 || static_cast<int>(mel_Ts.size()) != B) return false;
    if (B == 1) {
        int nf = 0;
        if (!encode_to_dev_f16(*mels[0], mel_Ts[0], out_dev_f16, nf)) return false;
        stride_frames_out = nf;
        num_frames_out = {nf};
        return true;
    }

    const int n_window_double = n_window_ * 2;
    std::vector<int> clip_chunk_off(B, 0);
    std::vector<int> clip_chunk_cnt(B, 0);
    std::vector<int> all_chunk_lens;
    int max_chunk_len = 1;

    for (int b = 0; b < B; ++b) {
        const int mT = mel_Ts[static_cast<size_t>(b)];
        if (!mels[static_cast<size_t>(b)] ||
            static_cast<int>(mels[static_cast<size_t>(b)]->size()) != num_mel_bins_ * mT) {
            return false;
        }
        clip_chunk_off[b] = static_cast<int>(all_chunk_lens.size());
        const int cnum = (mT + n_window_double - 1) / n_window_double;
        clip_chunk_cnt[b] = cnum;
        int rem = mT % n_window_double;
        for (int c = 0; c < cnum; ++c) {
            int cl = (c == cnum - 1 && rem != 0) ? rem : n_window_double;
            all_chunk_lens.push_back(cl);
            if (cl > max_chunk_len) max_chunk_len = cl;
        }
    }

    const int total_chunks = static_cast<int>(all_chunk_lens.size());
    std::vector<float> padded_mel(
        static_cast<size_t>(total_chunks) * num_mel_bins_ * max_chunk_len, 0.0f);
    for (int b = 0; b < B; ++b) {
        const float *mel_ptr = mels[static_cast<size_t>(b)]->data();
        const int mT = mel_Ts[static_cast<size_t>(b)];
        int col_off = 0;
        for (int ci = 0; ci < clip_chunk_cnt[b]; ++ci) {
            const int g_c = clip_chunk_off[b] + ci;
            const int clen = all_chunk_lens[static_cast<size_t>(g_c)];
            for (int m = 0; m < num_mel_bins_; ++m) {
                std::memcpy(
                    padded_mel.data() + (static_cast<size_t>(g_c) * num_mel_bins_ + m) * max_chunk_len,
                    mel_ptr + static_cast<size_t>(m) * mT + col_off,
                    static_cast<size_t>(clen) * sizeof(float));
            }
            col_off += clen;
        }
    }

    auto conv_sz = [](int x) { return (x + 2 - 3) / 2 + 1; };
    const int frames_per_chunk = conv_sz(conv_sz(conv_sz(max_chunk_len)));

    // Run Conv2d stem + conv_out across ALL chunks in waves of <= 128 chunks (1 wave for <=128s!)
    std::vector<float> conv_out(
        static_cast<size_t>(total_chunks) * frames_per_chunk * d_model_);
    constexpr int MAX_CONV_WAVE = 128;
    for (int c0 = 0; c0 < total_chunks; c0 += MAX_CONV_WAVE) {
        const int cw = std::min(MAX_CONV_WAVE, total_chunks - c0);
        const size_t in_off = static_cast<size_t>(c0) * num_mel_bins_ * max_chunk_len;
        const size_t in_cnt = static_cast<size_t>(cw) * num_mel_bins_ * max_chunk_len;
        std::vector<float> sub_in(padded_mel.begin() + in_off, padded_mel.begin() + in_off + in_cnt);
        std::vector<float> sub_out;
        if (!run_conv2d_stack_(sub_in, cw, num_mel_bins_, max_chunk_len, sub_out)) {
            return false;
        }
        std::memcpy(conv_out.data() + static_cast<size_t>(c0) * frames_per_chunk * d_model_,
                    sub_out.data(), sub_out.size() * sizeof(float));
    }

    num_frames_out.assign(static_cast<size_t>(B), 0);
    int max_frames = 1;
    for (int b = 0; b < B; ++b) {
        int tot = 0;
        for (int ci = 0; ci < clip_chunk_cnt[b]; ++ci) {
            tot += get_feat_extract_output_lengths_(
                all_chunk_lens[static_cast<size_t>(clip_chunk_off[b] + ci)]);
        }
        num_frames_out[static_cast<size_t>(b)] = tot;
        if (tot > max_frames) max_frames = tot;
    }

    // Pack [B, max_frames, d_model] F16 with exact per-chunk sinusoidal pos_emb
    std::vector<uint16_t> batch_f16(
        static_cast<size_t>(B) * max_frames * d_model_, 0U);
#pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        int f_off = 0;
        for (int ci = 0; ci < clip_chunk_cnt[b]; ++ci) {
            const int g_c   = clip_chunk_off[b] + ci;
            const int valid = get_feat_extract_output_lengths_(all_chunk_lens[static_cast<size_t>(g_c)]);
            for (int f = 0; f < valid; ++f) {
                const int pos = std::min(f, max_source_positions_ - 1);
                const float *src = conv_out.data() + (static_cast<size_t>(g_c) * frames_per_chunk + f) * d_model_;
                const float *pe  = pos_emb_host_.data() + static_cast<size_t>(pos) * d_model_;
                uint16_t *dst    = batch_f16.data() +
                                   (static_cast<size_t>(b) * max_frames + f_off + f) * d_model_;
                for (int d = 0; d < d_model_; ++d) {
                    dst[d] = qwen_quant::f32_to_f16(src[d] + pe[d]);
                }
            }
            f_off += valid;
        }
    }

    if (!run_transformer_on_device_(batch_f16, B, max_frames, &num_frames_out)) {
        return false;
    }

    stride_frames_out = max_frames;
    if (out_dev_f16) *out_dev_f16 = out_f16_dev_;
    return true;
}

bool AudioEncoderCann::encode(const std::vector<float> &mel, int mel_T,
                              std::vector<float> &output_f32, int &num_frames) {
    void *dev_ptr = nullptr;
    if (!encode_to_dev_f16(mel, mel_T, &dev_ptr, num_frames)) return false;

    g_cann.aclrtSynchronizeStream(stream_);
    const size_t n = static_cast<size_t>(num_frames) * output_dim_;
    std::vector<uint16_t> h16(n);
    g_cann.aclrtMemcpy(h16.data(), n * sizeof(uint16_t),
                       dev_ptr, n * sizeof(uint16_t),
                       ACL_MEMCPY_DEVICE_TO_HOST);
    output_f32.resize(n);
    for (size_t i = 0; i < n; ++i) {
        output_f32[i] = qwen_quant::f16_to_f32(h16[i]);
    }
    return true;
}
