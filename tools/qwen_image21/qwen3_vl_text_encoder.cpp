#include "qwen3_vl_text_encoder.h"
#include "../qwen_tts/cp_cann_symbols.h"
#include <nlohmann/json.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sys/stat.h>

namespace qimg21 {

namespace {
bool file_exists(const std::string &p) {
    struct stat st{};
    return stat(p.c_str(), &st) == 0;
}

bool extract_tok_json_to_files(const std::string &tok_json_path,
                               const std::string &vocab_out,
                               const std::string &merges_out) {
    std::ifstream ifs(tok_json_path);
    if (!ifs) return false;
    auto j = nlohmann::json::parse(ifs);
    if (!j.contains("model")) return false;
    const auto &m = j["model"];
    if (!m.contains("vocab") || !m.contains("merges")) return false;
    {
        std::ofstream vo(vocab_out);
        vo << m["vocab"].dump();
    }
    {
        std::ofstream mo(merges_out);
        mo << "#version: 0.2\n";
        for (const auto &entry : m["merges"]) {
            if (entry.is_string()) {
                mo << entry.get<std::string>() << "\n";
            } else if (entry.is_array() && entry.size() == 2) {
                mo << entry[0].get<std::string>() << " " << entry[1].get<std::string>() << "\n";
            }
        }
    }
    return true;
}

inline aclTensor *mk_t2d(void *p, int64_t r, int64_t c, aclDataType dt) {
    int64_t s[2] = {r, c}, st[2] = {c, 1};
    return g_cann.aclCreateTensor(s, 2, dt, st, 0, ACL_FORMAT_ND, s, 2, p);
}
inline aclTensor *mk_t1d(void *p, int64_t n, aclDataType dt) {
    int64_t s[1] = {n}, st[1] = {1};
    return g_cann.aclCreateTensor(s, 1, dt, st, 0, ACL_FORMAT_ND, s, 1, p);
}
inline aclTensor *mk_t4d(void *p, int64_t d0, int64_t d1, int64_t d2, int64_t d3, aclDataType dt) {
    int64_t s[4] = {d0, d1, d2, d3};
    int64_t st[4] = {d1 * d2 * d3, d2 * d3, d3, 1};
    return g_cann.aclCreateTensor(s, 4, dt, st, 0, ACL_FORMAT_ND, s, 4, p);
}
} // namespace

void Qwen3VLTextEncoder::release() {
    for (auto &L : layers_) {
        qwen_cann::free_dev_ptr(L.in_ln_w);
        qwen_cann::free_dev_ptr(L.post_ln_w);
        qwen_cann::free_dev_ptr(L.q_norm_w);
        qwen_cann::free_dev_ptr(L.k_norm_w);
        L.qkv.release();
        L.o.release();
        L.gu.release();
        L.dn.release();
    }
    layers_.clear();
    qwen_cann::free_dev_ptr(h_dev_);
    qwen_cann::free_dev_ptr(delta_dev_);
    qwen_cann::free_dev_ptr(act_i8_dev_);
    qwen_cann::free_dev_ptr(act_sc_dev_);
    qwen_cann::free_dev_ptr(qkv_dev_);
    qwen_cann::free_dev_ptr(q_dev_);
    qwen_cann::free_dev_ptr(k_dev_);
    qwen_cann::free_dev_ptr(v_dev_);
    qwen_cann::free_dev_ptr(attn_dev_);
    qwen_cann::free_dev_ptr(gu_dev_);
    qwen_cann::free_dev_ptr(cos_dev_);
    qwen_cann::free_dev_ptr(sin_dev_);
    qwen_cann::free_dev_ptr(causal_mask_dev_);
    qwen_cann::free_dev_ptr(out_dev_);
    st_.close();
    ready_ = false;
}

bool Qwen3VLTextEncoder::init(const std::string &model_dir, aclrtStream stream, void *&ws, size_t &ws_cap) {
    release();
    model_dir_ = model_dir;
    stream_ = stream;
    ws_ptr_ = &ws;
    ws_cap_ptr_ = &ws_cap;

    // 1. Load tokenizer
    std::string vocab_p = model_dir + "/processor/vocab.json";
    std::string merges_p = model_dir + "/processor/merges.txt";
    if (!file_exists(vocab_p) || !file_exists(merges_p)) {
        // Turbo shares the exact same Qwen3-VL tokenizer; prefer sibling processor dir with tokenizer_config.json!
        if (file_exists("/data/models/Qwen-Image-2.1/processor/vocab.json")) {
            vocab_p  = "/data/models/Qwen-Image-2.1/processor/vocab.json";
            merges_p = "/data/models/Qwen-Image-2.1/processor/merges.txt";
        } else {
            std::string tok_j = model_dir + "/processor/tokenizer.json";
            vocab_p  = model_dir + "/processor/vocab.json";
            merges_p = model_dir + "/processor/merges.txt";
            extract_tok_json_to_files(tok_j, vocab_p, merges_p);
        }
    }
    if (!tokenizer_.load(vocab_p, merges_p)) {
        fprintf(stderr, "[qwen3_vl_te] failed to load tokenizer\n");
        return false;
    }

    const std::string sys_prefix = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
    auto sys_toks = tokenizer_.encode(sys_prefix);
    drop_idx_ = static_cast<int>(sys_toks.size());
    fprintf(stderr, "[qwen3_vl_te] tokenizer ready (drop_idx=%d)\n", drop_idx_);

    // 2. Open text_encoder safetensors
    auto t0 = std::chrono::high_resolution_clock::now();
    if (!st_.open_dir(model_dir + "/text_encoder")) return false;

    layers_.resize(N_LAYERS_);
    for (int il = 0; il < N_LAYERS_; ++il) {
        auto &L = layers_[il];
        std::string p = "model.language_model.layers." + std::to_string(il) + ".";
        if (!st_.upload_f32_dev(p + "input_layernorm.weight", L.in_ln_w) ||
            !st_.upload_f32_dev(p + "post_attention_layernorm.weight", L.post_ln_w) ||
            !st_.upload_f32_dev(p + "self_attn.q_norm.weight", L.q_norm_w) ||
            !st_.upload_f32_dev(p + "self_attn.k_norm.weight", L.k_norm_w) ||
            !st_.upload_concat_w8a8_nz(stream_, *ws_ptr_, *ws_cap_ptr_,
                {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"}, L.qkv) ||
            !st_.upload_concat_w8a8_nz(stream_, *ws_ptr_, *ws_cap_ptr_, {p + "self_attn.o_proj.weight"}, L.o) ||
            !st_.upload_concat_w8a8_nz(stream_, *ws_ptr_, *ws_cap_ptr_,
                {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, L.gu) ||
            !st_.upload_concat_w8a8_nz(stream_, *ws_ptr_, *ws_cap_ptr_, {p + "mlp.down_proj.weight"}, L.dn)) {
            fprintf(stderr, "[qwen3_vl_te] failed loading layer %d\n", il);
            return false;
        }
    }
    g_cann.aclrtSynchronizeStream(stream_);

    // 3. Allocate scratch buffers & precompute 1D split-half RoPE [MAX_SEQ_, 128] + causal mask
    const size_t E = sizeof(uint16_t);
    auto alloc = [&](void *&p, size_t sz) -> bool {
        return g_cann.aclrtMalloc(&p, sz, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    };
    if (!alloc(h_dev_,      MAX_SEQ_ * D_ * E) ||
        !alloc(delta_dev_,  MAX_SEQ_ * D_ * E) ||
        !alloc(act_i8_dev_, MAX_SEQ_ * INTER_) ||
        !alloc(act_sc_dev_, (MAX_SEQ_ + 64) * sizeof(float)) ||
        !alloc(qkv_dev_,    MAX_SEQ_ * (N_HEADS_ + 2 * N_KV_) * HD_ * E) ||
        !alloc(q_dev_,      MAX_SEQ_ * D_ * E) ||
        !alloc(k_dev_,      MAX_SEQ_ * N_KV_ * HD_ * E) ||
        !alloc(v_dev_,      MAX_SEQ_ * N_KV_ * HD_ * E) ||
        !alloc(attn_dev_,   MAX_SEQ_ * D_ * E) ||
        !alloc(gu_dev_,     MAX_SEQ_ * 2 * INTER_ * E) ||
        !alloc(cos_dev_,    MAX_SEQ_ * HD_ * sizeof(float)) ||
        !alloc(sin_dev_,    MAX_SEQ_ * HD_ * sizeof(float)) ||
        !alloc(causal_mask_dev_, MAX_SEQ_ * MAX_SEQ_) ||
        !alloc(out_dev_,    MAX_SEQ_ * D_ * E)) {
        return false;
    }

    // Precompute split-half RoPE: cos128[k]=cos128[k+64]=c[k], sin128[k]=-s[k], sin128[k+64]=+s[k]
    std::vector<float> cos_h(MAX_SEQ_ * HD_), sin_h(MAX_SEQ_ * HD_);
    double inv_freq[HD_ / 2];
    for (int k = 0; k < HD_ / 2; ++k) {
        inv_freq[k] = 1.0 / std::pow(ROPE_THETA_, (2.0 * k) / static_cast<double>(HD_));
    }
    for (int p = 0; p < MAX_SEQ_; ++p) {
        for (int k = 0; k < HD_ / 2; ++k) {
            double ang = static_cast<double>(p) * inv_freq[k];
            float c = static_cast<float>(std::cos(ang));
            float s = static_cast<float>(std::sin(ang));
            cos_h[p * HD_ + k]           = c;
            cos_h[p * HD_ + k + HD_ / 2] = c;
            sin_h[p * HD_ + k]           = -s;
            sin_h[p * HD_ + k + HD_ / 2] = +s;
        }
    }
    g_cann.aclrtMemcpy(cos_dev_, cos_h.size() * sizeof(float), cos_h.data(), cos_h.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    g_cann.aclrtMemcpy(sin_dev_, sin_h.size() * sizeof(float), sin_h.data(), sin_h.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);

    std::vector<uint8_t> cmask(MAX_SEQ_ * MAX_SEQ_, 1);
    for (int i = 0; i < MAX_SEQ_; ++i) std::memset(cmask.data() + i * MAX_SEQ_, 0, i + 1);
    g_cann.aclrtMemcpy(causal_mask_dev_, cmask.size(), cmask.data(), cmask.size(), ACL_MEMCPY_HOST_TO_DEVICE);

    double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    fprintf(stderr, "[qwen3_vl_te] loaded 36L Qwen3-VL-8B W8A8_NZ in %.1f ms\n", ms);
    ready_ = true;
    return true;
}

bool Qwen3VLTextEncoder::encode_prompt(const std::string &prompt, void *&out_f16_dev, int &L_txt_out, double &ms_out) {
    if (!ready_) return false;
    auto t0 = std::chrono::high_resolution_clock::now();

    std::string clean_p = prompt.empty() ? " " : prompt;
    std::string formatted =
        "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
        "<|im_start|>user\n" + clean_p + "<|im_end|>\n"
        "<|im_start|>assistant\n";
    auto ids = tokenizer_.encode(formatted);
    const int S = std::min(static_cast<int>(ids.size()), MAX_SEQ_);
    if (S <= drop_idx_) {
        fprintf(stderr, "[qwen3_vl_te] prompt too short (%d <= drop_idx=%d)\n", S, drop_idx_);
        return false;
    }

    // 1. Gather token embeddings directly from mmap'd BF16 embed_tokens -> F16 on NPU
    const uint16_t *emb_bf16 = reinterpret_cast<const uint16_t *>(st_.raw_ptr("model.language_model.embed_tokens.weight"));
    if (!emb_bf16) return false;
    std::vector<uint16_t> h16(static_cast<size_t>(S) * D_);
    __fp16 *dst = reinterpret_cast<__fp16 *>(h16.data());
    for (int s = 0; s < S; ++s) {
        const uint16_t *row = emb_bf16 + static_cast<size_t>(ids[s]) * D_;
        for (int d = 0; d < D_; ++d) dst[static_cast<size_t>(s) * D_ + d] = static_cast<__fp16>(bf16_to_f32(row[d]));
    }
    g_cann.aclrtMemcpyAsync(h_dev_, h16.size() * sizeof(uint16_t), h16.data(), h16.size() * sizeof(uint16_t),
                            ACL_MEMCPY_HOST_TO_DEVICE, stream_);

    // 2. Run all 36 layers in W8A8 FRACTAL_NZ + custom AIV K7/K2/K3 + FIAv2 causal!
    auto &aiv = Qimg21AivRuntime::instance();
    const int64_t qkv_dim = (N_HEADS_ + 2 * N_KV_) * HD_;
    const double fa_scale = 1.0 / std::sqrt(static_cast<double>(HD_));
    char layout[5] = {'B', 'S', 'N', 'D', 0};

    aclTensor *t_x_d   = mk_t2d(act_i8_dev_, S, D_, ACL_INT8);
    aclTensor *t_x_i   = mk_t2d(act_i8_dev_, S, INTER_, ACL_INT8);
    aclTensor *t_sc    = mk_t1d(act_sc_dev_, S, ACL_FLOAT);
    aclTensor *t_qkv   = mk_t2d(qkv_dev_, S, qkv_dim, ACL_FLOAT16);
    aclTensor *t_del   = mk_t2d(delta_dev_, S, D_, ACL_FLOAT16);
    aclTensor *t_gu    = mk_t2d(gu_dev_, S, 2 * INTER_, ACL_FLOAT16);
    aclTensor *t_q     = mk_t4d(q_dev_, 1, S, N_HEADS_, HD_, ACL_FLOAT16);
    aclTensor *t_k     = mk_t4d(k_dev_, 1, S, N_KV_, HD_, ACL_FLOAT16);
    aclTensor *t_v     = mk_t4d(v_dev_, 1, S, N_KV_, HD_, ACL_FLOAT16);
    aclTensor *t_attn  = mk_t4d(attn_dev_, 1, S, N_HEADS_, HD_, ACL_FLOAT16);

    int64_t ms[2] = {S, S}, mst[2] = {MAX_SEQ_, 1};
    int64_t mstor[1] = {MAX_SEQ_ * MAX_SEQ_};
    aclTensor *t_mask = g_cann.aclCreateTensor(ms, 2, ACL_BOOL, mst, 0, ACL_FORMAT_ND, mstor, 1, causal_mask_dev_);

    for (int il = 0; il < N_LAYERS_; ++il) {
        const auto &L = layers_[il];
        // Input RMSNorm + Quant (fuse previous layer's FFN residual add for il > 0!)
        if (il == 0) {
            aiv.launch_rmsnorm_quant_i8_f16(
                stream_, h_dev_, nullptr, L.in_ln_w, nullptr, act_i8_dev_, act_sc_dev_,
                S, D_, EPS_, RQ_DO_RMSNORM | RQ_EMIT_I8);
        } else {
            aiv.launch_rmsnorm_quant_i8_f16(
                stream_, delta_dev_, h_dev_, L.in_ln_w, nullptr, act_i8_dev_, act_sc_dev_,
                S, D_, EPS_, RQ_ADD_RESIDUAL | RQ_DO_RMSNORM | RQ_EMIT_I8);
        }

        qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_d, t_sc, L.qkv, t_qkv);

        aiv.launch_qk_norm_rope3d_f16(
            stream_, qkv_dev_, L.q_norm_w, L.k_norm_w, cos_dev_, sin_dev_,
            q_dev_, k_dev_, v_dev_, S, 0, N_HEADS_, N_KV_, EPS_, /*split_half=*/true);

        {
            aclTensorList *kl = g_cann.aclCreateTensorList(&t_k, 1);
            aclTensorList *vl = g_cann.aclCreateTensorList(&t_v, 1);
            uint64_t fws = 0; aclOpExecutor *fex = nullptr;
            g_cann.aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
                t_q, kl, vl, nullptr, t_mask, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                N_HEADS_, fa_scale, 65535, 65535, layout,
                N_KV_, 0, /*innerPrecise=*/0, 0, 0, false, 0, 0,
                t_attn, nullptr, &fws, &fex);
            qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, fws);
            g_cann.aclnnFusedInferAttentionScoreV2(fws > 0 ? *ws_ptr_ : nullptr, fws, fex, stream_);
            g_cann.aclDestroyTensorList(kl);
            g_cann.aclDestroyTensorList(vl);
            t_k = mk_t4d(k_dev_, 1, S, N_KV_, HD_, ACL_FLOAT16);
            t_v = mk_t4d(v_dev_, 1, S, N_KV_, HD_, ACL_FLOAT16);
        }

        // Quantize attn_out -> O proj
        aiv.launch_rmsnorm_quant_i8_f16(
            stream_, attn_dev_, nullptr, nullptr, nullptr, act_i8_dev_, act_sc_dev_,
            S, D_, EPS_, RQ_EMIT_I8);
        qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_d, t_sc, L.o, t_del);

        // Post-Attn Residual Add + RMSNorm + Quant -> GateUp -> SwiGLU+Quant -> Down
        aiv.launch_rmsnorm_quant_i8_f16(
            stream_, delta_dev_, h_dev_, L.post_ln_w, nullptr, act_i8_dev_, act_sc_dev_,
            S, D_, EPS_, RQ_ADD_RESIDUAL | RQ_DO_RMSNORM | RQ_EMIT_I8);
        qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_d, t_sc, L.gu, t_gu);
        aiv.launch_swiglu_quant_i8_f16(stream_, gu_dev_, nullptr, act_i8_dev_, act_sc_dev_, S, INTER_, 1LL);
        qwen_cann::dispatch_w8a8_matmul(stream_, *ws_ptr_, *ws_cap_ptr_, t_x_i, t_sc, L.dn, t_del);
    }

    // Final residual add of layer 35 WITHOUT final RMSNorm! (QwenImage21 uses hidden_states[-1] pre-norm!)
    aiv.launch_rmsnorm_quant_i8_f16(
        stream_, delta_dev_, h_dev_, nullptr, nullptr, nullptr, nullptr,
        S, D_, EPS_, RQ_ADD_RESIDUAL);

    // Slice [drop_idx_ .. S-1] into out_dev_
    L_txt_out = S - drop_idx_;
    const size_t copy_bytes = static_cast<size_t>(L_txt_out) * D_ * sizeof(uint16_t);
    const size_t src_off    = static_cast<size_t>(drop_idx_) * D_ * sizeof(uint16_t);
    g_cann.aclrtMemcpyAsync(out_dev_, copy_bytes,
                            reinterpret_cast<uint8_t *>(h_dev_) + src_off, copy_bytes,
                            ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    g_cann.aclrtSynchronizeStream(stream_);

    g_cann.aclDestroyTensor(t_x_d);
    g_cann.aclDestroyTensor(t_x_i);
    g_cann.aclDestroyTensor(t_sc);
    g_cann.aclDestroyTensor(t_qkv);
    g_cann.aclDestroyTensor(t_del);
    g_cann.aclDestroyTensor(t_gu);
    g_cann.aclDestroyTensor(t_q);
    g_cann.aclDestroyTensor(t_k);
    g_cann.aclDestroyTensor(t_v);
    g_cann.aclDestroyTensor(t_attn);
    g_cann.aclDestroyTensor(t_mask);

    out_f16_dev = out_dev_;
    ms_out = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    fprintf(stderr, "[qwen3_vl_te] encoded prompt -> L_txt=%d (total=%d, dropped=%d) in %.1f ms\n",
            L_txt_out, S, drop_idx_, ms_out);
    return true;
}

} // namespace qimg21
