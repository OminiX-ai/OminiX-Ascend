// ============================================================================
// AsrTextDecoderCannEngine implementation — native Qwen3-ASR on Ascend NPU.
// Supports both legacy F16/A16W8 path (100% backward compatible) and the
// CANN 9.3+ fast path (native AudioEncoderCann + cached KV prefix + fused
// single prefill + W8A8 FRACTAL_NZ 28L & lm_head + AIV ArgMax+Embed +
// 6-bucket decode aclGraph + batched multi-clip decode).
// ============================================================================

#include "../../qwen_common/qwen_gguf_reader.h"
#include "../../qwen_common/qwen_speech_weights.h"
#include "asr_text_decoder_engine.h"

#include "audio_io.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "../../qwen_common/ascend_kernels/qwen_aiv_runtime.h"
#include "../../qwen_common/qwen_cann_quant.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

static inline uint16_t fp32_to_fp16_local(float f) {
    return qwen_quant::f32_to_f16(f);
}

static aclTensor *asr_make_tensor(void *buf, int64_t rank,
                                   const int64_t *shape, const int64_t *strides,
                                   aclDataType dtype) {
    int64_t storage_len = 0;
    if (rank > 0) {
        int64_t max_off = 0;
        for (int64_t i = 0; i < rank; ++i) {
            if (shape[i] > 0) max_off += (shape[i] - 1) * strides[i];
        }
        storage_len = max_off + 1;
    }
    return g_cann.aclCreateTensor(shape, rank, dtype, strides, 0,
                                   ACL_FORMAT_ND, &storage_len, 1, buf);
}

static aclTensor *asr_tensor_1d(void *buf, int64_t n, aclDataType dtype) {
    int64_t shape[1]   = {n};
    int64_t strides[1] = {1};
    return asr_make_tensor(buf, 1, shape, strides, dtype);
}

static aclTensor *asr_tensor_2d(void *buf, int64_t d0, int64_t d1,
                                 aclDataType dtype) {
    int64_t shape[2]   = {d0, d1};
    int64_t strides[2] = {d1, 1};
    return asr_make_tensor(buf, 2, shape, strides, dtype);
}

#define ASR_ACL_CHECK(expr)                                                    \
    do {                                                                        \
        aclError _err = (expr);                                                 \
        if (_err != 0) {                                                        \
            fprintf(stderr, "[asr_native] ACL call failed (%s:%d) err=%d\n",   \
                    __FILE__, __LINE__, (int)_err);                             \
            std::abort();                                                       \
        }                                                                       \
    } while (0)

AsrTextDecoderCannEngine::~AsrTextDecoderCannEngine() {
    if (!cp_cann_load_symbols()) return;
    if (g_cann.aclmdlRIDestroy) {
        if (lm_head_graph_b1_) {
            g_cann.aclmdlRIDestroy(lm_head_graph_b1_);
            lm_head_graph_b1_ = nullptr;
        }
        for (int i = 0; i < MAX_LM_BATCH_GRAPHS; ++i) {
            if (lm_head_graph_batch_[i]) {
                g_cann.aclmdlRIDestroy(lm_head_graph_batch_[i]);
                lm_head_graph_batch_[i] = nullptr;
            }
        }
    }
    lm_head_w8a8_.release();
    qwen_cann::free_dev_ptr(lm_head_w_dev_);
    qwen_cann::free_dev_ptr(lm_head_h_f16_dev_);
    qwen_cann::free_dev_ptr(lm_head_h_f32_dev_);
    qwen_cann::free_dev_ptr(logits_f16_dev_);
    qwen_cann::free_dev_ptr(logits_f32_dev_);
    qwen_cann::free_dev_ptr(lm_workspace_dev_);
    qwen_cann::free_dev_ptr(lm_act_i8_dev_);
    qwen_cann::free_dev_ptr(lm_act_sc_dev_);
    qwen_cann::free_dev_ptr(tok_id_i32_dev_);
    qwen_cann::free_dev_ptr(lm_partial_u32_dev_);
    qwen_cann::free_dev_ptr(batch_emb_f16_dev_);
    qwen_cann::free_dev_ptr(batch_hid_f16_dev_);
    qwen_cann::free_dev_ptr(pre_embeds_f16_dev_);
    qwen_cann::free_dev_ptr(post_embeds_f16_dev_);
    qwen_cann::free_dev_ptr(fused_prefill_f16_dev_);
    lm_head_ready_ = false;
    ready_ = false;
}

bool AsrTextDecoderCannEngine::load_embedding_and_lm_head_(const std::string &gguf_path) {
    qwen_cann::GgufReader weights(gguf_path);
    auto *ctx = weights.tensors();
    auto *gg = weights.metadata();
    if (!gg || !ctx) {
        fprintf(stderr, "[asr_native] failed to open GGUF %s\n", gguf_path.c_str());
        return false;
    }

    ggml_tensor *t = ggml_get_tensor(ctx, "token_embd.weight");
    if (!t) {
        fprintf(stderr, "[asr_native] missing token_embd.weight\n");
        return false;
    }

    const size_t expected = static_cast<size_t>(vocab_size_) * n_embd_;
    const size_t nelems   = ggml_nelements(t);
    if (nelems != expected) {
        fprintf(stderr, "[asr_native] token_embd.weight has %zu elems, expected %zu\n",
                nelems, expected);
        return false;
    }

    // Keep native FP16 rows for CPU prompt lookups. Only requested
    // rows need FP32 values, even for a 151936-token vocabulary.
    const bool native_f16 = t->type == GGML_TYPE_F16;
    if (native_f16) {
        const auto *src = static_cast<const uint16_t *>(t->data);
        tok_embd_f16_.assign(src, src + expected);
        std::vector<float>().swap(tok_embd_host_);
    } else {
        std::vector<uint16_t>().swap(tok_embd_f16_);
        tok_embd_host_.resize(expected);
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(tok_embd_host_.data(), t->data, expected * sizeof(float));
        } else {
            const auto *tr = ggml_get_type_traits(t->type);
            if (!tr || !tr->to_float) return false;
            tr->to_float(t->data, tok_embd_host_.data(), static_cast<int64_t>(expected));
        }
    }

    lm_stream_ = talker_.get_primary_stream();
    lm_workspace_size_ = 32 * 1024 * 1024;
    ASR_ACL_CHECK(g_cann.aclrtMalloc(&lm_workspace_dev_, lm_workspace_size_,
                                      ACL_MEM_MALLOC_HUGE_FIRST));

    // Upload F16 token embedding table [vocab, n_embd] (used directly by
    // qwen_fused_argmax_embed_f16 for zero-H2D next-token lookup, and by legacy lm_head).
    std::vector<uint16_t> f16buf;
    if (!native_f16) {
        f16buf.resize(expected);
        for (size_t i = 0; i < expected; ++i)
            f16buf[i] = fp32_to_fp16_local(tok_embd_host_[i]);
    }

    ASR_ACL_CHECK(g_cann.aclrtMalloc(&lm_head_w_dev_,
                                      expected * sizeof(uint16_t),
                                      ACL_MEM_MALLOC_HUGE_FIRST));
    ASR_ACL_CHECK(g_cann.aclrtMemcpy(
        lm_head_w_dev_, expected * sizeof(uint16_t),
        native_f16 ? tok_embd_f16_.data() : f16buf.data(), expected * sizeof(uint16_t),
        ACL_MEMCPY_HOST_TO_DEVICE));

    const int max_b = std::max(1, cfg_.max_batch_size);
    ASR_ACL_CHECK(g_cann.aclrtMalloc(&lm_head_h_f32_dev_,
                                      static_cast<size_t>(n_embd_) * sizeof(float),
                                      ACL_MEM_MALLOC_HUGE_FIRST));
    ASR_ACL_CHECK(g_cann.aclrtMalloc(&lm_head_h_f16_dev_,
                                      static_cast<size_t>(n_embd_) * sizeof(uint16_t),
                                      ACL_MEM_MALLOC_HUGE_FIRST));
    ASR_ACL_CHECK(g_cann.aclrtMalloc(&logits_f16_dev_,
                                      static_cast<size_t>(max_b) * vocab_size_ * sizeof(uint16_t),
                                      ACL_MEM_MALLOC_HUGE_FIRST));
    ASR_ACL_CHECK(g_cann.aclrtMalloc(&logits_f32_dev_,
                                      static_cast<size_t>(vocab_size_) * sizeof(float),
                                      ACL_MEM_MALLOC_HUGE_FIRST));

    // CANN 9.3 Fast Path: quantize lm_head [151936, 2048] -> W8A8 FRACTAL_NZ
    // [2048, 151936] (~311 MB, halves lm_head bandwidth on every decode token!).
    if (cann93_fast_active_ && qwen_aiv::QwenAivRuntime::instance().is_ready() &&
        (g_cann.has_quant_matmul_nz() || g_cann.has_quant_matmul_v5())) {
        qwen_cann::SpeechWeightLoader uploader(lm_stream_, lm_workspace_dev_, lm_workspace_size_);
        bool uploaded = native_f16 && uploader.device(lm_head_w8a8_, n_embd_,
            {{tok_embd_f16_.data(), vocab_size_}}, false, true);
        if (!uploaded) {
            std::vector<float> converted;
            if (native_f16) {
                converted.resize(expected);
                ggml_fp16_to_fp32_row(tok_embd_f16_.data(), converted.data(), expected);
            }
            const auto *src = native_f16 ? converted.data() : tok_embd_host_.data();
            uploaded = uploader.from_f32(lm_head_w8a8_, n_embd_, {{src, vocab_size_}}, true);
        }
        if (uploaded) {
            ASR_ACL_CHECK(g_cann.aclrtMalloc(&lm_partial_u32_dev_, 512 * sizeof(uint32_t),
                                              ACL_MEM_MALLOC_HUGE_FIRST));
            ASR_ACL_CHECK(g_cann.aclrtMalloc(&lm_act_i8_dev_,
                                              static_cast<size_t>(max_b) * n_embd_,
                                              ACL_MEM_MALLOC_HUGE_FIRST));
            ASR_ACL_CHECK(g_cann.aclrtMalloc(&lm_act_sc_dev_,
                                              static_cast<size_t>(max_b) * sizeof(float),
                                              ACL_MEM_MALLOC_HUGE_FIRST));
            ASR_ACL_CHECK(g_cann.aclrtMalloc(&tok_id_i32_dev_,
                                              static_cast<size_t>(max_b) * sizeof(int32_t),
                                              ACL_MEM_MALLOC_HUGE_FIRST));
            ASR_ACL_CHECK(g_cann.aclrtMalloc(&batch_emb_f16_dev_,
                                              static_cast<size_t>(max_b) * n_embd_ * sizeof(uint16_t),
                                              ACL_MEM_MALLOC_HUGE_FIRST));
            ASR_ACL_CHECK(g_cann.aclrtMalloc(&batch_hid_f16_dev_,
                                              static_cast<size_t>(max_b) * n_embd_ * sizeof(uint16_t),
                                              ACL_MEM_MALLOC_HUGE_FIRST));
            printf("[asr_native] lm_head W8A8 %s uploaded ([%d, %d], %.1f MB) + "
                   "zero-sync AIV ArgMax+Embed active\n",
                   lm_head_w8a8_.is_nz ? "FRACTAL_NZ" : "ND",
                   n_embd_, vocab_size_,
                   static_cast<double>(expected) / 1048576.0);
        }
    }

    lm_head_ready_ = true;
    return true;
}

void AsrTextDecoderCannEngine::ensure_lm_workspace_(size_t bytes) {
    if (bytes <= lm_workspace_size_) return;
    qwen_cann::free_dev_ptr(lm_workspace_dev_);
    lm_workspace_size_ = bytes;
    ASR_ACL_CHECK(g_cann.aclrtMalloc(&lm_workspace_dev_, lm_workspace_size_,
                                      ACL_MEM_MALLOC_HUGE_FIRST));
}

bool AsrTextDecoderCannEngine::ensure_fused_prefill_buf_(size_t bytes) {
    if (bytes <= fused_prefill_f16_cap_) return true;
    qwen_cann::free_dev_ptr(fused_prefill_f16_dev_);
    fused_prefill_f16_cap_ = 0;
    size_t alloc_sz = (bytes + 65535ULL) & ~65535ULL;
    if (g_cann.aclrtMalloc(&fused_prefill_f16_dev_, alloc_sz,
                           ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    fused_prefill_f16_cap_ = alloc_sz;
    return true;
}

bool AsrTextDecoderCannEngine::init(const AsrConfig &cfg) {
    if (ready_) return true;
    cfg_ = cfg;

    auto env_on = [](const char *k) -> bool {
        const char *v = std::getenv(k);
        return v && v[0] != '\0' && v[0] != '0';
    };
    const bool want_fast = cfg_.use_cann93_fast ||
                           env_on("ASR_CANN93_FAST") ||
                           env_on("TALKER_CANN93_FAST") ||
                           env_on("TALKER_W8A8_NZ");

    // 1. Mel filterbank (sparse+NEON automatically rebuilt inside load_mel_filterbank).
    if (!cfg.mel_filters_path.empty()) {
        if (!mel_.load_mel_filterbank(cfg.mel_filters_path)) {
            printf("[asr_native] mel filter load failed, using built-in HTK filterbank\n");
        }
    }

    // 2. Tokenizer.
    tokenizer_ = std::make_unique<BpeTokenizer>();
    if (!tokenizer_->load(cfg.vocab_path, cfg.merges_path)) {
        fprintf(stderr, "[asr_native] tokenizer load failed\n");
        return false;
    }
    init_reverse_vocab_(cfg.vocab_path);

    // 3. Text decoder via TalkerCannEngine.
    talker_cfg_.hidden_size          = 2048;
    talker_cfg_.num_hidden_layers    = 28;
    talker_cfg_.num_attention_heads  = 16;
    talker_cfg_.num_key_value_heads  = 8;
    talker_cfg_.intermediate_size    = 6144;
    talker_cfg_.head_dim             = 128;
    talker_cfg_.rope_theta           = 1000000.0f;
    talker_cfg_.rms_norm_eps         = 1e-6f;
    talker_cfg_.max_position_embeddings = 32768;

    n_embd_     = talker_cfg_.hidden_size;
    vocab_size_ = 151936;

    if (want_fast) {
        talker_.set_use_w8a8_nz(true);
        talker_.set_use_single_graph(true);
    }

    if (!talker_.init_from_gguf(cfg.decoder_path, talker_cfg_, cfg_.device_id)) {
        fprintf(stderr, "[asr_native] TalkerCannEngine init_from_gguf failed\n");
        return false;
    }

    cann93_fast_active_ = talker_.w8a8_nz_applied();

    // 4. Audio encoder: try native CANN 9.3 AudioEncoderCann first (borrowing
    //    Talker's primary stream for zero cross-stream sync!), else legacy ggml-cann.
    native_enc_active_ = false;
    if (want_fast && !env_on("ASR_LEGACY_ENCODER")) {
        if (audio_encoder_cann_.init(cfg.audio_encoder_path, cfg_.device_id,
                                     talker_.get_primary_stream())) {
            native_enc_active_ = true;
        } else {
            printf("[asr_native] native AudioEncoderCann unavailable; falling back to ggml AudioEncoder\n");
        }
    }
    if (!native_enc_active_) {
        if (!audio_encoder_.load(cfg.audio_encoder_path, cfg.device, cfg.n_threads)) {
            if (!audio_encoder_.load(cfg.audio_encoder_path, "CPU", cfg.n_threads))
                return false;
        }
    }

    // 5. Load tok_embd + upload lm_head (W8A8 FRACTAL_NZ + F16 tok_embd on NPU).
    if (!load_embedding_and_lm_head_(cfg.decoder_path)) return false;

    // 6. Precompute constant prompt segments, upload pre/post_embeds F16 once, and
    //    snapshot the constant 9-token pre_tokens KV prefix on NPU!
    build_prompt_segments_(pre_tokens_, post_tokens_);
    {
        auto upload_toks_f16 = [&](const std::vector<int> &toks, void *&dst_dev) {
            auto f32 = embed_tokens_(toks);
            std::vector<uint16_t> f16(f32.size());
            for (size_t i = 0; i < f32.size(); ++i) f16[i] = fp32_to_fp16_local(f32[i]);
            const size_t bytes = f16.size() * sizeof(uint16_t);
            ASR_ACL_CHECK(g_cann.aclrtMalloc(&dst_dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
            ASR_ACL_CHECK(g_cann.aclrtMemcpy(dst_dev, bytes, f16.data(), bytes,
                                              ACL_MEMCPY_HOST_TO_DEVICE));
        };
        upload_toks_f16(pre_tokens_,  pre_embeds_f16_dev_);
        upload_toks_f16(post_tokens_, post_embeds_f16_dev_);
    }

    if (cann93_fast_active_ && cfg_.max_batch_size > 1) {
        talker_.init_batch_kv(cfg_.max_batch_size, /*max_seq_per_slot=*/512);
    }

    // 7. Init warmup (eliminates cold CANN JIT spike on clip 0 for AudioEncoder,
    //    Talker single-graph, lm_head, and batched decode aclGraph) + KV prefix cache!
    if (cfg_.warmup_on_init && !env_on("ASR_NO_WARMUP")) {
        if (cann93_fast_active_ && cfg_.max_batch_size > 1 && native_enc_active_) {
            const int wb = cfg_.max_batch_size;
            // Warm up largest B=wb encoder buckets FIRST so ensure_buf_ never invalidates B=1 graphs!
            for (int bmT : {1250, 1100, 950, 800}) {
                std::vector<float> dummy_mel(static_cast<size_t>(128) * bmT, 0.0f);
                std::vector<const std::vector<float> *> dm(static_cast<size_t>(wb), &dummy_mel);
                std::vector<int> dT(static_cast<size_t>(wb), bmT), dnf;
                void *ddev = nullptr; int dstr = 0;
                (void)audio_encoder_cann_.encode_batch_to_dev_f16(dm, dT, &ddev, dstr, dnf);
            }
            g_cann.aclrtSynchronizeStream(lm_stream_);
        }
        if (native_enc_active_) {
            for (int mT : {1250, 950, 700, 450}) {
                std::vector<float> dummy_mel(static_cast<size_t>(128) * mT, 0.0f);
                void *dummy_dev = nullptr;
                int dummy_frames = 0;
                (void)audio_encoder_cann_.encode_to_dev_f16(dummy_mel, mT, &dummy_dev, dummy_frames);
            }
            g_cann.aclrtSynchronizeStream(lm_stream_);
        }
        talker_.warmup(/*sample_prefill_len=*/64);
        if (cann93_fast_active_) {
            for (int p9s : {64, 80, 96, 112, 128, 144, 160}) {
                if (ensure_fused_prefill_buf_(static_cast<size_t>(p9s) * n_embd_ * sizeof(uint16_t))) {
                    talker_.forward_prefill_from_dev_f16(fused_prefill_f16_dev_, p9s, /*start_pos=*/9, nullptr);
                }
            }
            g_cann.aclrtSynchronizeStream(lm_stream_);
        }
        if (lm_head_w8a8_.w_t != nullptr) {
            (void)forward_lm_head_argmax_embed_dev_(
                talker_.get_output_f16_dev(), talker_.get_input_f16_dev());
            if (lm_head_w8a8_.w_rm_dev != nullptr) {
                int wpos = 16;
                int32_t wtok = 0;
                (void)talker_.forward_decode_asr_fused_b1(
                    wpos, true, lm_head_w8a8_.w_rm_dev, lm_head_w8a8_.scale_dev,
                    lm_head_w_dev_, vocab_size_, &wtok, &lm_head_w8a8_, logits_f16_dev_);
            }
        }
        if (cann93_fast_active_ && cfg_.max_batch_size > 1 && batch_emb_f16_dev_ && batch_hid_f16_dev_) {
            const int wb = cfg_.max_batch_size;
            for (int bsp : {160, 144, 128}) {
                if (ensure_fused_prefill_buf_(static_cast<size_t>(wb) * bsp * n_embd_ * sizeof(uint16_t))) {
                    std::vector<int32_t> wvl(static_cast<size_t>(wb), bsp);
                    talker_.forward_prefill_batch_from_dev_f16(
                        wb, bsp, wvl.data(), fused_prefill_f16_dev_, batch_hid_f16_dev_);
                }
            }
            std::vector<int> w_buckets = {wb};
            for (int cb : {12, 8, 4, 2}) {
                if (cb < wb) w_buckets.push_back(cb);
            }
            for (int cb : w_buckets) {
                std::vector<int32_t> wp(static_cast<size_t>(cb), 16);
                std::vector<int32_t> wt(static_cast<size_t>(cb), 0);
                if (lm_head_w8a8_.w_t != nullptr) {
                    (void)talker_.forward_decode_batch_asr_fused(
                        cb, wp.data(), batch_emb_f16_dev_, lm_head_w8a8_,
                        lm_head_w_dev_, vocab_size_, logits_f16_dev_, tok_id_i32_dev_, wt.data());
                }
            }
            if (lm_head_w8a8_.w_t != nullptr) {
                std::vector<int32_t> dummy_toks(static_cast<size_t>(wb), 0);
                forward_lm_head_argmax_embed_batch_dev_(
                    wb, batch_hid_f16_dev_, batch_emb_f16_dev_, dummy_toks.data());
            }
            g_cann.aclrtSynchronizeStream(lm_stream_);
        }
    }

    // Prefill constant pre_tokens ONCE and snapshot KV across all 28 layers (~1 MB)!
    {
        talker_.reset_kv_cache();
        auto pre_embeds = embed_tokens_(pre_tokens_);
        talker_.forward_prefill(pre_embeds.data(), static_cast<int>(pre_tokens_.size()),
                                /*start_pos=*/0, /*last_hidden_out=*/nullptr);
        prefix_cached_ = talker_.snapshot_prefix_kv(static_cast<int>(pre_tokens_.size()));
        if (prefix_cached_) {
            printf("[asr_native] Cached constant %zu-token prompt prefix KV on NPU\n",
                   pre_tokens_.size());
        }
    }

    ready_ = true;
    printf("[asr_native] ready (28L x 2048, vocab=%d, cann93_fast=%d, native_enc=%d, prefix_kv=%d)\n",
           vocab_size_, cann93_fast_active_ ? 1 : 0,
           native_enc_active_ ? 1 : 0, prefix_cached_ ? 1 : 0);
    return true;
}

void AsrTextDecoderCannEngine::build_prompt_segments_(std::vector<int> &pre,
                                                       std::vector<int> &post) {
    pre.clear(); post.clear();
    auto nl = tokenizer_->encode("\n");

    pre.push_back(cfg_.im_start_id);
    auto sys = tokenizer_->encode("system\n");
    pre.insert(pre.end(), sys.begin(), sys.end());
    pre.push_back(cfg_.im_end_id);
    pre.insert(pre.end(), nl.begin(), nl.end());
    pre.push_back(cfg_.im_start_id);
    auto user = tokenizer_->encode("user\n");
    pre.insert(pre.end(), user.begin(), user.end());
    pre.push_back(cfg_.audio_start_id);

    post.push_back(cfg_.audio_end_id);
    post.push_back(cfg_.im_end_id);
    post.insert(post.end(), nl.begin(), nl.end());
    post.push_back(cfg_.im_start_id);
    auto asst = tokenizer_->encode("assistant\n");
    post.insert(post.end(), asst.begin(), asst.end());
}

void AsrTextDecoderCannEngine::copy_embedding_(int id, float *dst) const {
    const size_t offset = static_cast<size_t>(id) * n_embd_;
    if (!tok_embd_f16_.empty()) {
        ggml_fp16_to_fp32_row(tok_embd_f16_.data() + offset, dst, n_embd_);
    } else {
        std::memcpy(dst, tok_embd_host_.data() + offset, n_embd_ * sizeof(float));
    }
}

std::vector<float> AsrTextDecoderCannEngine::embed_tokens_(const std::vector<int> &tokens) {
    std::vector<float> out(tokens.size() * static_cast<size_t>(n_embd_));
    for (size_t i = 0; i < tokens.size(); ++i) {
        int id = tokens[i];
        if (id < 0 || id >= vocab_size_) {
            std::memset(&out[i * n_embd_], 0, static_cast<size_t>(n_embd_) * sizeof(float));
            continue;
        }
        copy_embedding_(id, &out[i * n_embd_]);
    }
    return out;
}

// ============================================================================
// Zero-Sync On-Device W8A8 FRACTAL_NZ lm_head + AIV ArgMax + Next-Embed Copy
// ============================================================================

void AsrTextDecoderCannEngine::run_lm_head_argmax_embed_ops_(
    int B, void *hidden_f16_dev, void *next_emb_f16_dev) {
    auto &aiv = qwen_aiv::QwenAivRuntime::instance();
    if (B <= 2 && lm_head_w8a8_.w_rm_dev != nullptr && lm_partial_u32_dev_ != nullptr) {
        for (int b = 0; b < B; ++b) {
            uint16_t *h_b   = reinterpret_cast<uint16_t *>(hidden_f16_dev) + static_cast<size_t>(b) * n_embd_;
            uint16_t *emb_b = reinterpret_cast<uint16_t *>(next_emb_f16_dev) + static_cast<size_t>(b) * n_embd_;
            int32_t  *tid_b = reinterpret_cast<int32_t *>(tok_id_i32_dev_) + b;
            aiv.launch_norm_gemv_i8_f16(
                lm_stream_, h_b, nullptr, nullptr, nullptr, nullptr,
                lm_head_w8a8_.w_rm_dev, lm_head_w8a8_.scale_dev, lm_partial_u32_dev_,
                vocab_size_, n_embd_, talker_cfg_.rms_norm_eps,
                qwen_aiv::GEMV_FLAG_ARGMAX);
            aiv.launch_argmax48_embed_f16(
                lm_stream_, lm_partial_u32_dev_, lm_head_w_dev_,
                tid_b, emb_b, nullptr, nullptr,
                48, n_embd_, qwen_aiv::ARGMAX_FLAG_WRITE_EMB);
        }
        return;
    }

    // 1. Dynamic INT8 quant of [B, 2048] F16 hidden on NPU
    aiv.launch_dynamic_quant_f16_i8(
        lm_stream_, hidden_f16_dev, lm_act_i8_dev_, lm_act_sc_dev_, B, n_embd_);

    // 2. W8A8 FRACTAL_NZ lm_head: [B, 2048] @ [2048, 151936] -> [B, 151936] F16
    void *prev_ws = lm_workspace_dev_;
    {
        aclTensor *t_x  = asr_tensor_2d(lm_act_i8_dev_, B, n_embd_, ACL_INT8);
        aclTensor *t_sc = asr_tensor_1d(lm_act_sc_dev_, B, ACL_FLOAT);
        aclTensor *t_y  = asr_tensor_2d(logits_f16_dev_, B, vocab_size_, ACL_FLOAT16);
        qwen_cann::dispatch_w8a8_matmul(
            lm_stream_, lm_workspace_dev_, lm_workspace_size_,
            t_x, t_sc, lm_head_w8a8_, t_y);
        g_cann.aclDestroyTensor(t_x);
        g_cann.aclDestroyTensor(t_sc);
        g_cann.aclDestroyTensor(t_y);
    }
    if (lm_workspace_dev_ != prev_ws && g_cann.aclmdlRIDestroy) {
        if (lm_head_graph_b1_) {
            g_cann.aclmdlRIDestroy(lm_head_graph_b1_);
            lm_head_graph_b1_ = nullptr;
        }
        for (int i = 0; i < MAX_LM_BATCH_GRAPHS; ++i) {
            if (lm_head_graph_batch_[i]) {
                g_cann.aclmdlRIDestroy(lm_head_graph_batch_[i]);
                lm_head_graph_batch_[i] = nullptr;
            }
        }
    }

    // 3. Custom AIV ArgMax over 151,936 logits + next-token F16 embed copy on NPU!
    aiv.launch_argmax_embed(
        lm_stream_, logits_f16_dev_, lm_head_w_dev_,
        tok_id_i32_dev_, next_emb_f16_dev,
        nullptr, nullptr, B, vocab_size_, n_embd_,
        qwen_aiv::ARGMAX_FLAG_WRITE_EMB);
}

int AsrTextDecoderCannEngine::forward_lm_head_argmax_embed_dev_(
    void *hidden_f16_dev, void *next_emb_f16_dev) {
    static const bool allow_graph = (std::getenv("TALKER_CANN_NO_GRAPH") == nullptr);
    const bool can_graph = allow_graph && g_cann.has_aclgraph() &&
                           hidden_f16_dev == talker_.get_output_f16_dev() &&
                           next_emb_f16_dev == talker_.get_input_f16_dev();

    if (can_graph) {
        bool replayed = false;
        if (lm_head_graph_b1_ != nullptr &&
            lm_head_b1_in_ptr_ == hidden_f16_dev &&
            lm_head_b1_out_ptr_ == next_emb_f16_dev) {
            if (g_cann.aclmdlRIExecuteAsync(lm_head_graph_b1_, lm_stream_) == ACL_SUCCESS) {
                replayed = true;
            } else {
                g_cann.aclmdlRIDestroy(lm_head_graph_b1_);
                lm_head_graph_b1_ = nullptr;
            }
        }
        if (!replayed) {
            if (lm_head_graph_b1_ != nullptr) {
                g_cann.aclmdlRIDestroy(lm_head_graph_b1_);
                lm_head_graph_b1_ = nullptr;
            }
            // Warm run executes current step + locks workspace; capture records graph!
            run_lm_head_argmax_embed_ops_(1, hidden_f16_dev, next_emb_f16_dev);
            ASR_ACL_CHECK(g_cann.aclrtSynchronizeStream(lm_stream_));
            if (g_cann.aclmdlRICaptureBegin(
                    lm_stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
                run_lm_head_argmax_embed_ops_(1, hidden_f16_dev, next_emb_f16_dev);
                aclmdlRI g = nullptr;
                if (g_cann.aclmdlRICaptureEnd(lm_stream_, &g) == ACL_SUCCESS && g != nullptr) {
                    lm_head_graph_b1_  = g;
                    lm_head_b1_in_ptr_  = hidden_f16_dev;
                    lm_head_b1_out_ptr_ = next_emb_f16_dev;
                } else if (g) {
                    g_cann.aclmdlRIDestroy(g);
                }
            }
        }
    } else {
        run_lm_head_argmax_embed_ops_(1, hidden_f16_dev, next_emb_f16_dev);
    }

    // 4. Download ONLY 4 bytes (int32_t token ID) instead of 607 KB F32 logits!
    int32_t tok_id = 0;
    ASR_ACL_CHECK(g_cann.aclrtSynchronizeStream(lm_stream_));
    ASR_ACL_CHECK(g_cann.aclrtMemcpy(&tok_id, sizeof(int32_t),
                                      tok_id_i32_dev_, sizeof(int32_t),
                                      ACL_MEMCPY_DEVICE_TO_HOST));
    return static_cast<int>(tok_id);
}

void AsrTextDecoderCannEngine::forward_lm_head_argmax_embed_batch_dev_(
    int B, void *hidden_f16_dev, void *next_emb_f16_dev, int32_t *tok_ids_host) {
    static const bool allow_graph = (std::getenv("TALKER_CANN_NO_GRAPH") == nullptr);
    const bool can_graph = allow_graph && g_cann.has_aclgraph() &&
                           B > 0 && B < MAX_LM_BATCH_GRAPHS;

    if (can_graph) {
        aclmdlRI &slot = lm_head_graph_batch_[B];
        bool replayed = false;
        if (slot != nullptr &&
            lm_head_batch_in_ptr_[B] == hidden_f16_dev &&
            lm_head_batch_out_ptr_[B] == next_emb_f16_dev) {
            if (g_cann.aclmdlRIExecuteAsync(slot, lm_stream_) == ACL_SUCCESS) {
                replayed = true;
            } else {
                g_cann.aclmdlRIDestroy(slot);
                slot = nullptr;
            }
        }
        if (!replayed) {
            if (slot != nullptr) {
                g_cann.aclmdlRIDestroy(slot);
                slot = nullptr;
            }
            run_lm_head_argmax_embed_ops_(B, hidden_f16_dev, next_emb_f16_dev);
            ASR_ACL_CHECK(g_cann.aclrtSynchronizeStream(lm_stream_));
            if (g_cann.aclmdlRICaptureBegin(
                    lm_stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
                run_lm_head_argmax_embed_ops_(B, hidden_f16_dev, next_emb_f16_dev);
                aclmdlRI g = nullptr;
                if (g_cann.aclmdlRICaptureEnd(lm_stream_, &g) == ACL_SUCCESS && g != nullptr) {
                    slot = g;
                    lm_head_batch_in_ptr_[B]  = hidden_f16_dev;
                    lm_head_batch_out_ptr_[B] = next_emb_f16_dev;
                } else if (g) {
                    g_cann.aclmdlRIDestroy(g);
                }
            }
        }
    } else {
        run_lm_head_argmax_embed_ops_(B, hidden_f16_dev, next_emb_f16_dev);
    }

    ASR_ACL_CHECK(g_cann.aclrtSynchronizeStream(lm_stream_));
    ASR_ACL_CHECK(g_cann.aclrtMemcpy(
        tok_ids_host, static_cast<size_t>(B) * sizeof(int32_t),
        tok_id_i32_dev_, static_cast<size_t>(B) * sizeof(int32_t),
        ACL_MEMCPY_DEVICE_TO_HOST));
}

void AsrTextDecoderCannEngine::forward_lm_head_(const float *hidden_f32,
                                                 std::vector<float> &logits_out) {
    ASR_ACL_CHECK(g_cann.aclrtMemcpyAsync(
        lm_head_h_f32_dev_, static_cast<size_t>(n_embd_) * sizeof(float),
        hidden_f32,         static_cast<size_t>(n_embd_) * sizeof(float),
        ACL_MEMCPY_HOST_TO_DEVICE, lm_stream_));

    {
        aclTensor *t_h_f32 = asr_tensor_1d(lm_head_h_f32_dev_, n_embd_, ACL_FLOAT);
        aclTensor *t_h_f16 = asr_tensor_1d(lm_head_h_f16_dev_, n_embd_, ACL_FLOAT16);
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        ASR_ACL_CHECK(g_cann.aclnnCastGetWorkspaceSize(
            t_h_f32, ACL_FLOAT16, t_h_f16, &ws, &exec));
        ensure_lm_workspace_(ws);
        ASR_ACL_CHECK(g_cann.aclnnCast(lm_workspace_dev_, ws, exec, lm_stream_));
        g_cann.aclDestroyTensor(t_h_f32);
        g_cann.aclDestroyTensor(t_h_f16);
    }
    {
        aclTensor *t_w = asr_tensor_2d(lm_head_w_dev_, vocab_size_, n_embd_, ACL_FLOAT16);
        aclTensor *t_x = asr_tensor_2d(lm_head_h_f16_dev_, n_embd_, 1, ACL_FLOAT16);
        aclTensor *t_y = asr_tensor_2d(logits_f16_dev_, vocab_size_, 1, ACL_FLOAT16);
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        ASR_ACL_CHECK(g_cann.aclnnMmGetWorkspaceSize(
            t_w, t_x, t_y, 0, &ws, &exec));
        ensure_lm_workspace_(ws);
        ASR_ACL_CHECK(g_cann.aclnnMm(lm_workspace_dev_, ws, exec, lm_stream_));
        g_cann.aclDestroyTensor(t_w);
        g_cann.aclDestroyTensor(t_x);
        g_cann.aclDestroyTensor(t_y);
    }
    {
        aclTensor *t_l_f16 = asr_tensor_1d(logits_f16_dev_, vocab_size_, ACL_FLOAT16);
        aclTensor *t_l_f32 = asr_tensor_1d(logits_f32_dev_, vocab_size_, ACL_FLOAT);
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        ASR_ACL_CHECK(g_cann.aclnnCastGetWorkspaceSize(
            t_l_f16, ACL_FLOAT, t_l_f32, &ws, &exec));
        ensure_lm_workspace_(ws);
        ASR_ACL_CHECK(g_cann.aclnnCast(lm_workspace_dev_, ws, exec, lm_stream_));
        g_cann.aclDestroyTensor(t_l_f16);
        g_cann.aclDestroyTensor(t_l_f32);
    }

    ASR_ACL_CHECK(g_cann.aclrtSynchronizeStream(lm_stream_));
    logits_out.resize(vocab_size_);
    ASR_ACL_CHECK(g_cann.aclrtMemcpy(
        logits_out.data(), static_cast<size_t>(vocab_size_) * sizeof(float),
        logits_f32_dev_,   static_cast<size_t>(vocab_size_) * sizeof(float),
        ACL_MEMCPY_DEVICE_TO_HOST));
}

// ============================================================================
// Zero-Copy Fast Path: Audio F16 on NPU -> Restore Prefix KV -> Single Fused
// [audio, post] Prefill -> Zero-Sync W8A8 NZ Decode + AIV ArgMax+Embed
// ============================================================================

bool AsrTextDecoderCannEngine::transcribe_from_dev_f16_(
    void *audio_f16_dev, int num_audio_frames, std::string &text_out) {
    auto t0 = std::chrono::high_resolution_clock::now();

    const int pre_len  = static_cast<int>(pre_tokens_.size());
    const int post_len = static_cast<int>(post_tokens_.size());

    // 1. Restore cached 9-token prompt prefix KV (<15 us async D2D!)
    if (prefix_cached_) {
        talker_.restore_prefix_kv();
    } else {
        talker_.reset_kv_cache();
        auto pre_embeds = embed_tokens_(pre_tokens_);
        talker_.forward_prefill(pre_embeds.data(), pre_len, 0, nullptr);
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    // 2. Concatenate [audio_f16_dev, post_embeds_f16_dev_] on NPU -> ONE prefill!
    const int fused_len = num_audio_frames + post_len;
    int pad_len = fused_len;
    if (pre_len == 9 && fused_len <= 256 && std::getenv("ASR_NO_P9_PAD") == nullptr) {
        pad_len = ((fused_len + 15) / 16) * 16;
        if (pad_len < 64) pad_len = 64;
    }
    const size_t audio_bytes = static_cast<size_t>(num_audio_frames) * n_embd_ * sizeof(uint16_t);
    const size_t post_bytes  = static_cast<size_t>(post_len) * n_embd_ * sizeof(uint16_t);
    const size_t pad_bytes   = static_cast<size_t>(pad_len) * n_embd_ * sizeof(uint16_t);
    if (!ensure_fused_prefill_buf_(pad_bytes)) return false;

    g_cann.aclrtMemcpyAsync(fused_prefill_f16_dev_, audio_bytes,
                            audio_f16_dev, audio_bytes,
                            ACL_MEMCPY_DEVICE_TO_DEVICE, lm_stream_);
    g_cann.aclrtMemcpyAsync(
        reinterpret_cast<uint8_t *>(fused_prefill_f16_dev_) + audio_bytes,
        post_bytes, post_embeds_f16_dev_, post_bytes,
        ACL_MEMCPY_DEVICE_TO_DEVICE, lm_stream_);

    talker_.forward_prefill_from_dev_f16(
        fused_prefill_f16_dev_, pad_len, /*start_pos=*/pre_len,
        /*last_hidden_out=*/nullptr);
    if (pad_len > fused_len) {
        talker_.compute_prefill_final_norm_at(fused_len - 1);
    }
    auto t2 = std::chrono::high_resolution_clock::now();

    // 3. Zero-sync decode loop: W8A8 NZ lm_head + AIV ArgMax+Embed + 6-bucket decode!
    std::vector<int> gen_tokens;
    int pos = pre_len + fused_len;

    int best = forward_lm_head_argmax_embed_dev_(
        talker_.get_prefill_last_output_f16_dev(),
        talker_.get_input_f16_dev());

    const bool use_fused_b1 = (lm_head_w8a8_.w_rm_dev != nullptr &&
                               std::getenv("ASR_NO_FUSED_B1") == nullptr);
    int pipe_k = 1;
    if (const char *ek = std::getenv("ASR_B1_K")) {
        pipe_k = std::max(1, std::min(12, std::atoi(ek)));
    }
    bool first_fused = true;
    if (use_fused_b1 && pipe_k > 1) {
        int32_t next_ids[12];
        int step = 0;
        while (step < cfg_.max_new_tokens) {
            if (best == cfg_.im_end_id || best == cfg_.endoftext_id) break;
            gen_tokens.push_back(best);
            ++step;
            const int k_run = std::min(pipe_k, cfg_.max_new_tokens - step + 1);
            if (!talker_.forward_decode_asr_fused_b1_k(
                    pos, first_fused, k_run,
                    lm_head_w8a8_.w_rm_dev, lm_head_w8a8_.scale_dev,
                    lm_head_w_dev_, vocab_size_, next_ids,
                    &lm_head_w8a8_, logits_f16_dev_)) {
                break;
            }
            first_fused = false;
            bool stopped = false;
            for (int j = 0; j < k_run - 1; ++j) {
                int nid = static_cast<int>(next_ids[j]);
                if (nid == cfg_.im_end_id || nid == cfg_.endoftext_id || step >= cfg_.max_new_tokens) {
                    stopped = true;
                    break;
                }
                gen_tokens.push_back(nid);
                ++step;
            }
            if (stopped) break;
            best = static_cast<int>(next_ids[k_run - 1]);
        }
    } else {
        for (int step = 0; step < cfg_.max_new_tokens; ++step) {
            if (best == cfg_.im_end_id || best == cfg_.endoftext_id) break;
            gen_tokens.push_back(best);

            int32_t next_id = 0;
            if (use_fused_b1 && talker_.forward_decode_asr_fused_b1(
                    pos, first_fused, lm_head_w8a8_.w_rm_dev, lm_head_w8a8_.scale_dev,
                    lm_head_w_dev_, vocab_size_, &next_id,
                    &lm_head_w8a8_, logits_f16_dev_)) {
                first_fused = false;
                best = static_cast<int>(next_id);
            } else {
                talker_.forward_decode_from_dev_f16(pos, /*also_cast_f32=*/false);
                ++pos;
                best = forward_lm_head_argmax_embed_dev_(
                    talker_.get_output_f16_dev(),
                    talker_.get_input_f16_dev());
            }
        }
    }
    auto t3 = std::chrono::high_resolution_clock::now();

    text_out = decode_tokens_(gen_tokens);
    timing_.gen_tokens = static_cast<int>(gen_tokens.size());
    timing_.pre_ms     = std::chrono::duration<double, std::milli>(t1 - t0).count();
    timing_.audio_ms   = std::chrono::duration<double, std::milli>(t2 - t1).count();
    timing_.post_ms    = 0.0; // fused into audio prefill
    timing_.gen_ms     = std::chrono::duration<double, std::milli>(t3 - t2).count();
    timing_.dec_ms     = std::chrono::duration<double, std::milli>(t3 - t0).count();
    return true;
}

bool AsrTextDecoderCannEngine::transcribe_from_features(
    const std::vector<float> &audio_features, int num_audio_frames,
    std::string &text_out) {
    if (!ready_) {
        fprintf(stderr, "[asr_native] not ready\n");
        return false;
    }

    // If CANN 9.3 fast path + W8A8 lm_head are active, upload features as F16
    // and run the fused prefix-cached + zero-sync decode path!
    if (cann93_fast_active_ && lm_head_w8a8_.w_t != nullptr) {
        const size_t n = static_cast<size_t>(num_audio_frames) * n_embd_;
        std::vector<uint16_t> h16(n);
        for (size_t i = 0; i < n; ++i) h16[i] = fp32_to_fp16_local(audio_features[i]);

        const int post_len = static_cast<int>(post_tokens_.size());
        const size_t audio_bytes = n * sizeof(uint16_t);
        const size_t post_bytes  = static_cast<size_t>(post_len) * n_embd_ * sizeof(uint16_t);
        if (!ensure_fused_prefill_buf_(audio_bytes + post_bytes)) return false;

        g_cann.aclrtMemcpyAsync(fused_prefill_f16_dev_, audio_bytes,
                                h16.data(), audio_bytes,
                                ACL_MEMCPY_HOST_TO_DEVICE, lm_stream_);
        return transcribe_from_dev_f16_(fused_prefill_f16_dev_, num_audio_frames, text_out);
    }

    // Legacy 3-phase F32 path (100% unchanged for backward compatibility).
    auto t0 = std::chrono::high_resolution_clock::now();
    talker_.reset_kv_cache();

    const int pre_len   = static_cast<int>(pre_tokens_.size());
    const int audio_len = num_audio_frames;
    const int post_len  = static_cast<int>(post_tokens_.size());

    auto pre_embeds = embed_tokens_(pre_tokens_);
    talker_.forward_prefill(pre_embeds.data(), pre_len, 0, nullptr);
    auto t1 = std::chrono::high_resolution_clock::now();

    talker_.forward_prefill(audio_features.data(), audio_len, pre_len, nullptr);
    auto t2 = std::chrono::high_resolution_clock::now();

    auto post_embeds = embed_tokens_(post_tokens_);
    std::vector<float> last_hidden(static_cast<size_t>(n_embd_), 0.0f);
    talker_.forward_prefill(post_embeds.data(), post_len, pre_len + audio_len,
                             last_hidden.data());
    auto t3 = std::chrono::high_resolution_clock::now();

    std::vector<int> gen_tokens;
    int pos = pre_len + audio_len + post_len;
    std::vector<float> logits;
    std::vector<float> next_embed(static_cast<size_t>(n_embd_), 0.0f);

    forward_lm_head_(last_hidden.data(), logits);
    for (int step = 0; step < cfg_.max_new_tokens; ++step) {
        int best = 0;
        float best_val = logits[0];
        for (int i = 1; i < vocab_size_; ++i) {
            if (logits[i] > best_val) { best_val = logits[i]; best = i; }
        }
        if (best == cfg_.im_end_id || best == cfg_.endoftext_id) break;
        gen_tokens.push_back(best);

        copy_embedding_(best, next_embed.data());
        std::vector<float> hidden(static_cast<size_t>(n_embd_), 0.0f);
        talker_.forward_decode(next_embed.data(), pos, hidden.data());
        pos++;
        forward_lm_head_(hidden.data(), logits);
    }
    auto t4 = std::chrono::high_resolution_clock::now();

    text_out = decode_tokens_(gen_tokens);
    timing_.gen_tokens = static_cast<int>(gen_tokens.size());
    timing_.pre_ms   = std::chrono::duration<double, std::milli>(t1 - t0).count();
    timing_.audio_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    timing_.post_ms  = std::chrono::duration<double, std::milli>(t3 - t2).count();
    timing_.gen_ms   = std::chrono::duration<double, std::milli>(t4 - t3).count();
    timing_.dec_ms   = std::chrono::duration<double, std::milli>(t4 - t0).count();
    return true;
}

// ============================================================================
// Batched Multi-Clip Transcription (B = 1..max_batch_size)
// ============================================================================

bool AsrTextDecoderCannEngine::transcribe_batch(
    const std::vector<std::vector<float>> &audios_16k,
    std::vector<std::string> &texts_out) {
    if (!ready_) return false;
    const int N = static_cast<int>(audios_16k.size());
    texts_out.assign(static_cast<size_t>(N), "");
    if (N == 0) return true;

    // Fall back to serial transcribe when B==1 or fast batched mode unavailable.
    if (N == 1 || !cann93_fast_active_ || lm_head_w8a8_.w_t == nullptr ||
        cfg_.max_batch_size < 2) {
        bool all_ok = true;
        for (int i = 0; i < N; ++i) {
            all_ok &= transcribe(audios_16k[static_cast<size_t>(i)],
                                 texts_out[static_cast<size_t>(i)]);
        }
        return all_ok;
    }

    const int max_b = cfg_.max_batch_size;
    const int pre_len  = static_cast<int>(pre_tokens_.size());
    const int post_len = static_cast<int>(post_tokens_.size());
    const size_t emb_bytes = static_cast<size_t>(n_embd_) * sizeof(uint16_t);

    auto t_b0 = std::chrono::high_resolution_clock::now();
    // Stage 0: Parallel OpenMP Mel extraction across all N clips (6x-8x faster on ARM64!)
    std::vector<std::vector<float>> all_mels(static_cast<size_t>(N));
    std::vector<int> all_mel_T(static_cast<size_t>(N), 0);
    std::vector<uint8_t> mel_ok(static_cast<size_t>(N), 0);
#pragma omp parallel for schedule(dynamic) num_threads(14)
    for (int i = 0; i < N; ++i) {
        int mT = 0;
        if (mel_.compute(audios_16k[static_cast<size_t>(i)], all_mels[static_cast<size_t>(i)], mT)) {
            all_mel_T[static_cast<size_t>(i)] = mT;
            mel_ok[static_cast<size_t>(i)] = 1;
        }
    }

    double b_mel_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_b0).count();
    for (int base = 0; base < N; base += max_b) {
        auto t_enc0 = std::chrono::high_resolution_clock::now();
        const int B = std::min(max_b, N - base);
        std::vector<int32_t> positions(static_cast<size_t>(B), 0);
        std::vector<std::vector<int>> gen_tokens(static_cast<size_t>(B));
        std::vector<bool> finished(static_cast<size_t>(B), false);

        // Stage 1: Batched AudioEncoderCann + Batched Talker Prefill (ONE 24L
        // encoder pass + ONE 28L prefill pass directly into batch KV cache!)
        bool all_mel_ok = true;
        for (int b = 0; b < B; ++b) {
            if (!mel_ok[static_cast<size_t>(base + b)]) { all_mel_ok = false; break; }
        }
        bool batched_stage1_done = false;
        if (native_enc_active_ && all_mel_ok && B >= 2) {
            std::vector<const std::vector<float> *> wave_mels(static_cast<size_t>(B));
            std::vector<int> wave_mel_Ts(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                const size_t idx = static_cast<size_t>(base + b);
                wave_mels[static_cast<size_t>(b)]   = &all_mels[idx];
                wave_mel_Ts[static_cast<size_t>(b)] = all_mel_T[idx];
            }
            void *enc_dev = nullptr;
            int enc_stride = 0;
            std::vector<int> wave_nframes;
            if (audio_encoder_cann_.encode_batch_to_dev_f16(
                    wave_mels, wave_mel_Ts, &enc_dev, enc_stride, wave_nframes)) {
                if (std::getenv("ASR_PROF")) g_cann.aclrtSynchronizeStream(lm_stream_);
                double b_enc_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_enc0).count();
                auto t_pf0 = std::chrono::high_resolution_clock::now();
                int max_seq = 1;
                for (int b = 0; b < B; ++b) {
                    const int sl = pre_len + wave_nframes[static_cast<size_t>(b)] + post_len;
                    positions[static_cast<size_t>(b)] = sl;
                    if (sl > max_seq) max_seq = sl;
                }
                if (max_seq <= 256) {
                    max_seq = ((max_seq + 15) / 16) * 16;
                }
                const size_t pre_bytes  = static_cast<size_t>(pre_len)  * emb_bytes;
                const size_t post_bytes = static_cast<size_t>(post_len) * emb_bytes;
                if (max_seq <= 512 &&
                    ensure_fused_prefill_buf_(static_cast<size_t>(B) * max_seq * emb_bytes)) {
                    // Assemble [B, max_seq, n_embd] F16 on NPU: [pre | audio_b | post]
                    for (int b = 0; b < B; ++b) {
                        const int nf = wave_nframes[static_cast<size_t>(b)];
                        const size_t aud_bytes = static_cast<size_t>(nf) * emb_bytes;
                        uint8_t *row_dst = reinterpret_cast<uint8_t *>(fused_prefill_f16_dev_) +
                                           static_cast<size_t>(b) * max_seq * emb_bytes;
                        const uint8_t *aud_src = reinterpret_cast<const uint8_t *>(enc_dev) +
                                                 static_cast<size_t>(b) * enc_stride * emb_bytes;
                        g_cann.aclrtMemcpyAsync(row_dst, pre_bytes,
                                                pre_embeds_f16_dev_, pre_bytes,
                                                ACL_MEMCPY_DEVICE_TO_DEVICE, lm_stream_);
                        g_cann.aclrtMemcpyAsync(row_dst + pre_bytes, aud_bytes,
                                                aud_src, aud_bytes,
                                                ACL_MEMCPY_DEVICE_TO_DEVICE, lm_stream_);
                        g_cann.aclrtMemcpyAsync(row_dst + pre_bytes + aud_bytes, post_bytes,
                                                post_embeds_f16_dev_, post_bytes,
                                                ACL_MEMCPY_DEVICE_TO_DEVICE, lm_stream_);
                    }
                    talker_.forward_prefill_batch_from_dev_f16(
                        B, max_seq, positions.data(),
                        fused_prefill_f16_dev_, batch_hid_f16_dev_);
                    if (std::getenv("ASR_PROF")) {
                        g_cann.aclrtSynchronizeStream(lm_stream_);
                        double b_pf_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_pf0).count();
                        printf("[asr_batch_prof] mel=%.1fms enc=%.1fms prefill=%.1fms\n", b_mel_ms, b_enc_ms, b_pf_ms);
                    }
                    batched_stage1_done = true;
                }
            }
        }

        if (!batched_stage1_done) {
            // Fallback: per-clip AudioEncoder + Prefill into batch KV slot `b`
            for (int b = 0; b < B; ++b) {
                const size_t idx = static_cast<size_t>(base + b);
                if (!mel_ok[idx]) {
                    finished[static_cast<size_t>(b)] = true;
                    continue;
                }
                const auto &mel = all_mels[idx];
                const int mel_T = all_mel_T[idx];
                void *aud_dev = nullptr;
                int n_frames = 0;
                if (native_enc_active_) {
                    if (!audio_encoder_cann_.encode_to_dev_f16(mel, mel_T, &aud_dev, n_frames)) {
                        finished[static_cast<size_t>(b)] = true;
                        continue;
                    }
                } else {
                    std::vector<float> feats;
                    if (!audio_encoder_.encode(mel, mel_T, feats, n_frames)) {
                        finished[static_cast<size_t>(b)] = true;
                        continue;
                    }
                    std::vector<uint16_t> h16(feats.size());
                    for (size_t i = 0; i < feats.size(); ++i) h16[i] = fp32_to_fp16_local(feats[i]);
                    if (!ensure_fused_prefill_buf_(h16.size() * sizeof(uint16_t) +
                                                   static_cast<size_t>(post_len) * emb_bytes)) {
                        return false;
                    }
                    g_cann.aclrtMemcpyAsync(fused_prefill_f16_dev_, h16.size() * sizeof(uint16_t),
                                            h16.data(), h16.size() * sizeof(uint16_t),
                                            ACL_MEMCPY_HOST_TO_DEVICE, lm_stream_);
                    aud_dev = fused_prefill_f16_dev_;
                }

                if (prefix_cached_) talker_.restore_prefix_kv();
                else {
                    talker_.reset_kv_cache();
                    auto pre_e = embed_tokens_(pre_tokens_);
                    talker_.forward_prefill(pre_e.data(), pre_len, 0, nullptr);
                }

                const int fused_len = n_frames + post_len;
                const size_t aud_bytes  = static_cast<size_t>(n_frames) * emb_bytes;
                const size_t post_bytes = static_cast<size_t>(post_len) * emb_bytes;
                if (!ensure_fused_prefill_buf_(aud_bytes + post_bytes)) return false;
                if (aud_dev != fused_prefill_f16_dev_) {
                    g_cann.aclrtMemcpyAsync(fused_prefill_f16_dev_, aud_bytes,
                                            aud_dev, aud_bytes,
                                            ACL_MEMCPY_DEVICE_TO_DEVICE, lm_stream_);
                }
                g_cann.aclrtMemcpyAsync(
                    reinterpret_cast<uint8_t *>(fused_prefill_f16_dev_) + aud_bytes,
                    post_bytes, post_embeds_f16_dev_, post_bytes,
                    ACL_MEMCPY_DEVICE_TO_DEVICE, lm_stream_);

                talker_.forward_prefill_from_dev_f16(
                    fused_prefill_f16_dev_, fused_len, pre_len, nullptr);

                const int seq_len = pre_len + fused_len;
                talker_.copy_kv_to_batch_slot(b, seq_len);
                positions[static_cast<size_t>(b)] = seq_len;

                // Copy last prefill hidden [1, n_embd] F16 -> batch_hid_f16_dev_[b]
                g_cann.aclrtMemcpyAsync(
                    reinterpret_cast<uint8_t *>(batch_hid_f16_dev_) + static_cast<size_t>(b) * emb_bytes,
                    emb_bytes, talker_.get_prefill_last_output_f16_dev(), emb_bytes,
                    ACL_MEMCPY_DEVICE_TO_DEVICE, lm_stream_);
            }
        }

        // Stage 2: Single-graph fused batched decode + Dynamic Active-Slot Compaction (B -> 8 -> 4 -> 2 -> 1)!
        auto t_s2_0 = std::chrono::high_resolution_clock::now();
        std::vector<int32_t> tok_ids(static_cast<size_t>(B), 0);
        forward_lm_head_argmax_embed_batch_dev_(
            B, batch_hid_f16_dev_, batch_emb_f16_dev_, tok_ids.data());

        int cur_B = B;
        std::vector<int> slot_to_orig(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) slot_to_orig[static_cast<size_t>(b)] = b;
        std::vector<int32_t> cur_pos = positions;
        std::vector<bool> cur_fin = finished;
        bool in_b1_single = false;
        bool b1_first_pos = true;
        int  b1_pos = 0;
        int  total_steps = 0;
        double bkt_ms[20] = {}; int bkt_cnt[20] = {};

        auto pick_bucket = [&](int n_act, int cur) -> int {
            if (n_act <= 1) return 1;
            if (n_act <= 2 && cur > 2) return 2;
            if (n_act <= 4 && cur > 4) return 4;
            if (n_act <= 8 && cur > 8) return 8;
            if (n_act <= 12 && cur > 12) return 12;
            return cur;
        };

        for (int step = 0; step < cfg_.max_new_tokens; ++step) {
            int n_active = 0;
            for (int s = 0; s < cur_B; ++s) {
                if (cur_fin[static_cast<size_t>(s)]) continue;
                int id = static_cast<int>(tok_ids[static_cast<size_t>(s)]);
                if (id == cfg_.im_end_id || id == cfg_.endoftext_id) {
                    cur_fin[static_cast<size_t>(s)] = true;
                } else {
                    gen_tokens[static_cast<size_t>(slot_to_orig[static_cast<size_t>(s)])].push_back(id);
                    ++n_active;
                }
            }
            if (n_active == 0) break;
            ++total_steps;

            const int target_B = pick_bucket(n_active, cur_B);
            if (!in_b1_single && target_B < cur_B) {
                std::vector<int> keep_src;
                std::vector<int> new_orig;
                std::vector<int32_t> new_pos;
                std::vector<bool> new_fin;
                keep_src.reserve(static_cast<size_t>(target_B));
                for (int s = 0; s < cur_B; ++s) {
                    if (!cur_fin[static_cast<size_t>(s)]) {
                        keep_src.push_back(s);
                        new_orig.push_back(slot_to_orig[static_cast<size_t>(s)]);
                        new_pos.push_back(cur_pos[static_cast<size_t>(s)]);
                        new_fin.push_back(false);
                    }
                }
                while (static_cast<int>(keep_src.size()) < target_B) {
                    keep_src.push_back(keep_src.back());
                    new_orig.push_back(new_orig.back());
                    new_pos.push_back(new_pos.back());
                    new_fin.push_back(true);
                }
                if (target_B == 1 && lm_head_w8a8_.w_rm_dev != nullptr &&
                    talker_.copy_batch_slot_to_single_kv(keep_src[0], new_pos[0])) {
                    g_cann.aclrtMemcpyAsync(
                        talker_.get_input_f16_dev(), emb_bytes,
                        reinterpret_cast<uint8_t *>(batch_emb_f16_dev_) + static_cast<size_t>(keep_src[0]) * emb_bytes,
                        emb_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, lm_stream_);
                    slot_to_orig = std::move(new_orig);
                    cur_pos = std::move(new_pos);
                    cur_fin = std::move(new_fin);
                    cur_B = 1;
                    b1_pos = cur_pos[0];
                    in_b1_single = true;
                    b1_first_pos = true;
                } else {
                    talker_.compact_batch_kv_slots(cur_B, keep_src.data(), target_B, new_pos.data());
                    for (int dst = 0; dst < target_B; ++dst) {
                        const int src = keep_src[static_cast<size_t>(dst)];
                        if (src != dst) {
                            g_cann.aclrtMemcpyAsync(
                                reinterpret_cast<uint8_t *>(batch_emb_f16_dev_) + static_cast<size_t>(dst) * emb_bytes,
                                emb_bytes,
                                reinterpret_cast<uint8_t *>(batch_emb_f16_dev_) + static_cast<size_t>(src) * emb_bytes,
                                emb_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, lm_stream_);
                        }
                    }
                    slot_to_orig = std::move(new_orig);
                    cur_pos = std::move(new_pos);
                    cur_fin = std::move(new_fin);
                    cur_B = target_B;
                }
            }

            auto t_st0 = std::chrono::high_resolution_clock::now();
            if (in_b1_single) {
                int32_t next_id = 0;
                talker_.forward_decode_asr_fused_b1(
                    b1_pos, b1_first_pos, lm_head_w8a8_.w_rm_dev, lm_head_w8a8_.scale_dev,
                    lm_head_w_dev_, vocab_size_, &next_id, &lm_head_w8a8_, logits_f16_dev_);
                b1_first_pos = false;
                tok_ids[0] = next_id;
                cur_pos[0] = b1_pos;
            } else if (talker_.forward_decode_batch_asr_fused(
                           cur_B, cur_pos.data(), batch_emb_f16_dev_, lm_head_w8a8_,
                           lm_head_w_dev_, vocab_size_, logits_f16_dev_, tok_id_i32_dev_, tok_ids.data())) {
                for (int s = 0; s < cur_B; ++s) {
                    if (!cur_fin[static_cast<size_t>(s)]) cur_pos[static_cast<size_t>(s)]++;
                }
            } else {
                talker_.forward_decode_batch_dev_f16(
                    cur_B, cur_pos.data(), batch_emb_f16_dev_, batch_hid_f16_dev_);
                for (int s = 0; s < cur_B; ++s) {
                    if (!cur_fin[static_cast<size_t>(s)]) cur_pos[static_cast<size_t>(s)]++;
                }
                forward_lm_head_argmax_embed_batch_dev_(
                    cur_B, batch_hid_f16_dev_, batch_emb_f16_dev_, tok_ids.data());
            }
            if (std::getenv("ASR_PROF")) {
                int bi = in_b1_single ? 1 : (cur_B < 20 ? cur_B : 19);
                bkt_ms[bi] += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_st0).count();
                bkt_cnt[bi]++;
            }
        }
        double s2_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t_s2_0).count();
        if (std::getenv("ASR_PROF")) {
            printf("[asr_batch_prof] B=%d decode=%.1fms steps=%d (final_B=%d) |", B, s2_ms, total_steps, cur_B);
            for (int bi = 1; bi < 20; ++bi) if (bkt_cnt[bi]) printf(" B%d:%d*%.2fms=%.1fms", bi, bkt_cnt[bi], bkt_ms[bi]/bkt_cnt[bi], bkt_ms[bi]);
            printf("\n");
        }

        for (int b = 0; b < B; ++b) {
            texts_out[static_cast<size_t>(base + b)] =
                decode_tokens_(gen_tokens[static_cast<size_t>(b)]);
        }
    }
    return true;
}

bool AsrTextDecoderCannEngine::transcribe(const std::vector<float> &audio_16k,
                                           std::string &text_out) {
    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<float> mel;
    int mel_T = 0;
    if (!mel_.compute(audio_16k, mel, mel_T)) return false;
    auto t1 = std::chrono::high_resolution_clock::now();

    bool ok = false;
    if (native_enc_active_ && cann93_fast_active_ && lm_head_w8a8_.w_t != nullptr) {
        void *aud_dev = nullptr;
        int num_frames = 0;
        if (!audio_encoder_cann_.encode_to_dev_f16(mel, mel_T, &aud_dev, num_frames)) {
            return false;
        }
        auto t2 = std::chrono::high_resolution_clock::now();
        ok = transcribe_from_dev_f16_(aud_dev, num_frames, text_out);
        auto t3 = std::chrono::high_resolution_clock::now();
        timing_.mel_ms   = std::chrono::duration<double, std::milli>(t1 - t0).count();
        timing_.enc_ms   = std::chrono::duration<double, std::milli>(t2 - t1).count();
        timing_.dec_ms   = std::chrono::duration<double, std::milli>(t3 - t2).count();
        timing_.total_ms = std::chrono::duration<double, std::milli>(t3 - t0).count();
    } else {
        std::vector<float> audio_features;
        int num_audio_frames = 0;
        if (native_enc_active_) {
            if (!audio_encoder_cann_.encode(mel, mel_T, audio_features, num_audio_frames))
                return false;
        } else {
            if (!audio_encoder_.encode(mel, mel_T, audio_features, num_audio_frames))
                return false;
        }
        auto t2 = std::chrono::high_resolution_clock::now();
        ok = transcribe_from_features(audio_features, num_audio_frames, text_out);
        auto t3 = std::chrono::high_resolution_clock::now();
        timing_.mel_ms   = std::chrono::duration<double, std::milli>(t1 - t0).count();
        timing_.enc_ms   = std::chrono::duration<double, std::milli>(t2 - t1).count();
        timing_.dec_ms   = std::chrono::duration<double, std::milli>(t3 - t2).count();
        timing_.total_ms = std::chrono::duration<double, std::milli>(t3 - t0).count();
    }

    printf("[asr_native] timing: mel=%.1fms, encoder=%.1fms, decoder=%.1fms "
           "(pre=%.1f audio=%.1f gen=%.1f tok=%d), total=%.1fms\n",
           timing_.mel_ms, timing_.enc_ms, timing_.dec_ms,
           timing_.pre_ms, timing_.audio_ms, timing_.gen_ms,
           timing_.gen_tokens, timing_.total_ms);
    return ok;
}

bool AsrTextDecoderCannEngine::transcribe_file(const std::string &audio_path,
                                                std::string &text_out) {
    std::vector<float> samples;
    if (!audio_io::load_audio(audio_path, 16000, samples)) {
        fprintf(stderr, "[asr_native] failed to load audio %s\n", audio_path.c_str());
        return false;
    }
    return transcribe(samples, text_out);
}

// ============================================================================
// Detokenization (byte-level BPE, baseline parity)
// ============================================================================

void AsrTextDecoderCannEngine::init_reverse_vocab_(const std::string &vocab_path) {
    std::memset(unicode_to_byte_, 0, sizeof(unicode_to_byte_));
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        int cp = ((b>=33&&b<=126)||(b>=161&&b<=172)||(b>=174&&b<=255)) ? b : 256+n++;
        if (cp < 512) unicode_to_byte_[cp] = static_cast<uint8_t>(b);
    }
    std::ifstream f(vocab_path);
    if (!f.is_open()) return;
    std::stringstream ss; ss << f.rdbuf(); f.close();
    std::string content = ss.str();

    size_t p = 0;
    while (p < content.size()) {
        size_t q1 = content.find('"', p);
        if (q1 == std::string::npos) break;
        size_t q2 = q1 + 1;
        while (q2 < content.size()) {
            if (content[q2] == '\\') { q2 += 2; continue; }
            if (content[q2] == '"') break;
            q2++;
        }
        if (q2 >= content.size()) break;

        std::string key_raw = content.substr(q1 + 1, q2 - q1 - 1);
        std::string key;
        for (size_t k = 0; k < key_raw.size(); ++k) {
            if (key_raw[k] == '\\' && k + 1 < key_raw.size()) {
                char e = key_raw[k + 1];
                if      (e == '"')  { key += '"';  k++; }
                else if (e == '\\') { key += '\\'; k++; }
                else if (e == 'n')  { key += '\n'; k++; }
                else if (e == 't')  { key += '\t'; k++; }
                else if (e == 'u' && k + 5 < key_raw.size()) {
                    uint32_t cp = static_cast<uint32_t>(
                        strtol(key_raw.substr(k + 2, 4).c_str(), nullptr, 16));
                    if (cp < 0x80) key += static_cast<char>(cp);
                    else if (cp < 0x800) {
                        key += static_cast<char>(0xC0 | (cp >> 6));
                        key += static_cast<char>(0x80 | (cp & 0x3F));
                    } else {
                        key += static_cast<char>(0xE0 | (cp >> 12));
                        key += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                        key += static_cast<char>(0x80 | (cp & 0x3F));
                    }
                    k += 5;
                } else { key += key_raw[k]; }
            } else { key += key_raw[k]; }
        }
        size_t colon = content.find(':', q2 + 1);
        if (colon == std::string::npos) break;
        size_t ns = content.find_first_of("0123456789", colon + 1);
        if (ns == std::string::npos) break;
        size_t ne = content.find_first_not_of("0123456789", ns);
        if (ne == std::string::npos) ne = content.size();

        int id = std::atoi(content.substr(ns, ne - ns).c_str());
        id_to_bytes_[id] = bpe_unicode_to_bytes_(key);
        p = ne;
    }
}

std::string AsrTextDecoderCannEngine::bpe_unicode_to_bytes_(const std::string &s) {
    std::string r;
    size_t p = 0;
    while (p < s.size()) {
        uint32_t cp = 0;
        uint8_t c = static_cast<uint8_t>(s[p]);
        int len = (c < 0x80) ? 1 : (c < 0xE0) ? 2 : (c < 0xF0) ? 3 : 4;
        cp = (len == 1) ? c : (len == 2) ? (c & 0x1F) : (len == 3) ? (c & 0x0F) : (c & 0x07);
        for (int i = 1; i < len && p + i < s.size(); ++i)
            cp = (cp << 6) | (static_cast<uint8_t>(s[p + i]) & 0x3F);
        p += len;
        if (cp < 512) r += static_cast<char>(unicode_to_byte_[cp]);
        else if (cp < 0x80) r += static_cast<char>(cp);
        else if (cp < 0x800) {
            r += static_cast<char>(0xC0 | (cp >> 6));
            r += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            r += static_cast<char>(0xE0 | (cp >> 12));
            r += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            r += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            r += static_cast<char>(0xF0 | (cp >> 18));
            r += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            r += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            r += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }
    return r;
}

std::string AsrTextDecoderCannEngine::decode_tokens_(const std::vector<int> &ids) {
    std::string r;
    for (int id : ids) {
        auto it = id_to_bytes_.find(id);
        if (it != id_to_bytes_.end()) r += it->second;
    }
    return r;
}
