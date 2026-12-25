// ============================================================================
// qwen_asr_api.cpp — Persistent C ABI wrapper around AsrTextDecoderCannEngine.
// ============================================================================

#include "qwen_asr_api.h"
#include "native/asr_text_decoder_engine.h"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include "../qwen_tts/cp_cann_symbols.h"
#include <string>
#include <vector>

struct qwen_asr_ctx {
    std::unique_ptr<AsrTextDecoderCannEngine> engine;
    int device_id = 0;
    std::mutex mu;
};

namespace {

std::string join_path(const std::string &dir, const char *file) {
    if (dir.empty()) return std::string(file);
    if (dir.back() == '/') return dir + file;
    return dir + "/" + file;
}

char *dup_cstr(const std::string &s) {
    char *p = static_cast<char *>(std::malloc(s.size() + 1));
    if (!p) return nullptr;
    std::memcpy(p, s.data(), s.size());
    p[s.size()] = '\0';
    return p;
}

} // namespace

extern "C" {

qwen_asr_ctx_t* qwen_asr_load(const qwen_asr_load_params_t* params) {
    if (!params) return nullptr;

    AsrConfig cfg;
    if (params->model_dir) cfg.model_dir = params->model_dir;
    cfg.audio_encoder_path = params->encoder_path
        ? std::string(params->encoder_path)
        : join_path(cfg.model_dir, "qwen_asr_audio_encoder.gguf");
    cfg.decoder_path = params->decoder_path
        ? std::string(params->decoder_path)
        : join_path(cfg.model_dir, "qwen_asr_decoder.gguf");
    cfg.vocab_path = params->vocab_path
        ? std::string(params->vocab_path)
        : join_path(cfg.model_dir, "vocab.json");
    cfg.merges_path = params->merges_path
        ? std::string(params->merges_path)
        : join_path(cfg.model_dir, "merges.txt");
    if (params->mel_filters_path) {
        cfg.mel_filters_path = params->mel_filters_path;
    }
    cfg.device_id       = params->device_id;
    cfg.n_threads       = params->n_threads > 0 ? params->n_threads : 4;
    cfg.max_new_tokens  = params->max_new_tokens > 0 ? params->max_new_tokens : 256;
    cfg.max_batch_size  = params->max_batch_size > 0 ? params->max_batch_size : 8;
    cfg.use_cann93_fast = (params->use_cann93_fast != 0);
    cfg.warmup_on_init  = (params->warmup_on_init != 0);

    auto ctx = std::make_unique<qwen_asr_ctx>();
    ctx->device_id = cfg.device_id;
    ctx->engine = std::make_unique<AsrTextDecoderCannEngine>();
    if (!ctx->engine->init(cfg)) {
        return nullptr;
    }
    return ctx.release();
}

void qwen_asr_free(qwen_asr_ctx_t* ctx) {
    delete ctx;
}

int qwen_asr_transcribe_pcm(
    qwen_asr_ctx_t* ctx,
    const float*    samples_16k,
    size_t          num_samples,
    char**          text_out) {
    if (!ctx || !ctx->engine || !samples_16k || num_samples == 0 || !text_out) {
        return -1;
    }
    std::lock_guard<std::mutex> guard(ctx->mu);
#ifdef QWEN_TTS_HAS_CP_CANN
    if (g_cann.aclrtSetDevice) { g_cann.aclrtSetDevice(ctx->device_id); }
#endif
    *text_out = nullptr;
    std::vector<float> audio(samples_16k, samples_16k + num_samples);
    std::string text;
    if (!ctx->engine->transcribe(audio, text)) {
        return -2;
    }
    *text_out = dup_cstr(text);
    return *text_out ? 0 : -3;
}

int qwen_asr_transcribe_file(
    qwen_asr_ctx_t* ctx,
    const char*     audio_path,
    char**          text_out) {
    if (!ctx || !ctx->engine || !audio_path || !text_out) {
        return -1;
    }
    std::lock_guard<std::mutex> guard(ctx->mu);
#ifdef QWEN_TTS_HAS_CP_CANN
    if (g_cann.aclrtSetDevice) { g_cann.aclrtSetDevice(ctx->device_id); }
#endif
    *text_out = nullptr;
    std::string text;
    if (!ctx->engine->transcribe_file(audio_path, text)) {
        return -2;
    }
    *text_out = dup_cstr(text);
    return *text_out ? 0 : -3;
}

int qwen_asr_transcribe_batch_pcm(
    qwen_asr_ctx_t*     ctx,
    const float* const* samples_list,
    const size_t*       num_samples_list,
    int                 batch_size,
    char**              texts_out) {
    if (!ctx || !ctx->engine || !samples_list || !num_samples_list ||
        batch_size <= 0 || !texts_out) {
        return -1;
    }
    std::lock_guard<std::mutex> guard(ctx->mu);
#ifdef QWEN_TTS_HAS_CP_CANN
    if (g_cann.aclrtSetDevice) { g_cann.aclrtSetDevice(ctx->device_id); }
#endif
    std::vector<std::vector<float>> audios(static_cast<size_t>(batch_size));
    for (int i = 0; i < batch_size; ++i) {
        texts_out[i] = nullptr;
        if (!samples_list[i] || num_samples_list[i] == 0) return -1;
        audios[static_cast<size_t>(i)].assign(
            samples_list[i], samples_list[i] + num_samples_list[i]);
    }
    std::vector<std::string> results;
    if (!ctx->engine->transcribe_batch(audios, results)) {
        return -2;
    }
    for (int i = 0; i < batch_size; ++i) {
        texts_out[i] = dup_cstr(results[static_cast<size_t>(i)]);
        if (!texts_out[i]) return -3;
    }
    return 0;
}

int qwen_asr_last_timing(const qwen_asr_ctx_t* ctx, qwen_asr_timing_t* out) {
    if (!ctx || !ctx->engine || !out) return -1;
    const auto &t = ctx->engine->last_timing();
    out->mel_ms     = t.mel_ms;
    out->enc_ms     = t.enc_ms;
    out->dec_ms     = t.dec_ms;
    out->pre_ms     = t.pre_ms;
    out->audio_ms   = t.audio_ms;
    out->post_ms    = t.post_ms;
    out->gen_ms     = t.gen_ms;
    out->total_ms   = t.total_ms;
    out->gen_tokens = t.gen_tokens;
    return 0;
}

void qwen_asr_string_free(char* s) {
    std::free(s);
}

} // extern "C"
