/**
 * qwen_asr_api.h — Persistent C API for Qwen3-ASR on Ascend NPU.
 *
 * Mirrors qwen_tts_api.h so OminiX-API (Rust/C consumers) can keep a single
 * warmed-up Qwen3-ASR engine resident on NPU with zero subprocess / cold-load
 * overhead, supporting both single-clip and batched multi-clip transcription.
 */

#ifndef QWEN_ASR_API_H
#define QWEN_ASR_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qwen_asr_ctx qwen_asr_ctx_t;

typedef struct {
    const char* model_dir;          /* Optional root directory (auto-resolves missing paths) */
    const char* encoder_path;       /* qwen_asr_audio_encoder.gguf (NULL = auto from model_dir) */
    const char* decoder_path;       /* qwen_asr_decoder.gguf (NULL = auto from model_dir) */
    const char* vocab_path;         /* vocab.json (NULL = auto from model_dir) */
    const char* merges_path;        /* merges.txt (NULL = auto from model_dir) */
    const char* mel_filters_path;   /* Optional mel_filters_whisper.npy */
    int         device_id;          /* Ascend NPU device ID (default 0) */
    int         n_threads;          /* Fallback CPU threads (0 = default 4) */
    int         max_new_tokens;     /* Max generated tokens (0 = default 256) */
    int         max_batch_size;     /* Batched decode capacity (0 = default 8) */
    int         use_cann93_fast;    /* 1 = enable CANN 9.3 W8A8 NZ + custom AIV fast path */
    int         warmup_on_init;     /* 1 = run warmup during load (0 = skip) */
} qwen_asr_load_params_t;

typedef struct {
    double mel_ms;
    double enc_ms;
    double dec_ms;
    double pre_ms;
    double audio_ms;
    double post_ms;
    double gen_ms;
    double total_ms;
    int    gen_tokens;
} qwen_asr_timing_t;

/** Load and initialize a persistent Qwen3-ASR engine. Returns NULL on failure. */
qwen_asr_ctx_t* qwen_asr_load(const qwen_asr_load_params_t* params);

/** Free all NPU and host resources. Safe to call with NULL. */
void qwen_asr_free(qwen_asr_ctx_t* ctx);

/**
 * Transcribe 16kHz mono float32 PCM samples.
 * Allocates a NUL-terminated UTF-8 string in *text_out; caller frees via qwen_asr_string_free().
 * Returns 0 on success, non-zero on error.
 */
int qwen_asr_transcribe_pcm(
    qwen_asr_ctx_t* ctx,
    const float*    samples_16k,
    size_t          num_samples,
    char**          text_out
);

/**
 * Transcribe an audio file (WAV/FLAC/etc. resampled to 16kHz mono).
 * Allocates a NUL-terminated UTF-8 string in *text_out; caller frees via qwen_asr_string_free().
 * Returns 0 on success, non-zero on error.
 */
int qwen_asr_transcribe_file(
    qwen_asr_ctx_t* ctx,
    const char*     audio_path,
    char**          text_out
);

/**
 * Transcribe a batch of `batch_size` 16kHz mono float32 clips simultaneously.
 * texts_out: caller-allocated array of `batch_size` char* pointers; each non-NULL
 *            entry must be freed with qwen_asr_string_free().
 * Returns 0 on success, non-zero on error.
 */
int qwen_asr_transcribe_batch_pcm(
    qwen_asr_ctx_t*     ctx,
    const float* const* samples_list,
    const size_t*       num_samples_list,
    int                 batch_size,
    char**              texts_out
);

/** Retrieve timing breakdown for the most recent single-clip transcription. */
int qwen_asr_last_timing(const qwen_asr_ctx_t* ctx, qwen_asr_timing_t* out);

/** Free a string returned by qwen_asr_transcribe_*. Safe to call with NULL. */
void qwen_asr_string_free(char* s);

#ifdef __cplusplus
}
#endif

#endif /* QWEN_ASR_API_H */
