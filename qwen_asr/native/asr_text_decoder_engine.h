#pragma once
// ============================================================================
// AsrTextDecoderCannEngine — native Qwen3-ASR engine on Ascend NPU.
//
// CANN 9.3+ Fast Path (`ASR_CANN93_FAST=1` / `TALKER_CANN93_FAST=1` /
// `cfg.use_cann93_fast=true`):
//   1. Sparse + NEON MelSpectrogram (~15-30x faster, bit-exact)
//   2. Native CANN 9.3 AudioEncoderCann (3x aclnnConvolution + 24L W8A8 NZ +
//      bidirectional FIAv2 + custom AIV GELU_erf, zero ggml graph rebuild,
//      zero-copy F16 output on NPU)
//   3. Cached constant 9-token pre_tokens KV prefix snapshot (<15 us restore)
//      + single fused [audio, post] prefill directly from NPU F16 buffers
//   4. 28L TalkerCannEngine V2 (W8A8 FRACTAL_NZ + fused QKV/GateUp + custom
//      AIV + 6-bucket fixed-shape decode aclGraph)
//   5. W8A8 FRACTAL_NZ lm_head (311 MB vs 622 MB F16) + custom AIV
//      qwen_fused_argmax_embed_f16 (4-byte token D2H vs 607 KB, zero CPU
//      argmax, zero H2D next-embed!)
//   6. Init warmup (zero cold JIT cliff on clip 1) + batched multi-clip
//      decode (`transcribe_batch`, B = 1..16) for OminiX-API serving.
// ============================================================================

#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../qwen_tts/talker.h"               // TalkerConfig
#include "../../qwen_tts/talker_cann_engine.h"   // TalkerCannEngine
#include "../../qwen_tts/cp_cann_symbols.h"      // g_cann
#include "../../qwen_common/qwen_cann_nz_ops.h"  // W8A8Weight
#include "../audio_encoder.h"
#include "../mel_spectrogram.h"
#include "audio_encoder_cann.h"
#include "bpe_tokenizer.h"

// Config mirrors tools/qwen_asr/main.cpp flags.
struct AsrConfig {
    std::string model_dir;          // weight root (for vocab/merges)
    std::string audio_encoder_path; // qwen_asr_audio_encoder.gguf
    std::string decoder_path;       // qwen_asr_decoder.gguf
    std::string vocab_path;         // vocab.json
    std::string merges_path;        // merges.txt
    std::string mel_filters_path;   // mel_filters_whisper.npy (optional)
    std::string device = "CANN0";   // audio encoder backend
    int device_id      = 0;         // Ascend NPU device ID
    int n_threads      = 4;         // fallback CPU threads
    int max_new_tokens = 256;
    int max_batch_size = 8;         // batched decode capacity (transcribe_batch)
    bool use_cann93_fast = false;   // opt-in CANN 9.3 W8A8 NZ + custom AIV fast path
    bool warmup_on_init  = true;    // warm up kernels/graphs in init()

    // Special token IDs (defaults match Qwen3-ASR tokenizer).
    int audio_start_id = 151669;
    int audio_end_id   = 151670;
    int audio_pad_id   = 151676;
    int im_start_id    = 151644;
    int im_end_id      = 151645;
    int endoftext_id   = 151643;
};

class AsrTextDecoderCannEngine {
public:
    AsrTextDecoderCannEngine() = default;
    ~AsrTextDecoderCannEngine();

    bool init(const AsrConfig &cfg);

    // End-to-end: audio file path -> transcript.
    bool transcribe_file(const std::string &audio_path, std::string &text_out);

    // End-to-end: 16kHz F32 mono samples -> transcript.
    bool transcribe(const std::vector<float> &audio_16k, std::string &text_out);

    // Batched multi-clip transcription (B <= max_batch_size).
    // Uses batched W8A8 FRACTAL_NZ decode + batched lm_head + batched AIV
    // ArgMax+Embed to maximize NPU throughput (500-1000+ xRT).
    bool transcribe_batch(const std::vector<std::vector<float>> &audios_16k,
                          std::vector<std::string> &texts_out);

    // Low-level: feed pre-computed audio features ([num_frames, 2048] F32,
    // row-major) directly, skipping mel + encoder.
    bool transcribe_from_features(const std::vector<float> &audio_features,
                                   int num_audio_frames,
                                   std::string &text_out);

    bool is_ready() const { return ready_; }
    bool cann93_fast_active() const { return cann93_fast_active_; }
    bool native_encoder_active() const { return native_enc_active_; }

    struct Timing {
        double mel_ms   = 0.0;
        double enc_ms   = 0.0;
        double dec_ms   = 0.0;
        double pre_ms   = 0.0;
        double audio_ms = 0.0;
        double post_ms  = 0.0;
        double gen_ms   = 0.0;
        int    gen_tokens = 0;
        double total_ms = 0.0;
    };
    const Timing &last_timing() const { return timing_; }

private:
    bool ready_ = false;
    bool cann93_fast_active_ = false;
    bool native_enc_active_  = false;
    bool prefix_cached_      = false;
    AsrConfig cfg_;

    MelSpectrogram   mel_;
    AudioEncoder     audio_encoder_;       // legacy ggml-cann fallback
    AudioEncoderCann audio_encoder_cann_;  // CANN 9.3 native fast encoder
    std::unique_ptr<BpeTokenizer> tokenizer_;
    TalkerCannEngine talker_;
    TalkerConfig     talker_cfg_;
    int n_embd_      = 0;
    int vocab_size_  = 0;

    // Exactly one host embedding table is populated, in its native precision.
    std::vector<float> tok_embd_host_;
    std::vector<uint16_t> tok_embd_f16_;
    void copy_embedding_(int id, float *dst) const;

    // Precomputed prompt segments & pre/post-token F16 embeddings on NPU
    std::vector<int> pre_tokens_;
    std::vector<int> post_tokens_;
    void *pre_embeds_f16_dev_  = nullptr; // F16 [pre_len, n_embd]
    void *post_embeds_f16_dev_ = nullptr; // F16 [post_len, n_embd]
    void *fused_prefill_f16_dev_ = nullptr;
    size_t fused_prefill_f16_cap_ = 0;

    // Legacy F16 lm_head buffers
    void *lm_head_w_dev_        = nullptr; // F16 [vocab, n_embd] (also reused as tok_embd_f16 on NPU!)
    void *lm_head_h_f16_dev_    = nullptr; // F16 [n_embd]
    void *lm_head_h_f32_dev_    = nullptr; // F32 [n_embd]
    void *logits_f16_dev_       = nullptr; // F16 [max_batch * vocab]
    void *logits_f32_dev_       = nullptr; // F32 [vocab]
    aclrtStream lm_stream_      = nullptr;
    bool lm_head_ready_         = false;
    void *lm_workspace_dev_     = nullptr;
    size_t lm_workspace_size_   = 0;

    // CANN 9.3 W8A8 FRACTAL_NZ lm_head + zero-sync AIV ArgMax+Embed buffers
    qwen_cann::W8A8Weight lm_head_w8a8_; // [n_embd, vocab] I8 FRACTAL_NZ (311 MB)
    void *lm_act_i8_dev_   = nullptr;    // I8  [max_batch, n_embd]
    void *lm_act_sc_dev_   = nullptr;    // F32 [max_batch]
    void *tok_id_i32_dev_  = nullptr;    // I32 [max_batch]
    void *lm_partial_u32_dev_ = nullptr; // U32 [128] for K11 ARGMAX48
    void *batch_emb_f16_dev_ = nullptr;  // F16 [max_batch, n_embd]
    void *batch_hid_f16_dev_ = nullptr;  // F16 [max_batch, n_embd]

    // Captured lm_head + ArgMax + Embed aclGraphs (eliminates per-step host dispatch)
    aclmdlRI lm_head_graph_b1_ = nullptr;
    void    *lm_head_b1_in_ptr_  = nullptr;
    void    *lm_head_b1_out_ptr_ = nullptr;
    static constexpr int MAX_LM_BATCH_GRAPHS = 17; // indexed by B = 1..16
    aclmdlRI lm_head_graph_batch_[MAX_LM_BATCH_GRAPHS] = {};
    void    *lm_head_batch_in_ptr_[MAX_LM_BATCH_GRAPHS]  = {};
    void    *lm_head_batch_out_ptr_[MAX_LM_BATCH_GRAPHS] = {};

    std::unordered_map<int, std::string> id_to_bytes_;
    uint8_t unicode_to_byte_[512] = {0};

    Timing timing_;

    bool load_embedding_and_lm_head_(const std::string &gguf_path);
    void build_prompt_segments_(std::vector<int> &pre, std::vector<int> &post);
    std::vector<float> embed_tokens_(const std::vector<int> &tokens);
    void forward_lm_head_(const float *hidden_f32, std::vector<float> &logits_out);

    // Zero-sync on-device W8A8 NZ lm_head + AIV ArgMax + next-embed copy
    void run_lm_head_argmax_embed_ops_(int B, void *hidden_f16_dev, void *next_emb_f16_dev);
    int  forward_lm_head_argmax_embed_dev_(void *hidden_f16_dev, void *next_emb_f16_dev);
    void forward_lm_head_argmax_embed_batch_dev_(int B, void *hidden_f16_dev,
                                                 void *next_emb_f16_dev,
                                                 int32_t *tok_ids_host);

    bool transcribe_from_dev_f16_(void *audio_f16_dev, int num_audio_frames,
                                  std::string &text_out);

    std::string decode_tokens_(const std::vector<int> &ids);
    void init_reverse_vocab_(const std::string &vocab_path);
    std::string bpe_unicode_to_bytes_(const std::string &s);
    void ensure_lm_workspace_(size_t bytes);
    bool ensure_fused_prefill_buf_(size_t bytes);
};
