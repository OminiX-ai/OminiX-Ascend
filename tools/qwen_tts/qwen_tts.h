#pragma once

#include "bpe_tokenizer.h"
#include "speaker_encoder.h"
#include "speech_tokenizer_encoder.h"
#include "speech_tokenizer_decoder.h"
#include "talker.h"
#include "tts_transformer.h"
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

struct QwenTTSParams {
    std::string model_dir;           // Directory containing GGUF files
    std::string tokenizer_dir;       // Directory containing vocab.json + merges.txt
    std::string text;                // Target text to synthesize
    std::string target_lang = "English";
    std::string ref_audio;           // Reference audio path (WAV, 24kHz mono)
    std::string ref_text;            // Reference audio transcript
    std::string ref_lang = "English";
    std::string output = "output.wav";
    std::string device = "CPU";
    std::string talker_model;       // Override Talker GGUF filename (e.g. qwen_tts_talker_llama_q4km.gguf)
    std::string cp_model;           // Override CP llama GGUF (for NPU acceleration)
    bool cp_cann = true;            // Use native CANN CP engine (Ascend only) — DEFAULT
    bool native_talker = true;      // Use native CANN Talker engine (Ascend only) — DEFAULT
    std::string ref_cache;          // Pre-computed ref_codes + spk_embedding cache file
    int n_threads = 8;
    int n_gpu_layers = 0;            // Number of layers to offload to GPU/NPU (0=CPU only)
    int max_new_tokens = 2048;
    bool profiling = false;
    // Mode: "icl" (default, voice clone with ref audio), "xvec" (x-vector clone), "customvoice" (built-in speaker)
    std::string mode = "icl";
    std::string speaker;             // Speaker name for customvoice mode (e.g., "serena")
    int batch_size = 1;              // Multi-stream xvec batch size (1..16)
    std::vector<std::string> batch_texts; // Optional per-stream texts (else repeats `text`)
    // Streaming TTS parameters (low-TTFA xvec mode)
    bool stream = false;
    int stream_first_chunk_frames = 8;   // Frames before emitting chunk 0 (8 = 640 ms)
    int stream_chunk_frames = 16;        // New frames per subsequent chunk (16 = 1.28 s)
    int stream_overlap_frames = 16;      // Left context overlap frames for seamless vocoding
    int stream_repeat = 1;               // CLI repeat count (cold vs warm TTFA benchmark)
    // Sampling parameters (matching Python defaults)
    TalkerSamplingParams sampling;
};

class QwenTTS {
public:
    struct StreamChunkInfo {
        int chunk_idx = 0;       // 0-based emitted chunk index
        int start_frame = 0;     // first new codec frame covered by this chunk
        int end_frame = 0;       // exclusive end codec frame
        double elapsed_ms = 0.0; // wall-clock ms from generate_xvec_streaming() entry
        double vocode_ms = 0.0;  // decoder forward_chunk() ms for this chunk
        bool used_cann = false;  // true if CANN0 decoded this chunk, false if CPU
    };

    // Callback invoked synchronously for each decoded 24 kHz mono PCM chunk.
    // Return true to continue synthesis, false to cancel early.
    using AudioChunkCallback = std::function<bool(const float *pcm,
                                                  int n_samples,
                                                  const StreamChunkInfo &info)>;

    QwenTTS() = default;
    ~QwenTTS() { if (standalone_tfm_) tts_transformer_free(standalone_tfm_); }

    bool load(const QwenTTSParams& params);
    bool generate(const QwenTTSParams& params, std::vector<float>& audio_out);
    bool generate_xvec(const QwenTTSParams& params, std::vector<float>& audio_out);
    bool generate_xvec_streaming(const QwenTTSParams& params,
                                 AudioChunkCallback on_chunk,
                                 std::vector<float> *full_audio_out = nullptr,
                                 double *ttfa_ms_out = nullptr);
    bool generate_xvec_batch(const QwenTTSParams& params,
                             std::vector<std::vector<float>>& audios_out);
    bool generate_customvoice(const QwenTTSParams& params, std::vector<float>& audio_out);
    void clear_speaker_cache() { spk_cache_.clear(); }

private:
    QwenTTSParams params_;
    bool loaded_ = false;
    std::string cached_ref_text_;  // ref_text from cache file
    std::unordered_map<std::string, std::vector<float>> spk_cache_; // ref_audio path -> spk_embedding

    bool get_or_extract_speaker(const std::string &ref_audio_path,
                                std::vector<float> &spk_out,
                                double *load_ms_out = nullptr,
                                double *extract_ms_out = nullptr,
                                bool *cache_hit_out = nullptr);

    // Sub-components
    BpeTokenizer tokenizer_;
    SpeakerEncoder speaker_encoder_;
    SpeechTokenizerEncoder tokenizer_encoder_;
    SpeechTokenizerDecoder tokenizer_decoder_;
    TalkerLLM talker_;
    TtsTransformer *standalone_tfm_ = nullptr;  // Correct MRoPE backbone for xvec/customvoice

    // Tokenize text — produces separate ref and target text token vectors
    void tokenize_tts_text(const std::string &ref_text,
                            const std::string &target_text,
                            std::vector<int> &ref_text_tokens,
                            std::vector<int> &target_text_tokens) const;
};
