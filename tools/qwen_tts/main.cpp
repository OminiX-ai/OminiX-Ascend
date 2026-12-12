#include "qwen_tts.h"
#include "audio_io.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void print_usage(const char* prog) {
    printf("Qwen3-TTS Voice Clone\n\n");
    printf("Usage: %s [options]\n\n", prog);
    printf("Required:\n");
    printf("  -m, --model_dir <path>     GGUF model directory\n");
    printf("  -t, --text <text>          Target text to synthesize\n");
    printf("  -r, --ref_audio <path>     Reference audio file (WAV, 24kHz)\n");
    printf("  --ref_text <text>          Reference audio transcript\n");
    printf("\nOptional:\n");
    printf("  --tokenizer_dir <path>     Tokenizer directory (vocab.json + merges.txt)\n");
    printf("                             Default: same as model_dir\n");
    printf("  --target_lang <lang>       Target language (English/Chinese, default: English)\n");
    printf("  --ref_lang <lang>          Reference language (default: English)\n");
    printf("  -o, --output <path>        Output audio file (default: output.wav)\n");
    printf("  --ref_cache <path>         Pre-computed ref cache file (.bin)\n");
    printf("                             If file exists: load and skip encoder\n");
    printf("                             If not exists + ref_audio given: encode and save\n");
    printf("  --talker_model <path>      Override Talker GGUF file (for quantized models)\n");
    printf("  --cp_cann                  [DEFAULT] Use native CANN CP engine (Ascend only).\n");
    printf("  --native_talker            [DEFAULT] Use native CANN Talker engine (Ascend only).\n");
    printf("  -d, --device <device>      Compute device (CPU, default: CPU)\n");
    printf("  -n, --n_threads <num>      Thread count (default: 8)\n");
    printf("  --n_gpu_layers <num>       Layers to offload to GPU/NPU (default: 0)\n");
    printf("  --max_tokens <num>         Max generated codec frames (default: 2048)\n");
    printf("  --temperature <float>      Sampling temperature (default: 0.9)\n");
    printf("  --top_k <int>              Top-K sampling (default: 50, 0=disabled)\n");
    printf("  --top_p <float>            Top-P nucleus sampling (default: 1.0)\n");
    printf("  --repetition_penalty <f>   Repetition penalty (default: 1.05)\n");
    printf("  --greedy                   Disable sampling on both Talker and CP (greedy decoding)\n");
    printf("  --cp_greedy                Greedy CP sampling only (Talker still samples). Eliminates\n");
    printf("                             logit-drift amplification in the native CP engine.\n");
    printf("  --seed <int>               Random seed for sampling (default: 42)\n");
    printf("  --cp_groups <int>          Max codec groups to predict (1-15, default=all 15)\n");
    printf("                             Lower = faster but less detail (8 recommended)\n");
    printf("  --cp_layers <int>          Max CP transformer layers (1-5, default=all 5)\n");
    printf("                             Fewer layers = faster CP but less accurate codes\n");
  printf("  --mode <mode>              Generation mode: icl (default), xvec, customvoice\n");
    printf("  --speaker <name>           Speaker name for customvoice mode (e.g., serena)\n");
    printf("  --stream                   Enable low-TTFA streaming xvec synthesis (incremental vocode)\n");
    printf("  --first_chunk <int>        Frames before chunk 0 emission (default: 8 = 640 ms)\n");
    printf("  --chunk_frames <int>       New frames per subsequent chunk (default: 16 = 1.28 s)\n");
    printf("  --overlap_frames <int>     Left context overlap frames for vocoder (default: 16)\n");
    printf("  --stream_repeat <int>      Repeat streaming synthesis N times (cold vs warm TTFA)\n");
    printf("  -p, --profiling            Enable profiling\n");
    printf("  -h, --help                 Show this help\n");
    printf("\nExample:\n");
    printf("  %s -m gguf/ --tokenizer_dir /path/to/Qwen3-TTS/ \\\n", prog);
    printf("     -r ref.wav --ref_text \"Hello\" -t \"How are you?\" -o out.wav\n");
}

int main(int argc, char** argv) {
    QwenTTSParams params;
    int user_seed = 42;
    bool user_seed_set = false;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if ((arg == "-m" || arg == "--model_dir") && i + 1 < argc) {
            params.model_dir = argv[++i];
        } else if (arg == "--tokenizer_dir" && i + 1 < argc) {
            params.tokenizer_dir = argv[++i];
        } else if ((arg == "-t" || arg == "--text") && i + 1 < argc) {
            params.text = argv[++i];
        } else if (arg == "--target_lang" && i + 1 < argc) {
            params.target_lang = argv[++i];
        } else if ((arg == "-r" || arg == "--ref_audio") && i + 1 < argc) {
            params.ref_audio = argv[++i];
        } else if (arg == "--ref_text" && i + 1 < argc) {
            params.ref_text = argv[++i];
        } else if (arg == "--ref_lang" && i + 1 < argc) {
            params.ref_lang = argv[++i];
        } else if ((arg == "-o" || arg == "--output") && i + 1 < argc) {
            params.output = argv[++i];
        } else if (arg == "--talker_model" && i + 1 < argc) {
            params.talker_model = argv[++i];
        } else if (arg == "--cp_model" && i + 1 < argc) {
            params.cp_model = argv[++i];
        } else if (arg == "--cp_cann") {
            params.cp_cann = true;
        } else if (arg == "--native_talker") {
            params.native_talker = true;
        } else if (arg == "--llama_fallback") {
            fprintf(stderr, "Error: --llama_fallback was removed; qwen_tts is 100%% native CANN (zero llama.cpp).\n");
            return 1;
        } else if (arg == "--ref_cache" && i + 1 < argc) {
            params.ref_cache = argv[++i];
        } else if ((arg == "-d" || arg == "--device") && i + 1 < argc) {
            params.device = argv[++i];
        } else if ((arg == "-n" || arg == "--n_threads") && i + 1 < argc) {
            params.n_threads = std::atoi(argv[++i]);
        } else if (arg == "--n_gpu_layers" && i + 1 < argc) {
            params.n_gpu_layers = std::atoi(argv[++i]);
        } else if (arg == "--max_tokens" && i + 1 < argc) {
            params.max_new_tokens = std::atoi(argv[++i]);
        } else if (arg == "--temperature" && i + 1 < argc) {
            params.sampling.temperature = std::atof(argv[++i]);
        } else if (arg == "--top_k" && i + 1 < argc) {
            params.sampling.top_k = std::atoi(argv[++i]);
        } else if (arg == "--top_p" && i + 1 < argc) {
            params.sampling.top_p = std::atof(argv[++i]);
        } else if (arg == "--repetition_penalty" && i + 1 < argc) {
            params.sampling.repetition_penalty = std::atof(argv[++i]);
        } else if (arg == "--cp_greedy") {
            params.sampling.cp_do_sample = false;
        } else if (arg == "--greedy") {
            params.sampling.do_sample = false;
            params.sampling.cp_do_sample = false;
        } else if (arg == "--cp_groups" && i + 1 < argc) {
            params.sampling.cp_max_groups = std::atoi(argv[++i]);
        } else if (arg == "--cp_layers" && i + 1 < argc) {
            params.sampling.cp_max_layers = std::atoi(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            user_seed = std::atoi(argv[++i]);
            user_seed_set = true;
            set_sampling_seed(static_cast<uint32_t>(user_seed));
        } else if (arg == "--stream") {
            params.stream = true;
        } else if (arg == "--first_chunk" && i + 1 < argc) {
            params.stream_first_chunk_frames = std::atoi(argv[++i]);
        } else if (arg == "--chunk_frames" && i + 1 < argc) {
            params.stream_chunk_frames = std::atoi(argv[++i]);
        } else if (arg == "--overlap_frames" && i + 1 < argc) {
            params.stream_overlap_frames = std::atoi(argv[++i]);
        } else if (arg == "--stream_repeat" && i + 1 < argc) {
            params.stream_repeat = std::atoi(argv[++i]);
        } else if (arg == "--mode" && i + 1 < argc) {
            params.mode = argv[++i];
        } else if (arg == "--speaker" && i + 1 < argc) {
            params.speaker = argv[++i];
        } else if (arg == "--batch_size" && i + 1 < argc) {
            params.batch_size = std::atoi(argv[++i]);
        } else if (arg == "--batch_texts" && i + 1 < argc) {
            std::string all = argv[++i];
            size_t pos = 0;
            while (pos <= all.size()) {
                size_t bar = all.find('|', pos);
                if (bar == std::string::npos) {
                    params.batch_texts.push_back(all.substr(pos));
                    break;
                }
                params.batch_texts.push_back(all.substr(pos, bar - pos));
                pos = bar + 1;
            }
            if ((int)params.batch_texts.size() > params.batch_size) {
                params.batch_size = (int)params.batch_texts.size();
            }
        } else if (arg == "-p" || arg == "--profiling") {
            params.profiling = true;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    // Validate based on mode
    if (params.mode == "customvoice") {
        if (params.model_dir.empty() || params.text.empty() || params.speaker.empty()) {
            fprintf(stderr, "Error: --model_dir, --text, and --speaker required for customvoice mode\n\n");
            print_usage(argv[0]);
            return 1;
        }
    } else if (params.mode == "xvec") {
        if (params.model_dir.empty() || params.text.empty() || params.ref_audio.empty()) {
            fprintf(stderr, "Error: --model_dir, --text, and --ref_audio required for xvec mode\n\n");
            print_usage(argv[0]);
            return 1;
        }
    } else {
        // ICL mode (default)
        bool has_ref_cache = !params.ref_cache.empty();
        bool has_ref_audio = !params.ref_audio.empty() && !params.ref_text.empty();
        if (params.model_dir.empty() || params.text.empty() ||
            (!has_ref_cache && !has_ref_audio)) {
            fprintf(stderr, "Error: --model_dir, --text, and (--ref_audio + --ref_text or --ref_cache) are required\n\n");
            print_usage(argv[0]);
            return 1;
        }
    }

    QwenTTS tts;
    if (!tts.load(params)) {
        fprintf(stderr, "Failed to load models\n");
        return 1;
    }

    // Warmup run (ICL mode only — xvec/customvoice don't need ref audio warmup)
    if (params.mode == "icl") {
        printf("\n=== Warmup run ===\n");
        QwenTTSParams warmup_params = params;
        warmup_params.max_new_tokens = 5;
        warmup_params.profiling = false;
        std::vector<float> warmup_audio;
        tts.generate(warmup_params, warmup_audio);
        printf("=== Warmup complete ===\n\n");
    }

    if (params.mode == "xvec" && params.batch_size > 1) {
        std::vector<std::vector<float>> audios_out;
        if (!tts.generate_xvec_batch(params, audios_out)) {
            fprintf(stderr, "Failed to generate batched audio\n");
            return 1;
        }
        std::string base = params.output;
        std::string ext = ".wav";
        if (base.size() >= 4 && base.substr(base.size() - 4) == ".wav") {
            base = base.substr(0, base.size() - 4);
        }
        for (size_t b = 0; b < audios_out.size(); ++b) {
            std::string out_p = base + "_" + std::to_string(b) + ext;
            if (!audios_out[b].empty() && audio_io::save_wav(out_p, audios_out[b], 24000)) {
                printf("Saved stream %zu to %s (%zu samples, %.2f sec)\n",
                       b, out_p.c_str(), audios_out[b].size(), audios_out[b].size() / 24000.0f);
            }
        }
        return 0;
    }

    std::vector<float> audio_out;
    bool ok = false;
    if (params.mode == "xvec" && params.stream) {
        const int repeats = std::max(1, params.stream_repeat);
        for (int rep = 0; rep < repeats; ++rep) {
            if (user_seed_set) {
                set_sampling_seed(static_cast<uint32_t>(user_seed));
            }
            double ttfa_ms = -1.0;
            int chunks_seen = 0;
            auto on_chunk = [&](const float * /*pcm*/, int /*n*/,
                                const QwenTTS::StreamChunkInfo & /*info*/) -> bool {
                chunks_seen++;
                return true;
            };
            ok = tts.generate_xvec_streaming(params, on_chunk, &audio_out, &ttfa_ms);
            if (!ok) {
                fprintf(stderr, "Failed streaming generation on repeat %d\n", rep);
                return 1;
            }
            printf("[stream-run] %d/%d (%s): TTFA=%.1f ms | chunks=%d | samples=%zu (%.2f s)\n",
                   rep + 1, repeats, rep == 0 ? "cold" : "warm",
                   ttfa_ms, chunks_seen, audio_out.size(), audio_out.size() / 24000.0);
        }
    } else if (params.mode == "xvec") {
        ok = tts.generate_xvec(params, audio_out);
    } else if (params.mode == "customvoice") {
        ok = tts.generate_customvoice(params, audio_out);
    } else {
        ok = tts.generate(params, audio_out);
    }
    if (!ok) {
        fprintf(stderr, "Failed to generate audio\n");
        return 1;
    }

    // Save output audio
    if (!audio_out.empty()) {
        if (audio_io::save_wav(params.output, audio_out, 24000)) {
            printf("Saved output to %s (%zu samples, %.2f sec)\n",
                   params.output.c_str(), audio_out.size(),
                   audio_out.size() / 24000.0f);
        } else {
            fprintf(stderr, "Failed to save output audio\n");
            return 1;
        }
    }

    return 0;
}
