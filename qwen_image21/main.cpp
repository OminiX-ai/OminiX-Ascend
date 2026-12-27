#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb/stb_image_write.h>
#include "qimg21_aiv_runtime.h"
#include "qwen3_vl_text_encoder.h"
#include "qwen_image21_dit.h"
#include "qwen_image21_vae.h"
#include "../qwen_tts/cp_cann_symbols.h"
#include <nlohmann/json.hpp>

#include <acl/acl.h>
#include <hccl/hccl.h>
#include <chrono>
#include <future>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

std::vector<float> build_flowmatch_sigmas(const std::string &model_dir, int &steps, int seq_len) {
    // 1. Check model_index.json for fixed sample_sigmas (Turbo!)
    std::string mi_path = model_dir + "/model_index.json";
    std::ifstream ifs(mi_path);
    if (ifs) {
        auto j = nlohmann::json::parse(ifs);
        if (j.contains("sample_sigmas") && j["sample_sigmas"].is_array() && !j["sample_sigmas"].empty()) {
            auto sigs = j["sample_sigmas"].get<std::vector<float>>();
            steps = static_cast<int>(sigs.size());
            sigs.push_back(0.0f);
            fprintf(stderr, "[scheduler] using model_index.json sample_sigmas (%d steps, Turbo)\n", steps);
            return sigs;
        }
    }

    // 2. Dynamic exponential shifting (Qwen-Image-2.1 Base 40-step!)
    double base_seq = 256.0, max_seq = 8192.0, base_shift = 0.5, max_shift = 0.9, shift_term = 0.02;
    bool use_dyn = true;
    std::ifstream sfs(model_dir + "/scheduler/scheduler_config.json");
    if (sfs) {
        auto sj = nlohmann::json::parse(sfs);
        base_seq   = sj.value("base_image_seq_len", 256.0);
        max_seq    = sj.value("max_image_seq_len", 8192.0);
        base_shift = sj.value("base_shift", 0.5);
        max_shift  = sj.value("max_shift", 0.9);
        use_dyn    = sj.value("use_dynamic_shifting", true);
        if (sj.contains("shift_terminal") && !sj["shift_terminal"].is_null()) {
            shift_term = sj["shift_terminal"].get<double>();
        } else {
            shift_term = -1.0;
        }
    }

    std::vector<double> s(steps);
    for (int i = 0; i < steps; ++i) {
        double frac = (steps > 1) ? static_cast<double>(i) / static_cast<double>(steps - 1) : 0.0;
        s[i] = 1.0 + frac * ((1.0 / static_cast<double>(steps)) - 1.0);
    }

    if (use_dyn) {
        double m = (max_shift - base_shift) / (max_seq - base_seq);
        double b = base_shift - m * base_seq;
        double mu = static_cast<double>(seq_len) * m + b;
        double emu = std::exp(mu);
        for (int i = 0; i < steps; ++i) {
            if (s[i] >= 1.0) s[i] = 1.0;
            else s[i] = emu / (emu + (1.0 / s[i] - 1.0));
        }
        if (shift_term > 0.0) {
            double one_minus_last = 1.0 - s.back();
            double scale_f = one_minus_last / (1.0 - shift_term);
            for (int i = 0; i < steps; ++i) {
                s[i] = 1.0 - (1.0 - s[i]) / scale_f;
            }
        }
        fprintf(stderr, "[scheduler] dynamic exponential shift (steps=%d, seq=%d, mu=%.4f, s0=%.4f, s_last=%.4f)\n",
                steps, seq_len, mu, s.front(), s.back());
    }

    std::vector<float> out(steps + 1, 0.0f);
    for (int i = 0; i < steps; ++i) out[i] = static_cast<float>(s[i]);
    return out;
}

} // namespace

int main(int argc, char **argv) {
    std::string model_dir = "/data/models/Qwen-Image-2.1";
    std::string prompt    = "A capybara wearing a wizard hat, reading a book by candlelight, oil painting";
    std::string out_path  = "/tmp/qwen_image21_out.png";
    std::string save_lat  = "";
    int width = 1024, height = 1024, steps = 40, seed = 42, device_id = 0, repeat = 1, tp = 1, sp = 1;
    int vae_halo = 6; // >0 enables parallel spatial-strip VAE across all n_ranks (0 = single-card VAE)
    bool baseline = false;
    int cache_stride = 1; // >1 enables Taylor residual caching on middle steps (e.g. 2 for 40-step Base)

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model_dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--save_latent" && i + 1 < argc) save_lat = argv[++i];
        else if (a == "--width" && i + 1 < argc) width = std::atoi(argv[++i]);
        else if (a == "--height" && i + 1 < argc) height = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--device_id" && i + 1 < argc) device_id = std::atoi(argv[++i]);
        else if (a == "--tp" && i + 1 < argc) tp = std::atoi(argv[++i]);
        else if (a == "--sp" && i + 1 < argc) sp = std::atoi(argv[++i]);
        else if (a == "--vae_halo" && i + 1 < argc) vae_halo = std::atoi(argv[++i]);
        else if (a == "--repeat" && i + 1 < argc) repeat = std::atoi(argv[++i]);
        else if (a == "--baseline") baseline = true;
        else if (a == "--cache" && i + 1 < argc) cache_stride = std::atoi(argv[++i]);
        else if (a == "-h" || a == "--help") {
            printf("Usage: %s --model_dir DIR --prompt TEXT [--width 1024] [--height 1024] "
                   "[--steps 40] [--seed 42] [--tp 1|2|4] [--sp 1|2|4|8] [--vae_halo 6] [--baseline] [--repeat 1] [--save_latent FILE] --out FILE.png\n", argv[0]);
            return 0;
        }
    }
    if (baseline || tp < 1) tp = 1;
    if (baseline || sp < 1) sp = 1;
    if (sp > 1) {
        if (sp != 2 && sp != 4 && sp != 8) {
            fprintf(stderr, "[qimg21] --sp must be 1, 2, 4, or 8 (got %d)\n", sp);
            return 1;
        }
        tp = 1;
    }
    const int n_ranks = (sp > 1) ? sp : tp;

    width  = (width  / 32) * 32;
    height = (height / 32) * 32;
    const int lat_H = height / 16;
    const int lat_W = width  / 16;
    const int S_img = lat_H * lat_W;

    if (!cp_cann_load_symbols()) {
        fprintf(stderr, "[qimg21] failed loading CANN symbols\n");
        return 1;
    }
    aclInit(nullptr);
    if (aclrtSetDevice(device_id) != ACL_SUCCESS) return 1;
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) return 1;

    if (!qimg21::Qimg21AivRuntime::for_device(device_id).ensure_loaded(device_id)) {
        fprintf(stderr, "[qimg21] failed loading custom AIV kernels\n");
        return 1;
    }

    std::vector<int32_t> rank_devs(n_ranks);
    for (int r = 0; r < n_ranks; ++r) rank_devs[r] = device_id + r;
    std::vector<HcclComm> rank_comms(n_ranks, nullptr);
    if (n_ranks > 1) {
        if (HcclCommInitAll(n_ranks, rank_devs.data(), rank_comms.data()) != HCCL_SUCCESS) {
            fprintf(stderr, "[qimg21] HcclCommInitAll(%d) failed\n", n_ranks);
            return 1;
        }
    }

    struct TextResources {
        aclrtStream stream = nullptr;
        void *ws = nullptr;
        size_t cap = 0;
        void release() {
            qwen_cann::free_dev_ptr(ws);
            if (stream) aclrtDestroyStream(stream);
            stream = nullptr;
        }
        ~TextResources() { release(); }
    } text;
    qimg21::Qwen3VLTextEncoder te;
    qimg21::QwenImage21VAE vae;

    struct RankWorker {
        int dev = 0;
        aclrtStream stream = nullptr;
        void *ws = nullptr;
        size_t ws_cap = 0;
        std::unique_ptr<qimg21::QwenImage21DiT> dit;
        std::unique_ptr<qimg21::QwenImage21VAE> vae;
        void *txt_dev = nullptr;
        size_t txt_cap = 0;
        void *lat_dev = nullptr, *lat_f32_dev = nullptr, *pred_dev = nullptr;
        void *lat_loc_dev = nullptr, *lat_loc_f32_dev = nullptr, *pred_loc_dev = nullptr, *lat_gather_f32_dev = nullptr;
        size_t sp_loc_cap = 0;
    };
    std::vector<RankWorker> workers(n_ranks);
    workers[0].dev = device_id;
    workers[0].stream = stream;
    if (!qwen_cann::ensure_workspace(workers[0].ws, workers[0].ws_cap, 2048ULL << 20)) return 1;
    workers[0].dit = std::make_unique<qimg21::QwenImage21DiT>();
    const size_t lat_elems = static_cast<size_t>(S_img) * 64;

    auto t_load0 = std::chrono::high_resolution_clock::now();
    // A separate stream and workspace let the text encoder load while
    // the ranks prepare the VAE and DiT. encode_prompt synchronizes its
    // stream before the first DiT step reads the encoded prompt.
    std::future<bool> text_ready;
    if (n_ranks > 1 && aclrtCreateStream(&text.stream) == ACL_SUCCESS) {
        text_ready = std::async(std::launch::async, [&]() {
            if (aclrtSetDevice(device_id) != ACL_SUCCESS) return false;
            return te.init(model_dir, text.stream, text.ws, text.cap);
        });
    } else if (!te.init(model_dir, stream, workers[0].ws, workers[0].ws_cap)) {
        return 1;
    }
    if (!vae.init(model_dir, stream, workers[0].ws, workers[0].ws_cap, device_id, false)) return 1;

    bool init_ok = true;
    if (n_ranks == 1) {
        init_ok = workers[0].dit->init(model_dir, baseline, stream, workers[0].ws, workers[0].ws_cap, device_id, 0, 1, nullptr, 0, 1);
        g_cann.aclrtMalloc(&workers[0].lat_dev,     lat_elems * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST);
        g_cann.aclrtMalloc(&workers[0].lat_f32_dev, lat_elems * sizeof(float),    ACL_MEM_MALLOC_HUGE_FIRST);
        g_cann.aclrtMalloc(&workers[0].pred_dev,    lat_elems * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST);
    } else {
        std::vector<std::thread> ths;
        qimg21::WeightLoadBarrier loading(n_ranks);
        std::vector<int> oks(n_ranks, 0);
        for (int r = 0; r < n_ranks; ++r) {
            ths.emplace_back([&, r]() {
                struct CancelOnFailure {
                    qimg21::WeightLoadBarrier &group;
                    int &ok;
                    ~CancelOnFailure() { if (!ok) group.cancel(); }
                } guard{loading, oks[r]};
                const int d = rank_devs[r];
                if (g_cann.aclrtSetDevice(d) != ACL_SUCCESS) return;
                if (!qimg21::Qimg21AivRuntime::for_device(d).ensure_loaded(d)) return;
                if (r > 0) {
                    workers[r].dev = d;
                    if (aclrtCreateStream(&workers[r].stream) != ACL_SUCCESS) return;
                    if (!qwen_cann::ensure_workspace(workers[r].ws, workers[r].ws_cap, 1024ULL << 20)) return;
                    workers[r].dit = std::make_unique<qimg21::QwenImage21DiT>();
                    if (vae_halo > 0) {
                        workers[r].vae = std::make_unique<qimg21::QwenImage21VAE>();
                        if (!workers[r].vae->init(model_dir, workers[r].stream, workers[r].ws, workers[r].ws_cap, d, /*up_only=*/true)) return;
                    }
                }
                const int tp_r = (sp > 1) ? 0 : r;
                const int sp_r = (sp > 1) ? r : 0;
                if (!workers[r].dit->init(model_dir, false, workers[r].stream, workers[r].ws, workers[r].ws_cap,
                                          d, tp_r, tp, rank_comms[r], sp_r, sp, &loading)) return;
                g_cann.aclrtMalloc(&workers[r].lat_dev,     lat_elems * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST);
                if (sp <= 1) {
                    g_cann.aclrtMalloc(&workers[r].lat_f32_dev, lat_elems * sizeof(float),    ACL_MEM_MALLOC_HUGE_FIRST);
                    g_cann.aclrtMalloc(&workers[r].pred_dev,    lat_elems * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST);
                }
                oks[r] = 1;
            });
        }
        for (auto &th : ths) th.join();
        g_cann.aclrtSetDevice(device_id);
        for (int ok : oks) if (!ok) init_ok = false;
    }
    if (text_ready.valid() && !text_ready.get()) return 1;
    if (!init_ok) return 1;
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_load0).count();
    fprintf(stderr, "[qimg21] all 3 models ready in %.1f ms (%s, tp=%d sp=%d)\n", load_ms, baseline ? "BASELINE" : "OPTIMIZED", tp, sp);

    void *lat_dev = workers[0].lat_dev, *lat_f32_dev = workers[0].lat_f32_dev, *pred_dev = workers[0].pred_dev;
    qimg21::QwenImage21DiT &dit = *workers[0].dit;

    auto sigmas = build_flowmatch_sigmas(model_dir, steps, S_img);

    std::vector<float> lat_f32(lat_elems);
    std::vector<uint16_t> lat_f16(lat_elems), pred_f16(lat_elems);
    std::vector<uint8_t> rgb;

    for (int rep = 0; rep < repeat; ++rep) {
        // Deterministic Gaussian noise N(0, 1) from seed
        std::mt19937 rng(static_cast<uint32_t>(seed));
        std::normal_distribution<float> norm(0.0f, 1.0f);
        for (size_t i = 0; i < lat_elems; ++i) lat_f32[i] = norm(rng);

        auto t_e2e0 = std::chrono::high_resolution_clock::now();

        // 1. Text encode (on device 0)
        g_cann.aclrtSetDevice(device_id);
        void *txt_dev = nullptr;
        int L_txt = 0;
        double te_ms = 0.0;
        if (!te.encode_prompt(prompt, txt_dev, L_txt, te_ms)) return 1;

        // 2. Prepare DiT (txt_in + 3D RoPE + mask)
        auto t_dit0 = std::chrono::high_resolution_clock::now();
        double step0_ms = 0.0, steady_ms = 0.0;

        if (n_ranks == 1) {
            if (!dit.prepare_generation(txt_dev, L_txt, lat_H, lat_W)) return 1;
            if (baseline) {
                for (int i = 0; i < steps; ++i) {
                    auto ts0 = std::chrono::high_resolution_clock::now();
                    __fp16 *lp = reinterpret_cast<__fp16 *>(lat_f16.data());
                    for (size_t k = 0; k < lat_elems; ++k) lp[k] = static_cast<__fp16>(lat_f32[k]);
                    g_cann.aclrtMemcpyAsync(lat_dev, lat_elems * sizeof(uint16_t),
                                            lat_f16.data(), lat_elems * sizeof(uint16_t),
                                            ACL_MEMCPY_HOST_TO_DEVICE, stream);
                    if (!dit.forward_step(lat_dev, sigmas[i], i, pred_dev)) return 1;
                    g_cann.aclrtSynchronizeStream(stream);
                    g_cann.aclrtMemcpy(pred_f16.data(), lat_elems * sizeof(uint16_t),
                                       pred_dev, lat_elems * sizeof(uint16_t),
                                       ACL_MEMCPY_DEVICE_TO_HOST);
                    const float dt = sigmas[i + 1] - sigmas[i];
                    const __fp16 *pp = reinterpret_cast<const __fp16 *>(pred_f16.data());
                    for (size_t k = 0; k < lat_elems; ++k) lat_f32[k] += dt * static_cast<float>(pp[k]);
                    double sms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - ts0).count();
                    if (i == 0) step0_ms = sms;
                    else steady_ms += sms;
                }
            } else {
                if (rep == 0) { if (!dit.prepare_sigmas(sigmas)) return 1; }
                __fp16 *lp = reinterpret_cast<__fp16 *>(lat_f16.data());
                for (size_t k = 0; k < lat_elems; ++k) lp[k] = static_cast<__fp16>(lat_f32[k]);
                g_cann.aclrtMemcpyAsync(lat_f32_dev, lat_elems * sizeof(float), lat_f32.data(), lat_elems * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE, stream);
                g_cann.aclrtMemcpyAsync(lat_dev, lat_elems * sizeof(uint16_t), lat_f16.data(), lat_elems * sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE, stream);
                auto &aiv = qimg21::Qimg21AivRuntime::for_device(device_id);
                auto ts0 = std::chrono::high_resolution_clock::now();
                if (!dit.forward_step_async(lat_dev, 0, pred_dev)) return 1;
                aiv.launch_euler_step_f16(stream, lat_f32_dev, pred_dev, lat_dev, static_cast<int64_t>(lat_elems), sigmas[1] - sigmas[0]);
                g_cann.aclrtSynchronizeStream(stream);
                step0_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - ts0).count();
                auto ts1 = std::chrono::high_resolution_clock::now();
                for (int i = 1; i < steps; ++i) {
                    bool skip = (cache_stride > 1 && steps >= 16 && i >= 4 && i < steps - 4 && ((i - 4) % cache_stride != 0));
                    if (!skip) {
                        if (!dit.forward_step_async(lat_dev, i, pred_dev)) return 1;
                    }
                    aiv.launch_euler_step_f16(stream, lat_f32_dev, pred_dev, lat_dev, static_cast<int64_t>(lat_elems), sigmas[i + 1] - sigmas[i]);
                }
                g_cann.aclrtSynchronizeStream(stream);
                steady_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - ts1).count();
                g_cann.aclrtMemcpy(lat_f32.data(), lat_elems * sizeof(float), lat_f32_dev, lat_elems * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
            }
        } else if (sp > 1) {
            // Multi-card Ulysses SP=2/4/8 lockstep denoising with INT8 All-to-All + Prefix KV + AclGraph!
            const size_t txt_bytes = static_cast<size_t>(L_txt) * 4096 * sizeof(uint16_t);
            std::vector<uint16_t> txt_host(static_cast<size_t>(L_txt) * 4096);
            g_cann.aclrtMemcpy(txt_host.data(), txt_bytes, txt_dev, txt_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
            __fp16 *lp = reinterpret_cast<__fp16 *>(lat_f16.data());
            for (size_t k = 0; k < lat_elems; ++k) lp[k] = static_cast<__fp16>(lat_f32[k]);

            std::vector<std::thread> ths;
            std::vector<int> oks(sp, 0);
            for (int r = 0; r < sp; ++r) {
                ths.emplace_back([&, r]() {
                    auto &w = workers[r];
                    g_cann.aclrtSetDevice(w.dev);
                    void *tdev = (r == 0) ? txt_dev : w.txt_dev;
                    if (r > 0) {
                        if (w.txt_cap < txt_bytes) {
                            qwen_cann::free_dev_ptr(w.txt_dev);
                            g_cann.aclrtMalloc(&w.txt_dev, txt_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
                            w.txt_cap = txt_bytes;
                        }
                        tdev = w.txt_dev;
                        g_cann.aclrtMemcpyAsync(tdev, txt_bytes, txt_host.data(), txt_bytes, ACL_MEMCPY_HOST_TO_DEVICE, w.stream);
                    }
                    if (!w.dit->prepare_generation(tdev, L_txt, lat_H, lat_W)) return;
                    if (rep == 0) { if (!w.dit->prepare_sigmas(sigmas)) return; }

                    const int SL_img = w.dit->sp_sl_img();
                    const size_t loc_elems = static_cast<size_t>(SL_img) * 64;
                    if (w.sp_loc_cap < loc_elems) {
                        qwen_cann::free_dev_ptr(w.lat_loc_dev);
                        qwen_cann::free_dev_ptr(w.lat_loc_f32_dev);
                        qwen_cann::free_dev_ptr(w.pred_loc_dev);
                        qwen_cann::free_dev_ptr(w.lat_gather_f32_dev);
                        g_cann.aclrtMalloc(&w.lat_loc_dev,        loc_elems * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST);
                        g_cann.aclrtMalloc(&w.lat_loc_f32_dev,    loc_elems * sizeof(float),    ACL_MEM_MALLOC_HUGE_FIRST);
                        g_cann.aclrtMalloc(&w.pred_loc_dev,       loc_elems * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST);
                        g_cann.aclrtMalloc(&w.lat_gather_f32_dev, static_cast<size_t>(sp) * loc_elems * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
                        w.sp_loc_cap = loc_elems;
                    }

                    // Upload full FP16 latents for Step 0, and local FP32 slice for Euler updates!
                    g_cann.aclrtMemcpyAsync(w.lat_dev, lat_elems * sizeof(uint16_t), lat_f16.data(), lat_elems * sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE, w.stream);
                    std::vector<float> loc_f32(loc_elems, 0.0f);
                    const int img0 = r * SL_img;
                    const int img1 = std::min(S_img, img0 + SL_img);
                    if (img0 < img1) {
                        std::memcpy(loc_f32.data(), lat_f32.data() + static_cast<size_t>(img0) * 64,
                                    static_cast<size_t>(img1 - img0) * 64 * sizeof(float));
                    }
                    g_cann.aclrtMemcpyAsync(w.lat_loc_f32_dev, loc_elems * sizeof(float), loc_f32.data(), loc_elems * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE, w.stream);

                    auto &aiv = qimg21::Qimg21AivRuntime::for_device(w.dev);
                    auto ts0 = std::chrono::high_resolution_clock::now();
                    if (!w.dit->forward_step_async(w.lat_dev, 0, w.pred_loc_dev)) return;
                    aiv.launch_euler_step_f16(w.stream, w.lat_loc_f32_dev, w.pred_loc_dev, w.lat_loc_dev, static_cast<int64_t>(loc_elems), sigmas[1] - sigmas[0]);
                    g_cann.aclrtSynchronizeStream(w.stream);
                    double s0 = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - ts0).count();

                    auto ts1 = std::chrono::high_resolution_clock::now();
                    for (int i = 1; i < steps; ++i) {
                        bool skip = (cache_stride > 1 && steps >= 16 && i >= 4 && i < steps - 4 && ((i - 4) % cache_stride != 0));
                        if (!skip) {
                            if (!w.dit->forward_step_async(w.lat_loc_dev, i, w.pred_loc_dev)) return;
                        }
                        aiv.launch_euler_step_f16(w.stream, w.lat_loc_f32_dev, w.pred_loc_dev, w.lat_loc_dev, static_cast<int64_t>(loc_elems), sigmas[i + 1] - sigmas[i]);
                    }
                    // Single final AllGather of FP32 denoised latents (1 MB total!)
                    HcclAllGather(w.lat_loc_f32_dev, w.lat_gather_f32_dev, loc_elems,
                                  HCCL_DATA_TYPE_FP32, rank_comms[r], w.stream);
                    g_cann.aclrtSynchronizeStream(w.stream);
                    double st = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - ts1).count();
                    if (r == 0) {
                        step0_ms = s0;
                        steady_ms = st;
                        g_cann.aclrtMemcpy(lat_f32.data(), lat_elems * sizeof(float), w.lat_gather_f32_dev, lat_elems * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
                    }
                    oks[r] = 1;
                });
            }
            for (auto &th : ths) th.join();
            g_cann.aclrtSetDevice(device_id);
            for (int ok : oks) if (!ok) return 1;
        } else {
            // Multi-card TP=2/4 lockstep denoising with AclGraph + HcclAllReduce!
            const size_t txt_bytes = static_cast<size_t>(L_txt) * 4096 * sizeof(uint16_t);
            std::vector<uint16_t> txt_host(static_cast<size_t>(L_txt) * 4096);
            g_cann.aclrtMemcpy(txt_host.data(), txt_bytes, txt_dev, txt_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
            __fp16 *lp = reinterpret_cast<__fp16 *>(lat_f16.data());
            for (size_t k = 0; k < lat_elems; ++k) lp[k] = static_cast<__fp16>(lat_f32[k]);

            std::vector<std::thread> ths;
            std::vector<int> oks(tp, 0);
            for (int r = 0; r < tp; ++r) {
                ths.emplace_back([&, r]() {
                    auto &w = workers[r];
                    g_cann.aclrtSetDevice(w.dev);
                    void *tdev = (r == 0) ? txt_dev : w.txt_dev;
                    if (r > 0) {
                        if (w.txt_cap < txt_bytes) {
                            qwen_cann::free_dev_ptr(w.txt_dev);
                            g_cann.aclrtMalloc(&w.txt_dev, txt_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
                            w.txt_cap = txt_bytes;
                        }
                        tdev = w.txt_dev;
                        g_cann.aclrtMemcpyAsync(tdev, txt_bytes, txt_host.data(), txt_bytes, ACL_MEMCPY_HOST_TO_DEVICE, w.stream);
                    }
                    if (!w.dit->prepare_generation(tdev, L_txt, lat_H, lat_W)) return;
                    if (rep == 0) { if (!w.dit->prepare_sigmas(sigmas)) return; }
                    g_cann.aclrtMemcpyAsync(w.lat_f32_dev, lat_elems * sizeof(float), lat_f32.data(), lat_elems * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE, w.stream);
                    g_cann.aclrtMemcpyAsync(w.lat_dev, lat_elems * sizeof(uint16_t), lat_f16.data(), lat_elems * sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE, w.stream);
                    auto &aiv = qimg21::Qimg21AivRuntime::for_device(w.dev);
                    auto ts0 = std::chrono::high_resolution_clock::now();
                    if (!w.dit->forward_step_async(w.lat_dev, 0, w.pred_dev)) return;
                    aiv.launch_euler_step_f16(w.stream, w.lat_f32_dev, w.pred_dev, w.lat_dev, static_cast<int64_t>(lat_elems), sigmas[1] - sigmas[0]);
                    g_cann.aclrtSynchronizeStream(w.stream);
                    double s0 = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - ts0).count();
                    auto ts1 = std::chrono::high_resolution_clock::now();
                    for (int i = 1; i < steps; ++i) {
                        bool skip = (cache_stride > 1 && steps >= 16 && i >= 4 && i < steps - 4 && ((i - 4) % cache_stride != 0));
                        if (!skip) {
                            if (!w.dit->forward_step_async(w.lat_dev, i, w.pred_dev)) return;
                        }
                        aiv.launch_euler_step_f16(w.stream, w.lat_f32_dev, w.pred_dev, w.lat_dev, static_cast<int64_t>(lat_elems), sigmas[i + 1] - sigmas[i]);
                    }
                    g_cann.aclrtSynchronizeStream(w.stream);
                    double st = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - ts1).count();
                    if (r == 0) {
                        step0_ms = s0;
                        steady_ms = st;
                        g_cann.aclrtMemcpy(lat_f32.data(), lat_elems * sizeof(float), w.lat_f32_dev, lat_elems * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
                    }
                    oks[r] = 1;
                });
            }
            for (auto &th : ths) th.join();
            g_cann.aclrtSetDevice(device_id);
            for (int ok : oks) if (!ok) return 1;
        }
        double dit_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_dit0).count();

        // 3. VAE decode (parallel spatial-strip across all n_ranks when n_ranks > 1 && vae_halo > 0!)
        double vae_ms = 0.0;
        if (n_ranks > 1 && vae_halo > 0) {
            auto t_vae0 = std::chrono::high_resolution_clock::now();
            rgb.resize(static_cast<size_t>(height) * width * 3);
            std::vector<std::thread> vths;
            std::vector<int> voks(n_ranks, 0);
            for (int r = 0; r < n_ranks; ++r) {
                vths.emplace_back([&, r]() {
                    auto &w = workers[r];
                    g_cann.aclrtSetDevice(w.dev);
                    qimg21::QwenImage21VAE &rv = (r == 0) ? vae : *w.vae;
                    if (!rv.ensure_mid_bcast_buf(lat_H, lat_W)) return;
                    if (r == 0) {
                        if (!rv.encode_mid_async(lat_f32, lat_H, lat_W)) return;
                    }
                    HcclBroadcast(rv.mid_bcast_dev(), static_cast<uint64_t>(1152) * lat_H * lat_W,
                                  HCCL_DATA_TYPE_FP16, 0, rank_comms[r], w.stream);
                    const int yc0 = (r * lat_H) / n_ranks;
                    const int yc1 = ((r + 1) * lat_H) / n_ranks;
                    if (!rv.decode_up_strip_to_rgb(lat_H, lat_W, yc0, yc1, vae_halo, rgb.data())) return;
                    voks[r] = 1;
                });
            }
            for (auto &th : vths) th.join();
            g_cann.aclrtSetDevice(device_id);
            for (int ok : voks) if (!ok) return 1;
            vae_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_vae0).count();
            fprintf(stderr, "[qimg21_vae] parallel %dx strip decoded [%d x %d] (halo=%d) -> [%d x %d] RGB in %.1f ms\n",
                    n_ranks, lat_H, lat_W, vae_halo, height, width, vae_ms);
        } else {
            if (!vae.decode_to_rgb(lat_f32, lat_H, lat_W, rgb, vae_ms)) return 1;
        }

        double e2e_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_e2e0).count();
        double avg_steady = (steps > 1) ? (steady_ms / (steps - 1)) : step0_ms;

        // Compute image stats (verify non-black, non-NaN)
        double mean_px = 0.0, var_px = 0.0;
        for (auto v : rgb) mean_px += v;
        mean_px /= static_cast<double>(rgb.size());
        for (auto v : rgb) { double d = v - mean_px; var_px += d * d; }
        double std_px = std::sqrt(var_px / static_cast<double>(rgb.size()));

        printf("[qimg21] run %d/%d (%s tp=%d sp=%d) %dx%d %d-step: e2e=%.1f ms (%.3f s) | te=%.1f ms | dit=%.1f ms (step0=%.1f ms, steady=%.1f ms/step) | vae=%.1f ms | px_mean=%.1f px_std=%.1f\n",
               rep + 1, repeat, baseline ? "BASELINE" : "OPTIMIZED", tp, sp, width, height, steps,
               e2e_ms, e2e_ms / 1000.0, te_ms, dit_ms, step0_ms, avg_steady, vae_ms, mean_px, std_px);
    }

    if (!save_lat.empty()) {
        std::ofstream ofs(save_lat, std::ios::binary);
        ofs.write(reinterpret_cast<const char *>(lat_f32.data()), lat_f32.size() * sizeof(float));
        fprintf(stderr, "[qimg21] saved raw final latents (%zu floats) to %s\n", lat_f32.size(), save_lat.c_str());
    }
    if (stbi_write_png(out_path.c_str(), width, height, 3, rgb.data(), width * 3)) {
        fprintf(stderr, "[qimg21] saved PNG to %s\n", out_path.c_str());
    } else {
        fprintf(stderr, "[qimg21] FAILED writing PNG to %s\n", out_path.c_str());
    }

    for (int r = 0; r < n_ranks; ++r) {
        g_cann.aclrtSetDevice(workers[r].dev);
        if (workers[r].dit) workers[r].dit->release();
        if (workers[r].vae) workers[r].vae->release();
        qwen_cann::free_dev_ptr(workers[r].lat_dev);
        qwen_cann::free_dev_ptr(workers[r].lat_f32_dev);
        qwen_cann::free_dev_ptr(workers[r].pred_dev);
        qwen_cann::free_dev_ptr(workers[r].lat_loc_dev);
        qwen_cann::free_dev_ptr(workers[r].lat_loc_f32_dev);
        qwen_cann::free_dev_ptr(workers[r].pred_loc_dev);
        qwen_cann::free_dev_ptr(workers[r].lat_gather_f32_dev);
        qwen_cann::free_dev_ptr(workers[r].txt_dev);
        if (r > 0) {
            qwen_cann::free_dev_ptr(workers[r].ws);
            aclrtDestroyStream(workers[r].stream);
        }
    }
    g_cann.aclrtSetDevice(device_id);
    qwen_cann::free_dev_ptr(workers[0].ws);
    te.release(); vae.release();
    text.release();
    for (int r = 0; r < n_ranks; ++r) if (rank_comms[r]) HcclCommDestroy(rank_comms[r]);
    aclrtDestroyStream(stream);
    aclFinalize();
    return 0;
}
