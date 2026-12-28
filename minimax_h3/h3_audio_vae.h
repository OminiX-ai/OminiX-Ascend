#pragma once
// =============================================================================
// MiniMax-H3 AudioVAE: Native CANN 9.3 BigVGAN 32 kHz Stereo Decoder
// Uses aclnnConvolution (1D via [B, C, 1, L] 2D conv!) + 48-core AIV
// h3_audio_snakebeta_f16 & h3_audio_edge_pad_f16 + AclGraph capture/replay!
// Loads real /data/models/MiniMax-H3/audio_vae/diffusion_pytorch_model.safetensors
// with exact FP32 weight-norm folding & Kaiser-sinc anti-alias filters.
// =============================================================================

#include "../qwen_common/qwen_cann_nz_ops.h"
#include "../qwen_image21/safetensors_loader.h"
#include "../qwen_tts/cp_cann_symbols.h"

#include <acl/acl.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace h3 {

struct AudioConv1d {
    void *w_dev = nullptr; // [C_out, C_in_or_1, 1, K] F16 (transposed: [C_in, C_out, 1, K])
    void *b_dev = nullptr; // [C_out] F16 (optional)
    int c_in = 0, c_out = 0, k = 1, stride = 1, pad = 0, dil = 1, groups = 1;
    bool transposed = false;

    void release() {
        qwen_cann::free_dev_ptr(w_dev);
        qwen_cann::free_dev_ptr(b_dev);
    }
};

struct AudioAct1d {
    void *alpha_f32 = nullptr;     // [C] F32 pre-exp'd
    void *inv_beta_f32 = nullptr;  // [C] F32 = 1 / (exp(beta) + 1e-9)
    AudioConv1d up_conv;           // depthwise transposed stride=2, k=uk (filter * 2.0)
    AudioConv1d down_conv;         // depthwise conv stride=2, k=dk
    int up_pad = 0, up_pad_left = 0, up_pad_right = 0;
    int down_pad_left = 0, down_pad_right = 0;
    int channels = 0;

    void release() {
        qwen_cann::free_dev_ptr(alpha_f32);
        qwen_cann::free_dev_ptr(inv_beta_f32);
        up_conv.release();
        down_conv.release();
    }
};

struct AudioAmpBlock {
    std::vector<AudioConv1d> convs1;
    std::vector<AudioConv1d> convs2;
    std::vector<AudioAct1d>  acts;

    void release() {
        for (auto &c : convs1) c.release();
        for (auto &c : convs2) c.release();
        for (auto &a : acts) a.release();
        convs1.clear(); convs2.clear(); acts.clear();
    }
};

inline bool write_wav_stereo_pcm16(const std::string &path, const float *ch0, const float *ch1,
                                   size_t n_samples, uint32_t sample_rate = 32000) {
    FILE *fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    std::vector<int16_t> pcm(n_samples * 2);
    for (size_t i = 0; i < n_samples; ++i) {
        auto q = [](float v) -> int16_t {
            if (v > 1.0f) v = 1.0f;
            if (v < -1.0f) v = -1.0f;
            return static_cast<int16_t>(std::lrintf(v * 32767.0f));
        };
        pcm[2 * i + 0] = q(ch0[i]);
        pcm[2 * i + 1] = q(ch1[i]);
    }
    uint32_t data_bytes = static_cast<uint32_t>(pcm.size() * 2);
    uint32_t riff_size = 36 + data_bytes;
    uint32_t fmt_sz = 16, byte_rate = sample_rate * 4;
    uint16_t audio_fmt = 1, num_ch = 2, block_align = 4, bits_ps = 16;
    std::fwrite("RIFF", 1, 4, fp); std::fwrite(&riff_size, 4, 1, fp);
    std::fwrite("WAVEfmt ", 1, 8, fp); std::fwrite(&fmt_sz, 4, 1, fp);
    std::fwrite(&audio_fmt, 2, 1, fp); std::fwrite(&num_ch, 2, 1, fp);
    std::fwrite(&sample_rate, 4, 1, fp); std::fwrite(&byte_rate, 4, 1, fp);
    std::fwrite(&block_align, 2, 1, fp); std::fwrite(&bits_ps, 2, 1, fp);
    std::fwrite("data", 1, 4, fp); std::fwrite(&data_bytes, 4, 1, fp);
    std::fwrite(pcm.data(), 2, pcm.size(), fp);
    const bool ok = !std::ferror(fp);
    return std::fclose(fp) == 0 && ok;
}

} // namespace h3
