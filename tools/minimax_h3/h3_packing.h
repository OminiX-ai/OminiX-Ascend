#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace h3 {

static constexpr int FPS = 24;
static constexpr int FRAMES_PER_CHUNK = 17;
static constexpr int LATENTS_PER_CHUNK = 5;
static constexpr int AUDIO_LATENTS_PER_SEC = 40;
static constexpr int AUDIO_CHANNELS = 2;
static constexpr int TAG_VIDEO = 0;
static constexpr int TAG_TEXT  = 1;
static constexpr int TAG_AUDIO = 2;
static constexpr int MODALITY_NUM = 3;

static constexpr double ROPE_FRAME_RESCALE = 5.0 / 3.0;
static constexpr double ROPE_FRAMES_PER_LATENT[5] = {1.0, 4.0, 4.0, 4.0, 4.0};
static constexpr double ROPE_SPATIAL_SCALE = 32.0;

inline int align_num_frames(int num_frames) {
    if (num_frames < 1) num_frames = 1;
    while (num_frames % FRAMES_PER_CHUNK != LATENTS_PER_CHUNK) ++num_frames;
    return num_frames;
}

inline int video_latent_num_frames(int num_frames) {
    return (num_frames - LATENTS_PER_CHUNK) / FRAMES_PER_CHUNK * LATENTS_PER_CHUNK + 2;
}

inline int audio_latent_num_frames(int num_frames) {
    return static_cast<int>(std::llround(static_cast<double>(num_frames) / FPS * AUDIO_LATENTS_PER_SEC));
}

struct PackedSequence {
    int seq_len = 0;
    int num_text = 0;
    int num_cond_video = 0;
    int num_audio = 0;
    int num_target_video = 0;
    int condition_start = 0;
    int audio_start = 0;
    int video_start = 0;
    int rows_per_frame = 0;
    int num_latent_frames = 0;
    int latent_h = 0;
    int latent_w = 0;
    int num_audio_latents = 0;
    std::vector<float> position_ids; // [seq_len * 3]
    std::vector<int32_t> token_tags; // [seq_len]

    static PackedSequence build(int num_text_tokens, int lf, int lh, int lw, int la, int ph = 2, int pw = 2) {
        PackedSequence p;
        p.num_text = num_text_tokens;
        p.num_latent_frames = lf;
        p.latent_h = lh;
        p.latent_w = lw;
        p.num_audio_latents = la;
        p.rows_per_frame = (lh / ph) * (lw / pw);
        p.num_cond_video = 0;
        p.num_audio = la * AUDIO_CHANNELS;
        p.num_target_video = lf * p.rows_per_frame;
        p.condition_start = p.num_text;
        p.audio_start = p.condition_start + p.num_cond_video;
        p.video_start = p.audio_start + p.num_audio;
        p.seq_len = p.video_start + p.num_target_video;

        std::vector<double> pos(static_cast<size_t>(p.seq_len) * 3, 0.0);
        for (int i = 0; i < p.num_text; ++i) pos[i * 3] = static_cast<double>(i);

        double sqrt_area = std::sqrt(static_cast<double>(lh * lw));
        auto spatial_grid = [&](int dim, int patch) {
            int n = dim / patch;
            double ratio = static_cast<double>(dim) / sqrt_area;
            double left = (1.0 - ratio) / 2.0;
            double step = ratio / static_cast<double>(n);
            std::vector<double> g(n);
            for (int i = 0; i < n; ++i) g[i] = (left + i * step) * ROPE_SPATIAL_SCALE;
            return g;
        };
        auto hg = spatial_grid(lh, ph);
        auto wg = spatial_grid(lw, pw);
        double w_left = wg.front(), w_right = wg.back();

        for (int ch = 0; ch < AUDIO_CHANNELS; ++ch) {
            double wv = (ch == 0) ? w_left : w_right;
            for (int a = 0; a < la; ++a) {
                int row = p.audio_start + ch * la + a;
                pos[row * 3 + 0] = static_cast<double>(p.num_text + a);
                pos[row * 3 + 1] = 0.0;
                pos[row * 3 + 2] = wv;
            }
        }

        double acc = 0.0;
        for (int f = 0; f < lf; ++f) {
            double tv = static_cast<double>(p.num_text) + acc;
            int lo = p.video_start + f * p.rows_per_frame;
            int r = 0;
            for (double hv : hg) {
                for (double wv : wg) {
                    int o = (lo + r) * 3;
                    pos[o + 0] = tv;
                    pos[o + 1] = hv;
                    pos[o + 2] = wv;
                    ++r;
                }
            }
            if (f + 1 < lf) acc += ROPE_FRAME_RESCALE * ROPE_FRAMES_PER_LATENT[f % 5];
        }

        p.position_ids.resize(pos.size());
        for (size_t i = 0; i < pos.size(); ++i) p.position_ids[i] = static_cast<float>(pos[i]);

        p.token_tags.assign(p.seq_len, TAG_VIDEO);
        for (int i = 0; i < p.num_text; ++i) p.token_tags[i] = TAG_TEXT;
        for (int i = p.audio_start; i < p.video_start; ++i) p.token_tags[i] = TAG_AUDIO;
        return p;
    }

    // Build [seq_pad, 96] split-half cos/sin tables (inv_freq_len=16, theta=10000.0)
    void build_rope(int seq_pad, std::vector<float> &cos_out, std::vector<float> &sin_out,
                    int inv_freq_len = 16, double theta = 10000.0) const {
        const int half_rot = 3 * inv_freq_len; // 48
        const int rot_dim  = 2 * half_rot;     // 96
        cos_out.assign(static_cast<size_t>(seq_pad) * rot_dim, 1.0f);
        sin_out.assign(static_cast<size_t>(seq_pad) * rot_dim, 0.0f);
        std::vector<float> inv_f(inv_freq_len);
        for (int i = 0; i < inv_freq_len; ++i) {
            inv_f[i] = static_cast<float>(1.0 / std::pow(theta, static_cast<double>(2 * i) / (2 * inv_freq_len)));
        }
        for (int s = 0; s < seq_len; ++s) {
            float *cp = &cos_out[static_cast<size_t>(s) * rot_dim];
            float *sp = &sin_out[static_cast<size_t>(s) * rot_dim];
            for (int axis = 0; axis < 3; ++axis) {
                float pv = position_ids[static_cast<size_t>(s) * 3 + axis];
                for (int i = 0; i < inv_freq_len; ++i) {
                    float a = pv * inv_f[i];
                    float c = std::cos(a), sn = std::sin(a);
                    int k = axis * inv_freq_len + i;
                    cp[k] = c; cp[k + half_rot] = c;
                    sp[k] = sn; sp[k + half_rot] = sn;
                }
            }
        }
    }

    void build_step_adaln_indices(int video_t_idx, int audio_t_idx, int seq_pad,
                                  std::vector<int32_t> &t_idx, std::vector<int32_t> &adaln_idx) const {
        t_idx.assign(seq_pad, 0);
        adaln_idx.assign(seq_pad, 0);
        for (int i = 0; i < seq_len; ++i) {
            int ti = (i >= audio_start && i < video_start) ? audio_t_idx : video_t_idx;
            t_idx[i] = ti;
            adaln_idx[i] = ti * MODALITY_NUM + std::max(0, token_tags[i]);
        }
    }
};

// Temporal-Anchored Sol-Attn routing boost matrix [nb_q, nb_k]:
//   +4e4 prefix sinks -> +3e4 self frame -> +2.5e4 5-latent seam bridge -> +2e4 Frame-0 -> +1.5e4 +/-1 neighbors
//   AND -1e9 on partial trailing block (if S % bk != 0) so unmasked FIAv2 ONLY sees full 64-token valid blocks!
inline std::vector<float> build_sol_boost(int S, int prefix, int nb_q, int nb_k, int bq, int bk, bool temporal_anchor = true) {
    const int sink_blocks = (prefix + bk - 1) / bk;
    const bool partial_last = (S % bk) != 0;
    std::vector<float> bm(static_cast<size_t>(nb_q) * nb_k, 0.0f);
    std::vector<std::pair<int, int>> blk_frames(nb_k);
    for (int bi = 0; bi < nb_k; ++bi) {
        if (bi < sink_blocks) {
            blk_frames[bi] = {-1, -1};
        } else {
            int t_lo = bi * bk;
            int t_hi = std::min((bi + 1) * bk, S) - 1;
            int f_lo = std::max(0, t_lo - prefix) / bq;
            int f_hi = std::max(0, t_hi - prefix) / bq;
            blk_frames[bi] = {f_lo, f_hi};
        }
    }
    for (int qi = 0; qi < nb_q; ++qi) {
        float *row = &bm[static_cast<size_t>(qi) * nb_k];
        bool seam_prev = (qi % 5 == 0) && qi > 0;
        bool seam_next = (qi % 5 == 4) && (qi + 1 < nb_q);
        for (int bi = 0; bi < nb_k; ++bi) {
            if (partial_last && bi == nb_k - 1) {
                row[bi] = -1.0e9f; // Always place partial trailing block into omitted centroid with exact log(len)!
                continue;
            }
            if (bi < sink_blocks) {
                row[bi] = temporal_anchor ? 4.0e4f : 1.0e4f;
                continue;
            }
            if (!temporal_anchor) continue;
            auto [f_lo, f_hi] = blk_frames[bi];
            auto touches = [&](int f) { return f >= f_lo && f <= f_hi; };
            if (touches(qi)) row[bi] = 3.0e4f;
            else if ((seam_prev && touches(qi - 1)) || (seam_next && touches(qi + 1))) row[bi] = 2.5e4f;
            else if (touches(0)) row[bi] = 2.0e4f;
            else if ((qi > 0 && touches(qi - 1)) || (qi + 1 < nb_q && touches(qi + 1))) row[bi] = 1.5e4f;
        }
    }
    return bm;
}

struct PiFlowScheduler {
    float shift = 12.0f;
    std::vector<float> sigmas;
    std::vector<float> timesteps;

    static PiFlowScheduler build(float shift_val, int num_steps) {
        PiFlowScheduler sc;
        sc.shift = shift_val;
        double max_raw_t = 1.0, final_scale = 0.5;
        double end_raw = max_raw_t * final_scale / (static_cast<double>(num_steps) - 1.0 + final_scale);
        sc.sigmas.reserve(num_steps + 1);
        for (int i = 0; i < num_steps; ++i) {
            float b = (num_steps <= 1) ? 1.0f : static_cast<float>(max_raw_t + (end_raw - max_raw_t) * (static_cast<double>(i) / (num_steps - 1)));
            float s = (shift_val * b) / (1.0f + (shift_val - 1.0f) * b);
            sc.sigmas.push_back(s);
        }
        sc.sigmas.push_back(0.0f);
        sc.timesteps.resize(num_steps);
        for (int i = 0; i < num_steps; ++i) sc.timesteps[i] = 1.0f - sc.sigmas[i];
        return sc;
    }

    float coeff_v(int step_idx) const {
        float sigma_from_t = 1.0f - timesteps[step_idx];
        float ratio = sigmas[step_idx + 1] / sigmas[step_idx];
        return (1.0f - ratio) * sigma_from_t;
    }
};

} // namespace h3
