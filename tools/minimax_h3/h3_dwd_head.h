#pragma once
// =============================================================================
// MiniMax-H3 pi-H3 SolH3DWDHead (8-Layer Shifted-Window Pixel Refiner, TP=8/SP=8)
// Matches /tmp/Ominix-H3-MLX/minimax-h3-mlx/src/pi_h3.rs bit-for-bit!
// =============================================================================

#include "../qwen_common/qwen_cann_nz_ops.h"
#include "../qwen_tts/cp_cann_symbols.h"

#include <acl/acl.h>
#include <hccl/hccl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace h3 {

static constexpr int SOL_HEADS    = 32;
static constexpr int SOL_HEAD_DIM = 64;
static constexpr int SOL_DIM      = SOL_HEADS * SOL_HEAD_DIM; // 2048
static constexpr int SOL_FFN      = SOL_DIM * 4;              // 8192
static constexpr int SOL_ROPE_DIM = 48;                       // 0.75 * 64
static constexpr double SOL_ROPE_THETA = 100.0;
static constexpr float SOL_NORM_EPS    = 1.0e-5f;
static constexpr int SOL_WINDOW   = 16;
static constexpr int SOL_BLOCK    = 5;
static constexpr int SOL_T_SHIFT  = 2;
static constexpr int SOL_GLOBAL_S = 5; // 4 registers + 1 zero cls token

struct SolGeometryCPU {
    int t = 0, h = 0, w = 0, n = 0, nb = 0, n_win = 0;
    int g_stride = 0, w_len = 0, wk_len = 0;
    std::vector<float>   cos_arr;    // [N * 48] F32 (split-half)
    std::vector<float>   sin_arr;    // [N * 48] F32 (split-half)
    std::vector<int32_t> g_k_rows;   // [nb * g_stride]
    std::vector<uint8_t> g_k_mask;   // [nb * g_stride] bool (1=mask out, 0=keep for FIAv2!)
    std::vector<int32_t> w_q_rows;   // [n_win * 1280]
    std::vector<int32_t> w_k_rows;   // [n_win * 1290]
    std::vector<uint8_t> w_k_mask;   // [n_win * 1290] bool (1=mask out, 0=keep!)
    std::vector<int32_t> w_out_rows; // [N]

    static SolGeometryCPU build(int t_in, int h_in, int w_in, bool shifted) {
        SolGeometryCPU g;
        g.t = t_in; g.h = h_in; g.w = w_in;
        g.n = t_in * h_in * w_in;
        g.nb = (t_in + SOL_BLOCK - 1) / SOL_BLOCK;
        const int s  = shifted ? (SOL_WINDOW / 2) : 0;
        const int st = shifted ? SOL_T_SHIFT : 0;

        // 1. Exact Sol 3D RoPE angles [N, 48] split-half
        constexpr int n_freq = SOL_ROPE_DIM / 6; // 8
        double inv_freq[n_freq];
        for (int k = 0; k < n_freq; ++k) {
            inv_freq[k] = 1.0 / std::pow(SOL_ROPE_THETA, static_cast<double>(k) * 6.0 / SOL_ROPE_DIM);
        }
        const double two_pi = 2.0 * M_PI;
        g.cos_arr.resize(static_cast<size_t>(g.n) * SOL_ROPE_DIM);
        g.sin_arr.resize(static_cast<size_t>(g.n) * SOL_ROPE_DIM);
        int idx = 0;
        for (int ti = 0; ti < t_in; ++ti) {
            double tn = (static_cast<double>((ti + st) % SOL_BLOCK) + 0.5) / SOL_BLOCK * 2.0 - 1.0;
            for (int yi = 0; yi < h_in; ++yi) {
                double yn = (static_cast<double>((yi + s) % SOL_WINDOW) + 0.5) / SOL_WINDOW * 2.0 - 1.0;
                for (int xi = 0; xi < w_in; ++xi) {
                    double xn = (static_cast<double>((xi + s) % SOL_WINDOW) + 0.5) / SOL_WINDOW * 2.0 - 1.0;
                    double coords[3] = {tn, yn, xn};
                    float *cp = &g.cos_arr[static_cast<size_t>(idx) * SOL_ROPE_DIM];
                    float *sp = &g.sin_arr[static_cast<size_t>(idx) * SOL_ROPE_DIM];
                    int p = 0;
                    for (int ci = 0; ci < 3; ++ci) {
                        for (int k = 0; k < n_freq; ++k) {
                            float a = static_cast<float>(two_pi * coords[ci] * inv_freq[k]);
                            float cv = std::cos(a), sv = std::sin(a);
                            cp[p] = cp[p + 24] = cv;
                            sp[p] = sp[p + 24] = sv;
                            ++p;
                        }
                    }
                    ++idx;
                }
            }
        }

        // 2. Global rows: [nb, 5*H*W + 5]
        const int blk_toks = SOL_BLOCK * h_in * w_in;
        g.g_stride = blk_toks + SOL_GLOBAL_S;
        g.g_k_rows.resize(static_cast<size_t>(g.nb) * g.g_stride);
        g.g_k_mask.resize(static_cast<size_t>(g.nb) * g.g_stride);
        for (int b = 0; b < g.nb; ++b) {
            for (int j = 0; j < blk_toks; ++j) {
                int tok = b * blk_toks + j;
                size_t o = static_cast<size_t>(b) * g.g_stride + j;
                if (tok < g.n) { g.g_k_rows[o] = tok; g.g_k_mask[o] = 0; }
                else           { g.g_k_rows[o] = 0;   g.g_k_mask[o] = 1; }
            }
            for (int gi = 0; gi < SOL_GLOBAL_S; ++gi) {
                size_t o = static_cast<size_t>(b) * g.g_stride + blk_toks + gi;
                g.g_k_rows[o] = g.n + b * SOL_GLOBAL_S + gi;
                g.g_k_mask[o] = 0;
            }
        }

        // 3. Window rows: [nt*nh*nw, 1280] Q, [nt*nh*nw, 1290] K, [N] out_rows
        const int tp = ((t_in + st + SOL_BLOCK - 1) / SOL_BLOCK) * SOL_BLOCK;
        const int hp = ((h_in + s + SOL_WINDOW - 1) / SOL_WINDOW) * SOL_WINDOW;
        const int wp = ((w_in + s + SOL_WINDOW - 1) / SOL_WINDOW) * SOL_WINDOW;
        const int nt = tp / SOL_BLOCK, nh = hp / SOL_WINDOW, nw = wp / SOL_WINDOW;
        g.n_win  = nt * nh * nw;
        g.w_len  = SOL_BLOCK * SOL_WINDOW * SOL_WINDOW; // 1280
        g.wk_len = g.w_len + 2 * SOL_GLOBAL_S;          // 1290

        g.w_q_rows.resize(static_cast<size_t>(g.n_win) * g.w_len);
        g.w_k_rows.resize(static_cast<size_t>(g.n_win) * g.wk_len);
        g.w_k_mask.resize(static_cast<size_t>(g.n_win) * g.wk_len);
        g.w_out_rows.assign(g.n, 0);

        int win_idx = 0;
        for (int wt = 0; wt < nt; ++wt) {
            int t_lo = std::max(0, wt * SOL_BLOCK - st);
            int t_hi = std::min(t_in, std::max(0, (wt + 1) * SOL_BLOCK - st));
            int b0 = t_lo / SOL_BLOCK;
            int b1 = std::max(0, t_hi - 1) / SOL_BLOCK;
            for (int wy = 0; wy < nh; ++wy) {
                for (int wx = 0; wx < nw; ++wx) {
                    int base_flat = win_idx * g.w_len;
                    size_t qb = static_cast<size_t>(win_idx) * g.w_len;
                    size_t kb = static_cast<size_t>(win_idx) * g.wk_len;
                    int lp = 0;
                    for (int lt = 0; lt < SOL_BLOCK; ++lt) {
                        int pt = wt * SOL_BLOCK + lt;
                        bool vt = (pt >= st && pt < st + t_in);
                        int ot = pt - st;
                        for (int ly = 0; ly < SOL_WINDOW; ++ly) {
                            int py = wy * SOL_WINDOW + ly;
                            bool vy = (py >= s && py < s + h_in);
                            int oy = py - s;
                            for (int lx = 0; lx < SOL_WINDOW; ++lx) {
                                int px = wx * SOL_WINDOW + lx;
                                bool vx = (px >= s && px < s + w_in);
                                int ox = px - s;
                                if (vt && vy && vx) {
                                    int orig = (ot * h_in + oy) * w_in + ox;
                                    g.w_q_rows[qb + lp] = orig;
                                    g.w_k_rows[kb + lp] = orig;
                                    g.w_k_mask[kb + lp] = 0;
                                    g.w_out_rows[orig] = base_flat + lp;
                                } else {
                                    g.w_q_rows[qb + lp] = 0;
                                    g.w_k_rows[kb + lp] = 0;
                                    g.w_k_mask[kb + lp] = 1;
                                }
                                ++lp;
                            }
                        }
                    }
                    for (int gi = 0; gi < SOL_GLOBAL_S; ++gi) {
                        g.w_k_rows[kb + g.w_len + gi] = g.n + b0 * SOL_GLOBAL_S + gi;
                        g.w_k_mask[kb + g.w_len + gi] = 0;
                    }
                    for (int gi = 0; gi < SOL_GLOBAL_S; ++gi) {
                        g.w_k_rows[kb + g.w_len + SOL_GLOBAL_S + gi] = g.n + b1 * SOL_GLOBAL_S + gi;
                        g.w_k_mask[kb + g.w_len + SOL_GLOBAL_S + gi] = (b1 != b0) ? 0 : 1;
                    }
                    ++win_idx;
                }
            }
        }
        return g;
    }
};

} // namespace h3
