#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <vector>

namespace h3 {

// Copy small rectangular tiles through a local transpose. The model stores
// rows by output channel. Ascend matmul needs them by input channel.
template <class T, class Row, class Convert>
inline void pack_nk_to_kn(int64_t n, int64_t k, T *kn, Row row, Convert convert, bool parallel) {
    constexpr int64_t block = 32;
    #pragma omp parallel for schedule(static) if(parallel)
    for (int64_t n0 = 0; n0 < n; n0 += block) {
        T buf[block][block];
        const int64_t nr = std::min(block, n - n0);
        for (int64_t k0 = 0; k0 < k; k0 += block) {
            const int64_t nc = std::min(block, k - k0);
            for (int64_t i = 0; i < nr; ++i) {
                const float *src = row(n0 + i) + k0;
                for (int64_t j = 0; j < nc; ++j) buf[i][j] = convert(src[j], n0 + i);
            }
            for (int64_t j = 0; j < nc; ++j) {
                T *dst = kn + (k0 + j) * n + n0;
                for (int64_t i = 0; i < nr; ++i) dst[i] = buf[i][j];
            }
        }
    }
}

// Both the 50-layer DiT and the decoder use the same symmetric INT8
// packing. Keep the scale division and lrintf rounding order unchanged.
template <class Row>
inline void pack_int8(int64_t n, int64_t k, Row row, std::vector<int8_t> &kn,
                      std::vector<float> &sc, bool parallel) {
    kn.resize(static_cast<size_t>(k) * n);
    sc.resize(n);
    constexpr int64_t block = 32;
    #pragma omp parallel for schedule(static) if(parallel)
    for (int64_t n0 = 0; n0 < n; n0 += block) {
        const int64_t nr = std::min(block, n - n0);
        int8_t buf[block][block];
        float inv[block];
        for (int64_t i = 0; i < nr; ++i) {
            const float *src = row(n0 + i);
            float peak = 0.0f;
            int64_t j = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            auto vmax = vdupq_n_f32(0.f);
            for (; j + 4 <= k; j += 4)
                vmax = vmaxnmq_f32(vmax, vabsq_f32(vld1q_f32(src + j)));
            peak = vmaxnmvq_f32(vmax);
#endif
            for (; j < k; ++j) peak = std::max(peak, std::fabs(src[j]));
            sc[n0 + i] = std::max(peak / 127.0f, 1.0e-8f);
            inv[i] = 1.0f / sc[n0 + i];
        }
        for (int64_t k0 = 0; k0 < k; k0 += block) {
            const int64_t nc = std::min(block, k - k0);
            for (int64_t i = 0; i < nr; ++i) {
                const float *src = row(n0 + i) + k0;
                int64_t j = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
                auto four = [&](const float *p) {
                    // vrndi uses the same active rounding mode as lrintf.
                    return vqmovn_s32(vcvtq_s32_f32(vrndiq_f32(vmulq_n_f32(vld1q_f32(p), inv[i]))));
                };
                for (; j + 16 <= nc; j += 16) {
                    const auto lo = vqmovn_s16(vcombine_s16(four(src + j), four(src + j + 4)));
                    const auto hi = vqmovn_s16(vcombine_s16(four(src + j + 8), four(src + j + 12)));
                    vst1q_s8(buf[i] + j, vmaxq_s8(vcombine_s8(lo, hi), vdupq_n_s8(-127)));
                }
#endif
                for (; j < nc; ++j) {
                    const int q = static_cast<int>(std::lrintf(src[j] * inv[i]));
                    buf[i][j] = static_cast<int8_t>(std::clamp(q, -127, 127));
                }
            }
            for (int64_t j = 0; j < nc; ++j) {
                int8_t *dst = kn.data() + (k0 + j) * n + n0;
                for (int64_t i = 0; i < nr; ++i) dst[i] = buf[i][j];
            }
        }
    }
}

} // namespace h3
