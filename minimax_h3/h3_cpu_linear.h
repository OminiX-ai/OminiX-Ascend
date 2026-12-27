#pragma once

#include <cstddef>
#include <vector>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace h3 {

// X[M,K] * W[N,K]^T + optional bias[N]. Accumulate in the same order
// and precision as the scalar projection, including the initial bias.
// A product of two finite FP32 values is exactly representable in FP64.
inline void cpu_linear_f32(const std::vector<float> &x, const std::vector<float> &w,
                           const std::vector<float> *bias, int M, int K, int N,
                           std::vector<float> &out) {
    out.resize(static_cast<size_t>(M) * N);
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (M >= 4 && K >= 16 && N >= 8 && N % 8 == 0) {
        // Pack eight weight rows at a time. Vector lanes belong to
        // different output columns, so no horizontal reduction changes
        // the rounding of the dot products. Keep four input rows live.
        auto pack = [&](double *panel, int n) {
            for (int k = 0; k < K; ++k) {
                for (int j = 0; j < 8; ++j)
                    panel[k * 8 + j] = w[static_cast<size_t>(n + j) * K + k];
            }
        };
        auto project = [&](const double *panel, int n, int first, int end) {
            float64x2_t init[4];
            for (int j = 0; j < 4; ++j) {
                init[j] = bias ? vcvt_f64_f32(vld1_f32(bias->data() + n + 2 * j))
                               : vdupq_n_f64(0.0);
            }
            for (int m = first; m < end; m += 4) {
                const float *row = x.data() + static_cast<size_t>(m) * K;
                const float *r1 = m + 1 < M ? row + K : row;
                const float *r2 = m + 2 < M ? row + 2 * K : row;
                const float *r3 = m + 3 < M ? row + 3 * K : row;
                float64x2_t acc[4][4];
                for (int r = 0; r < 4; ++r)
                    for (int j = 0; j < 4; ++j) acc[r][j] = init[j];
                for (int k = 0; k < K; ++k) {
                    const double a = row[k], b = r1[k], c = r2[k], d = r3[k];
                    for (int j = 0; j < 4; ++j) {
                        const auto v = vld1q_f64(panel + k * 8 + j * 2);
                        acc[0][j] = vfmaq_n_f64(acc[0][j], v, a);
                        acc[1][j] = vfmaq_n_f64(acc[1][j], v, b);
                        acc[2][j] = vfmaq_n_f64(acc[2][j], v, c);
                        acc[3][j] = vfmaq_n_f64(acc[3][j], v, d);
                    }
                }
                for (int r = 0; r < 4 && m + r < M; ++r) {
                    float *dst = out.data() + static_cast<size_t>(m + r) * N + n;
                    for (int j = 0; j < 4; ++j)
                        vst1_f32(dst + 2 * j, vcvt_f32_f64(acc[r][j]));
                }
            }
        };
        if ((M >= 512 && N <= 128) || (M >= 4096 && K <= 128 && N <= 8192)) {
            // Use row tiles when the projection has a small packed weight matrix.
            // This avoids revisiting the first cache line of every large output row
            // hundreds of times and avoids sharing cache lines between workers.
            std::vector<double> packed(static_cast<size_t>(K) * N);
            #pragma omp parallel
            {
                #pragma omp for schedule(static)
                for (int n = 0; n < N; n += 8) pack(packed.data() + static_cast<size_t>(n) * K, n);
                #pragma omp for schedule(static)
                for (int m = 0; m < M; m += 64) {
                    for (int n = 0; n < N; n += 8)
                        project(packed.data() + static_cast<size_t>(n) * K, n, m, m + 64 < M ? m + 64 : M);
                }
            }
        } else {
            #pragma omp parallel
            {
                std::vector<double> panel(static_cast<size_t>(K) * 8);
                #pragma omp for schedule(static)
                for (int n = 0; n < N; n += 8) {
                    pack(panel.data(), n);
                    project(panel.data(), n, 0, M);
                }
            }
        }
        return;
    }
#endif
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const float *row = x.data() + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const float *weight = w.data() + static_cast<size_t>(n) * K;
            double acc = bias ? (*bias)[n] : 0.0;
            for (int k = 0; k < K; ++k) acc += static_cast<double>(row[k]) * weight[k];
            out[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
}

} // namespace h3
