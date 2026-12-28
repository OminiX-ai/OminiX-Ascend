#pragma once
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace h3 {
namespace audio_weights {

// Match the decoder's existing conversion, including truncation, signed
// zero for half subnormals and saturation at the largest finite magnitude.
inline uint16_t pack(float value) {
    uint32_t x;
    std::memcpy(&x, &value, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs = (x & 0x7fffffffu) >> 13;
    const uint32_t half = abs < (113u << 10) ? 0u : abs - (112u << 10);
    return static_cast<uint16_t>(sign | std::min(half, 0x7bffu));
}

inline float read_float(const uint8_t* bytes) {
    float v;
    std::memcpy(&v, bytes, sizeof(v));
    return v;
}

inline void pack_row(const uint8_t *input, float gain, double sq,
                     size_t width, uint16_t *output) {
    const float scale = gain / static_cast<float>(std::sqrt(sq) + 1e-12);
#ifdef _OPENMP
    #pragma omp simd
#endif
    for (size_t j = 0; j < width; ++j)
        output[j] = pack(read_float(input + j * sizeof(float)) * scale);
}

// Read one row at a time directly from a mapped FP32 checkpoint.
// Only independent rows and the final conversion may run in parallel.
// Keep the order of the double sum and the FP32 scale computation.
inline void normalize_row(const uint8_t *input, float gain, size_t width, uint16_t *output) {
    double sq = 0;
    for (size_t j = 0; j < width; ++j) {
        const double x = read_float(input + j * sizeof(float));
        sq += x * x;
    }
    pack_row(input, gain, sq, width, output);
}

// Interleave independent sums to avoid a single long dependence chain.
// The column order of each row is unchanged.
template<size_t Rows>
inline void normalize_rows(const uint8_t *input, const uint8_t *gains,
                           size_t width, uint16_t *output) {
    static_assert(Rows % 2 == 0, "process pairs of rows");
    double sq[Rows] = {};
#if defined(__aarch64__) && defined(__ARM_NEON)
    // Interleave two adjacent rows in each vector. Visiting columns in
    // their original order preserves the double sum for each row.
    float64x2_t sums[Rows / 2];
    for (auto &s : sums) s = vdupq_n_f64(0);
    size_t j = 0;
    for (; j + 4 <= width; j += 4) {
        for (size_t i = 0; i < Rows / 2; ++i) {
            const auto *p = input + (2 * i * width + j) * sizeof(float);
            const auto a = vreinterpretq_f32_u8(vld1q_u8(p));
            const auto b = vreinterpretq_f32_u8(vld1q_u8(p + width * sizeof(float)));
            const auto lo = vzip1q_f32(a, b);
            const auto hi = vzip2q_f32(a, b);
            const auto x0 = vcvt_f64_f32(vget_low_f32(lo));
            const auto x1 = vcvt_high_f64_f32(lo);
            const auto x2 = vcvt_f64_f32(vget_low_f32(hi));
            const auto x3 = vcvt_high_f64_f32(hi);
            auto s = vfmaq_f64(sums[i], x0, x0);
            s = vfmaq_f64(s, x1, x1);
            s = vfmaq_f64(s, x2, x2);
            sums[i] = vfmaq_f64(s, x3, x3);
        }
    }
    for (size_t i = 0; i < Rows / 2; ++i)
        vst1q_f64(sq + 2 * i, sums[i]);
#else
    size_t j = 0;
#endif
    for (; j < width; ++j) {
        for (size_t i = 0; i < Rows; ++i) {
            const double x = read_float(input + (i * width + j) * sizeof(float));
            sq[i] += x * x;
        }
    }
    for (size_t i = 0; i < Rows; ++i) {
        const float gain = read_float(gains + i * sizeof(float));
        pack_row(input + i * width * sizeof(float), gain, sq[i], width, output + i * width);
    }
}

inline void normalize(const uint8_t *v, const uint8_t *gains, int64_t rows,
                      size_t width, uint16_t *packed) {
    constexpr int64_t block = 8;
    const int64_t bulk = rows - rows % block;
    const auto group = [=](int64_t r) {
        const size_t offset = size_t(r) * width;
        normalize_rows<block>(v + offset * sizeof(float), gains + r * sizeof(float),
                              width, packed + offset);
    };
#ifdef _OPENMP
    if (bulk >= block * 2 && static_cast<size_t>(rows) * width >= 131072 &&
        omp_get_max_threads() > 1) {
        const int threads = std::min(8, omp_get_max_threads());
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (int64_t r = 0; r < bulk; r += block) group(r);
    } else
#endif
    {
        for (int64_t r = 0; r < bulk; r += block) group(r);
    }
    for (int64_t r = bulk; r < rows; ++r) {
        const size_t offset = size_t(r) * width;
        normalize_row(v + offset * sizeof(float), read_float(gains + r * sizeof(float)),
                      width, packed + offset);
    }
}
} // namespace audio_weights
} // namespace h3
