#pragma once
// ============================================================================
// Shared quantization, weight-fusion, and CANN 9.3 FRACTAL_NZ utilities for
// Qwen3-ASR and Qwen3-TTS native Ascend engines.
//
// Pure CPU helpers (quantization, weight fusion, INT4 group packing) are
// header-only and standalone-testable without an NPU runtime.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace qwen_quant {

// IEEE-754 F16 <-> F32 conversion helpers (pure C++, portable).
inline float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x3FFU;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x400U) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFU;
            bits = sign | ((exp + 112U) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000U;
    int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFU;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000U;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t round_bit = 1U << (shift - 1);
        return static_cast<uint16_t>(sign | ((mant + round_bit) >> shift));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    uint32_t h_mant = (mant + 0x1000U) >> 13;
    if (h_mant >= 0x400U) {
        h_mant = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00U);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | h_mant);
}

// ----------------------------------------------------------------------------
// Per-output-channel symmetric INT8 quantization from row-major F32 [N, K]
// (PyTorch / GGUF [out_features, in_features]) into transposed [K, N] INT8
// (ready for aclnnQuantMatmulWeightNz / aclnnWeightQuantBatchMatmulV3 without
// transposeX2) + F32 per-channel scales [N].
// ----------------------------------------------------------------------------
inline void quantize_f32_nk_to_i8_kn(
    const float *src_nk, int64_t N, int64_t K,
    std::vector<int8_t> &dst_kn, std::vector<float> &scales_f32) {
    dst_kn.resize(static_cast<size_t>(K) * static_cast<size_t>(N));
    scales_f32.resize(static_cast<size_t>(N));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t n = 0; n < N; ++n) {
        const float *row = src_nk + n * K;
        float max_abs = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            float a = std::fabs(row[k]);
            if (a > max_abs) max_abs = a;
        }
        float scale = (max_abs > 1e-12f) ? (max_abs / 127.0f) : 1.0f;
        float inv_scale = 1.0f / scale;
        scales_f32[static_cast<size_t>(n)] = scale;
        for (int64_t k = 0; k < K; ++k) {
            int32_t q = static_cast<int32_t>(std::lrintf(row[k] * inv_scale));
            q = std::max(-127, std::min(127, q));
            dst_kn[static_cast<size_t>(k) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                static_cast<int8_t>(q);
        }
    }
}

// Per-output-channel symmetric INT8 quantization from already-transposed
// F16 [K, N] buffer (as used by TalkerCannEngine/CpCannEngine) into [K, N] I8
// + F32 scales [N].
inline void quantize_f16_kn_to_i8_kn(
    const uint16_t *src_kn_f16, int64_t K, int64_t N,
    std::vector<int8_t> &dst_kn, std::vector<float> &scales_f32) {
    dst_kn.resize(static_cast<size_t>(K) * static_cast<size_t>(N));
    scales_f32.assign(static_cast<size_t>(N), 0.0f);
    for (int64_t k = 0; k < K; ++k) {
        const uint16_t *row = src_kn_f16 + k * N;
        for (int64_t n = 0; n < N; ++n) {
            float a = std::fabs(f16_to_f32(row[n]));
            if (a > scales_f32[static_cast<size_t>(n)]) {
                scales_f32[static_cast<size_t>(n)] = a;
            }
        }
    }
    std::vector<float> inv_scales(static_cast<size_t>(N));
    for (int64_t n = 0; n < N; ++n) {
        float max_abs = scales_f32[static_cast<size_t>(n)];
        float s = (max_abs > 1e-12f) ? (max_abs / 127.0f) : 1.0f;
        scales_f32[static_cast<size_t>(n)] = s;
        inv_scales[static_cast<size_t>(n)] = 1.0f / s;
    }
    for (int64_t k = 0; k < K; ++k) {
        const uint16_t *src_row = src_kn_f16 + k * N;
        int8_t *dst_row = dst_kn.data() + k * N;
        for (int64_t n = 0; n < N; ++n) {
            int32_t q = static_cast<int32_t>(std::lrintf(f16_to_f32(src_row[n]) * inv_scales[static_cast<size_t>(n)]));
            q = std::max(-127, std::min(127, q));
            dst_row[n] = static_cast<int8_t>(q);
        }
    }
}

// Concatenate multiple [K, N_i] INT8 weight matrices along the N (column) axis
// into a single [K, sum(N_i)] INT8 matrix, and concatenate their per-channel
// F32 scales [N_i] into [sum(N_i)].
// Used to fuse [Q, K, V] -> [K, q_dim+2*kv_dim] and [Gate, Up] -> [K, 2*inter].
struct QuantMatrixView {
    const int8_t *w_kn;
    const float  *scale_n;
    int64_t       N;
};

inline void concat_i8_kn_along_n(
    int64_t K,
    const std::vector<QuantMatrixView> &parts,
    std::vector<int8_t> &fused_kn,
    std::vector<float> &fused_scale) {
    int64_t total_n = 0;
    for (const auto &p : parts) total_n += p.N;
    fused_kn.resize(static_cast<size_t>(K) * static_cast<size_t>(total_n));
    fused_scale.resize(static_cast<size_t>(total_n));

    int64_t col_off = 0;
    for (const auto &p : parts) {
        std::memcpy(fused_scale.data() + col_off, p.scale_n,
                    static_cast<size_t>(p.N) * sizeof(float));
        for (int64_t k = 0; k < K; ++k) {
            std::memcpy(
                fused_kn.data() + k * total_n + col_off,
                p.w_kn + k * p.N,
                static_cast<size_t>(p.N));
        }
        col_off += p.N;
    }
}

// ----------------------------------------------------------------------------
// Per-group symmetric INT4 quantization & CANN ACL_INT4 nibble packing
// (for aclnnWeightQuantBatchMatmulV3 with antiquantGroupSize = 128).
//
// Layout:
//   Input:  src_kn_f32 [K, N], K divisible by group_size (default 128), N even.
//   Output:
//     packed_int4 [K, N/2] uint8: low nibble = even col n (signed 4-bit [-7..7]),
//                                 high nibble = odd col n+1 (signed 4-bit [-7..7]).
//     scales_f16  [K/group_size, N] uint16 (F16 per-group scales).
// ----------------------------------------------------------------------------
inline void quantize_f32_kn_to_int4_group(
    const float *src_kn, int64_t K, int64_t N, int64_t group_size,
    std::vector<uint8_t> &packed_kn_half,
    std::vector<uint16_t> &scales_gn_f16) {
    const int64_t n_groups = (K + group_size - 1) / group_size;
    const int64_t n_half   = (N + 1) / 2;
    packed_kn_half.assign(static_cast<size_t>(K) * static_cast<size_t>(n_half), 0U);
    scales_gn_f16.assign(static_cast<size_t>(n_groups) * static_cast<size_t>(N), 0U);

    for (int64_t g = 0; g < n_groups; ++g) {
        const int64_t k0 = g * group_size;
        const int64_t k1 = std::min(K, k0 + group_size);
        std::vector<float> inv_s(static_cast<size_t>(N), 1.0f);
        for (int64_t n = 0; n < N; ++n) {
            float max_abs = 0.0f;
            for (int64_t k = k0; k < k1; ++k) {
                float a = std::fabs(src_kn[k * N + n]);
                if (a > max_abs) max_abs = a;
            }
            float s = (max_abs > 1e-12f) ? (max_abs / 7.0f) : 1.0f;
            uint16_t s16 = f32_to_f16(s);
            scales_gn_f16[static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(n)] = s16;
            float s_eff = f16_to_f32(s16);
            inv_s[static_cast<size_t>(n)] = (s_eff > 1e-12f) ? (1.0f / s_eff) : 1.0f;
        }
        for (int64_t k = k0; k < k1; ++k) {
            uint8_t *dst_row = packed_kn_half.data() + k * n_half;
            for (int64_t n = 0; n < N; n += 2) {
                int32_t q0 = static_cast<int32_t>(std::lrintf(src_kn[k * N + n] * inv_s[static_cast<size_t>(n)]));
                q0 = std::max(-7, std::min(7, q0));
                int32_t q1 = 0;
                if (n + 1 < N) {
                    q1 = static_cast<int32_t>(std::lrintf(src_kn[k * N + n + 1] * inv_s[static_cast<size_t>(n + 1)]));
                    q1 = std::max(-7, std::min(7, q1));
                }
                uint8_t lo = static_cast<uint8_t>(q0 & 0x0F);
                uint8_t hi = static_cast<uint8_t>(q1 & 0x0F);
                dst_row[n >> 1] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
}

inline float dequant_int4_group_elem(
    const uint8_t *packed_kn_half, const uint16_t *scales_gn_f16,
    int64_t N, int64_t group_size, int64_t k, int64_t n) {
    const int64_t n_half = (N + 1) / 2;
    uint8_t byte = packed_kn_half[k * n_half + (n >> 1)];
    uint8_t nib  = (n & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
    int32_t q    = (nib & 0x08) ? static_cast<int32_t>(nib) - 16 : static_cast<int32_t>(nib);
    int64_t g    = k / group_size;
    return static_cast<float>(q) * f16_to_f32(scales_gn_f16[g * N + n]);
}

} // namespace qwen_quant
