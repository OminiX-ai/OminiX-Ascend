#pragma once
// ============================================================================
// CANN 9.3+ W8A8 FRACTAL_NZ & A16W4 Group-128 weight containers and dispatch
// helpers shared across TalkerCannEngine, CpCannEngine, AudioEncoderCann,
// and AsrTextDecoderEngine.
// ============================================================================

#include "../qwen_tts/cp_cann_symbols.h"
#include "qwen_cann_quant.h"

#include <acl/acl.h>
#include <aclnn/acl_meta.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <thread>

namespace qwen_cann {

// Constants matching CANN 9.3 acl_base_rt.h (safe even on older 8.x headers).
constexpr int kFormatFractalNz     = 29;  // ACL_FORMAT_FRACTAL_NZ
constexpr int kFormatFractalNzC016 = 50;  // ACL_FORMAT_FRACTAL_NZ_C0_16
constexpr int kFormatFractalNzC032 = 51;  // ACL_FORMAT_FRACTAL_NZ_C0_32
constexpr int kDtypeInt4           = 29;  // ACL_INT4

inline void free_dev_ptr(void *&p) {
    if (p && g_cann.aclrtFree) {
        g_cann.aclrtFree(p);
    }
    p = nullptr;
}

inline void destroy_tensor(aclTensor *&t) {
    if (t && g_cann.aclDestroyTensor) {
        g_cann.aclDestroyTensor(t);
    }
    t = nullptr;
}

inline aclTensor *create_nd_tensor(void *data, aclDataType dtype,
                                   const std::vector<int64_t> &dims) {
    std::vector<int64_t> strides(dims.size(), 1);
    for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] =
            strides[static_cast<size_t>(i + 1)] * dims[static_cast<size_t>(i + 1)];
    }
    return g_cann.aclCreateTensor(
        dims.data(), dims.size(), dtype,
        strides.data(), 0, ACL_FORMAT_ND,
        dims.data(), dims.size(), data);
}

inline bool ensure_workspace(void *&ws, size_t &ws_cap, uint64_t needed) {
    if (needed <= ws_cap) return true;
    size_t alloc_sz = static_cast<size_t>(needed);
    // Align up to 2 MB to avoid repeated reallocs.
    alloc_sz = (alloc_sz + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
    free_dev_ptr(ws);
    ws_cap = 0;
    if (g_cann.aclrtMalloc(&ws, alloc_sz, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    ws_cap = alloc_sz;
    return true;
}

// ----------------------------------------------------------------------------
// W8A8 FRACTAL_NZ (or ND fallback) weight matrix [K, N] INT8 + F32 scales [N].
// ----------------------------------------------------------------------------
struct W8A8Weight {
    void      *w_dev      = nullptr;
    void      *w_rm_dev   = nullptr;  // Row-major [N, K] INT8 for 48-core AIV GEMV
    void      *scale_dev  = nullptr;
    aclTensor *w_t        = nullptr;
    aclTensor *scale_t    = nullptr;
    int64_t    K          = 0;
    int64_t    N          = 0;
    bool       is_nz      = false;

    void release() {
        destroy_tensor(w_t);
        destroy_tensor(scale_t);
        free_dev_ptr(w_dev);
        free_dev_ptr(w_rm_dev);
        free_dev_ptr(scale_dev);
        K = N = 0;
        is_nz = false;
    }

    ~W8A8Weight() { release(); }

    W8A8Weight() = default;
    W8A8Weight(const W8A8Weight &) = delete;
    W8A8Weight &operator=(const W8A8Weight &) = delete;
    W8A8Weight(W8A8Weight &&o) noexcept {
        *this = std::move(o);
    }
    W8A8Weight &operator=(W8A8Weight &&o) noexcept {
        if (this != &o) {
            release();
            w_dev = o.w_dev; o.w_dev = nullptr;
            w_rm_dev = o.w_rm_dev; o.w_rm_dev = nullptr;
            scale_dev = o.scale_dev; o.scale_dev = nullptr;
            w_t = o.w_t; o.w_t = nullptr;
            scale_t = o.scale_t; o.scale_t = nullptr;
            K = o.K; N = o.N; is_nz = o.is_nz;
            o.K = o.N = 0; o.is_nz = false;
        }
        return *this;
    }

    // Upload host [K, N] INT8 + [N] F32 scale. If `want_nz` and CANN 9.3
    // NpuFormatCast + QuantMatmulWeightNz are available, converts on device to
    // FRACTAL_NZ_C0_32 and frees the temporary ND buffer immediately.
    bool upload_from_i8_kn(aclrtStream stream, void *&ws, size_t &ws_cap,
                           const int8_t *w_kn, const float *scale_n,
                           int64_t k_dim, int64_t n_dim, bool want_nz = true,
                           bool also_rm = false) {
        auto upload = [&](void *dst, size_t bytes) {
            return g_cann.aclrtMemcpy(dst, bytes, w_kn, bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
        };
        return init_i8_kn(stream, ws, ws_cap, scale_n, k_dim, n_dim, want_nz, upload,
                          also_rm ? w_kn : nullptr);
    }

    // Populate the ND device matrix before the optional NZ conversion.
    // The producer must finish before returning, including on the ND fallback.
    template<class Fill>
    bool init_i8_kn(aclrtStream stream, void *&ws, size_t &ws_cap,
                    const float *scale_n, int64_t k_dim, int64_t n_dim,
                    bool want_nz, Fill fill, const int8_t *w_kn = nullptr) {
        release();
        K = k_dim;
        N = n_dim;

        const size_t w_bytes = static_cast<size_t>(K) * static_cast<size_t>(N);
        const int64_t n_pad  = (N + 15) & ~15LL;
        const size_t s_alloc = static_cast<size_t>(n_pad) * sizeof(float);
        const size_t s_bytes = static_cast<size_t>(N) * sizeof(float);

        if (g_cann.aclrtMalloc(&scale_dev, s_alloc, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            return false;
        }
        std::vector<float> s_padded(static_cast<size_t>(n_pad), 0.0f);
        std::memcpy(s_padded.data(), scale_n, s_bytes);
        if (g_cann.aclrtMemcpy(scale_dev, s_alloc, s_padded.data(), s_alloc,
                               ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            release();
            return false;
        }
        if (w_kn && (K & 1023) == 0 && (N & 15) == 0) {
            // Cache-blocked multi-threaded transpose [K, N] -> [N, K] (<5ms/matrix!)
            std::vector<int8_t> w_rm(w_bytes);
            const int n_thr = (w_bytes >= (4ULL << 20)) ? 16 : 1;
            auto worker = [&](int tid) {
                const int64_t kb0 = (K * tid) / n_thr;
                const int64_t kb1 = (K * (tid + 1)) / n_thr;
                constexpr int64_t BLK = 64;
                for (int64_t k0 = kb0; k0 < kb1; k0 += BLK) {
                    const int64_t k1 = std::min(k0 + BLK, kb1);
                    for (int64_t n0 = 0; n0 < N; n0 += BLK) {
                        const int64_t n1 = std::min(n0 + BLK, N);
                        for (int64_t k = k0; k < k1; ++k) {
                            const int8_t *src = w_kn + k * N;
                            for (int64_t n = n0; n < n1; ++n) {
                                w_rm[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)] = src[n];
                            }
                        }
                    }
                }
            };
            if (n_thr == 1) {
                worker(0);
            } else {
                std::vector<std::thread> ts;
                ts.reserve(n_thr);
                for (int t = 0; t < n_thr; ++t) ts.emplace_back(worker, t);
                for (auto &th : ts) th.join();
            }
            if (g_cann.aclrtMalloc(&w_rm_dev, w_bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) {
                if (g_cann.aclrtMemcpy(w_rm_dev, w_bytes, w_rm.data(), w_bytes,
                                       ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
                    free_dev_ptr(w_rm_dev);
                }
            }
        }
        scale_t = create_nd_tensor(scale_dev, ACL_FLOAT, {N});
        if (!scale_t) {
            release();
            return false;
        }

        void *nd_dev = nullptr;
        if (g_cann.aclrtMalloc(&nd_dev, w_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            release();
            return false;
        }
        if (!fill(nd_dev, w_bytes)) {
            free_dev_ptr(nd_dev);
            release();
            return false;
        }
        aclTensor *nd_t = create_nd_tensor(nd_dev, ACL_INT8, {K, N});
        if (!nd_t) {
            free_dev_ptr(nd_dev);
            release();
            return false;
        }

        if (want_nz && g_cann.has_quant_matmul_nz()) {
            int64_t *dst_shape = nullptr;
            uint64_t dst_shape_sz = 0;
            int actual_fmt = 0;
            aclnnStatus st = g_cann.aclnnNpuFormatCastCalculateSizeAndFormat(
                nd_t, kFormatFractalNz, static_cast<int>(ACL_INT8),
                &dst_shape, &dst_shape_sz, &actual_fmt);
            if (st == 0 && dst_shape && dst_shape_sz > 0) {
                int64_t total_elems = 1;
                for (uint64_t i = 0; i < dst_shape_sz; ++i) {
                    total_elems *= dst_shape[i];
                }
                const size_t nz_bytes = static_cast<size_t>(total_elems);
                void *nz_dev = nullptr;
                if (g_cann.aclrtMalloc(&nz_dev, nz_bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) {
                    std::vector<int64_t> view_dims = {K, N};
                    std::vector<int64_t> view_strides = {N, 1};
                    aclTensor *nz_t = g_cann.aclCreateTensor(
                        view_dims.data(), 2, ACL_INT8,
                        view_strides.data(), 0,
                        static_cast<aclFormat>(actual_fmt),
                        dst_shape, dst_shape_sz, nz_dev);
                    if (nz_t) {
                        uint64_t need_ws = 0;
                        aclOpExecutor *exec = nullptr;
                        st = g_cann.aclnnNpuFormatCastGetWorkspaceSize(
                            nd_t, nz_t, &need_ws, &exec);
                        if (st == 0 && ensure_workspace(ws, ws_cap, need_ws)) {
                            st = g_cann.aclnnNpuFormatCast(ws, need_ws, exec, stream);
                            if (st == 0 && g_cann.aclrtSynchronizeStream(stream) == ACL_SUCCESS) {
                                // Success! Free temporary ND weight buffer.
                                destroy_tensor(nd_t);
                                free_dev_ptr(nd_dev);
                                std::free(dst_shape);
                                w_dev = nz_dev;
                                w_t   = nz_t;
                                is_nz = true;
                                return true;
                            }
                        }
                        destroy_tensor(nz_t);
                    }
                    free_dev_ptr(nz_dev);
                }
                std::free(dst_shape);
            }
        }

        // Fallback: keep ND layout (consumed by aclnnQuantMatmulV5).
        w_dev = nd_dev;
        w_t   = nd_t;
        is_nz = false;
        return true;
    }

    // Convenience: quantize host row-major F32 [N, K] -> W8A8 NZ/ND [K, N].
    bool upload_from_f32_nk(aclrtStream stream, void *&ws, size_t &ws_cap,
                            const float *src_nk, int64_t n_dim, int64_t k_dim,
                            bool want_nz = true, bool also_rm = false) {
        std::vector<int8_t> w_i8;
        std::vector<float>  sc;
        qwen_quant::quantize_f32_nk_to_i8_kn(src_nk, n_dim, k_dim, w_i8, sc);
        return upload_from_i8_kn(stream, ws, ws_cap, w_i8.data(), sc.data(),
                                 k_dim, n_dim, want_nz, also_rm);
    }
};

// Dispatch W8A8 matmul: y_f16 = (x_i8 * x_sc) @ (w_i8 * w_sc) [+ bias]
// Uses aclnnQuantMatmulWeightNz when weight is FRACTAL_NZ, else aclnnQuantMatmulV5.
inline bool dispatch_w8a8_matmul(
    aclrtStream stream, void *&ws, size_t &ws_cap,
    const aclTensor *x_i8_t, const aclTensor *x_sc_f32_t,
    const W8A8Weight &w, aclTensor *y_f16_t,
    const aclTensor *bias_opt = nullptr) {
    uint64_t need_ws = 0;
    aclOpExecutor *exec = nullptr;
    aclnnStatus st = -1;
    if (w.is_nz && g_cann.has_quant_matmul_nz()) {
        st = g_cann.aclnnQuantMatmulWeightNzGetWorkspaceSize(
            x_i8_t, w.w_t, x_sc_f32_t, w.scale_t,
            /*yScale=*/nullptr, /*x1Off=*/nullptr, /*x2Off=*/nullptr,
            /*yOff=*/nullptr, bias_opt,
            /*transposeX1=*/false, /*transposeX2=*/false,
            /*groupSize=*/0, y_f16_t, &need_ws, &exec);
        if (st != 0) return false;
        if (!ensure_workspace(ws, ws_cap, need_ws)) return false;
        return g_cann.aclnnQuantMatmulWeightNz(ws, need_ws, exec, stream) == 0;
    }
    if (g_cann.has_quant_matmul_v5()) {
        st = g_cann.aclnnQuantMatmulV5GetWorkspaceSize(
            x_i8_t, w.w_t, x_sc_f32_t, w.scale_t,
            nullptr, nullptr, nullptr, nullptr, bias_opt,
            false, false, 0, y_f16_t, &need_ws, &exec);
        if (st != 0) return false;
        if (!ensure_workspace(ws, ws_cap, need_ws)) return false;
        return g_cann.aclnnQuantMatmulV5(ws, need_ws, exec, stream) == 0;
    }
    return false;
}

// ----------------------------------------------------------------------------
// A16W4 group-128 weight container for aclnnWeightQuantBatchMatmulV3
// (halves HBM weight traffic vs INT8 for decode-bound regimes).
// ----------------------------------------------------------------------------
struct W4GroupWeight {
    void      *w_dev     = nullptr;
    void      *scale_dev = nullptr;
    aclTensor *w_t       = nullptr;
    aclTensor *scale_t   = nullptr;
    int64_t    K         = 0;
    int64_t    N         = 0;
    int64_t    group_sz  = 128;

    void release() {
        destroy_tensor(w_t);
        destroy_tensor(scale_t);
        free_dev_ptr(w_dev);
        free_dev_ptr(scale_dev);
        K = N = 0;
    }

    ~W4GroupWeight() { release(); }

    W4GroupWeight() = default;
    W4GroupWeight(const W4GroupWeight &) = delete;
    W4GroupWeight &operator=(const W4GroupWeight &) = delete;
    W4GroupWeight(W4GroupWeight &&o) noexcept { *this = std::move(o); }
    W4GroupWeight &operator=(W4GroupWeight &&o) noexcept {
        if (this != &o) {
            release();
            w_dev = o.w_dev; o.w_dev = nullptr;
            scale_dev = o.scale_dev; o.scale_dev = nullptr;
            w_t = o.w_t; o.w_t = nullptr;
            scale_t = o.scale_t; o.scale_t = nullptr;
            K = o.K; N = o.N; group_sz = o.group_sz;
            o.K = o.N = 0;
        }
        return *this;
    }

    bool upload_from_f32_kn(const float *src_kn, int64_t k_dim, int64_t n_dim,
                            int64_t gsz = 128) {
        release();
        K = k_dim;
        N = n_dim;
        group_sz = gsz;
        std::vector<uint8_t>  packed;
        std::vector<uint16_t> scales;
        qwen_quant::quantize_f32_kn_to_int4_group(src_kn, K, N, group_sz, packed, scales);

        const size_t w_bytes = packed.size();
        const size_t s_bytes = scales.size() * sizeof(uint16_t);
        if (g_cann.aclrtMalloc(&w_dev, w_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            g_cann.aclrtMalloc(&scale_dev, s_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            release();
            return false;
        }
        if (g_cann.aclrtMemcpy(w_dev, w_bytes, packed.data(), w_bytes,
                               ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
            g_cann.aclrtMemcpy(scale_dev, s_bytes, scales.data(), s_bytes,
                               ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            release();
            return false;
        }
        const int64_t n_groups = (K + group_sz - 1) / group_sz;
        w_t = create_nd_tensor(w_dev, static_cast<aclDataType>(kDtypeInt4), {K, N});
        scale_t = create_nd_tensor(scale_dev, ACL_FLOAT16, {n_groups, N});
        if (!w_t || !scale_t) {
            release();
            return false;
        }
        return true;
    }
};

inline bool dispatch_a16w4_matmul(
    aclrtStream stream, void *&ws, size_t &ws_cap,
    const aclTensor *x_f16_t, const W4GroupWeight &w, aclTensor *y_f16_t,
    const aclTensor *bias_opt = nullptr) {
    if (!g_cann.aclnnWeightQuantBatchMatmulV3GetWorkspaceSize ||
        !g_cann.aclnnWeightQuantBatchMatmulV3) {
        return false;
    }
    uint64_t need_ws = 0;
    aclOpExecutor *exec = nullptr;
    aclnnStatus st = g_cann.aclnnWeightQuantBatchMatmulV3GetWorkspaceSize(
        x_f16_t, w.w_t, w.scale_t, /*antiquantOffset=*/nullptr,
        /*quantScale=*/nullptr, /*quantOffset=*/nullptr, bias_opt,
        static_cast<int>(w.group_sz), /*innerPrecise=*/0,
        y_f16_t, &need_ws, &exec);
    if (st != 0) return false;
    if (!ensure_workspace(ws, ws_cap, need_ws)) return false;
    return g_cann.aclnnWeightQuantBatchMatmulV3(ws, need_ws, exec, stream) == 0;
}

} // namespace qwen_cann
