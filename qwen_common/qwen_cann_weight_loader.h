#pragma once
#include "qwen_cann_nz_ops.h"

namespace qwen_cann {

// Consecutive output channels of one matrix in the original host layout.
struct WeightRows {
    const void *data;
    int64_t rows;
};

// Build the same INT8 [K,N] and FP32 scales as the host loader. Some speech
// GEMV paths also need [N,K], which is already the quantizer's output.
// Call only during weight initialization, before capturing any graphs.
template<class Quantize>
bool try_quantized_upload(aclrtStream stream, void *&ws, size_t &cap,
                          const std::vector<WeightRows> &parts,
                          int64_t k, int64_t stride, int64_t col,
                          size_t elem_size, bool keep_rows,
                          W8A8Weight &weight, Quantize quantize) {
    if (parts.empty() || k < 32 || k > 12288 || k % 32 ||
        stride < k || stride > INT32_MAX || stride % 16 || col < 0 ||
        col > stride - k || col % 16 || (elem_size != 2 && elem_size != 4) ||
        !g_cann.aclnnPermuteGetWorkspaceSize || !g_cann.aclnnPermute ||
        !g_cann.aclCreateIntArray || !g_cann.aclDestroyIntArray) return false;
    int64_t n = 0;
    for (const auto &part : parts) {
        if (!part.data || part.rows <= 0 || part.rows > INT32_MAX - n) return false;
        n += part.rows;
    }
    keep_rows = keep_rows && k % 1024 == 0 && n % 16 == 0;
    const size_t bytes = static_cast<size_t>(n) * k;
    const size_t row_bytes = static_cast<size_t>(stride) * elem_size;
    const size_t offset = keep_rows ? 0 : (bytes + 511) & ~size_t(511);
    // Limit temporary BF16/FP16/FP32 space even for the full vocabulary.
    const size_t staging = std::max(row_bytes, size_t(4) << 20);
    if (!ensure_workspace(ws, cap, offset + staging)) return false;

    auto fill = [&](void *nd, size_t) {
        if (keep_rows && g_cann.aclrtMalloc(&weight.w_rm_dev, bytes,
                                             ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return false;
        auto *nk = static_cast<uint8_t *>(keep_rows ? weight.w_rm_dev : ws);
        auto *stage = static_cast<uint8_t *>(ws) + offset;
        auto *scales = static_cast<float *>(weight.scale_dev);
        const int64_t chunk = (cap - offset) / row_bytes;
        int64_t next = 0;
        for (const auto &part : parts) {
            const auto *src = static_cast<const uint8_t *>(part.data);
            for (int64_t r = 0; r < part.rows; r += chunk) {
                const int64_t count = std::min(chunk, part.rows - r);
                if (g_cann.aclrtMemcpy(stage, cap - offset, src + r * row_bytes,
                                       count * row_bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
                    !quantize(stream, stage + col * elem_size, nk + next * k, scales + next,
                              count, k, stride) ||
                    g_cann.aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
                next += count;
            }
        }

        // Staging can now hold the transpose workspace. Finish the operation
        // before W8A8Weight reuses the full buffer for the optional NZ cast.
        auto *in = create_nd_tensor(nk, ACL_INT8, {n, k});
        auto *out = create_nd_tensor(nd, ACL_INT8, {k, n});
        int64_t order[] = {1, 0};
        auto *perm = g_cann.aclCreateIntArray(order, 2);
        uint64_t size = 0;
        aclOpExecutor *exec = nullptr;
        const bool ok = in && out && perm &&
            g_cann.aclnnPermuteGetWorkspaceSize(in, perm, out, &size, &exec) == 0 &&
            size <= cap - offset &&
            g_cann.aclnnPermute(size ? stage : nullptr, size, exec, stream) == 0 &&
            g_cann.aclrtSynchronizeStream(stream) == ACL_SUCCESS;
        if (perm) g_cann.aclDestroyIntArray(perm);
        destroy_tensor(in);
        destroy_tensor(out);
        return ok;
    };
    std::vector<float> initial_scales(n, 0.f);
    return weight.init_i8_kn(stream, ws, cap, initial_scales.data(), k, n, true, fill);
}

} // namespace qwen_cann
