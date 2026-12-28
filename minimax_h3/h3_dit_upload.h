#pragma once

#include "h3_quant_cache.h"
#include "../qwen_common/qwen_cann_nz_ops.h"

#include <acl/acl.h>
#include <hccl/hccl.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace h3 {

// Each rank sends one consecutive slice of each INT8 matrix. The send,
// gather and format cast are ordered on the same stream, so all four
// projections can reuse the same device workspace. Only the pinned CPU
// slices need separate storage until the final cast has finished.
class DiTUpload {
    aclrtStream stream_;
    HcclComm comm_;
    int rank_, world_;
    void *&workspace_;
    size_t &capacity_;
    static constexpr size_t slot = 20ULL << 20;
    static constexpr size_t nd_size = 148ULL << 20;
    static constexpr size_t queue_depth = 4;
    void *host_ = nullptr;
    size_t used_ = 0;

public:
    DiTUpload(aclrtStream s, HcclComm comm, int r, int world, void *&ws, size_t &cap)
        : stream_(s), comm_(comm), rank_(r), world_(world), workspace_(ws), capacity_(cap) {
        if (world == 8 && ws && cap >= slot + nd_size && g_cann.has_quant_matmul_nz() &&
            g_cann.aclrtMemcpyAsync && aclrtMallocHost(&host_, queue_depth * slot) != ACL_SUCCESS)
            host_ = nullptr;
    }
    DiTUpload(const DiTUpload &) = delete;
    DiTUpload &operator=(const DiTUpload &) = delete;
    ~DiTUpload() {
        if (host_) {
            finish();
            aclrtFreeHost(host_);
        }
    }

    bool finish() {
        if (!used_) return true;
        if (g_cann.aclrtSynchronizeStream(stream_) != ACL_SUCCESS) return false;
        used_ = 0;
        return true;
    }

    bool add(qwen_cann::W8A8Weight &out, const Int8Matrix &matrix,
             const std::vector<float> &scales, int k, int n) {
        const size_t bytes = matrix.size(), count = scales.size() * sizeof(float);
        if (bytes != size_t(k) * n || scales.size() != size_t(n) || bytes % world_) return false;
        const size_t part = bytes / world_;
        const auto *src = matrix.data() + part * rank_;
        if (!host_ || part + count > slot || bytes > nd_size || (k % 16) || (n % 32)) {
            if (!finish()) return false;
            auto fill = [&](void *dst, size_t len) {
                return len == bytes && qwen_cann::ensure_workspace(workspace_, capacity_, part) &&
                       g_cann.aclrtMemcpy(workspace_, part, src, part, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
                       HcclAllGather(workspace_, dst, part, HCCL_DATA_TYPE_INT8, comm_, stream_) == HCCL_SUCCESS &&
                       g_cann.aclrtSynchronizeStream(stream_) == ACL_SUCCESS;
            };
            return out.init_i8_kn(stream_, workspace_, capacity_, scales.data(), k, n, true, fill);
        }
        if (used_ == queue_depth && !finish()) return false;
        auto *staging = static_cast<uint8_t *>(host_) + used_++ * slot;
        std::memcpy(staging, src, part);
        std::memcpy(staging + part, scales.data(), count);

        auto *shard = static_cast<uint8_t *>(workspace_);
        auto *nd = shard + slot;
        auto *scratch = nd + nd_size;
        out.release();
        out.K = k;
        out.N = n;
        if (g_cann.aclrtMalloc(&out.w_dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            g_cann.aclrtMalloc(&out.scale_dev, count, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return false;
        out.scale_t = qwen_cann::create_nd_tensor(out.scale_dev, ACL_FLOAT, {n});
        auto *view = qwen_cann::create_nd_tensor(nd, ACL_INT8, {k, n});
        if (!view) return false;
        int64_t *storage = nullptr;
        uint64_t dims = 0;
        int layout = 0;
        bool ok = out.scale_t && g_cann.aclnnNpuFormatCastCalculateSizeAndFormat(
            view, qwen_cann::kFormatFractalNz, ACL_INT8, &storage, &dims, &layout) == 0 &&
            storage && dims;
        size_t total = 1;
        if (ok) {
            for (uint64_t i = 0; i < dims; ++i) total *= storage[i];
            if (total == bytes) {
                int64_t shape[2] = {k, n}, strides[2] = {n, 1};
                out.w_t = g_cann.aclCreateTensor(shape, 2, ACL_INT8, strides, 0,
                                                static_cast<aclFormat>(layout), storage, dims, out.w_dev);
            }
        }
        std::free(storage);
        uint64_t required = 0;
        aclOpExecutor *exec = nullptr;
        ok = ok && out.w_t &&
             g_cann.aclnnNpuFormatCastGetWorkspaceSize(view, out.w_t, &required, &exec) == 0 &&
             required <= capacity_ - slot - nd_size &&
             g_cann.aclrtMemcpyAsync(out.scale_dev, count, staging + part, count,
                                     ACL_MEMCPY_HOST_TO_DEVICE, stream_) == ACL_SUCCESS &&
             g_cann.aclrtMemcpyAsync(shard, part, staging, part,
                                     ACL_MEMCPY_HOST_TO_DEVICE, stream_) == ACL_SUCCESS &&
             HcclAllGather(shard, nd, part, HCCL_DATA_TYPE_INT8, comm_, stream_) == HCCL_SUCCESS &&
             g_cann.aclnnNpuFormatCast(scratch, required, exec, stream_) == 0;
        qwen_cann::destroy_tensor(view);
        out.is_nz = ok;
        return ok;
    }
};

} // namespace h3
