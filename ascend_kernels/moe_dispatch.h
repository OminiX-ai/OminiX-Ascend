#pragma once
#include "router_topk.h"

namespace ominix_moe {
using namespace AscendC;

// Small expert-parallel batches. One core per token computes the inverse
// indices and copies each selected row into its expert group. Use the input
// slot to break ties exactly as in MoeInitRoutingV3. A separate core writes
// all INT64 group counts, including zeros when a rank has no selected rows.
//
// Packed input: payload, K IDs, K FP32 weights and optional alignment.
// Direct input: a contiguous FP16 activation matrix and a separate ID matrix.
// Weights have already been masked by the GLM router for the direct path.
template<int32_t H, int32_t K, bool Packed, bool Half>
__aicore__ inline void expand(GM_ADDR packets, GM_ADDR ids, GM_ADDR expanded, GM_ADDR row_idx,
                              GM_ADDR group_counts, GM_ADDR masked, int64_t tokens64,
                              int64_t first64, int64_t last64) {
    constexpr int32_t Packet = Packed ? H + 64 : H;
    constexpr int32_t Metadata = Packed ? 16 : K;
    constexpr int32_t MaxRows = 8;
    static_assert(H % 32 == 0 && K <= 8 && (Packed || K == 8));
    const int32_t rows = static_cast<int32_t>(tokens64);
    const int32_t first = static_cast<int32_t>(first64);
    const int32_t local = static_cast<int32_t>(last64) - first;
    const int32_t block = GetBlockIdx();
    if (rows < 1 || rows > MaxRows || block > rows || local < 1 || local > 64) return;

    TPipe pipe;
    TBuf<TPosition::VECCALC> meta_buf, x_buf, counts_buf, idx_buf, mw_buf;
    pipe.InitBuffer(meta_buf, MaxRows * 64);
    pipe.InitBuffer(x_buf, H);
    pipe.InitBuffer(counts_buf, 64 * 8);
    pipe.InitBuffer(idx_buf, 32);
    TBuf<TPosition::VECCALC> float_buf;
    if constexpr (Packed) pipe.InitBuffer(mw_buf, 32);
    if constexpr (Packed && Half) pipe.InitBuffer(float_buf, 32);
    auto meta = meta_buf.Get<int32_t>();
    auto x = x_buf.Get<int8_t>();
    auto cnt = counts_buf.Get<int32_t>();
    auto idx = idx_buf.Get<int32_t>();
    GlobalTensor<int8_t> src, dst;
    GlobalTensor<int32_t> groups, indices, info;
    GlobalTensor<uint16_t> weights;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packets));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(expanded));
    groups.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(group_counts));
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(row_idx));
    if constexpr (Packed) {
        weights.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(masked));
        info.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(packets));
        DataCopyParams fields{static_cast<uint16_t>(rows), 2, H/32, 0};
        DataCopy(meta, info[H/4], fields);
    } else {
        info.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ids));
        DataCopy(meta, info, rows * K);
    }
    if (block == rows) {
        // GroupedMatmulV5 consumes INT64 counts. Counts fit in the low
        // word since at most 64 input slots are expanded by this kernel.
        Duplicate(cnt, int32_t(0), 128);
        PipeBarrier<PIPE_ALL>();
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t j = 0; j < K; ++j) {
                int32_t e = meta.GetValue(r * Metadata + j) - first;
                if (e >= 0 && e < local) cnt.SetValue(2 * e, cnt.GetValue(2 * e) + 1);
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams bytes{1, static_cast<uint32_t>(local * 8), 0, 0, 0};
        DataCopyPad(groups, cnt, bytes);
        return;
    }

    DataCopy(x, src[block * Packet], H);
    PipeBarrier<PIPE_ALL>();
    for (int32_t j = 0; j < K; ++j) {
        const int32_t slot = block * Metadata + j;
        const int32_t expert = meta.GetValue(slot);
        int32_t pos = -1;
        float w = 0.0f;
        if (expert >= first && expert < first + local) {
            if constexpr (Packed) w = meta_buf.Get<float>().GetValue(slot + K);
            pos = 0;
            for (int32_t r = 0; r < rows; ++r) {
                for (int32_t t = 0; t < K; ++t) {
                    const int32_t other = r * Metadata + t;
                    const int32_t id = meta.GetValue(other);
                    pos += (id >= first && (id < expert || (id == expert && other < slot)));
                }
            }
            DataCopy(dst[pos * H], x, H);
        }
        idx.SetValue(j, pos);
        if constexpr (Packed && Half) float_buf.Get<float>().SetValue(j, w);
        if constexpr (Packed && !Half) {
            mw_buf.Get<uint16_t>().SetValue(j, ominix_router::f32_to_bf16_rne(w));
        }
    }
    PipeBarrier<PIPE_ALL>();
    DataCopyExtParams idx_bytes{1, K * 4, 0, 0, 0};
    DataCopyPad(indices[block * K], idx, idx_bytes);
    if constexpr (Packed) {
        if constexpr (Half) {
            Cast(mw_buf.Get<half>(), float_buf.Get<float>(), RoundMode::CAST_RINT, K);
            PipeBarrier<PIPE_ALL>();
        }
        DataCopyExtParams mask_bytes{1, K * 2, 0, 0, 0};
        DataCopyPad(weights[block * K], mw_buf.Get<uint16_t>(), mask_bytes);
    }
}
} // namespace ominix_moe
