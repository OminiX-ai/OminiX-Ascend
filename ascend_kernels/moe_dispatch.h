#pragma once
#include "router_topk.h"

namespace ominix_moe {
using namespace AscendC;

// Expand the local part of an expert-parallel batch in stable expert order.
// Launch min(48, rows + ceil(local / 8)) AIV cores. The last ceil(local / 8)
// cores write eight INT64 counts each (including zeros). The others take
// strided input rows, compute inverse indices, and copy only local payloads.
//
// Packed input: payload, K IDs, K FP32 weights and optional alignment.
// Direct input: a contiguous FP16 activation matrix and a separate ID matrix.
// Weights have already been masked by the GLM router for the direct path.
template<int32_t H, int32_t K, bool Packed, bool Half>
__aicore__ inline void expand(GM_ADDR packets, GM_ADDR ids, GM_ADDR expanded, GM_ADDR row_idx,
                              GM_ADDR group_counts, GM_ADDR masked, int64_t tokens64,
                              int64_t first64, int64_t last64) {
    // Every worker reads only the first 32 bytes of each footer to rank
    // the IDs. Row workers already copy their own payload, so include the
    // full footer there for the weights. DSpark has a shorter top-3 footer.
    constexpr int32_t Metadata = 8;
    constexpr int32_t Packet = Packed ? H + (K == 3 ? 32 : 64) : H;
    constexpr int32_t MaxRows = K == 8 ? 256 : 384;
    constexpr int32_t MaxSlots = MaxRows * Metadata;
    constexpr int32_t MaskBytes = MaxSlots / 8;
    constexpr int32_t CountsPerCore = 8;
    // Row workers need K comparisons plus the lower bound. Count workers
    // need both endpoints of an eight-expert range, even for top-3 DSpark.
    constexpr int32_t MasksPerCore = 1 + (K > CountsPerCore ? K : CountsPerCore);
    constexpr int32_t Stride = K == 8 ? 2048 : 4096;
    static_assert(H % 32 == 0 && (K == 8 || (Packed && (K == 6 || K == 3))));
    static_assert(MaxSlots <= Stride && MaskBytes % 32 == 0);
    static_assert(384 * Stride + MaxSlots <= (1 << 24));
    const int32_t rows = static_cast<int32_t>(tokens64);
    const int32_t first = static_cast<int32_t>(first64);
    const int32_t local = static_cast<int32_t>(last64) - first;
    const int32_t block = GetBlockIdx();
    const int32_t ncounts = (local + CountsPerCore - 1) / CountsPerCore;
    const int32_t workers = static_cast<int32_t>(GetBlockNum()) - ncounts;
    if (rows < 1 || rows > MaxRows || local < 1 || local > 64 ||
        workers < 1 || (block >= rows && block < workers)) return;

    TPipe pipe;
    TBuf<TPosition::VECCALC> meta_buf, x_buf, counts_buf, idx_buf, mw_buf;
    pipe.InitBuffer(meta_buf, MaxSlots * 4);
    pipe.InitBuffer(x_buf, Packet);
    pipe.InitBuffer(counts_buf, CountsPerCore * sizeof(int64_t));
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
    TBuf<TPosition::VECCALC> key_buf, seq_buf, mask_buf;
    pipe.InitBuffer(key_buf, MaxSlots * 4);
    pipe.InitBuffer(seq_buf, MaxSlots * 4);
    pipe.InitBuffer(mask_buf, MasksPerCore * MaskBytes);
    LocalTensor<float> keys = key_buf.Get<float>();
    LocalTensor<float> seq = seq_buf.Get<float>();
    LocalTensor<uint8_t> masks = mask_buf.Get<uint8_t>();
    LocalTensor<uint64_t> words = mask_buf.Get<uint64_t>();
    // Padding sorts above all local expert IDs.
    const int slots = (rows * Metadata + 63) & ~63;
    Duplicate(meta, int32_t(first + local), slots);
    CreateVecIndex(seq, 0.0f, slots);
    PipeBarrier<PIPE_ALL>();
    if constexpr (Packed) {
        weights.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(masked));
        info.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(packets));
        DataCopyParams fields{static_cast<uint16_t>(rows), 1, Packet / 32 - 1, 0};
        DataCopy(meta, info[H / 4], fields);
    } else {
        info.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ids));
        DataCopy(meta, info, rows * K);
    }
    if (block < workers) DataCopy(x, src[block * Packet], Packet);
    PipeBarrier<PIPE_ALL>();
    // Encode the sorted pair (expert, slot) in one FP32 value. For all
    // three routers the largest ID is at most 383 and slot < Stride, so
    // comparisons are exact. Ignore non-ID fields in each 8-word record.
    Cast(keys, meta, RoundMode::CAST_NONE, slots);
    PipeBarrier<PIPE_V>();
    Muls(keys, keys, static_cast<float>(Stride), slots);
    PipeBarrier<PIPE_V>();
    Add(keys, keys, seq, slots);
    PipeBarrier<PIPE_V>();
    constexpr uint64_t Valid = K == 8 ? ~0ULL
        : K == 6 ? 0x3f3f3f3f3f3f3f3fULL : 0x0707070707070707ULL;
    auto rank = [&](int32_t index) __aicore__ {
        const int32_t offset = index * (MaskBytes / 8);
        int32_t n = 0;
        for (int32_t i = 0; i < slots / 64; ++i) {
            n += GetBitCount<1>(words.GetValue(offset + i) & Valid);
        }
        return n;
    };
    if (block >= workers) {
        const int32_t start = (block - workers) * CountsPerCore;
        const int32_t n = local - start < CountsPerCore ? local - start : CountsPerCore;
        for (int32_t j = 0; j <= n; ++j) {
            Compares(masks[j * MaskBytes], keys, float((first + start + j) * Stride),
                     CMPMODE::LT, slots);
        }
        PipeBarrier<PIPE_ALL>();
        int32_t prev = rank(0);
        for (int32_t j = 0; j < n; ++j) {
            const int32_t end = rank(j + 1);
            cnt.SetValue(j * 2, end - prev);
            cnt.SetValue(j * 2 + 1, 0);
            prev = end;
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams bytes{1, static_cast<uint32_t>(n * 8), 0, 0, 0};
        DataCopyPad(groups[start * 2], cnt, bytes);
        return;
    }
    Compares(masks[K * MaskBytes], keys, float(first * Stride), CMPMODE::LT, slots);
    // Subtract the number of IDs assigned to lower ranks. The remainder
    // is the row offset expected by GroupedMatmulV5 and MoeTokenUnpermute.
    // All rows on a worker share this lower bound. Read the mask after
    // the first barrier and reuse the scalar on subsequent iterations.
    int32_t lower = 0;
    for (int32_t row = block; row < rows; row += workers) {
        if (row != block) DataCopy(x, src[row * Packet], Packet);
        for (int32_t j = 0; j < K; ++j) {
            const int32_t slot = row * Metadata + j;
            const int32_t expert = meta.GetValue(slot);
            if (expert >= first && expert < first + local) {
                Compares(masks[j * MaskBytes], keys, float(Stride * expert + slot),
                         CMPMODE::LT, slots);
            }
        }
        PipeBarrier<PIPE_ALL>();
        if (row == block) lower = rank(K);
        for (int32_t j = 0; j < K; ++j) {
            const int32_t slot = row * Metadata + j;
            const int32_t expert = meta.GetValue(slot);
            int32_t pos = -1;
            float w = 0.0f;
            if (expert >= first && expert < first + local) {
                if constexpr (Packed) w = x_buf.Get<float>().GetValue(H / 4 + K + j);
                pos = rank(j) - lower;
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
        DataCopyPad(indices[row * K], idx, idx_bytes);
        if constexpr (Packed) {
            if constexpr (Half) {
                Cast(mw_buf.Get<half>(), float_buf.Get<float>(), RoundMode::CAST_RINT, K);
                PipeBarrier<PIPE_ALL>();
            }
            DataCopyExtParams mask_bytes{1, K * 2, 0, 0, 0};
            DataCopyPad(weights[row * K], mw_buf.Get<uint16_t>(), mask_bytes);
        }
        if (row + workers < rows) PipeBarrier<PIPE_ALL>();
    }
}
} // namespace ominix_moe
