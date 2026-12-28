#pragma once
#include "kernel_operator.h"

namespace ominix_euler {
using namespace AscendC;

// Offset and pitch are multiples of 32 bytes. Only the last tile can end
// in a partial DMA block. Never round a global-memory transfer past count.
template <typename T>
__aicore__ inline void read_tile(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t count) {
    if (count % (32 / sizeof(T)) == 0) {
        DataCopy(dst, src, count);
    } else {
        DataCopyExtParams p{1, uint32_t(count * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(dst, src, p, pad);
    }
}

template <typename T>
__aicore__ inline void write_tile(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t count) {
    if (count % (32 / sizeof(T)) == 0) {
        DataCopy(dst, src, count);
    } else {
        DataCopyExtParams p{1, uint32_t(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst, src, p);
    }
}

// Update the latent in FP32. With a half predictor, also publish the same
// value rounded to FP16 for the next attention step.
template <bool Half>
__aicore__ inline void update(GM_ADDR latent, GM_ADDR prediction, GM_ADDR rounded, int64_t n, float coeff) {
    constexpr int Tile = 8192, Stages = 2;
    static_assert(Tile % 16 == 0 && Stages * Tile * (Half ? 10 : 8) <= 192 * 1024);
    const int64_t first = int64_t(GetBlockIdx()) * Tile;
    if (first >= n) return;
    const int64_t pitch = int64_t(GetBlockNum()) * Tile;
    GlobalTensor<float> x, v;
    GlobalTensor<half> p, out;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(latent));
    if constexpr (Half) {
        p.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(prediction));
        out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rounded));
    } else {
        v.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(prediction));
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> xb, vb, hb;
    pipe.InitBuffer(xb, Stages * Tile * sizeof(float));
    pipe.InitBuffer(vb, Stages * Tile * sizeof(float));
    if constexpr (Half) pipe.InitBuffer(hb, Stages * Tile * sizeof(half));
    // Input DMA for the next tile can overlap the current tile.
    // Only post a reuse event if another tile will overwrite this slot.
    auto read = pipe.AllocEventID<HardEvent::MTE2_V>();
    auto done = pipe.AllocEventID<HardEvent::V_MTE3>();
    auto reuse0 = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
    auto reuse1 = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
    int slot = 0;
    for (int64_t pos = first; pos < n;) {
        const uint32_t count = n - pos < Tile ? uint32_t(n - pos) : Tile;
        const auto reuse = slot == 0 ? reuse0 : reuse1;
        if (pos - first >= Stages * pitch) WaitFlag<HardEvent::MTE3_MTE2>(reuse);
        auto a = xb.Get<float>()[slot * Tile];
        auto b = vb.Get<float>()[slot * Tile];
        read_tile(a, x[pos], count);
        if constexpr (Half) read_tile(hb.Get<half>()[slot * Tile], p[pos], count);
        else read_tile(b, v[pos], count);
        SetFlag<HardEvent::MTE2_V>(read);
        WaitFlag<HardEvent::MTE2_V>(read);
        if constexpr (Half) {
            Cast(b, hb.Get<half>()[slot * Tile], RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
        }
        Axpy(a, b, coeff, count);
        if constexpr (Half) {
            PipeBarrier<PIPE_V>();
            Cast(hb.Get<half>()[slot * Tile], a, RoundMode::CAST_RINT, count);
        }
        SetFlag<HardEvent::V_MTE3>(done);
        WaitFlag<HardEvent::V_MTE3>(done);
        write_tile(x[pos], a, count);
        if constexpr (Half) write_tile(out[pos], hb.Get<half>()[slot * Tile], count);
        if (n - pos > Stages * pitch) SetFlag<HardEvent::MTE3_MTE2>(reuse);
        if (n - pos <= pitch) break;
        pos += pitch;
        slot ^= 1;
    }
    PipeBarrier<PIPE_ALL>();
    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(reuse1);
    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(reuse0);
    pipe.ReleaseEventID<HardEvent::V_MTE3>(done);
    pipe.ReleaseEventID<HardEvent::MTE2_V>(read);
}
} // namespace ominix_euler
