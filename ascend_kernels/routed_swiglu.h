#pragma once
#include "kernel_operator.h"

namespace ominix_moe {
using namespace AscendC;

// The first grouped matmul writes a compact prefix. Its remaining rows
// are reserved capacity. The second matmul uses the same group counts.
// Use the low words of the non-negative INT64 counts on the device.
template<typename T, int32_t N, bool Clipped>
__aicore__ inline void routed_swiglu(GM_ADDR src, GM_ADDR counts, GM_ADDR dst,
                                     int32_t capacity, int32_t experts) {
    const int32_t block = GetBlockIdx(), blocks = GetBlockNum();
    if (block >= capacity || experts <= 0 || experts > 64 || experts % 4) return;
    constexpr int32_t Tile = 4;
    constexpr int32_t Width = Tile * N;
    TPipe pipe;
    TBuf<TPosition::VECCALC> info_buf, f_buf, sum_buf, work_buf;
    TBuf<TPosition::VECCALC> x_buf, g_buf, u_buf, tmp_buf;
    pipe.InitBuffer(info_buf, 128 * sizeof(int32_t));
    pipe.InitBuffer(f_buf, 128 * sizeof(float));
    pipe.InitBuffer(sum_buf, 32);
    pipe.InitBuffer(work_buf, 512);
    pipe.InitBuffer(x_buf, 2 * Width * sizeof(T));
    pipe.InitBuffer(g_buf, Width * sizeof(float));
    pipe.InitBuffer(u_buf, Width * sizeof(float));
    pipe.InitBuffer(tmp_buf, Width * sizeof(float));
    auto info = info_buf.Get<int32_t>();
    auto f = f_buf.Get<float>();
    auto sum = sum_buf.Get<float>();
    auto x = x_buf.Get<T>();
    auto g = g_buf.Get<float>();
    auto u = u_buf.Get<float>();
    auto tmp = tmp_buf.Get<float>();
    GlobalTensor<int32_t> groups;
    groups.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(counts));
    GlobalTensor<T> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dst));
    DataCopy(info, groups, 2 * experts);
    PipeBarrier<PIPE_ALL>();
    Cast(f, info, RoundMode::CAST_NONE, 2 * experts);
    PipeBarrier<PIPE_V>();
    ReduceSum(sum, f, work_buf.Get<float>(), 2 * experts);
    PipeBarrier<PIPE_ALL>();
    int32_t rows = static_cast<int32_t>(sum.GetValue(0));
    if (rows > capacity) rows = capacity;

    int32_t count = rows / blocks, extra = rows % blocks;
    const int32_t begin = block * count + (block < extra ? block : extra);
    count += block < extra;
    for (int32_t i = 0; i < count; i += Tile) {
        const int32_t part = count - i < Tile ? count - i : Tile;
        const int32_t size = part * N;
        const int64_t off = static_cast<int64_t>(begin + i) * N;
        DataCopyParams gather{static_cast<uint16_t>(part), N / 16, N / 16, 0};
        DataCopy(x, input[2 * off], gather);
        DataCopy(x[Width], input[2 * off + N], gather);
        PipeBarrier<PIPE_ALL>();
        Cast(g, x, RoundMode::CAST_NONE, size);
        Cast(u, x[Width], RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        if constexpr (Clipped) {
            Mins(g, g, 10.0f, size);
            Mins(u, u, 10.0f, size);
            PipeBarrier<PIPE_V>();
            Maxs(u, u, -10.0f, size);
            Muls(tmp, g, -1.0f, size);
        } else {
            Muls(tmp, g, -1.0f, size);
            PipeBarrier<PIPE_V>();
            Mins(tmp, tmp, 80.0f, size);
            PipeBarrier<PIPE_V>();
            Maxs(tmp, tmp, -80.0f, size);
        }
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, size);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, size);
        PipeBarrier<PIPE_V>();
        // Preserve the operation order of each reference. DeepSeek
        // divides the gate, while the shared FP16 kernel divides the up branch.
        if constexpr (Clipped) {
            Div(tmp, g, tmp, size);
            PipeBarrier<PIPE_V>();
            Mul(g, tmp, u, size);
        } else {
            Div(tmp, u, tmp, size);
            PipeBarrier<PIPE_V>();
            Mul(g, g, tmp, size);
        }
        PipeBarrier<PIPE_V>();
        Cast(x, g, RoundMode::CAST_RINT, size);
        PipeBarrier<PIPE_ALL>();
        DataCopy(output[off], x, size);
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace ominix_moe
