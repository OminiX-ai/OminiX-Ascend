#pragma once
#include "kernel_operator.h"

namespace qwen_weight {
using namespace AscendC;

// One scale per output channel. The loaders multiply by the reciprocal
// of the rounded FP32 scale. Dividing each element by the scale, or
// rounding through FP16 first, can change quantization near half integers.
// The image loader also accepts a column shard of a larger source tensor.
template<typename T, bool Image, bool FloatInput = false>
__aicore__ inline void quantize(
    GM_ADDR src, GM_ADDR dst, GM_ADDR scales, int64_t rows, int64_t cols, int64_t stride) {
    const int32_t n = static_cast<int32_t>(cols);
    if (rows < 1 || n < 32 || n > 12288 || n % 32 || stride < n || stride % 16) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> input, x, scratch, tmp, out, high;
    pipe.InitBuffer(input, n * sizeof(T));
    pipe.InitBuffer(x, n * 4);
    pipe.InitBuffer(scratch, n * 4);
    pipe.InitBuffer(tmp, 2048);
    pipe.InitBuffer(out, n);
    pipe.InitBuffer(high, 32);
    auto row = input.Get<T>();
    auto fp = x.Get<float>();
    auto f = scratch.Get<float>();
    auto amax = high.Get<float>();
    auto quant = out.Get<int8_t>();
    GlobalTensor<T> w;
    GlobalTensor<int8_t> y;
    GlobalTensor<float> s;
    w.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dst));
    s.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales));
    DataCopyExtParams scale_bytes{1, sizeof(float), 0, 0, 0};
    for (int64_t r = GetBlockIdx(); r < rows; r += GetBlockNum()) {
        DataCopy(row, w[r * stride], n);
        PipeBarrier<PIPE_ALL>();
        if constexpr (FloatInput) {
            DataCopy(fp, row, n);
        } else {
            Cast(fp, row, RoundMode::CAST_NONE, n);
        }
        PipeBarrier<PIPE_V>();
        Abs(f, fp, n);
        PipeBarrier<PIPE_V>();
        ReduceMax(amax, f, tmp.Get<float>(), n, false);
        PipeBarrier<PIPE_ALL>();
        const float peak = amax.GetValue(0);
        const float scale = Image ? (peak > 0.0f ? peak / 127.0f : 1.e-8f)
                                  : (peak > 1.e-12f ? peak / 127.0f : 1.0f);
        const float inv = 1.0f / scale;
        amax.SetValue(0, scale);
        Muls(fp, fp, inv, n);
        PipeBarrier<PIPE_V>();
        Cast(scratch.Get<int32_t>(), fp, RoundMode::CAST_RINT, n);
        PipeBarrier<PIPE_V>();
        Cast(fp, scratch.Get<int32_t>(), RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Cast(input.Get<half>(), fp, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Cast(quant, input.Get<half>(), RoundMode::CAST_RINT, n);
        PipeBarrier<PIPE_ALL>();
        DataCopy(y[r * n], quant, n);
        DataCopyPad(s[r], amax, scale_bytes);
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace qwen_weight
