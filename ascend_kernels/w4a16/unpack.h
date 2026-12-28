#pragma once
#include "kernel_operator.h"
using namespace AscendC;
// Consume one K strip of 128 output columns per vector subblock.
// Group-32 BF16 needs FP32 products with one final round to BF16.
// Group-128 FP16 follows the native half-precision path.
template <typename T, int KT, int NT, int G> struct Unpack {
    static_assert(KT % G == 0 || G % KT == 0);
    static_assert(NT == 64 || NT == 128 || NT == 256);
    static constexpr int Count = KT * NT;
    static constexpr int ScaleRows = (KT + G - 1) / G;
    static constexpr int Strip = KT < G ? KT : G;
    static constexpr bool Brain = std::is_same_v<T, bfloat16_t>;
    TQue<QuePosition::VECIN, 2> iq;
    TQue<QuePosition::VECOUT, 2> oq;
    TBuf<TPosition::VECCALC> values, scale, tmp;
    __aicore__ inline void init(TPipe& p) {
        p.InitBuffer(iq, 2, Count / 2 + ScaleRows * NT * 2);
        p.InitBuffer(oq, 2, Count * 2);
        if constexpr (Brain) {
            p.InitBuffer(values, Count * 4);
            p.InitBuffer(scale, ScaleRows * NT * 4);
            p.InitBuffer(tmp, Count * 2);
        }
    }
    __aicore__ inline void read(GlobalTensor<T> scales, GlobalTensor<uint8_t> w) {
        auto input = iq.AllocTensor<uint8_t>();
        DataCopy(input, w, Count / 2);
        DataCopy(input.ReinterpretCast<T>()[Count / 4], scales,
                 ScaleRows * NT);
        iq.EnQue(input);
    }
    __aicore__ inline void expand() {
        auto input = iq.DeQue<uint8_t>();
        auto packed = input.ReinterpretCast<int4b_t>();
        auto coeff = input.ReinterpretCast<T>()[Count / 4];
        auto dst = oq.AllocTensor<T>();
        const BinaryRepeatParams b{
            1, 1, 1, uint8_t(NT / (Brain ? 8 : 16)), uint8_t(NT / (Brain ? 8 : 16)), 0};
        if constexpr (Brain) {
            auto sc = scale.Get<float>();
            auto val = values.Get<float>();
            auto mid = tmp.Get<half>();
            Cast(mid, packed, RoundMode::CAST_NONE, Count);
            Cast(sc, coeff, RoundMode::CAST_NONE, ScaleRows * NT);
            PipeBarrier<PIPE_V>();
            Cast(val, mid, RoundMode::CAST_NONE, Count);
            PipeBarrier<PIPE_V>();
#pragma unroll
            for (int j = 0; j < ScaleRows; ++j) {
                const int at = j * Strip * NT;
#pragma unroll
                for (int q = 0; q < NT; q += 64)
                    Mul(val[at + q], val[at + q], sc[j * NT + q], 64, Strip, b);
            }
            PipeBarrier<PIPE_V>();
            Cast(dst, val, RoundMode::CAST_RINT, Count);
        } else {
            Cast(dst, packed, RoundMode::CAST_NONE, Count);
            PipeBarrier<PIPE_V>();
#pragma unroll
            for (int j = 0; j < ScaleRows; ++j) {
                const int at = j * Strip * NT;
#pragma unroll
                for (int q = 0; q < NT; q += 128)
                    Mul(dst[at + q], dst[at + q], coeff[j * NT + q], (NT < 128 ? NT : 128), Strip, b);
            }
        }
        iq.FreeTensor(input);
        oq.EnQue(dst);
    }
    __aicore__ inline void store(GlobalTensor<T> y, int n) {
        auto dst = oq.DeQue<T>();
        DataCopy(y, dst, DataCopyParams{KT, NT / 16, 0, uint16_t((n - NT) / 16)});
        oq.FreeTensor(dst);
    }
};
