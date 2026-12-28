#pragma once
#include "kernel_operator.h"

namespace dsv41_rope {
using namespace AscendC;

// Each block reads the last 64 BF16 channels of consecutive heads. The
// two F32 angle tables are shared by all heads at the same token. Keep
// the interleaved pair swap and both products in FP32 until the final cast.
template<int Group>
__aicore__ inline void staged(GM_ADDR data, GM_ADDR cos, GM_ADDR sin,
                              int32_t tokens, int32_t heads, int32_t width) {
    constexpr int R = 64;
    if (tokens <= 0 || heads <= 0 || width < R || (width & 15) != 0) return;

    const bool single = heads == 1;
    if (Group < heads || Group % heads) return;
    const int per = Group / heads;
    const int begin = GetBlockIdx() * per;
    if (begin >= tokens) return;
    GlobalTensor<bfloat16_t> x;
    GlobalTensor<float> c, s;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(data));
    c.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(cos));
    s.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sin));
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> read_queue;
    TQue<QuePosition::VECOUT, 2> write_queue;
    TBuf<TPosition::VECCALC> xf, yf, mask;
    pipe.InitBuffer(read_queue, 2, Group * R * 10);
    pipe.InitBuffer(write_queue, 2, Group * R * 2);
    pipe.InitBuffer(xf, Group * R * 4);
    pipe.InitBuffer(yf, Group * R * 4);
    pipe.InitBuffer(mask, Group * R * 4);

    auto a = xf.Get<float>(), b = yf.Get<float>();

    auto offset = mask.Get<int32_t>();
    uint64_t even[2] = {0x5555555555555555ULL, 0};
    uint64_t odd[2] = {0xaaaaaaaaaaaaaaaaULL, 0};
    const UnaryRepeatParams contig{1, 1, 8, 8};
    const BinaryRepeatParams trig{1, 1, 1, 8, 8, 0};
    CreateVecIndex(offset, int32_t(0), Group * R);
    PipeBarrier<PIPE_V>();
    ShiftLeft(offset, offset, int32_t(2), Group * R);
    PipeBarrier<PIPE_V>();
    Adds(offset, offset, int32_t(4), even, Group, contig);
    PipeBarrier<PIPE_V>();
    Adds(offset, offset, int32_t(-4), odd, Group, contig);

    PipeBarrier<PIPE_V>();
    for (int token = begin; token < tokens; token += GetBlockNum() * per) {
        const int steps = tokens-token < per ? tokens-token : per;
        const int size = steps * heads;
        const int elems = size * R;
        const int64_t at = int64_t(token) * heads * width + width - R;
        const uint16_t gap = (width - R) / 16;
        auto raw = read_queue.AllocTensor<bfloat16_t>();
        auto angles = raw.ReinterpretCast<float>();
        DataCopy(raw, x[at], DataCopyParams{uint16_t(size), 4, gap, 0});
        DataCopy(angles[Group * R / 2], c[int64_t(token) * R], steps * R);
        DataCopy(angles[Group * R * 3 / 2], s[int64_t(token) * R], steps * R);
        read_queue.EnQue(raw);
        auto input = read_queue.DeQue<bfloat16_t>();
        auto ct = input.ReinterpretCast<float>()[Group * R / 2];
        auto st = input.ReinterpretCast<float>()[Group * R * 3 / 2];
        Cast(a, input, RoundMode::CAST_NONE, elems);
        PipeBarrier<PIPE_V>();
        Gather(b, a, offset.ReinterpretCast<uint32_t>(), 0u, elems);
        PipeBarrier<PIPE_V>();
        Muls(b, b, -1.f, even, size, contig);
        PipeBarrier<PIPE_V>();
        if (single) {
            Mul(a, a, ct, elems);
            Mul(b, b, st, elems);
        } else {
            for (int i=0; i<steps; ++i) {
                const int j = i * heads * R;
                Mul(a[j], a[j], ct[i*R], R, heads, trig);
                Mul(b[j], b[j], st[i*R], R, heads, trig);
            }
        }
        read_queue.FreeTensor(input);
        PipeBarrier<PIPE_V>();
        Add(a, a, b, elems);
        PipeBarrier<PIPE_V>();
        auto y = write_queue.AllocTensor<bfloat16_t>();
        Cast(y, a, RoundMode::CAST_RINT, elems);
        PipeBarrier<PIPE_V>();
        write_queue.EnQue(y);
        auto dest = write_queue.DeQue<bfloat16_t>();
        DataCopy(x[at], dest, DataCopyParams{uint16_t(size), 4, 0, gap});
        write_queue.FreeTensor(dest);
    }
}
} // namespace dsv41_rope
