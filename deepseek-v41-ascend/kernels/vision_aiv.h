#pragma once
#include "kernel_operator.h"

using namespace AscendC;

// Keep the BF16 bias rounding point before the two FP32 products per
// rotation. Q and V go directly into head-major storage for attention.
extern "C" __global__ __aicore__ void dsv41_vision_qkv(
    GM_ADDR mm, GM_ADDR bias, GM_ADDR ct, GM_ADDR st, GM_ADDR q, GM_ADDR k,
    GM_ADDR v, int64_t n, int64_t tile) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int H = 1024, D = 64, R = D / 2, C = 3 * H;
    if (n <= GetBlockIdx() || n > 9216 || tile != 128) return;
    GlobalTensor<bfloat16_t> xm, bm, qm, km, vm;
    GlobalTensor<float> cm, sm;
    xm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mm));
    bm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bias));
    qm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));
    km.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));
    vm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    cm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ct));
    sm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(st));
    TPipe pipe;
    TBuf<TPosition::VECCALC> xb, bb, trig, fb, ab, tb;
    pipe.InitBuffer(xb, 2 * C);
    pipe.InitBuffer(bb, 4 * C);
    pipe.InitBuffer(trig, 4 * D);
    pipe.InitBuffer(fb, 4 * C);
    pipe.InitBuffer(ab, 4 * 2 * H);
    pipe.InitBuffer(tb, 4 * 2 * H);
    auto x = xb.Get<bfloat16_t>();
    auto b = bb.Get<float>();
    auto f = fb.Get<float>();
    auto a = ab.Get<float>();
    auto t = tb.Get<float>();
    auto c = trig.Get<float>();
    auto s = c[R];
    DataCopy(x, bm, C);
    PipeBarrier<PIPE_ALL>();
    Cast(b, x, RoundMode::CAST_NONE, C);
    PipeBarrier<PIPE_ALL>();
    const BinaryRepeatParams broadcast{1, 1, 1, 8, 8, 0};
    const BinaryRepeatParams pair{1, 1, 1, 8, 8, 8};
    // Round only the output width of QK. The PV reduction keeps the
    // true patch count because changing its K can change BF16 rounding.
    const int ld = (n + 63) / 64 * 64;
    const DataCopyParams keys{16, 4, 0, uint16_t(4 * (ld - 1))};
    const DataCopyParams scatter{16, 4, 0, uint16_t(4 * (n - 1))};
    for (int row = GetBlockIdx(); row < n; row += GetBlockNum()) {
        DataCopy(x, xm[row * C], C);
        DataCopy(c, cm[row * R], R);
        DataCopy(s, sm[row * R], R);
        PipeBarrier<PIPE_ALL>();
        Cast(f, x, RoundMode::CAST_NONE, C);
        PipeBarrier<PIPE_V>();
        Add(f, f, b, C);
        PipeBarrier<PIPE_V>();
        Cast(x, f, RoundMode::CAST_RINT, C);
        PipeBarrier<PIPE_V>();
        Cast(f, x, RoundMode::CAST_NONE, 2 * H);
        PipeBarrier<PIPE_V>();
        // 16 Q heads and 16 K heads share the same axial cos/sin row.
        Mul(a, f, c, R, 32, broadcast);
        Mul(a[R], f[R], c, R, 32, broadcast);
        Mul(t, f[R], s, R, 32, broadcast);
        Mul(t[R], f, s, R, 32, broadcast);
        PipeBarrier<PIPE_V>();
        Sub(f, a, t, R, 32, pair);
        Add(f[R], a[R], t[R], R, 32, pair);
        PipeBarrier<PIPE_V>();
        Cast(x, f, RoundMode::CAST_RINT, 2 * H);
        PipeBarrier<PIPE_ALL>();
        // Each Q tile is contiguous across heads. The final tile has
        // its own head stride. K and V keep the full sequence stride.
        const int start = row - row % tile;
        const int extent = n - start < tile ? n - start : tile;
        const DataCopyParams stride{16, 4, 0, uint16_t(4 * (extent - 1))};
        DataCopy(qm[start * H + (row - start) * D], x, stride);
        DataCopy(km[row * D], x[H], keys);
        DataCopy(vm[row * D], x[2 * H], scatter);
        PipeBarrier<PIPE_ALL>();
    }
}

// Process scaled scores in the same 64-lane order as the reference reduction.
extern "C" __global__ __aicore__ void dsv41_vision_softmax(
    GM_ADDR x, GM_ADDR y, int64_t m, int64_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (m <= 0 || m > 2048 || n < 128 || n > 9216) return;
    constexpr int T = 9216;
    const uint32_t pitch = (n + 63) / 64 * 64;
    const uint8_t repeats = pitch / 64;
    TPipe pipe;
    TBuf<TPosition::VECCALC> ib, fb, ab, mb, bb, ob;
    pipe.InitBuffer(ib, T * 4);
    pipe.InitBuffer(ob, T * 4);
    pipe.InitBuffer(fb, T * 4);
    pipe.InitBuffer(ab, 256);
    pipe.InitBuffer(mb, 256);
    pipe.InitBuffer(bb, 256);
    GlobalTensor<uint16_t> in, out;
    in.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(x));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(y));
    auto f = fb.Get<float>();
    auto a = ab.Get<float>();
    auto mx = mb.Get<float>();
    auto b = bb.Get<float>();
    DataCopyExtParams p{1, uint32_t(n * 2), 0, 0, 0};
    DataCopyPadExtParams<uint16_t> pad{true, 0, uint8_t((16 - n % 16) % 16), uint16_t(0xff80)};
    const BinaryRepeatParams broadcast{1, 1, 0, 8, 8, 0};
    auto ready = pipe.AllocEventID<HardEvent::MTE2_V>();
    auto done = pipe.AllocEventID<HardEvent::V_MTE3>();
    auto free0 = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
    auto free1 = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
    int slot = 0;
    const int first = GetBlockIdx();
    const int stride = GetBlockNum();
    // Fill the last vector of each input slot once. DMA overwrites
    // valid elements, with negative infinity in the final partial block.
    // The exponential then contributes zero outside the logical row.
    if (pitch != n) {
        Duplicate(ib.Get<uint16_t>()[pitch - 64], uint16_t(0xff80), 64);
        Duplicate(ib.Get<uint16_t>()[T + pitch - 64], uint16_t(0xff80), 64);
        PipeBarrier<PIPE_ALL>();
    }
    for (int r = first; r < m; r += stride) {
        auto reuse = slot ? free1 : free0;
        if (r - first >= 2 * stride) WaitFlag<HardEvent::MTE3_MTE2>(reuse);
        auto raw = ib.Get<uint16_t>()[slot * T];
        DataCopyPad(raw, in[r * pitch], p, pad);
        SetFlag<HardEvent::MTE2_V>(ready);
        WaitFlag<HardEvent::MTE2_V>(ready);
        Cast(f, ib.Get<bfloat16_t>()[slot * T], RoundMode::CAST_NONE, pitch);
        PipeBarrier<PIPE_V>();
        Muls(f, f, 0.125f, pitch);
        PipeBarrier<PIPE_V>();
        Max(a, f, f[64], 64);
        PipeBarrier<PIPE_V>();
        if (repeats > 2) {
            Max(a, f[128], a, 64, uint8_t(repeats - 2), BinaryRepeatParams{1, 1, 1, 0, 8, 0});
            PipeBarrier<PIPE_V>();
        }
        WholeReduceMax(mx, a, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Brcb(b, mx, 1, BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        Sub(f, f, b, 64, repeats, broadcast);
        PipeBarrier<PIPE_V>();
        Exp(f, f, pitch);
        PipeBarrier<PIPE_V>();
        // Preserve ACLNN's serial 64-lane accumulation, horizontal
        // reduction and final division. A reciprocal multiply or a
        // tree across chunks changes some rounded BF16 probabilities.
        Add(a, f, f[64], 64);
        PipeBarrier<PIPE_V>();
        if (repeats > 2) {
            Add(a, f[128], a, 64, uint8_t(repeats - 2), BinaryRepeatParams{1, 1, 1, 0, 8, 0});
            PipeBarrier<PIPE_V>();
        }
        WholeReduceSum(mx, a, 64, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Brcb(b, mx, 1, BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        Div(f, f, b, 64, repeats, broadcast);
        PipeBarrier<PIPE_V>();
        Cast(ob.Get<bfloat16_t>()[slot * T], f, RoundMode::CAST_RINT, pitch);
        SetFlag<HardEvent::V_MTE3>(done);
        WaitFlag<HardEvent::V_MTE3>(done);
        DataCopyPad(out[r * n], ob.Get<uint16_t>()[slot * T], p);
        if (m - r > 2 * stride) SetFlag<HardEvent::MTE3_MTE2>(reuse);
        slot ^= 1;
    }
    PipeBarrier<PIPE_ALL>();
    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(free1);
    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(free0);
    pipe.ReleaseEventID<HardEvent::V_MTE3>(done);
    pipe.ReleaseEventID<HardEvent::MTE2_V>(ready);
}

// The reference materializes SiLU as BF16 before multiplying by Up.
extern "C" __global__ __aicore__ void dsv41_vision_ffn(GM_ADDR gu, GM_ADDR out,
                                                         int64_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int I = 2816, Tile = 2, W = I * Tile;
    if (n <= 0 || n > 9216) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> xb, gb, ub, tb;
    pipe.InitBuffer(xb, 2 * 2 * W * 2);
    pipe.InitBuffer(gb, W * 4);
    pipe.InitBuffer(ub, W * 4);
    pipe.InitBuffer(tb, W * 4);
    auto g = gb.Get<float>();
    auto u = ub.Get<float>();
    auto t = tb.Get<float>();
    GlobalTensor<bfloat16_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gu));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));
    auto ready = pipe.AllocEventID<HardEvent::MTE2_V>();
    auto done = pipe.AllocEventID<HardEvent::V_MTE3>();
    auto free0 = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
    auto free1 = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
    int slot = 0;
    const int first = GetBlockIdx() * Tile;
    const int pitch = GetBlockNum() * Tile;
    for (int row = first; row < n; row += pitch) {
        const int rows = n - row < Tile ? int(n - row) : Tile;
        const int size = rows * I;
        auto reuse = slot ? free1 : free0;
        if (row - first >= 2 * pitch) WaitFlag<HardEvent::MTE3_MTE2>(reuse);
        auto x = xb.Get<bfloat16_t>()[slot * 2 * W];
        DataCopyParams p{uint16_t(rows), I / 16, I / 16, 0};
        DataCopy(x, src[2 * row * I], p);
        DataCopy(x[W], src[(2 * row + 1) * I], p);
        SetFlag<HardEvent::MTE2_V>(ready);
        WaitFlag<HardEvent::MTE2_V>(ready);
        Cast(g, x, RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Muls(t, g, -1.f, size);
        PipeBarrier<PIPE_V>();
        Exp(t, t, size);
        PipeBarrier<PIPE_V>();
        Adds(t, t, 1.f, size);
        PipeBarrier<PIPE_V>();
        Div(g, g, t, size);
        PipeBarrier<PIPE_V>();
        Cast(x, g, RoundMode::CAST_RINT, size);
        Cast(u, x[W], RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Cast(g, x, RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Mul(g, g, u, size);
        PipeBarrier<PIPE_V>();
        Cast(x, g, RoundMode::CAST_RINT, size);
        SetFlag<HardEvent::V_MTE3>(done);
        WaitFlag<HardEvent::V_MTE3>(done);
        DataCopy(dst[row * I], x, size);
        if (n - row > 2 * pitch) SetFlag<HardEvent::MTE3_MTE2>(reuse);
        slot ^= 1;
    }
    PipeBarrier<PIPE_ALL>();
    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(free1);
    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(free0);
    pipe.ReleaseEventID<HardEvent::V_MTE3>(done);
    pipe.ReleaseEventID<HardEvent::MTE2_V>(ready);
}

// Gather nine spatial BF16 values per channel directly into the aligner
// input, zeroing only rows or columns outside the patch grid.
extern "C" __global__ __aicore__ void dsv41_vision_down(
    GM_ADDR x, GM_ADDR offsets, GM_ADDR y, int64_t height, int64_t width) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int H = 1024, T = H * 9;
    if (height < 1 || width < 1 || height > 9216 || width > 9216 || height * width > 9216) return;
    const int cols = (width + 2) / 3;
    const int cells = ((height + 2) / 3) * cols;
    GlobalTensor<uint16_t> src, dst;
    GlobalTensor<uint32_t> table;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(x));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(y));
    table.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(offsets));
    TPipe pipe;
    TBuf<TPosition::VECCALC> ib, ob, idx;
    pipe.InitBuffer(ib, T * 2);
    pipe.InitBuffer(ob, T * 2);
    pipe.InitBuffer(idx, T * 4);
    auto tile = ib.Get<uint16_t>();
    auto row = ob.Get<uint16_t>();
    auto indices = idx.Get<uint32_t>();
    DataCopy(indices, table, T);
    for (int cell = GetBlockIdx(); cell < cells; cell += GetBlockNum()) {
        const int r0 = 3 * (cell / cols);
        const int c0 = 3 * (cell % cols);
        const int rows = r0 + 3 > height ? int(height) - r0 : 3;
        const int count = c0 + 3 > width ? int(width) - c0 : 3;
        if (rows < 3 || count < 3) {
            Duplicate(tile, uint16_t(0), T);
            PipeBarrier<PIPE_ALL>();
        }
        for (int j = 0; j < rows; ++j)
            DataCopy(tile[j * 3 * H], src[((r0 + j) * width + c0) * H], count * H);
        PipeBarrier<PIPE_ALL>();
        Gather(row, tile, indices, 0u, T);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst[cell * T], row, T);
        PipeBarrier<PIPE_ALL>();
    }
}

// Invert the Q packing, copying 16 heads into a whole hidden row.
// The final tile has its own (possibly one-row) stride.
extern "C" __global__ __aicore__ void dsv41_vision_merge(
    GM_ADDR source, GM_ADDR dest, int64_t n, int64_t tile) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (n <= GetBlockIdx() || n > 9216 || tile != 128) return;
    GlobalTensor<uint16_t> in, out;
    in.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(source));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(dest));
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, 4096);
    auto done0 = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
    auto done1 = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
    auto ready = pipe.AllocEventID<HardEvent::MTE2_MTE3>();
    const int first = GetBlockIdx();
    const int stride = GetBlockNum();
    int slot = 0;
    for (int row = first; row < n; row += stride) {
        const int start = row - row % tile;
        const int extent = n - start < tile ? n - start : tile;
        const DataCopyParams pack{16, 4, uint16_t(4 * (extent - 1)), 0};
        auto done = slot ? done1 : done0;
        if (row - first >= 2 * stride) WaitFlag<HardEvent::MTE3_MTE2>(done);
        auto x = scratch.Get<uint16_t>()[slot * 1024];
        DataCopy(x, in[start * 1024 + (row - start) * 64], pack);
        SetFlag<HardEvent::MTE2_MTE3>(ready);
        WaitFlag<HardEvent::MTE2_MTE3>(ready);
        DataCopy(out[row * 1024], x, 1024);
        if (n - row > 2 * stride) SetFlag<HardEvent::MTE3_MTE2>(done);
        slot ^= 1;
    }
    PipeBarrier<PIPE_ALL>();
    pipe.ReleaseEventID<HardEvent::MTE2_MTE3>(ready);
    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(done1);
    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(done0);
}
