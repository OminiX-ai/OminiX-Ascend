#include "kernel_operator.h"
using namespace AscendC;

// Attention absorbs the per-head key projection before sparse attention
// and applies the value projection afterwards. Both write [rows,H,N].
template <int K, int N, int Tile, int Rows>
__aicore__ inline void project(GM_ADDR input, GM_ADDR weight, GM_ADDR output, int rows, int heads,
                               int blocks) {
    using T = bfloat16_t;
    constexpr int Sub = K == 192 || Tile > 128 ? 64 : 128;
    constexpr int cols = N / Tile;
    constexpr int count = K / Sub;
    constexpr bool hFirst = K == 192;
    static_assert(K % Sub == 0 && N % Tile == 0);
    static_assert(Sub * Tile * 4 <= 65536 && Rows * Sub * 4 <= 65536);
    static_assert(Rows * Tile * 4 <= 131072 && K * (Rows + Tile) * 2 <= 524288);
    const int ht = heads * rows;
    GlobalTensor<T> x, w, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(input), ht * K);
    w.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(weight), heads * K * N);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(output), ht * N);
    TPipe pipe;
    TBuf<TPosition::A1> a1;
    TBuf<TPosition::A2> a2;
    TBuf<TPosition::B1> b1;
    TBuf<TPosition::B2> b2;
    TBuf<TPosition::CO1> acc;
    pipe.InitBuffer(a1, Rows * K * 2);
    pipe.InitBuffer(a2, Rows * Sub * 4);
    pipe.InitBuffer(b1, K * Tile * 2);
    pipe.InitBuffer(b2, Tile * Sub * 4);
    pipe.InitBuffer(acc, Rows * Tile * 4);
    TEventID even = pipe.AllocEventID<HardEvent::M_MTE1>();
    TEventID odd = pipe.AllocEventID<HardEvent::M_MTE1>();
    TEventID finish = pipe.AllocEventID<HardEvent::M_FIX>();
    TEventID recycle = pipe.AllocEventID<HardEvent::FIX_M>();
    const int jobs = heads * cols * ((rows + Rows - 1) / Rows);
    for (int j = GetBlockIdx(); j < jobs; j += blocks) {
        const int h = (j / cols) % heads;
        const int row = (j / cols / heads) * Rows;
        const int col = (j % cols) * Tile;
        const int start = hFirst ? (h * rows + row) * K : (row * heads + h) * K;
        const int m = rows - row < Rows ? rows - row : Rows;
        const int padded = (m + 15) / 16 * 16;
        DataCopy(a1.Get<T>(), x[start],
                 Nd2NzParams{1, uint16_t(m), K, 0, uint16_t(hFirst ? K : heads * K), Rows, 1, 0});
        DataCopy(b1.Get<T>(), w[h * K * N + col],
                 Nd2NzParams{K / 16, 16, Tile, 16 * N, N, 16, 1, 16 * Tile});
        SetFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(0);
#pragma unroll
        for (int i = 0; i < count; ++i) {
            int bank = i % 2;
            TEventID done = bank == 0 ? even : odd;
            if (i >= 2)
                WaitFlag<HardEvent::M_MTE1>(done);
            auto a = a2.Get<T>()[bank * Rows * Sub];
            auto b = b2.Get<T>()[bank * Sub * Tile];
#pragma unroll
            for (int r = 0; r < Rows / 16; ++r) {
                if (16 * r < m)
                    LoadData(a[r * 16 * Sub], a1.Get<T>()[i * Rows * Sub + r * 256],
                             LoadData2DParams{0, Sub / 16, Rows / 16, 0, 0, false, 0});
            }
            LoadData(b, b1.Get<T>()[i * Sub * Tile],
                     LoadData2DParams{0, Sub * Tile / 256, 1, 0, 0, true, 0});
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            MmadParams params;
            params.m = padded;
            params.n = Tile;
            params.k = Sub;
            params.cmatrixInitVal = i == 0;
            params.cmatrixSource = false;
            PipeBarrier<PIPE_M>();
            Mmad(acc.Get<float>(), a, b, params);
            if (i + 2 < count)
                SetFlag<HardEvent::M_MTE1>(done);
        }
        SetFlag<HardEvent::M_FIX>(finish);
        WaitFlag<HardEvent::M_FIX>(finish);
        FixpipeParamsV220 fp;
        fp.nSize = Tile;
        fp.mSize = m;
        fp.srcStride = padded;
        fp.dstStride = heads * N;
        fp.ndNum = 1;
        fp.quantPre = QuantMode_t::F322BF16;
        Fixpipe<T, float>(y[(row * heads + h) * N + col], acc.Get<float>(), fp);
        SetFlag<HardEvent::FIX_M>(recycle);
        WaitFlag<HardEvent::FIX_M>(recycle);
        PipeBarrier<PIPE_ALL>();
    }
    pipe.ReleaseEventID<HardEvent::FIX_M>(recycle);
    pipe.ReleaseEventID<HardEvent::M_FIX>(finish);
    pipe.ReleaseEventID<HardEvent::M_MTE1>(even);
    pipe.ReleaseEventID<HardEvent::M_MTE1>(odd);
}

template <int K, int N>
__aicore__ inline void route(GM_ADDR x, GM_ADDR w, GM_ADDR y, int rows, int heads, int blocks,
                             int tile) {
#define T(B, R) project<K, N, B, R>(x, w, y, rows, heads, blocks)
    if (tile == 256)
        T(256, 32);
    else if (tile == 129)
        T(128, 64);
#undef T
}

extern "C" __global__ __aicore__ void ominix_head_bmm(GM_ADDR x, GM_ADDR w, GM_ADDR y, int64_t rows,
                                                      int64_t heads, int64_t k, int64_t blocks,
                                                      int64_t tile) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (rows <= 0 || rows > 64 || (heads != 8 && heads != 16) || blocks <= 0 || blocks > 24)
        return;
    if (k == 192)
        route<192, 512>(x, w, y, rows, heads, blocks, tile);
    if (k == 512)
        route<512, 256>(x, w, y, rows, heads, blocks, tile);
}
