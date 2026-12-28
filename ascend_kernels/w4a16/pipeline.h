#pragma once
#include "kernel_operator.h"
using namespace AscendC;

// Stage larger groups with two L1 pages. Alternate L1 and L0
// slots independently because an L0 bank can hold at most 64 KiB.
template <class T, int K, int N, int Sub, int M> struct GroupPipe {
    static_assert((M + N) * K * 4 <= 524288);
    static_assert(M % 16 == 0 && M <= 256);
    static_assert(M * Sub * 2 <= 65536);
    static constexpr int area = K * N;
    static constexpr int l0 = Sub * N > 16384 || Sub * M > 16384 ? 1 : 2;
    static_assert(Sub * N <= 32768 && K % Sub == 0);
    static_assert(K * N <= 98304);
    static_assert(K % 16 == 0 && N % 16 == 0);
    // The C220 TPipe constructor has already posted three M_MTE1
    // flags. Reserve our own credits before recycling a L0 bank.
    TEventID credit0, credit1, ready, retired;
    TBuf<TPosition::A1> a1;
    TBuf<TPosition::A2> a2;
    TBuf<TPosition::B1> b1;
    TBuf<TPosition::B2> b2;
    TBuf<TPosition::CO1> acc;
    __aicore__ inline void init(TPipe& p, int k) {
        ready = p.AllocEventID<HardEvent::M_FIX>();
        retired = p.AllocEventID<HardEvent::FIX_M>();
        credit0 = p.AllocEventID<HardEvent::M_MTE1>();
        credit1 = p.AllocEventID<HardEvent::M_MTE1>();
        p.InitBuffer(a1, M == 16 ? M * k * 2 : 2 * M * K * 2);
        p.InitBuffer(a2, l0 * M * Sub * 2);
        p.InitBuffer(b1, 2 * area * 2);
        p.InitBuffer(b2, l0 * Sub * N * 2);
        p.InitBuffer(acc, M * N * 4);
    }
    __aicore__ inline void finish(TPipe& p) {
        p.ReleaseEventID<HardEvent::FIX_M>(retired);
        p.ReleaseEventID<HardEvent::M_FIX>(ready);
        p.ReleaseEventID<HardEvent::M_MTE1>(credit0);
        p.ReleaseEventID<HardEvent::M_MTE1>(credit1);
    }
    __aicore__ inline void begin(GlobalTensor<T> x, int m, int k) {
        if constexpr (M == 16) {
            DataCopy(a1.Get<T>(), x, Nd2NzParams{1, uint16_t(m), uint16_t(k), 0, uint16_t(k), M, 1, 0});
        }
    }
    __aicore__ inline void take(GlobalTensor<T> w, int index, GlobalTensor<T> x, int m, int k) {
        const int page = index % 2;
        if (index >= 2) WaitFlag<HardEvent::MTE1_MTE2>(page);
        if constexpr (M > 16)
            DataCopy(a1.Get<T>()[page * K * M], x,
                     Nd2NzParams{1, uint16_t(m), K, 0, uint16_t(k), M, 1, 0});
        DataCopy(b1.Get<T>()[page * area], w, Nd2NzParams{K / 16, 16, N, 16 * N, N, 16, 1, 16 * N});
    }
    __aicore__ inline void mul(int j, int steps, int m) {
        const int page = j % 2;
        SetFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(0);
#pragma unroll
        for (int panel = 0; panel < K / Sub; ++panel) {
            const int iter = j * (K / Sub) + panel;
            const int bank = iter % l0;
            const TEventID credit = bank == 0 ? credit0 : credit1;
            if (iter >= l0) WaitFlag<HardEvent::M_MTE1>(credit);
            auto a = a2.Get<T>()[bank * Sub * M];
            auto b = b2.Get<T>()[bank * Sub * N];
            auto packed = b1.Get<T>()[page * area + panel * Sub * N];
            if constexpr (M == 16) {
                LoadData(a, a1.Get<T>()[iter * M * Sub],
                         LoadData2DParams{0, Sub / 16, 1, 0, 0, false, 0});
            } else {
#pragma unroll
                for (int r = 0; r < M / 16; ++r) {
                    if (16 * r < m)
                        LoadData(a[r * Sub * 16], a1.Get<T>()[page * K * M + panel * Sub * M + r * 256],
                                 LoadData2DParams{0, Sub / 16, M / 16, 0, 0, false, 0});
                }
            }
            LoadData(b, packed, LoadData2DParams{0, Sub * N / 256, 1, 0, 0, true, 0});
            if (panel == K / Sub - 1 && j + 2 < steps) SetFlag<HardEvent::MTE1_MTE2>(page);
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            MmadParams mm;
            // Large expert tiles often end on a short row group. Compute
            // and store the same 16-aligned height in the accumulator.
            mm.m = (m + 15) / 16 * 16;
            mm.n = N;
            mm.k = Sub;
            mm.cmatrixInitVal = iter == 0;
            mm.cmatrixSource = false;
            // Every K slice accumulates into the same L0C region.
            PipeBarrier<PIPE_M>();
            Mmad(acc.Get<float>(), a, b, mm);
            if (iter + l0 < steps * (K / Sub)) SetFlag<HardEvent::M_MTE1>(credit);
        }
    }
    __aicore__ inline void store(GlobalTensor<T> y, int m, int n) {
        SetFlag<HardEvent::M_FIX>(ready);
        WaitFlag<HardEvent::M_FIX>(ready);
        FixpipeParamsV220 fp;
        fp.nSize = N;
        fp.mSize = m;
        fp.srcStride = (m + 15) / 16 * 16;
        fp.dstStride = n;
        fp.ndNum = 1;
        fp.quantPre = std::is_same_v<T, bfloat16_t> ? QuantMode_t::F322BF16 : QuantMode_t::F322F16;
        Fixpipe<T, float>(y, acc.Get<float>(), fp);
        // Only the matrix engine writes the accumulator. Its final
        // product also releases the last reads of the L0A/L0B banks.
        SetFlag<HardEvent::FIX_M>(retired);
        WaitFlag<HardEvent::FIX_M>(retired);
        PipeBarrier<PIPE_ALL>();
    }
};
