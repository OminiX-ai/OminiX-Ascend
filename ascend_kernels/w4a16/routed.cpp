#include "dispatch.h"
#ifdef __DAV_C220_CUBE__
#include "pipeline.h"
#else
#include "unpack.h"
#endif
using namespace AscendC;

// A Cube and two vector subblocks form a team. Each team takes every
// 24th (expert, M rows, 128 output channels) tile in count-list order.
// Both sides derive the same sequence from the same counts. The remaining
// capacity is padding and must stay untouched.
template <typename T, int G, int K, int M, bool Sparse = false>
__aicore__ inline void execute(GM_ADDR addr, GM_ADDR x, GM_ADDR w, GM_ADDR s, GM_ADDR counts, GM_ADDR y,
                               GM_ADDR temp, int experts, int capacity, int k, int n, int blocks) {
    constexpr int N = 128, Sub = 128, buffers = 2;
    // The FP16 path can expand twice as many rows in UB. A pair of
    // vector subblocks publishes one K strip per notification. The
    // Cube consumes it in smaller L1 pages, keeping two pages live.
    constexpr int V = G == 128 ? 256 : 128;
    constexpr int Page = M == 256 ? 256 : (K == 1024 ? 512 : K);
    static_assert(K % Page == 0 && K <= 1024);
    constexpr int tile = K * N;
    static_assert(V * N <= (G == 128 ? 32768 : 16384) && K % (2 * V) == 0);
    static_assert(V % G == 0 || (G % V == 0 && K % G == 0));
    if (capacity < 1 || experts < 1 || experts > 48 ||
        (M == 16 && Page * N * 4 + 32 * k > 524288) || k > 6144 || k < 128 || k % K || n < 128 || n > 6144 ||
        n % N || blocks < 1 || blocks > 24)
        return;
    set_ffts_base_addr(reinterpret_cast<uint64_t>(addr));
    auto list = reinterpret_cast<__gm__ int64_t*>(counts);
    uint64_t present = 0;
    if constexpr (Sparse) {
        static_assert(M == 16);
        present = *reinterpret_cast<__gm__ uint64_t*>(counts);
        if (present == 0 || (present >> experts) != 0 || GetBitCount<1>(present) > capacity)
            return;
    }
    GlobalTensor<T> scratch;
    scratch.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(temp));
    TPipe pipe;
#ifdef __DAV_C220_CUBE__
    const int lane = GetBlockIdx();
    GlobalTensor<T> A, C;
    A.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    C.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
    GroupPipe<T, Page, N, Sub, M> op;
    op.init(pipe, k);
#else
    const int lane = GetBlockIdx() / 2;
    const int offset = GetSubBlockIdx() * V;
    GlobalTensor<uint8_t> W;
    GlobalTensor<T> S;
    W.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(w));
    S.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(s));
    Unpack<T, V, N, G> op;
    op.init(pipe);
#endif
    int seq = 0;
    int job = lane;
    int prefix = 0;
    const int columns = n / N;
    for (int id = 0; id < experts && prefix < capacity; ++id) {
        int e = id;
        int64_t count;
        if constexpr (Sparse) {
            if (!present) break;
            const uint64_t low = present & (~present + 1);
            e = GetBitCount<1>(low - 1);
            present ^= low;
            count = 1;
        } else {
            count = list[e];
        }
        if (count < 0 || count > capacity - prefix) break;
        // count is int64. Even with INT32_MAX rows the largest
        // capacity uses at most ceil(INT32_MAX / 128) * 48 jobs.
        const int jobs = ((count + M - 1) / M) * columns;
        for (; job < jobs; job += blocks) {
            const int local = job / columns * M;
            const int64_t row0 = prefix + local;
            const int panel = job % columns;
            const int m = (count - local > M) ? M : int(count) - local;
#ifdef __DAV_C220_CUBE__
            op.begin(A[row0 * k], m, k);
#else
            // Loader writes [expert, column panel, K, 128] contiguously.
            const int origin = (e * columns + panel) * k + offset;
            op.read(S[(origin / G) * N], W[origin * (N / 2)]);
#endif
            // Keep sequence numbers across expert boundaries. For each
            // slot the vectors publish both strips with flag 1 or 2.
            // The Cube returns flag 5 or 6 once the GM read completes.
            for (int row = 0; row < k; row += K, ++seq) {
                const int slot = seq % buffers;
                const int base = (lane * buffers + slot) * tile;
#ifdef __DAV_C220_CUBE__
                CrossCoreWaitFlag(1 + slot);
#pragma unroll
                for (int delta = 0; delta < K; delta += Page) {
                    const int first = row + delta;
                    op.take(scratch[base + delta * N], first / Page, A[row0 * k + first], m, k);
                    if (delta + Page == K) CrossCoreSetFlag<2, PIPE_MTE2>(5 + slot);
                    op.mul(first / Page, k / Page, m);
                }
#else
#pragma unroll
                for (int strip = 0; strip < K; strip += 2 * V) {
                    const int r = origin + row + strip + 2 * V;
                    if (row + strip + 2 * V < k) op.read(S[(r / G) * N], W[r * (N / 2)]);
                    op.expand();
                    if (strip == 0 && seq >= buffers) CrossCoreWaitFlag(5 + slot);
                    op.store(scratch[base + (strip + offset) * N]);
                }
                CrossCoreSetFlag<2, PIPE_MTE3>(1 + slot);
#endif
            }
#ifdef __DAV_C220_CUBE__
            op.store(C[row0 * n + panel * N], m, n);
#endif
        }
        job -= jobs;
        prefix += int(count);
    }
#ifdef __DAV_C220_CUBE__
    op.finish(pipe);
#else
    for (int j = 0; j < buffers; ++j) {
        if (seq > j) CrossCoreWaitFlag(5 + j);
    }
#endif
}

// For small capacities keep a 16-row tile of A resident in L1.
// For larger groups, load the corresponding portion of A with each B page.
OP_MIX(ominix_routed_w4a16)(GM_ADDR ctrl, GM_ADDR x, GM_ADDR w, GM_ADDR s, GM_ADDR counts, GM_ADDR y,
                            GM_ADDR tmp, int64_t experts, int64_t cap, int64_t k, int64_t n,
                            int64_t blocks) {
#ifdef OMINIX_W4_FP16
    // The one-token FP16 path passes -32 for a 32-expert bitmap.
    // Other routes retain the original prefix counts and ABI.
    if (experts == -32 && cap == 8)
        execute<half, 128, 1024, 16, true>(ctrl, x, w, s, counts, y, tmp, 32, cap, k, n, blocks);
    else if (cap <= 128)
        execute<half, 128, 1024, 16>(ctrl, x, w, s, counts, y, tmp, experts, cap, k, n, blocks);
    else if (cap <= 768)
        execute<half, 128, 1024, 64>(ctrl, x, w, s, counts, y, tmp, experts, cap, k, n, blocks);
    else
        execute<half, 128, 1024, 128>(ctrl, x, w, s, counts, y, tmp, experts, cap, k, n, blocks);
#else
    if (k == 2304) {
        if (cap <= 96)
            execute<bfloat16_t, 32, 768, 16>(ctrl, x, w, s, counts, y, tmp, experts, cap, k, n, blocks);
        else if (cap <= 768)
            execute<bfloat16_t, 32, 768, 32>(ctrl, x, w, s, counts, y, tmp, experts, cap, k, n, blocks);
        else
            execute<bfloat16_t, 32, 768, 256>(ctrl, x, w, s, counts, y, tmp, experts, cap, k, n, blocks);
    } else {
        if (cap <= 96)
            execute<bfloat16_t, 32, 1024, 16>(ctrl, x, w, s, counts, y, tmp, experts, cap, k, n, blocks);
        else if (cap <= 768)
            execute<bfloat16_t, 32, 512, 64>(ctrl, x, w, s, counts, y, tmp, experts, cap, k, n, blocks);
        else
            execute<bfloat16_t, 32, 512, 256>(ctrl, x, w, s, counts, y, tmp, experts, cap, k, n, blocks);
    }
#endif
}
