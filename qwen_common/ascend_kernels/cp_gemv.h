#pragma once

// Specialized INT8 matrix-vector products for single-token speech decode.
// Preserve the FP16 fold order of qwen_fused_norm_gemv_i8_f16. In particular,
// all 1024-wide products are added together before reducing the 128 lanes.
__aicore__ inline void qwen_cp_scale(
    LocalTensor<half> x, LocalTensor<float> f, LocalTensor<float> z,
    LocalTensor<float> sc, LocalTensor<float> work, LocalTensor<float> s,
    int k, int rows)
{
    Cast(f, x, RoundMode::CAST_NONE, k);
    PipeBarrier<PIPE_V>();
    Abs(z, f, k);
    PipeBarrier<PIPE_V>();
    ReduceMax(sc, z, work, k, false);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    const float peak = sc.GetValue(0);
    const float scale = peak > 0 ? peak * 16.0f : 1.f;
    Muls(f, f, peak > 0 ? 1.0f / scale : 0.0f, k);
    PipeBarrier<PIPE_V>();
    Cast(x, f, RoundMode::CAST_NONE, k);
    Muls(s, s, scale, rows);
}

template <int RT>
__aicore__ inline void qwen_cp_reduce(
    LocalTensor<half> tile, LocalTensor<half> sums, uint8_t stride)
{
    BinaryRepeatParams pa(1, 1, 1, stride, stride, stride);
#pragma unroll
    for (int c = 0; c < 4; ++c)
        Add(tile[c*128], tile[c*128], tile[(c+4)*128], 128, RT, pa);
    PipeBarrier<PIPE_V>();
    Add(tile, tile, tile[256], 128, RT, pa);
    Add(tile[128], tile[128], tile[384], 128, RT, pa);
    PipeBarrier<PIPE_V>();
    Add(tile, tile, tile[128], 128, RT, pa);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(sums, tile, 128, RT, 1, 1, stride);
    PipeBarrier<PIPE_V>();
}

// The code predictor has up to 128 contiguous INT8 rows per core.
// Keep them in two 64 KiB slices, overlapping input normalization and
// the first matrix copy. Gate and up use distinct slices.
extern "C" __global__ __aicore__ void qwen_cp_gemv_1024(
    GM_ADDR x_f16, GM_ADDR residual_f16, GM_ADDR res_out_f16, GM_ADDR gamma_f32,
    GM_ADDR norm_out_f16, GM_ADDR w_i8, GM_ADDR w_scale_f32, GM_ADDR y_out,
    int64_t N64, int64_t K64, uint64_t eps_bits, int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (K64 != 1024 || !(((N64 == 2048 || N64 == 4096) && (flags == 2 || flags == 3))
                        || (N64 == 3072 && flags == 7))) return;
    constexpr int K = 1024;
    constexpr int RT = 16;
    const int N = static_cast<int>(N64);
    const int bid = GetBlockIdx();
    const bool gate = flags & 4;
    const bool add = flags & 1;
    const int per = gate ? 64 : (N == 4096 ? 96 : 48);
    const int offset = bid * per;
    if (offset >= N) return;
    const int count = (N - offset < per ? N - offset : per);
    const int left = count < 64 ? count : 64;
    const int right = gate ? count : count - left;
    const int next = gate ? N + offset : offset + left;
    TPipe pipe;
    TBuf<TPosition::VECCALC> weights, tile, xf, tmp, small, xbuf, work;
    pipe.InitBuffer(weights, 128 * K);
    pipe.InitBuffer(tile, RT * K * 2);
    pipe.InitBuffer(xf, K * 4);
    pipe.InitBuffer(tmp, K * 4);
    pipe.InitBuffer(small, 4096);
    pipe.InitBuffer(xbuf, K * 2);
    pipe.InitBuffer(work, 2048);
    auto w = weights.Get<int8_t>();
    auto a = tile.Get<half>();
    auto x = xbuf.Get<half>();
    // Byte offsets in small for scales, sums, products, scalar and output
    // are 0, 512, 768, 1280 and 1408. gamma/res are dead before the first cast to a.
    auto s = small.Get<float>();
    auto red = small.Get<half>()[256];
    auto out = small.Get<float>()[192];
    auto sc = small.Get<float>()[320];
    auto rv = small.Get<half>()[704];
    auto gamma = tile.Get<float>();
    auto res = tile.Get<half>()[2048];
    auto f = xf.Get<float>();
    auto z = tmp.Get<float>();
    auto b = work.Get<float>();
    GlobalTensor<half> gx, gr, gy, gr_out;
    GlobalTensor<int8_t> gw;
    GlobalTensor<float> gg, gs;
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gamma_f32));
    gw.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(w_i8));
    gs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w_scale_f32));
    gy.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_out));

    DataCopy(x, gx, K);
    DataCopy(gamma, gg, K);
    if (add) {
        gr.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(residual_f16));
        DataCopy(res, gr, K);
    }
    DataCopy(s, gs[offset], count);
    if (gate) DataCopy(s[64], gs[next], count);
    SetFlag<HardEvent::MTE2_V>(0);
    DataCopy(w, gw[offset * K], left * K);
    SetFlag<HardEvent::MTE2_V>(1);
    if (right) {
        DataCopy(w[64 * K], gw[next * K], right * K);
        SetFlag<HardEvent::MTE2_V>(2);
    }
    WaitFlag<HardEvent::MTE2_V>(0);

    if (add) {
        Add(x, x, res, K);
        PipeBarrier<PIPE_V>();
        if (bid == 0 && res_out_f16 != nullptr) {
            gr_out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(res_out_f16));
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(gr_out, x, K);
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
        }
    }
    union { uint32_t u; float f; } eps;
    eps.u = static_cast<uint32_t>(eps_bits);
    Cast(f, x, RoundMode::CAST_NONE, K);
    PipeBarrier<PIPE_V>();
    Mul(z, f, f, K);
    PipeBarrier<PIPE_V>();
    ReduceSum(sc, z, b, K);
    PipeBarrier<PIPE_V>();
    Muls(sc, sc, 1.0f / static_cast<float>(K), 1);
    PipeBarrier<PIPE_V>();
    Adds(sc, sc, eps.f, 1);
    PipeBarrier<PIPE_V>();
    Sqrt(sc, sc, 1);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    Muls(f, f, 1.0f / sc.GetValue(0), K);
    PipeBarrier<PIPE_V>();
    Mul(f, f, gamma, K);
    PipeBarrier<PIPE_V>();
    Cast(x, f, RoundMode::CAST_RINT, K);
    PipeBarrier<PIPE_V>();
    qwen_cp_scale(x, f, z, sc, b, s, K, left + right);

    BinaryRepeatParams pm(1, 1, 1, 64, 64, 0);
    WaitFlag<HardEvent::MTE2_V>(1);
    for (int t = 0; t < left + right; t += RT) {
        if (t == 64) WaitFlag<HardEvent::MTE2_V>(2);
        Cast(a, w[t * K], RoundMode::CAST_NONE, RT * K);
        PipeBarrier<PIPE_V>();
#pragma unroll
        for (int c = 0; c < 8; ++c)
            Mul(a[c*128], a[c*128], x[c*128], 128, RT, pm);
        PipeBarrier<PIPE_V>();
        qwen_cp_reduce<RT>(a, red[t], 64);
    }
    Cast(out, red, RoundMode::CAST_NONE, left + right);
    PipeBarrier<PIPE_V>();
    Mul(out, out, s, left + right);
    PipeBarrier<PIPE_V>();
    if (gate) {
        Adds(out, out, 0.0f, count);
        PipeBarrier<PIPE_V>();
        Muls(z, out, -1.0f, count);
        PipeBarrier<PIPE_V>();
        Exp(z, z, count);
        PipeBarrier<PIPE_V>();
        Adds(z, z, 1.0f, count);
        PipeBarrier<PIPE_V>();
        Div(z, out, z, count);
        PipeBarrier<PIPE_V>();
        Mul(out, z, out[64], count);
        PipeBarrier<PIPE_V>();
    }
    Cast(rv, out, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_ALL>();
    DataCopy(gy[offset], rv, count);
    PipeBarrier<PIPE_ALL>();
}

// Output projections have no normalization. Keep up to 96 KiB of
// weights in UB. Round the first DMA to eight rows for the reduction.
extern "C" __global__ __aicore__ void qwen_cp_gemv_proj(
    GM_ADDR x_f16, GM_ADDR residual_f16, GM_ADDR res_out_f16, GM_ADDR gamma_f32,
    GM_ADDR norm_out_f16, GM_ADDR w_i8, GM_ADDR w_scale_f32, GM_ADDR y_out,
    int64_t N64, int64_t K64, uint64_t eps_bits, int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (flags != 0 || !((K64 == 2048 && (N64 == 1024 || N64 == 2048))
                        || (K64 == 3072 && N64 == 1024))) return;
    constexpr int RT = 8;
    const int K = static_cast<int>(K64);
    const int N = static_cast<int>(N64);
    const int per = N == 1024 ? 24 : 48;
    const int start = GetBlockIdx() * per;
    if (start >= N) return;
    const int count = N - start < per ? N - start : per;
    const uint8_t stride = K / 16;

    TPipe pipe;
    TBuf<TPosition::VECCALC> weights, tile, xf, tmp, small, xbuf, work;
    pipe.InitBuffer(weights, 96 * 1024);
    pipe.InitBuffer(tile, RT * 3072 * 2);
    pipe.InitBuffer(xf, 3072 * 4);
    pipe.InitBuffer(tmp, 3072 * 4);
    pipe.InitBuffer(xbuf, 3072 * 2);
    pipe.InitBuffer(small, 1024);
    pipe.InitBuffer(work, 2048);

    auto w = weights.Get<int8_t>();
    auto a = tile.Get<half>();
    auto x = xbuf.Get<half>();
    // At most 48 scales and results. Reuse red for each eight-row tile.
    auto s = small.Get<float>();
    auto red = small.Get<half>()[96];
    auto out = small.Get<float>()[64];
    auto sc = small.Get<float>()[112];
    auto rv = small.Get<half>()[256];
    auto f = xf.Get<float>();
    auto z = tmp.Get<float>();

    GlobalTensor<half> gx, gy;
    GlobalTensor<int8_t> gw;
    GlobalTensor<float> gs;
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16));
    gw.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(w_i8));
    gs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w_scale_f32));
    gy.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_out));

    DataCopy(x, gx, K);
    DataCopy(s, gs[start], count);
    SetFlag<HardEvent::MTE2_V>(0);
    const int half_rows = (count / 2 + 7) & ~7;
    DataCopy(w, gw[start * K], half_rows * K);
    SetFlag<HardEvent::MTE2_V>(1);
    DataCopy(w[half_rows * K], gw[(start + half_rows) * K], (count - half_rows) * K);
    SetFlag<HardEvent::MTE2_V>(2);
    WaitFlag<HardEvent::MTE2_V>(0);
    qwen_cp_scale(x, f, z, sc, work.Get<float>(), s, K, count);

    BinaryRepeatParams pm(1, 1, 1, stride, stride, 0);
    BinaryRepeatParams pa(1, 1, 1, stride, stride, stride);
    WaitFlag<HardEvent::MTE2_V>(1);
    for (int t = 0; t < count; t += RT) {
        if (t == half_rows) WaitFlag<HardEvent::MTE2_V>(2);
        Cast(a, w[t * K], RoundMode::CAST_NONE, RT * K);
        PipeBarrier<PIPE_V>();
#pragma unroll
        for (int c = 0; c < 16; ++c)
            Mul(a[c*128], a[c*128], x[c*128], 128, RT, pm);
        if (K == 3072) {
#pragma unroll
            for (int c = 16; c < 24; ++c)
                Mul(a[c*128], a[c*128], x[c*128], 128, RT, pm);
        }
        PipeBarrier<PIPE_V>();
#pragma unroll
        for (int c = 0; c < 8; ++c)
            Add(a[c*128], a[c*128], a[(c+8)*128], 128, RT, pa);
        PipeBarrier<PIPE_V>();
        if (K == 3072) {
#pragma unroll
            for (int c = 0; c < 8; ++c)
                Add(a[c*128], a[c*128], a[(c+16)*128], 128, RT, pa);
            PipeBarrier<PIPE_V>();
        }
        qwen_cp_reduce<RT>(a, red, stride);
        Cast(out[t], red, RoundMode::CAST_NONE, RT);
        PipeBarrier<PIPE_V>();
    }
    Mul(out, out, s, count);
    PipeBarrier<PIPE_V>();
    Cast(rv, out, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_ALL>();
    DataCopyExtParams bytes{1, static_cast<uint32_t>(count * 2), 0, 0, 0};
    DataCopyPad(gy[start], rv, bytes);
    PipeBarrier<PIPE_ALL>();
}
