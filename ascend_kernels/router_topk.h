#pragma once
#include "kernel_operator.h"

namespace ominix_router {
using namespace AscendC;

enum Model { DeepSeek, GLM, Mistral };

// Sort stores one pair of FP32 score and source index per expert. The
// standalone kernels accept up to 512 experts, including the 384/6 and
// 256/8 configurations used by the packed expert-parallel paths.
constexpr int32_t SORT_BYTES = 2 * 512 * sizeof(float);

// Sort 32-element runs, then one vector instruction merges every quartet.
// At most k entries from a quartet can reach the final k. Keep the first
// 8 (12 for Mistral) in the final merge, preserving the original run order.
__aicore__ inline void rank128(LocalTensor<float> choice, LocalTensor<int32_t> source,
                               LocalTensor<float> ranked, LocalTensor<float> work,
                               int32_t experts, int32_t k) {
    const uint16_t n = k <= 8 ? 8 : 12;
    const uint16_t prefix[4] = {n, n, n, n};
    const uint16_t group[4] = {32, 32, 32, 32};
    if (experts == 128) {
        Sort32(work, choice, source.ReinterpretCast<uint32_t>(), 4);
        PipeBarrier<PIPE_V>();
        MrgSortSrcList<float> runs(work, work[64], work[128], work[192]);
        MrgSort(ranked, runs, MrgSort4Info(prefix, false, 15, 1));
    } else {
        const int32_t ng = experts / 128;
        Sort32(ranked, choice, source.ReinterpretCast<uint32_t>(), ng * 4);
        PipeBarrier<PIPE_V>();
        MrgSortSrcList<float> runs(ranked, ranked[64], ranked[128], ranked[192]);
        MrgSort(work, runs, MrgSort4Info(group, false, 15, ng));
        PipeBarrier<PIPE_V>();
        MrgSortSrcList<float> lists(work, work[256], work[ng >= 3 ? 512 : 0], work[ng == 4 ? 768 : 0]);
        MrgSort(ranked, lists, MrgSort4Info(prefix, false, uint16_t((1 << ng) - 1), 1));
    }
}

__aicore__ inline float select(LocalTensor<float> choice, LocalTensor<float> scores,
                               LocalTensor<int32_t> source, LocalTensor<float> ranked,
                               LocalTensor<float> work, LocalTensor<int32_t> ids,
                               LocalTensor<float> weights, int32_t experts, int32_t k) {
    auto index = ranked.ReinterpretCast<uint32_t>();
    const bool sort = (experts & 31) == 0 && k >= 3 && k <= experts;
    if (sort) {
        if ((experts & 127) == 0) {
            rank128(choice, source, ranked, work, experts, k);
        } else {
            Sort<float, true>(ranked, choice, source.ReinterpretCast<uint32_t>(), work, experts / 32);
        }
        PipeBarrier<PIPE_ALL>();
    }
    // Rank by biased choice, then normalize the original unbiased scores.
    // Accumulate in selection order to preserve scalar FP32 rounding.
    float sum = 0.0f;
    for (int32_t j = 0; j < k; ++j) {
        if (!sort) {
            ReduceMax(ranked, choice, work, experts, true);
            PipeBarrier<PIPE_ALL>();
        }
        int32_t expert = static_cast<int32_t>(index.GetValue(sort ? 2 * j + 1 : 1));
        if (expert < 0 || expert >= experts) expert = 0;
        const float score = scores.GetValue(expert);
        ids.SetValue(j, expert);
        weights.SetValue(j, score);
        sum += score;
        if (!sort) {
            choice.SetValue(expert, -3.4e38f);
            PipeBarrier<PIPE_ALL>();
        }
    }
    return sum;
}

__aicore__ inline uint16_t f32_to_bf16_rne(float v) {
    union {
        float f;
        uint32_t u;
    } cvt;
    cvt.f = v;
    uint32_t u = cvt.u;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

template<Model Kind>
__aicore__ inline void score_rows(LocalTensor<float> x, LocalTensor<float> tmp,
                                   LocalTensor<float> aux, LocalTensor<float> scores,
                                   int32_t count) {
    if constexpr (Kind != DeepSeek) {
        // GLM clamps before evaluating sigmoid to avoid exp overflow.
        // Mistral uses the raw logits for the sigmoid.
        if constexpr (Kind == GLM) {
            Maxs(tmp, x, -80.0f, count);
            PipeBarrier<PIPE_V>();
            Mins(tmp, tmp, 80.0f, count);
            PipeBarrier<PIPE_V>();
            Muls(tmp, tmp, -1.0f, count);
        } else {
            Muls(tmp, x, -1.0f, count);
        }
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, count);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, count);
        Duplicate(scores, 1.0f, count);
        PipeBarrier<PIPE_V>();
        Div(scores, scores, tmp, count);
    } else {
        // DeepSeek uses sqrt(max(x, 0) + log(1 + exp(-abs(x)))).
        Maxs(tmp, x, 0.0f, count);
        Abs(aux, x, count);
        PipeBarrier<PIPE_V>();
        Muls(aux, aux, -1.0f, count);
        PipeBarrier<PIPE_V>();
        Exp(aux, aux, count);
        PipeBarrier<PIPE_V>();
        Adds(aux, aux, 1.0f, count);
        PipeBarrier<PIPE_V>();
        Ln(aux, aux, count);
        PipeBarrier<PIPE_V>();
        Add(tmp, tmp, aux, count);
        PipeBarrier<PIPE_V>();
        Sqrt(scores, tmp, count);
    }
    PipeBarrier<PIPE_V>();
}

template<Model Kind>
__aicore__ inline void normalize(LocalTensor<float> weights, float sum, float scale, int32_t k) {
    const float inv = Kind == GLM ? scale / (sum + 1e-20f) : (sum > 0.0f ? scale / sum : 0.0f);
    for (int32_t j = 0; j < k; ++j) {
        float value = weights.GetValue(j) * inv;
        if constexpr (Kind == Mistral) {
            // Mistral stores a BF16-rounded value in an FP32 slot.
            union { uint32_t u; float f; } rounded;
            rounded.u = static_cast<uint32_t>(f32_to_bf16_rne(value)) << 16;
            value = rounded.f;
        }
        weights.SetValue(j, value);
    }
}

// Read adjacent groups of logits, apply the nonlinear transform to the
// entire tile, and rank each row separately. The sort scratch must not
// alias the input index vector, which is reused across rows.
template<Model Kind, int32_t MaxE, int32_t Rows>
struct Router {
    TBuf<TPosition::VECCALC> raw_buf, x_buf, bias_buf, tmp, aux, score_buf, choice_buf;
    TBuf<TPosition::VECCALC> iota_buf, ranked, work;
    GlobalTensor<uint16_t> logits16;
    GlobalTensor<float> logits32;
    int32_t experts, columns;
    bool half_in;

    __aicore__ inline void init(TPipe& pipe, GM_ADDR logits, GM_ADDR bias,
                                int32_t cols, uint64_t flags) {
        columns = cols;
        experts = (cols + 31) & ~31;
        half_in = Kind == GLM && ((flags >> 32) & 1u);
        pipe.InitBuffer(raw_buf, Rows * MaxE * 2);
        pipe.InitBuffer(x_buf, Rows * MaxE * 4);
        pipe.InitBuffer(bias_buf, MaxE * 4);
        pipe.InitBuffer(tmp, Rows * MaxE * 4);
        pipe.InitBuffer(aux, Rows * MaxE * 4);
        pipe.InitBuffer(score_buf, Rows * MaxE * 4);
        pipe.InitBuffer(choice_buf, Rows * MaxE * 4);
        pipe.InitBuffer(iota_buf, MaxE * 4);
        pipe.InitBuffer(ranked, SORT_BYTES);
        pipe.InitBuffer(work, SORT_BYTES);

        logits16.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(logits));
        logits32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logits));
        GlobalTensor<float> src_bias;
        src_bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias));
        CreateVecIndex(iota_buf.Get<int32_t>(), int32_t(0), experts);
        // Sort consumes whole groups of 32. Put zero logits and negative
        // infinity bias in padding, so a real candidate wins every finite tie.
        // DataCopyPad can fill only the tail of the final DMA block. Zero
        // the intervening blocks once, since both input buffers are read-only.
        if (columns != experts) {
            Duplicate(bias_buf.Get<float>(), -__builtin_inff(), experts);
            if (Kind == DeepSeek || half_in) {
                Duplicate(raw_buf.Get<uint16_t>(), uint16_t(0), Rows * experts);
            } else {
                Duplicate(x_buf.Get<float>(), 0.f, Rows * experts);
            }
            PipeBarrier<PIPE_ALL>();
        }
        DataCopyExtParams bytes{1, static_cast<uint32_t>(columns * 4), 0, 0, 0};
        DataCopyPadExtParams<float> pad{true, 0, uint8_t((-columns) & 7), -__builtin_inff()};
        DataCopyPad(bias_buf.Get<float>(), src_bias, bytes, pad);
    }

    __aicore__ inline void load(int32_t pos, int32_t n) {
        const int64_t offset = static_cast<int64_t>(pos) * columns;
        const bool packed = columns == experts;
        const int32_t len = packed ? n * columns : columns;
        const uint16_t blocks = packed ? 1 : uint16_t(n);
        if (Kind == DeepSeek || half_in) {
            DataCopyExtParams bytes{blocks, uint32_t(len*2), 0, uint32_t((experts-columns) / 16), 0};
            DataCopyPadExtParams<uint16_t> pad{true, 0, uint8_t((-columns) & 15), 0};
            DataCopyPad(raw_buf.Get<uint16_t>(), logits16[offset], bytes, pad);
        } else {
            DataCopyExtParams bytes{blocks, uint32_t(len*4), 0, uint32_t((experts-columns) / 8), 0};
            DataCopyPadExtParams<float> pad{true, 0, uint8_t((-columns) & 7), 0.f};
            DataCopyPad(x_buf.Get<float>(), logits32[offset], bytes, pad);
        }
    }

    __aicore__ inline void compute(int32_t n, bool bias_on_logits = false) {
        PipeBarrier<PIPE_ALL>();
        const int32_t count = n * experts;
        auto fp = x_buf.Get<float>();
        if constexpr (Kind == DeepSeek) {
            Cast(fp, raw_buf.Get<bfloat16_t>(), RoundMode::CAST_NONE, count);
        } else if (half_in) {
            Cast(fp, raw_buf.Get<half>(), RoundMode::CAST_NONE, count);
        }
        PipeBarrier<PIPE_V>();
        auto scores = score_buf.Get<float>();
        auto choice = choice_buf.Get<float>();
        score_rows<Kind>(fp, tmp.Get<float>(), aux.Get<float>(), scores, count);
        for (int32_t i = 0; i < n; ++i) {
            const int32_t offset = i * experts;
            if (Kind == Mistral && bias_on_logits) {
                Add(choice[offset], fp[offset], bias_buf.Get<float>(), experts);
            } else {
                Add(choice[offset], scores[offset], bias_buf.Get<float>(), experts);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void topk(int32_t i, int32_t k, float scale,
                                LocalTensor<int32_t> ids, LocalTensor<float> weights) {
        const int32_t row = i * experts;
        float sum = select(choice_buf.Get<float>()[row], score_buf.Get<float>()[row],
                           iota_buf.Get<int32_t>(), ranked.Get<float>(), work.Get<float>(),
                           ids, weights, experts, k);
        normalize<Kind>(weights, sum, scale, k);
    }
};

struct TokenRange {
    int32_t start, end;
    __aicore__ inline explicit TokenRange(int32_t tokens) {
        const int32_t block = GetBlockIdx(), blocks = GetBlockNum();
        const int32_t span = tokens / blocks, extra = tokens % blocks;
        start = block * span + (block < extra ? block : extra);
        end = start + span + (block < extra);
    }
};

// Route-only calls return compact IDs and optional normalized or masked
// weights. The EP exchange kernels below append the same IDs and weights to
// each activation row instead. In both cases one core owns contiguous rows.
template<Model Kind>
__aicore__ inline void route(GM_ADDR logits, GM_ADDR bias, GM_ADDR ids, GM_ADDR weights,
                             GM_ADDR masked, int32_t tokens, int32_t experts, int32_t k,
                             int32_t first, int32_t last, uint64_t scale_bits,
                             bool bias_on_logits = false) {
    constexpr int32_t Rows = 8, MaxE = 512, MaxK = Kind == Mistral ? 10 : 8;
    constexpr int32_t Slots = Rows * MaxK;
    if (tokens <= 0 || experts < 1 || experts > MaxE || k < 1 || k > MaxK || k > experts) return;
    const TokenRange range(tokens);
    if (range.start == range.end) return;
    const bool half_out = Kind == GLM && ((scale_bits >> 33) & 1u);
    const bool mask = Kind == GLM && masked != nullptr;
    union { uint32_t u; float f; } scale;
    scale.u = static_cast<uint32_t>(scale_bits);

    TPipe pipe;
    Router<Kind, MaxE, Rows> router;
    router.init(pipe, logits, bias, experts, scale_bits);
    TBuf<TPosition::VECCALC> id_buf, w_buf, mask_buf, fp_buf;
    pipe.InitBuffer(id_buf, Slots * 4);
    pipe.InitBuffer(w_buf, Slots * 4);
    if constexpr (Kind == GLM) {
        pipe.InitBuffer(mask_buf, Slots * 2);
        pipe.InitBuffer(fp_buf, Slots * 4);
    }

    auto out_ids = id_buf.Get<int32_t>();
    auto out_w = w_buf.Get<float>();
    GlobalTensor<uint16_t> dst_m;
    GlobalTensor<float> dst_w;
    GlobalTensor<int32_t> dst_ids;
    dst_ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ids));
    if (weights) dst_w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weights));
    if (mask) dst_m.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(masked));

    constexpr int32_t tile = Rows;
    for (int32_t pos = range.start; pos < range.end; pos += tile) {
        const int32_t n = range.end - pos < tile ? range.end - pos : tile;
        router.load(pos, n);
        router.compute(n, bias_on_logits);
        for (int32_t i = 0; i < n; ++i) {
            router.topk(i, k, scale.f, out_ids[i*k], out_w[i*k]);
            if (mask) {
                for (int32_t j = i*k; j < (i+1)*k; ++j) {
                    const int32_t expert = out_ids.GetValue(j);
                    const float w = expert >= first && expert < last ? out_w.GetValue(j) : 0.0f;
                    if (half_out) fp_buf.Get<float>().SetValue(j, w);
                    else mask_buf.Get<uint16_t>().SetValue(j, f32_to_bf16_rne(w));
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        if (mask && half_out) {
            Cast(mask_buf.Get<half>(), fp_buf.Get<float>(), RoundMode::CAST_RINT, n*k);
            PipeBarrier<PIPE_ALL>();
        }
        const int64_t slot = static_cast<int64_t>(pos) * k;
        DataCopyExtParams bytes{1, static_cast<uint32_t>(n*k*4), 0, 0, 0};
        DataCopyPad(dst_ids[slot], out_ids, bytes);
        if (weights) DataCopyPad(dst_w[slot], out_w, bytes);
        if (mask) {
            DataCopyExtParams half_bytes{1, static_cast<uint32_t>(n*k*2), 0, 0, 0};
            DataCopyPad(dst_m[slot], mask_buf.Get<uint16_t>(), half_bytes);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// Pack several rows with one payload DMA, leaving space after each row
// for metadata. Nonlinear score computation is independent across tokens.
template<int32_t H, int32_t Packet, int32_t E, int32_t K, bool Scaled, Model Kind, bool Counted = false>
__aicore__ inline void pack(GM_ADDR logits, GM_ADDR bias, GM_ADDR x, GM_ADDR scales,
                            GM_ADDR packets, int32_t tokens, uint64_t scale_bits, GM_ADDR active = nullptr) {
    static_assert(Packet % 32 == 0 && H % 32 == 0 && Packet >= H + 4*(Scaled + 2*K));
    constexpr int32_t Rows = 8;
    if (tokens <= 0) return;
    const TokenRange range(tokens);
    if (range.start == range.end) return;
    union { uint32_t u; float f; } scale;
    scale.u = static_cast<uint32_t>(scale_bits);

    TPipe pipe;
    Router<Kind, E, Rows> router;
    router.init(pipe, logits, bias, E, scale_bits);
    TBuf<TPosition::VECCALC> row_buf, scale_buf;
    pipe.InitBuffer(row_buf, Rows * Packet);
    if constexpr (Scaled) pipe.InitBuffer(scale_buf, Rows * 4);
    auto row = row_buf.Get<int8_t>();
    auto words = row_buf.Get<int32_t>();
    TBuf<TPosition::VECCALC> valid_buf;
    if constexpr (Counted) {
        pipe.InitBuffer(valid_buf, 32);
        GlobalTensor<int32_t> live_count;
        live_count.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(active), 1);
        DataCopyPad(valid_buf.Get<int32_t>(), live_count, DataCopyExtParams{1,4,0,0,0},
                    DataCopyPadExtParams<int32_t>{false,0,0,0});
    }

    GlobalTensor<int8_t> src, dst;
    GlobalTensor<int32_t> src_sc;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packets));
    if constexpr (Scaled) src_sc.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(scales));

    for (int32_t pos = range.start; pos < range.end; pos += Rows) {
        const int32_t n = range.end - pos < Rows ? range.end - pos : Rows;
        const int64_t offset = static_cast<int64_t>(pos);
        router.load(pos, n);
        DataCopyParams load{static_cast<uint16_t>(n), H / 32, 0, (Packet - H) / 32};
        DataCopy(row, src[offset * H], load);
        if constexpr (Scaled) {
            DataCopyExtParams sc_in{1, static_cast<uint32_t>(n * 4), 0, 0, 0};
            DataCopyPadExtParams<int32_t> no_pad{false, 0, 0, 0};
            DataCopyPad(scale_buf.Get<int32_t>(), src_sc[pos], sc_in, no_pad);
        }
        router.compute(n);
        for (int32_t i = 0; i < n; ++i) {
            const int32_t meta = (i * Packet + H) / 4;
            if constexpr (Scaled) words.SetValue(meta, scale_buf.Get<int32_t>().GetValue(i));
            auto ids = words[meta + Scaled];
            auto weights = row_buf.Get<float>()[meta + Scaled + K];
            if constexpr (Counted) {
                // Padding still participates in both collectives. Its IDs
                // fall outside all local expert ranges in vector expansion.
                if (pos+i < valid_buf.Get<int32_t>().GetValue(0)) {
                    router.topk(i, K, scale.f, ids, weights);
                } else {
                    for (int j = 0; j < K; ++j) {
                        ids.SetValue(j, E);
                        weights.SetValue(j, 0.f);
                    }
                }
            } else {
                router.topk(i, K, scale.f, ids, weights);
            }
            for (int32_t j = Scaled + 2 * K; j < (Packet - H) / 4; ++j) words.SetValue(meta+j, 0);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst[offset * Packet], row, n * Packet);
        PipeBarrier<PIPE_ALL>();
    }
}

// EP8 rows are 32-byte aligned. The payload is followed by an optional
// INT8 scale, expert IDs, FP32 weights and the padding up to the next row.
// Read a contiguous chunk in one DMA and strip its metadata with a strided
// store while the scalar unit builds the compact local mask.
template<int32_t H, int32_t Packet, int32_t K, bool Scaled, Model Kind, bool Single>
__aicore__ inline void unpack_rows(GM_ADDR packets, GM_ADDR x, GM_ADDR scales,
                              GM_ADDR ids, GM_ADDR masked,
                              int32_t tokens, int64_t first_flag, int32_t last) {
    static_assert(Packet % 32 == 0 && H % 32 == 0 && Packet >= H + 4*(Scaled + 2*K));
    constexpr int32_t Rows = Single ? 1 : (H <= 5120 ? 16 : 8);
    constexpr int32_t Slots = (Rows*K + 15) / 16 * 16;
    const int32_t first = static_cast<int32_t>(first_flag);
    const bool half_out = Kind == GLM && ((static_cast<uint64_t>(first_flag) >> 32) & 1u);
    const TokenRange range(Single ? GetBlockNum() : tokens);
    if (range.start >= tokens) return;

    TPipe pipe;
    TBuf<TPosition::VECCALC> input, id_buf, weight_buf, scale_buf, half_buf;
    pipe.InitBuffer(input, Rows * Packet);
    pipe.InitBuffer(id_buf, Slots * 4);
    pipe.InitBuffer(weight_buf, Slots * 2);
    if constexpr (Scaled) pipe.InitBuffer(scale_buf, Single ? 32 : Rows * 4);
    if constexpr (Kind == GLM) pipe.InitBuffer(half_buf, Slots * 4);
    auto data = input.Get<int8_t>();
    auto integers = input.Get<int32_t>();
    auto weights = input.Get<float>();
    auto out_ids = id_buf.Get<int32_t>();
    auto out_w = weight_buf.Get<uint16_t>();

    GlobalTensor<int8_t> src, dst;
    GlobalTensor<int32_t> dst_ids, dst_sc;
    GlobalTensor<uint16_t> dst_w;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packets));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x));
    dst_ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ids));
    dst_w.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(masked));
    if constexpr (Scaled) dst_sc.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(scales));

    for (int32_t pos = range.start; pos < range.end; pos += Rows) {
        const int32_t n = Single ? 1 : (range.end - pos < Rows ? range.end - pos : Rows);
        DataCopy(data, src[static_cast<int64_t>(pos) * Packet], n * Packet);
        PipeBarrier<PIPE_ALL>();
        DataCopyParams store{static_cast<uint16_t>(n), H / 32, (Packet - H) / 32, 0};
        if (n == 1) DataCopy(dst[static_cast<int64_t>(pos) * H], data, H);
        else DataCopy(dst[static_cast<int64_t>(pos) * H], data, store);
        for (int32_t i = 0; i < n; ++i) {
            const int32_t meta = (i * Packet + H) / 4;
            if constexpr (Scaled) scale_buf.Get<int32_t>().SetValue(i, integers.GetValue(meta));
            for (int32_t j = 0; j < K; ++j) {
                const int32_t offset = meta + Scaled + j;
                const int32_t expert = integers.GetValue(offset);
                const float w = expert >= first && expert < last ? weights.GetValue(offset + K) : 0.0f;
                out_ids.SetValue(i*K+j, expert);
                if (half_out) {
                    half_buf.Get<float>().SetValue(i*K+j, w);
                } else {
                    out_w.SetValue(i*K+j, f32_to_bf16_rne(w));
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        if (half_out) {
            Cast(weight_buf.Get<half>(), half_buf.Get<float>(), RoundMode::CAST_RINT, n*K);
            PipeBarrier<PIPE_ALL>();
        }
        if constexpr (Scaled) {
            DataCopyExtParams sc_out{1, static_cast<uint32_t>(n * 4), 0, 0, 0};
            DataCopyPad(dst_sc[pos], scale_buf.Get<int32_t>(), sc_out);
        }
        DataCopyExtParams id_out{1, static_cast<uint32_t>(n * K * 4), 0, 0, 0};
        DataCopyExtParams w_out{1, static_cast<uint32_t>(n * K * 2), 0, 0, 0};
        DataCopyPad(dst_ids[static_cast<int64_t>(pos)*K], out_ids, id_out);
        DataCopyPad(dst_w[static_cast<int64_t>(pos)*K], out_w, w_out);
        PipeBarrier<PIPE_ALL>();
    }
}

template<int32_t H, int32_t Packet, int32_t K, bool Scaled, Model Kind>
__aicore__ inline void unpack(GM_ADDR packets, GM_ADDR x, GM_ADDR scales,
                              GM_ADDR ids, GM_ADDR masked,
                              int32_t tokens, int64_t first_flag, int32_t last) {
    if (tokens <= 0) return;
    if (tokens <= static_cast<int32_t>(GetBlockNum())) {
        unpack_rows<H, Packet, K, Scaled, Kind, true>(
            packets, x, scales, ids, masked, tokens, first_flag, last);
    } else {
        unpack_rows<H, Packet, K, Scaled, Kind, false>(
            packets, x, scales, ids, masked, tokens, first_flag, last);
    }
}
} // namespace ominix_router
