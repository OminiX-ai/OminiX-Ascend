#pragma once

#include "h3_dec_runtime.h"
#include "h3_quant_cache.h"
#include "../qwen_image21/safetensors_loader.h"
#include "../qwen_tts/cp_cann_symbols.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace h3 {

// Prepare the ordinary H3 INT8 cache without materializing a full FP32
// checkpoint. Every rank owns disjoint layers. No HCCL transfers are needed
// until the normal replicated upload starts.
inline bool quantize_dit_blocks(const qimg21::SafetensorsDir &base,
                                const qimg21::SafetensorsDir &pi,
                                std::vector<BlockCPUQuant> &blocks,
                                int ranks, int dim, int attention, int ffn) {
    constexpr int tile = 2048;
    constexpr int max_cols = 14336;
    constexpr size_t max_elements = 28672ULL * 5376;
    constexpr int rank = 64;
    if (ranks <= 0 || dim != 5376 || attention != 7168 || ffn != 14336) return false;

    struct Projection {
        const uint8_t *data = nullptr;
        const uint8_t *a = nullptr;
        const uint8_t *b = nullptr;
        int dtype = 0;
    };
    struct Layer {
        Projection q, k, v, out, up, down;
    };
    std::vector<Layer> weights(blocks.size());
    // Validate the entire plan before allocating or writing output buffers.
    for (size_t i = 0; i < blocks.size(); ++i) {
        std::string prefix = "transformer_blocks." + std::to_string(i) + ".";
        const bool replacement = pi.has(prefix + "attn.to_out.0.weight");
        auto get = [&](Projection &w, const std::string &name, int n, int k, bool adapt) {
            const auto &st = adapt && replacement ? pi : base;
            std::string key = prefix + name;
            auto matches = [](const qimg21::TensorInfo *t, int rows, int cols) {
                return t && t->shape.size() == 2 && t->shape[0] == rows && t->shape[1] == cols &&
                       t->nbytes == static_cast<size_t>(rows) * cols * 2;
            };
            const auto *info = st.info(key + ".weight");
            if (!matches(info, n, k)) return false;
            if (info->dtype == "BF16") w.dtype = 2;
            else if (info->dtype == "F16") w.dtype = 1;
            else return false;
            w.data = st.raw_ptr(key + ".weight");
            if (!w.data) return false;
            if (!adapt || replacement) return true;
            const auto *a = pi.info(key + ".lora_A.weight");
            if (!a) return true;
            const auto *b = pi.info(key + ".lora_B.weight");
            if (w.dtype != 2 || !matches(a, rank, k) || !matches(b, n, rank) ||
                a->dtype != "F16" || b->dtype != "F16") return false;
            w.a = pi.raw_ptr(key + ".lora_A.weight");
            w.b = pi.raw_ptr(key + ".lora_B.weight");
            return w.a && w.b;
        };
        auto &layer = weights[i];
        if (!get(layer.q, "attn.to_q", attention, dim, false) ||
            !get(layer.k, "attn.to_k", attention, dim, false) ||
            !get(layer.v, "attn.to_v", attention, dim, false) ||
            !get(layer.out, "attn.to_out.0", dim, attention, true) ||
            !get(layer.up, "ff.net.0.proj", 2 * ffn, dim, true) ||
            !get(layer.down, "ff.net.2", dim, ffn, true)) return false;
    }

    std::vector<uint32_t> order(64 * 64);
    for (int i = 0; i < 64; ++i)
        for (int j = 0; j < 64; ++j) order[i * 64 + j] = (j * 64 + i) * sizeof(uint16_t);
    auto worker = [&](int device) {
        auto check = [&](bool ok, const char *op) {
            if (!ok) {
                std::fprintf(stderr, "[H3] Device %d failed during DiT weight %s\n", device, op);
                std::exit(1);
            }
        };
        check(g_cann.aclrtSetDevice(device) == ACL_SUCCESS, "device selection");
        aclrtStream stream = nullptr;
        check(g_cann.aclrtCreateStream(&stream) == ACL_SUCCESS, "stream creation");
        auto &dec = H3DecRuntime::for_device(device);
        check(dec.ensure_loaded(device), "kernel loading");
        auto alloc = [&](size_t size) {
            void *p = nullptr;
            check(g_cann.aclrtMalloc(&p, size, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "allocation");
            return p;
        };
        // One pinned block per worker handles transfers in both directions.
        // The input checkpoint stays mapped and the output keeps vector ownership.
        const size_t capacity = static_cast<size_t>(tile) * max_cols * 2;
        void *stage = nullptr;
        if (aclrtMallocHost(&stage, capacity) != ACL_SUCCESS) stage = nullptr;
        auto upload = [&](void *to, const void *from, size_t size) {
            if (stage && size <= capacity) {
                std::memcpy(stage, from, size);
                from = stage;
            }
            check(g_cann.aclrtMemcpy(to, size, from, size, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
                  "upload");
        };
        auto download = [&](void *to, const void *from, size_t size) {
            auto *dst = static_cast<uint8_t *>(to);
            auto *src = static_cast<const uint8_t *>(from);
            for (size_t done = 0; done < size; done += capacity) {
                const size_t count = std::min(capacity, size - done);
                void *chunk = stage ? stage : dst + done;
                check(g_cann.aclrtMemcpy(chunk, count, src + done, count,
                                          ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS, "download");
                if (stage) std::memcpy(dst + done, stage, count);
            }
        };
        void *input = alloc(tile * max_cols * 2);
        void *merged = alloc(tile * max_cols * 4);
        void *q = alloc(tile * max_cols);
        void *a = alloc(rank * max_cols * 2);
        void *b = alloc(tile * rank * 2);
        void *perm = alloc(order.size() * sizeof(uint32_t));
        auto *packed = static_cast<int8_t *>(alloc(max_elements));
        auto *sc = static_cast<float *>(alloc(2 * ffn * sizeof(float)));
        upload(perm, order.data(), order.size() * sizeof(uint32_t));

        auto convert = [&](const Projection &w, int n, int k, int pitch, int offset, bool swap) {
            if (w.a) upload(a, w.a, rank * k * 2);
            for (int start = 0; start < n;) {
                const int half = n / 2;
                const int stop = swap && start < half ? half : n;
                const int nr = std::min(tile, stop - start);
                // Gate and up channels change places in both the matrix and scales.
                const int target = offset + (swap ? (start + half) % n : start);
                upload(input, w.data + static_cast<size_t>(start) * k * 2, nr * k * 2);
                if (w.a) {
                    upload(b, w.b + start * rank * 2, nr * rank * 2);
                    check(dec.launch_fold(stream, input, a, b, merged, nr, k), "adapter folding");
                }
                check(dec.launch_quant(stream, w.a ? merged : input, q, sc + target, nr, k,
                                       w.a ? 0 : w.dtype), "quantization");
                check(dec.launch_pack(stream, q, perm, packed + target, nr, k, pitch), "transpose");
                check(g_cann.aclrtSynchronizeStream(stream) == ACL_SUCCESS, "synchronization");
                start += nr;
            }
        };
        auto store = [&](Int8Matrix &matrix, std::vector<float> &scales, int n, int k) {
            matrix.owned.resize(static_cast<size_t>(n) * k);
            scales.resize(n);
            download(matrix.owned.data(), packed, matrix.owned.size());
            download(scales.data(), sc, n * sizeof(float));
        };
        for (size_t i = device; i < weights.size(); i += ranks) {
            auto &out = blocks[i];
            const auto &w = weights[i];
            convert(w.q, attention, dim, 3 * attention, 0, false);
            convert(w.k, attention, dim, 3 * attention, attention, false);
            convert(w.v, attention, dim, 3 * attention, 2 * attention, false);
            store(out.qkv_i8, out.qkv_sc, 3 * attention, dim);
            convert(w.out, dim, attention, dim, 0, false);
            store(out.out_i8, out.out_sc, dim, attention);
            convert(w.up, 2 * ffn, dim, 2 * ffn, 0, true);
            store(out.fc1_i8, out.fc1_sc, 2 * ffn, dim);
            convert(w.down, dim, ffn, dim, 0, false);
            store(out.fc2_i8, out.fc2_sc, dim, ffn);
        }
        if (stage) aclrtFreeHost(stage);
        for (void *p : {input, merged, q, a, b, perm, static_cast<void *>(packed), static_cast<void *>(sc)})
            check(g_cann.aclrtFree(p) == ACL_SUCCESS, "release");
        check(g_cann.aclrtDestroyStream(stream) == ACL_SUCCESS, "stream release");
    };
    std::vector<std::thread> threads;
    for (int i = 0; i < ranks; ++i) threads.emplace_back(worker, i);
    for (auto &thread : threads) thread.join();
    return true;
}

} // namespace h3
