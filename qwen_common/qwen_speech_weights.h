#pragma once
#include "ascend_kernels/qwen_aiv_runtime.h"
#include "qwen_cann_weight_loader.h"

namespace qwen_cann {

// Only extend the device path to buffers with a known contiguous layout.
// GGUF quantized formats continue through their original dequantizers.
class SpeechWeightLoader {
    aclrtStream stream;
    void *&ws;
    size_t &cap;

public:
    SpeechWeightLoader(aclrtStream stream, void *&ws, size_t &cap)
        : stream(stream), ws(ws), cap(cap) {}

    bool device(W8A8Weight &out, int64_t k, const std::vector<WeightRows> &parts,
                bool f32, bool keep_rows) const {
        auto &aiv = qwen_aiv::QwenAivRuntime::instance();
        if (!aiv.is_ready()) return false;
        auto convert = [&](auto... args) { return aiv.launch_weight_quant_i8(args..., f32); };
        return try_quantized_upload(stream, ws, cap, parts, k, k, 0, f32 ? 4 : 2,
                                    keep_rows, out, convert);
    }

    bool from_f32(W8A8Weight &out, int64_t k, const std::vector<WeightRows> &parts,
                  bool keep_rows) const {
        if (k <= 0 || parts.empty()) return false;
        for (const auto &part : parts) if (!part.data || part.rows <= 0) return false;
        if (device(out, k, parts, true, keep_rows)) return true;
        if (parts.size() == 1) {
            return out.upload_from_f32_nk(stream, ws, cap,
                static_cast<const float *>(parts[0].data), parts[0].rows, k, true, keep_rows);
        }
        std::vector<std::vector<int8_t>> data(parts.size());
        std::vector<std::vector<float>> scales(parts.size());
        std::vector<qwen_quant::QuantMatrixView> views;
        int64_t n = 0;
        for (size_t i = 0; i < parts.size(); ++i) {
            const auto &part = parts[i];
            qwen_quant::quantize_f32_nk_to_i8_kn(static_cast<const float *>(part.data),
                                                 part.rows, k, data[i], scales[i]);
            views.push_back({data[i].data(), scales[i].data(), part.rows});
            n += part.rows;
        }
        std::vector<int8_t> fused;
        std::vector<float> scale;
        qwen_quant::concat_i8_kn_along_n(k, views, fused, scale);
        return out.upload_from_i8_kn(stream, ws, cap, fused.data(), scale.data(),
                                     k, n, true, keep_rows);
    }
};

} // namespace qwen_cann
