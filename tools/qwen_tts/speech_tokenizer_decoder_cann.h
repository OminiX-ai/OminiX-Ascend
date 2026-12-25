#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "cp_cann_symbols.h"

class SpeechTokenizerDecoderCann {
public:
    SpeechTokenizerDecoderCann() = default;
    ~SpeechTokenizerDecoderCann();

    bool load(const std::string &gguf_path, int device_id = 0);
    bool is_ready() const { return ready_; }

    bool decode(const std::vector<std::vector<int>> &codes,
                std::vector<float> &audio_out);

    int upsample_rate() const { return 1920; }
    int num_quantizers() const { return 16; }

private:
    struct PtLayerDev {
        void *in_ln_w = nullptr;
        void *post_ln_w = nullptr;
        void *attn_scale = nullptr;
        void *mlp_scale = nullptr;
        void *qkv_wt = nullptr;
        void *o_wt = nullptr;
        void *gate_wt = nullptr;
        void *up_wt = nullptr;
        void *down_wt = nullptr;
    };

    struct UpsampleDev {
        void *tconv_w = nullptr;
        void *tconv_b = nullptr;
        void *dw_w = nullptr;
        void *dw_b = nullptr;
        void *ln_w = nullptr;
        void *ln_b = nullptr;
        void *pw1_wt = nullptr;
        void *pw1_b = nullptr;
        void *pw2_wt = nullptr;
        void *pw2_b = nullptr;
        void *gamma = nullptr;
    };

    struct SnakeDev {
        void *a_dev = nullptr;
        void *inv_b_dev = nullptr;
    };

    struct ResUnitDev {
        SnakeDev act1;
        void *c1_w = nullptr;
        void *c1_b = nullptr;
        SnakeDev act2;
        void *c2_w = nullptr;
        void *c2_b = nullptr;
    };

    struct VocBlockDev {
        SnakeDev snake;
        void *tc_w = nullptr;
        void *tc_b = nullptr;
        int cin = 0, cout_c = 0, k = 0, stride = 0;
        ResUnitDev res[3];
    };

    bool ready_ = false;
    int device_id_ = 0;
    aclrtStream stream_ = nullptr;

    static constexpr int MAX_T = 256;
    static constexpr int SLIDING_WINDOW = 72;

    std::vector<std::vector<float>> rvq_proj_;

    void *pre_conv_w_ = nullptr, *pre_conv_b_ = nullptr;
    void *pt_in_wt_ = nullptr, *pt_in_b_ = nullptr;
    void *pt_out_wt_ = nullptr, *pt_out_b_ = nullptr;
    void *pt_norm_w_ = nullptr;
    void *rope_cos_f16_ = nullptr, *rope_sin_f16_ = nullptr;
    PtLayerDev pt_layers_[8];
    UpsampleDev ups_[2];
    void *voc_init_w_ = nullptr, *voc_init_b_ = nullptr;
    VocBlockDev voc_blocks_[4];
    SnakeDev voc_final_snake_;
    void *voc_final_w_ = nullptr, *voc_final_b_ = nullptr;

    int cur_cap_T_ = 0;
    void *in_rvq_dev_ = nullptr;
    void *buf_a_ = nullptr;
    void *buf_b_ = nullptr;
    void *buf_c_ = nullptr;
    void *buf_d_ = nullptr;
    void *pt_cur_ = nullptr;
    void *pt_norm_ = nullptr;
    void *pt_qkv_ = nullptr;
    void *pt_q32_ = nullptr, *pt_k32_ = nullptr, *pt_v32_ = nullptr;
    void *pt_q16_ = nullptr, *pt_k16_ = nullptr, *pt_v16_ = nullptr;
    void *pt_attn16_ = nullptr, *pt_attn32_ = nullptr;
    void *pt_tmp512_ = nullptr;
    void *pt_gate_ = nullptr, *pt_up_ = nullptr, *pt_silu_ = nullptr;
    void *pt_rstd_ = nullptr;
    void *up_ln_mean_ = nullptr, *up_ln_rstd_ = nullptr;
    void *up_pw_ = nullptr;
    void *out_audio_dev_ = nullptr;
    void *ws_dev_ = nullptr;
    size_t ws_cap_ = 0;

    std::unordered_map<int, void *> mask_cache_;
    std::unordered_map<int, aclmdlRI> graphs_;

    void release_all_();
    void invalidate_graphs_();
    bool ensure_capacity_(int T);
    bool ensure_ws_(uint64_t need);
    void *get_mask_f16_(int T);
    bool run_forward_ops_(int T);
};
