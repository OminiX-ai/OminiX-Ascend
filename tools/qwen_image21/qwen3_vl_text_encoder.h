#pragma once
#include "safetensors_loader.h"
#include "qimg21_aiv_runtime.h"
#include "../qwen_common/bpe_tokenizer.h"
#include "../qwen_common/qwen_cann_nz_ops.h"
#include <acl/acl.h>
#include <string>
#include <vector>

namespace qimg21 {

class Qwen3VLTextEncoder {
public:
    ~Qwen3VLTextEncoder() { release(); }

    bool init(const std::string &model_dir, aclrtStream stream, void *&ws, size_t &ws_cap);
    void release();

    // Encodes T2I prompt -> writes pre-final-norm hidden states [L_txt, 4096] F16 into out_f16_dev
    // (drops leading system prompt tokens, matching QwenImage21Pipeline._drop_idx exactly!)
    bool encode_prompt(const std::string &prompt, void *&out_f16_dev, int &L_txt_out, double &ms_out);

    int hidden_size() const { return D_; }

private:
    static constexpr int N_LAYERS_ = 36;
    static constexpr int D_        = 4096;
    static constexpr int N_HEADS_  = 32;
    static constexpr int N_KV_     = 8;
    static constexpr int HD_       = 128;
    static constexpr int INTER_    = 12288;
    static constexpr float EPS_    = 1.0e-6f;
    static constexpr double ROPE_THETA_ = 5000000.0;

    struct Layer {
        void *in_ln_w = nullptr;   // [4096] F32
        void *post_ln_w = nullptr; // [4096] F32
        void *q_norm_w = nullptr;  // [128] F32
        void *k_norm_w = nullptr;  // [128] F32
        qwen_cann::W8A8Weight qkv; // [4096, 6144] (4096+1024+1024)
        qwen_cann::W8A8Weight o;   // [4096, 4096]
        qwen_cann::W8A8Weight gu;  // [4096, 24576] (12288+12288)
        qwen_cann::W8A8Weight dn;  // [12288, 4096]
    };

    aclrtStream stream_ = nullptr;
    void **ws_ptr_ = nullptr;
    size_t *ws_cap_ptr_ = nullptr;

    BpeTokenizer tokenizer_;
    int drop_idx_ = 0;
    std::string model_dir_;
    SafetensorsDir st_; // kept mmap'd for O(1) embed_tokens row lookup (no 1.2GB HBM waste!)
    std::vector<Layer> layers_;

    // Scratch buffers (allocated for max_seq=512)
    static constexpr int MAX_SEQ_ = 512;
    void *h_dev_ = nullptr;
    void *delta_dev_ = nullptr;
    void *act_i8_dev_ = nullptr;
    void *act_sc_dev_ = nullptr;
    void *qkv_dev_ = nullptr;
    void *q_dev_ = nullptr;
    void *k_dev_ = nullptr;
    void *v_dev_ = nullptr;
    void *attn_dev_ = nullptr;
    void *gu_dev_ = nullptr;
    void *cos_dev_ = nullptr;
    void *sin_dev_ = nullptr;
    void *causal_mask_dev_ = nullptr; // [MAX_SEQ_, MAX_SEQ_] ACL_BOOL
    void *out_dev_ = nullptr;
    bool ready_ = false;
};

} // namespace qimg21
