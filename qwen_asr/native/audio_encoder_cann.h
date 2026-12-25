#pragma once
// ============================================================================
// AudioEncoderCann — Native CANN 9.3+ Qwen3-ASR Audio Encoder on Ascend NPU.
//
// Replaces ggml-cann's per-clip graph rebuild (`audio_encoder.cpp`, 118-335ms)
// with persistent on-device weights, native aclnnConvolution x 3, W8A8
// FRACTAL_NZ fused QKV / O / FC1 / FC2 / conv_out / proj1 / proj2, custom
// Ascend C `qwen_fused_bias_gelu_f16` (GELU_erf), and bidirectional FIAv2.
//
// Outputs F16 [num_frames, 2048] DIRECTLY ON NPU (`encode_to_dev_f16`) for
// zero-copy handoff into TalkerCannEngine::forward_prefill_from_dev_f16().
// ============================================================================

#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../qwen_common/qwen_cann_nz_ops.h"

class AudioEncoderCann {
public:
    AudioEncoderCann() = default;
    ~AudioEncoderCann();

    AudioEncoderCann(const AudioEncoderCann &) = delete;
    AudioEncoderCann &operator=(const AudioEncoderCann &) = delete;

    // Load qwen_asr_audio_encoder.gguf directly onto Ascend NPU.
    // Optionally borrows an existing stream (e.g., TalkerCannEngine's stream)
    // so zero cross-stream synchronization is needed between encoder & decoder!
    bool init(const std::string &gguf_path, int device = 0,
              aclrtStream shared_stream = nullptr);

    // Encode mel [num_mel_bins, mel_T] -> F16 [num_frames, output_dim] ON DEVICE.
    // `*out_dev_f16` receives a pointer to the engine-owned device buffer valid
    // until the next encode call.
    bool encode_to_dev_f16(const std::vector<float> &mel, int mel_T,
                           void **out_dev_f16, int &num_frames);

    // Batched encode of B clips simultaneously in ONE Conv2d + ONE 24L W8A8 NZ
    // Transformer pass (5-7x faster than serial encode!).
    // Output `*out_dev_f16` has shape [B, stride_frames_out, output_dim] F16 on
    // NPU; clip b's valid frames occupy rows [0 .. num_frames_out[b]).
    bool encode_batch_to_dev_f16(
        const std::vector<const std::vector<float> *> &mels,
        const std::vector<int> &mel_Ts,
        void **out_dev_f16,
        int &stride_frames_out,
        std::vector<int> &num_frames_out);

    // Convenience host-output variant (for parity tests / fallback callers).
    bool encode(const std::vector<float> &mel, int mel_T,
                std::vector<float> &output_f32, int &num_frames);

    bool is_ready() const { return ready_; }
    int  output_dim() const { return output_dim_; }
    int  d_model() const { return d_model_; }

private:
    struct EncoderLayer {
        void *ln1_w_f16 = nullptr; // [d_model] F16
        void *ln1_b_f16 = nullptr; // [d_model] F16
        qwen_cann::W8A8Weight qkv_w8a8; // [d_model, 3*d_model] I8 NZ
        void *qkv_b_f16 = nullptr;      // [3*d_model] F16
        aclTensor *qkv_b_t = nullptr;   // native F16 bias view for QmmNz
        qwen_cann::W8A8Weight o_w8a8;   // [d_model, d_model] I8 NZ
        void *o_b_f16   = nullptr;      // [d_model] F16
        aclTensor *o_b_t   = nullptr;

        void *ln2_w_f16 = nullptr;      // [d_model] F16
        void *ln2_b_f16 = nullptr;      // [d_model] F16
        qwen_cann::W8A8Weight fc1_w8a8; // [d_model, ffn_dim] I8 NZ
        void *fc1_b_f16 = nullptr;      // [ffn_dim] F16
        aclTensor *fc1_b_t = nullptr;
        qwen_cann::W8A8Weight fc2_w8a8; // [ffn_dim, d_model] I8 NZ
        void *fc2_b_f16 = nullptr;      // [d_model] F16
        aclTensor *fc2_b_t = nullptr;
    };

    bool ready_ = false;
    int device_ = 0;
    aclrtStream stream_ = nullptr;
    bool owns_stream_ = false;

    // Hyperparameters read from GGUF
    int d_model_ = 1024;
    int encoder_layers_ = 24;
    int encoder_attention_heads_ = 16;
    int encoder_ffn_dim_ = 4096;
    int num_mel_bins_ = 128;
    int downsample_hidden_size_ = 480;
    int output_dim_ = 2048;
    int max_source_positions_ = 1500;
    int n_window_ = 50;
    int mel_reduced_ = 16;
    int conv_out_dim_ = 7680;

    // Conv2d weights (F16 NCHW [OC, IC, 3, 3] + F16 bias [OC])
    void *conv1_w_f16_ = nullptr, *conv1_b_f16_ = nullptr;
    void *conv2_w_f16_ = nullptr, *conv2_b_f16_ = nullptr;
    void *conv3_w_f16_ = nullptr, *conv3_b_f16_ = nullptr;
    qwen_cann::W8A8Weight conv_out_w8a8_; // [conv_out_dim, d_model] I8 NZ

    // Sinusoidal positional embeddings [max_source_positions, d_model] F16
    std::vector<float> pos_emb_host_;
    void  *pos_emb_f16_dev_ = nullptr;
    void  *enc_map_i32_dev_ = nullptr; size_t enc_map_cap_ = 0;

    // 24 Transformer layers
    std::vector<EncoderLayer> layers_;

    // Output MLP
    void *ln_post_w_f16_ = nullptr, *ln_post_b_f16_ = nullptr;
    qwen_cann::W8A8Weight proj1_w8a8_; // [d_model, d_model] I8 NZ
    void *proj1_b_f16_ = nullptr;
    aclTensor *proj1_b_t_ = nullptr;
    qwen_cann::W8A8Weight proj2_w8a8_; // [d_model, output_dim] I8 NZ
    void *proj2_b_f16_ = nullptr;
    aclTensor *proj2_b_t_ = nullptr;

    // Preallocated scratch (grown lazily if longer clips arrive)
    void  *workspace_dev_  = nullptr;
    size_t workspace_size_ = 0;
    void  *conv_in_dev_    = nullptr; size_t conv_in_cap_  = 0;
    void  *conv_b1_dev_    = nullptr; size_t conv_b1_cap_  = 0;
    void  *conv_b2_dev_    = nullptr; size_t conv_b2_cap_  = 0;
    void  *x_dev_          = nullptr; size_t x_cap_        = 0;
    void  *norm_dev_       = nullptr; size_t norm_cap_     = 0;
    void  *qkv_dev_        = nullptr; size_t qkv_cap_      = 0;
    void  *q_dev_          = nullptr; size_t q_cap_        = 0;
    void  *k_dev_          = nullptr; size_t k_cap_        = 0;
    void  *v_dev_          = nullptr; size_t v_cap_        = 0;
    void  *attn_dev_       = nullptr; size_t attn_cap_     = 0;
    void  *ffn_dev_        = nullptr; size_t ffn_cap_      = 0;
    void  *act_i8_dev_     = nullptr; size_t act_i8_cap_   = 0;
    void  *act_sc_dev_     = nullptr; size_t act_sc_cap_   = 0;
    void  *out_f16_dev_    = nullptr; size_t out_f16_cap_  = 0;
    void  *ln_mean_dev_    = nullptr; size_t ln_mean_cap_  = 0;
    void  *ln_rstd_dev_    = nullptr; size_t ln_rstd_cap_  = 0;
    void  *pse_mask_dev_   = nullptr; size_t pse_mask_cap_ = 0;

    aclScalar *one_scalar_f16_ = nullptr;
    std::unordered_map<uint64_t, aclmdlRI> tf_graphs_;
    std::unordered_map<uint64_t, aclmdlRI> conv_graphs_;
    void invalidate_tf_graphs_();

    void release();
    bool ensure_buf_(void *&ptr, size_t &cap, size_t need);
    void compute_sinusoidal_pos_emb_();
    int  get_feat_extract_output_lengths_(int input_lengths) const;
    bool run_conv2d_stack_(const std::vector<float> &padded_mel,
                           int batch_size, int mel_h, int mel_w,
                           std::vector<float> &conv_out_host);
    bool run_conv2d_stack_f16_(const std::vector<float> &padded_mel, int batch_size, int mel_h, int mel_w, std::vector<uint16_t> *conv_out_f16_host);
    bool run_conv2d_stack_from_f16_(const uint16_t *in_f16_host, int batch_size, int mel_h, int mel_w, std::vector<uint16_t> *conv_out_f16_host);
    std::vector<uint16_t> conv_in_f16_host_buf_;
    std::vector<int32_t>  enc_map_host_buf_;
    bool run_transformer_on_device_(const std::vector<uint16_t> *hidden_f16_host,
                                    int batch_size, int seq_len,
                                    const std::vector<int> *valid_lens = nullptr);
};
