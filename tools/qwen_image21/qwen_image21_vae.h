#pragma once
#include "safetensors_loader.h"
#include "qimg21_aiv_runtime.h"
#include <acl/acl.h>
#include <string>
#include <vector>

namespace qimg21 {

class QwenImage21VAE {
public:
    ~QwenImage21VAE() { release(); }

    bool init(const std::string &model_dir, aclrtStream stream, void *&ws, size_t &ws_cap,
              int dev_id = 0, bool up_only = false);
    void release();

    // Decode packed latents [lat_H * lat_W, 64] F32 host -> RGB u8 [H*16 * W*16 * 3] host!
    bool decode_to_rgb(const std::vector<float> &latents_seq_f32, int lat_H, int lat_W,
                       std::vector<uint8_t> &rgb_out, double &ms_out);

    // Multi-card parallel spatial-strip VAE decode:
    //   1. All ranks call ensure_mid_bcast_buf(lat_H, lat_W).
    //   2. Rank 0 calls encode_mid_async(latents_seq_f32, lat_H, lat_W).
    //   3. All ranks call HcclBroadcast(mid_bcast_dev(), 1152*lat_H*lat_W, FP16, 0, comm, stream).
    //   4. All ranks call decode_up_strip_to_rgb(lat_H, lat_W, y_core0, y_core1, halo, rgb_dst).
    bool ensure_mid_bcast_buf(int lat_H, int lat_W);
    void *mid_bcast_dev() const { return mid_bcast_dev_; }
    bool encode_mid_async(const std::vector<float> &latents_seq_f32, int lat_H, int lat_W);
    bool decode_up_strip_to_rgb(int lat_H, int lat_W, int y_core0, int y_core1, int halo,
                                uint8_t *rgb_dst);

private:
    struct ConvW {
        void *w = nullptr; // [oc, ic, kh, kw] F16
        void *b = nullptr; // [oc] F16
        int ic = 0, oc = 0, k = 3;
    };
    struct ResnetW {
        void *norm1_g = nullptr; // [ic] F32 pre-scaled by sqrt(ic)
        ConvW conv1;
        void *norm2_g = nullptr; // [oc] F32 pre-scaled by sqrt(oc)
        ConvW conv2;
        ConvW shortcut; // valid when ic != oc
        bool has_shortcut = false;
    };
    struct UpBlockW {
        int in_c = 0, out_c = 0;
        bool up_flag = false;
        ResnetW resnets[3];
        ConvW upsample_conv;
    };

    int dev_id_ = 0;
    bool up_only_ = false;
    aclrtStream stream_ = nullptr;
    void **ws_ptr_ = nullptr;
    size_t *ws_cap_ptr_ = nullptr;
    bool ready_ = false;
    aclmdlRI vae_graph_ = nullptr;
    int vae_graph_H_ = 0, vae_graph_W_ = 0;
    void *vae_graph_out_ = nullptr;
    void *vae_graph_ws_ = nullptr;

    aclmdlRI mid_graph_ = nullptr;
    int mid_graph_H_ = 0, mid_graph_W_ = 0;
    void *mid_graph_ws_ = nullptr;
    aclmdlRI up_graph_ = nullptr;
    int up_graph_H_ = 0, up_graph_W_ = 0;
    void *up_graph_out_ = nullptr;
    void *up_graph_ws_ = nullptr;

    std::vector<float> latents_mean_; // [64]
    std::vector<float> latents_std_;  // [64]
    std::vector<uint16_t> z16_host_;  // persistent host staging buffer for async H2D

    ConvW post_quant_conv_;
    ConvW conv_in_;
    ResnetW mid_res0_, mid_res1_;
    void *mid_attn_norm_g_ = nullptr; // [1152] F32 pre-scaled by sqrt(1152)
    ConvW mid_attn_qkv_;              // [3456, 1152, 1, 1]
    ConvW mid_attn_proj_;             // [1152, 1152, 1, 1]
    UpBlockW up_blocks_[5];
    void *norm_out_g_ = nullptr;      // [144] F32 pre-scaled by sqrt(144)
    ConvW conv_out_;                  // [4, 144, 3, 3]

    // Scratch buffers (allocated dynamically for max activation size)
    void *buf_a_ = nullptr; size_t cap_a_ = 0;
    void *buf_b_ = nullptr; size_t cap_b_ = 0;
    void *buf_c_ = nullptr; size_t cap_c_ = 0;
    void *buf_copy_ = nullptr; size_t cap_copy_ = 0;
    void *buf_attn_ = nullptr; size_t cap_attn_ = 0;
    void *mid_bcast_dev_ = nullptr; size_t cap_mid_bcast_ = 0;
    aclScalar *one_f16_ = nullptr;
    aclIntArray *s1_ = nullptr, *p0_ = nullptr, *p1_ = nullptr, *d1_ = nullptr, *op0_ = nullptr;

    bool ensure_buf_(void *&ptr, size_t &cap, size_t need);
    void run_conv_(const ConvW &cw, void *in, void *out, int H, int W);
    void run_add_inplace_(void *dst, void *src, int64_t n_elems);
    void run_resnet_(const ResnetW &rw, void *&x, void *&tmp1, void *&tmp2, int H, int W);
    void run_mid_attn_(void *x, int H, int W);
};

} // namespace qimg21
