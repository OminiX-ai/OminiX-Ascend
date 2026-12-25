#include "qwen_image21_vae.h"
#include "../qwen_tts/cp_cann_symbols.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>

namespace qimg21 {

namespace {
inline aclTensor *mk_t1d(void *p, int64_t n, aclDataType dt) {
    int64_t s[1] = {n}, st[1] = {1};
    return g_cann.aclCreateTensor(s, 1, dt, st, 0, ACL_FORMAT_ND, s, 1, p);
}
inline aclTensor *mk_t3d(void *p, int64_t d0, int64_t d1, int64_t d2, aclDataType dt) {
    int64_t s[3] = {d0, d1, d2}, st[3] = {d1 * d2, d2, 1};
    return g_cann.aclCreateTensor(s, 3, dt, st, 0, ACL_FORMAT_ND, s, 3, p);
}
inline aclTensor *mk_t4d(void *p, int64_t n, int64_t c, int64_t h, int64_t w, aclDataType dt) {
    int64_t s[4] = {n, c, h, w}, st[4] = {c * h * w, h * w, w, 1};
    return g_cann.aclCreateTensor(s, 4, dt, st, 0, ACL_FORMAT_NCHW, s, 4, p);
}
} // namespace

void QwenImage21VAE::release() {
    auto free_conv = [](ConvW &cw) { qwen_cann::free_dev_ptr(cw.w); qwen_cann::free_dev_ptr(cw.b); };
    auto free_res = [&](ResnetW &rw) {
        qwen_cann::free_dev_ptr(rw.norm1_g); free_conv(rw.conv1);
        qwen_cann::free_dev_ptr(rw.norm2_g); free_conv(rw.conv2);
        free_conv(rw.shortcut);
    };
    free_conv(post_quant_conv_); free_conv(conv_in_);
    free_res(mid_res0_); free_res(mid_res1_);
    qwen_cann::free_dev_ptr(mid_attn_norm_g_);
    free_conv(mid_attn_qkv_); free_conv(mid_attn_proj_);
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 3; ++j) free_res(up_blocks_[i].resnets[j]);
        free_conv(up_blocks_[i].upsample_conv);
    }
    qwen_cann::free_dev_ptr(norm_out_g_);
    free_conv(conv_out_);

    qwen_cann::free_dev_ptr(buf_a_); cap_a_ = 0;
    qwen_cann::free_dev_ptr(buf_b_); cap_b_ = 0;
    qwen_cann::free_dev_ptr(buf_c_); cap_c_ = 0;
    qwen_cann::free_dev_ptr(buf_copy_); cap_copy_ = 0;
    qwen_cann::free_dev_ptr(buf_attn_); cap_attn_ = 0;
    qwen_cann::free_dev_ptr(mid_bcast_dev_); cap_mid_bcast_ = 0;

    if (one_f16_ && g_cann.aclDestroyScalar) { g_cann.aclDestroyScalar(one_f16_); one_f16_ = nullptr; }
    if (s1_)  { g_cann.aclDestroyIntArray(s1_);  s1_ = nullptr; }
    if (p0_)  { g_cann.aclDestroyIntArray(p0_);  p0_ = nullptr; }
    if (p1_)  { g_cann.aclDestroyIntArray(p1_);  p1_ = nullptr; }
    if (d1_)  { g_cann.aclDestroyIntArray(d1_);  d1_ = nullptr; }
    if (op0_) { g_cann.aclDestroyIntArray(op0_); op0_ = nullptr; }
    if (vae_graph_ && g_cann.aclmdlRIDestroy) { g_cann.aclmdlRIDestroy(vae_graph_); vae_graph_ = nullptr; }
    vae_graph_H_ = 0; vae_graph_W_ = 0; vae_graph_out_ = nullptr;
    if (mid_graph_ && g_cann.aclmdlRIDestroy) { g_cann.aclmdlRIDestroy(mid_graph_); mid_graph_ = nullptr; }
    mid_graph_H_ = 0; mid_graph_W_ = 0;
    if (up_graph_ && g_cann.aclmdlRIDestroy) { g_cann.aclmdlRIDestroy(up_graph_); up_graph_ = nullptr; }
    up_graph_H_ = 0; up_graph_W_ = 0; up_graph_out_ = nullptr;
    ready_ = false;
}

bool QwenImage21VAE::ensure_buf_(void *&ptr, size_t &cap, size_t need) {
    if (need <= cap) return true;
    if (vae_graph_ && g_cann.aclmdlRIDestroy) { g_cann.aclmdlRIDestroy(vae_graph_); vae_graph_ = nullptr; }
    if (mid_graph_ && g_cann.aclmdlRIDestroy) { g_cann.aclmdlRIDestroy(mid_graph_); mid_graph_ = nullptr; }
    if (up_graph_  && g_cann.aclmdlRIDestroy) { g_cann.aclmdlRIDestroy(up_graph_);  up_graph_ = nullptr; }
    qwen_cann::free_dev_ptr(ptr);
    cap = 0;
    size_t sz = (need + 65535ULL) & ~65535ULL;
    if (g_cann.aclrtMalloc(&ptr, sz, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return false;
    cap = sz;
    return true;
}

bool QwenImage21VAE::init(const std::string &model_dir, aclrtStream stream, void *&ws, size_t &ws_cap,
                          int dev_id, bool up_only) {
    release();
    dev_id_ = dev_id;
    up_only_ = up_only;
    stream_ = stream;
    ws_ptr_ = &ws;
    ws_cap_ptr_ = &ws_cap;

    auto t0 = std::chrono::high_resolution_clock::now();
    // 1. Parse latents_mean and latents_std from vae/config.json
    if (!up_only_) {
        std::ifstream ifs(model_dir + "/vae/config.json");
        if (!ifs) { fprintf(stderr, "[qimg21_vae] cannot open vae/config.json\n"); return false; }
        auto j = nlohmann::json::parse(ifs);
        latents_mean_ = j.at("latents_mean").get<std::vector<float>>();
        latents_std_  = j.at("latents_std").get<std::vector<float>>();
    }

    SafetensorsDir st;
    if (!st.open_dir(model_dir + "/vae")) return false;

    auto load_conv = [&](const std::string &prefix, ConvW &cw, int ic, int oc, int k) -> bool {
        cw.ic = ic; cw.oc = oc; cw.k = k;
        return st.upload_f16_dev(prefix + ".weight", cw.w, false) &&
               st.upload_f16_dev(prefix + ".bias",   cw.b, false);
    };
    auto load_norm = [&](const std::string &name, void *&dev_ptr, int C) -> bool {
        return st.upload_f32_dev(name, dev_ptr, 0.0f, std::sqrt(static_cast<float>(C)));
    };
    auto load_res = [&](const std::string &prefix, ResnetW &rw, int ic, int oc) -> bool {
        rw.has_shortcut = (ic != oc);
        if (!load_norm(prefix + ".norm1.gamma", rw.norm1_g, ic) ||
            !load_conv(prefix + ".conv1", rw.conv1, ic, oc, 3) ||
            !load_norm(prefix + ".norm2.gamma", rw.norm2_g, oc) ||
            !load_conv(prefix + ".conv2", rw.conv2, oc, oc, 3)) {
            return false;
        }
        if (rw.has_shortcut) {
            if (!load_conv(prefix + ".conv_shortcut", rw.shortcut, ic, oc, 1)) return false;
        }
        return true;
    };

    if (!up_only_) {
        if (!load_conv("post_quant_conv", post_quant_conv_, 64, 64, 1) ||
            !load_conv("decoder.conv_in", conv_in_, 64, 1152, 3) ||
            !load_res("decoder.mid_block.resnets.0", mid_res0_, 1152, 1152) ||
            !load_norm("decoder.mid_block.attentions.0.norm.gamma", mid_attn_norm_g_, 1152) ||
            !load_conv("decoder.mid_block.attentions.0.to_qkv", mid_attn_qkv_, 1152, 3456, 1) ||
            !load_conv("decoder.mid_block.attentions.0.proj", mid_attn_proj_, 1152, 1152, 1) ||
            !load_res("decoder.mid_block.resnets.1", mid_res1_, 1152, 1152)) {
            fprintf(stderr, "[qimg21_vae] failed loading mid decoder weights\n");
            return false;
        }
    }
    if (!load_norm("decoder.norm_out.gamma", norm_out_g_, 144) ||
        !load_conv("decoder.conv_out", conv_out_, 144, 4, 3)) {
        fprintf(stderr, "[qimg21_vae] failed loading out decoder weights\n");
        return false;
    }

    const int dims[6] = {1152, 1152, 1152, 576, 288, 144};
    for (int i = 0; i < 5; ++i) {
        auto &ub = up_blocks_[i];
        ub.in_c = dims[i];
        ub.out_c = dims[i + 1];
        ub.up_flag = (i < 4);
        std::string p = "decoder.up_blocks." + std::to_string(i) + ".";
        if (!load_res(p + "resnets.0", ub.resnets[0], ub.in_c, ub.out_c) ||
            !load_res(p + "resnets.1", ub.resnets[1], ub.out_c, ub.out_c) ||
            !load_res(p + "resnets.2", ub.resnets[2], ub.out_c, ub.out_c)) {
            fprintf(stderr, "[qimg21_vae] failed loading up_block %d resnets\n", i);
            return false;
        }
        if (ub.up_flag) {
            if (!load_conv(p + "upsampler.resample.1", ub.upsample_conv, ub.out_c, ub.out_c, 3)) {
                fprintf(stderr, "[qimg21_vae] failed loading up_block %d upsampler\n", i);
                return false;
            }
        }
    }

    int64_t a1[2] = {1, 1}, a0[2] = {0, 0};
    s1_  = g_cann.aclCreateIntArray(a1, 2);
    p0_  = g_cann.aclCreateIntArray(a0, 2);
    p1_  = g_cann.aclCreateIntArray(a1, 2);
    d1_  = g_cann.aclCreateIntArray(a1, 2);
    op0_ = g_cann.aclCreateIntArray(a0, 2);
    float fone = 1.0f;
    one_f16_ = g_cann.aclCreateScalar(&fone, ACL_FLOAT);

    double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    fprintf(stderr, "[qimg21_vae] loaded AutoencoderKLQwenImage21 decoder (%s, dev=%d) in %.1f ms\n",
            up_only_ ? "up_blocks_only" : "full", dev_id_, ms);
    ready_ = true;
    return true;
}

void QwenImage21VAE::run_conv_(const ConvW &cw, void *in, void *out, int H, int W) {
    aclTensor *ti = mk_t4d(in, 1, cw.ic, H, W, ACL_FLOAT16);
    aclTensor *tw = mk_t4d(cw.w, cw.oc, cw.ic, cw.k, cw.k, ACL_FLOAT16);
    aclTensor *tb = mk_t1d(cw.b, cw.oc, ACL_FLOAT16);
    aclTensor *to = mk_t4d(out, 1, cw.oc, H, W, ACL_FLOAT16);
    uint64_t ws = 0; aclOpExecutor *ex = nullptr;
    g_cann.aclnnConvolutionGetWorkspaceSize(
        ti, tw, tb, s1_, (cw.k == 3 ? p1_ : p0_), d1_, false, op0_, 1, to, /*cubeMathType=*/0, &ws, &ex);
    if (ws > *ws_cap_ptr_) { g_cann.aclrtSynchronizeStream(stream_); qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, ws); }
    g_cann.aclnnConvolution(ws > 0 ? *ws_ptr_ : nullptr, ws, ex, stream_);
    g_cann.aclDestroyTensor(ti); g_cann.aclDestroyTensor(tw);
    g_cann.aclDestroyTensor(tb); g_cann.aclDestroyTensor(to);
}

void QwenImage21VAE::run_add_inplace_(void *dst, void *src, int64_t n_elems) {
    aclTensor *td = mk_t1d(dst, n_elems, ACL_FLOAT16);
    aclTensor *ts = mk_t1d(src, n_elems, ACL_FLOAT16);
    uint64_t ws = 0; aclOpExecutor *ex = nullptr;
    g_cann.aclnnInplaceAddGetWorkspaceSize(td, ts, one_f16_, &ws, &ex);
    if (ws > *ws_cap_ptr_) { g_cann.aclrtSynchronizeStream(stream_); qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, ws); }
    g_cann.aclnnInplaceAdd(ws > 0 ? *ws_ptr_ : nullptr, ws, ex, stream_);
    g_cann.aclDestroyTensor(td); g_cann.aclDestroyTensor(ts);
}

void QwenImage21VAE::run_resnet_(const ResnetW &rw, void *&x, void *&tmp1, void *&tmp2, int H, int W) {
    auto &aiv = Qimg21AivRuntime::for_device(dev_id_);
    const int HW = H * W;
    // Shortcut -> tmp2 (or x directly if ic == oc)
    void *h_short = x;
    if (rw.has_shortcut) {
        run_conv_(rw.shortcut, x, tmp2, H, W);
        h_short = tmp2;
    }
    // norm1 + SiLU -> tmp1 -> conv1 -> (into x if has_shortcut else tmp2)
    aiv.launch_vae_rmsnorm_silu_f16(stream_, x, rw.norm1_g, tmp1, rw.conv1.ic, HW, /*do_silu=*/true);
    void *mid = rw.has_shortcut ? x : tmp2;
    run_conv_(rw.conv1, tmp1, mid, H, W);
    // norm2 + SiLU -> tmp1 -> conv2 -> mid
    aiv.launch_vae_rmsnorm_silu_f16(stream_, mid, rw.norm2_g, tmp1, rw.conv2.ic, HW, /*do_silu=*/true);
    run_conv_(rw.conv2, tmp1, mid, H, W);
    // Add residual: mid += h_short
    run_add_inplace_(mid, h_short, static_cast<int64_t>(rw.conv2.oc) * HW);
    if (rw.has_shortcut) {
        // Result is in x (mid == x)
    } else {
        std::swap(x, tmp2); // Result now in x!
    }
}

void QwenImage21VAE::run_mid_attn_(void *x, int H, int W) {
    // Single-head attention on [1, 1152, H, W] (H=W=64 => S=4096, C=1152)
    auto &aiv = Qimg21AivRuntime::for_device(dev_id_);
    const int C = 1152;
    const int S = H * W;
    const size_t E = sizeof(uint16_t);
    // buf_attn_ layout: qkv [3*C, S] F16 | scores [S, S] F16 | out [C, S] F16
    const size_t need = (static_cast<size_t>(4 * C) * S + static_cast<size_t>(S) * S) * E;
    ensure_buf_(buf_attn_, cap_attn_, need);

    void *qkv_dev = buf_attn_;
    void *q_dev   = qkv_dev;
    void *k_dev   = reinterpret_cast<uint8_t *>(qkv_dev) + static_cast<size_t>(C) * S * E;
    void *v_dev   = reinterpret_cast<uint8_t *>(qkv_dev) + static_cast<size_t>(2 * C) * S * E;
    void *sc_dev  = reinterpret_cast<uint8_t *>(qkv_dev) + static_cast<size_t>(3 * C) * S * E;
    void *ao_dev  = reinterpret_cast<uint8_t *>(sc_dev)  + static_cast<size_t>(S) * S * E;

    // 1. RMSNorm (NO SiLU) -> buf_b_ -> 1x1 conv to_qkv -> qkv_dev [3*C, S]
    aiv.launch_vae_rmsnorm_silu_f16(stream_, x, mid_attn_norm_g_, buf_b_, C, S, /*do_silu=*/false);
    run_conv_(mid_attn_qkv_, buf_b_, qkv_dev, H, W);

    // 2. Scores [1, S, S] = Q^T [1, S, C] x K [1, C, S] * (1/sqrt(C))
    //    Since Q is stored [C, S] row-major, its transpose [S, C] has strides {1, S}!
    int64_t qt_s[3] = {1, S, C}, qt_st[3] = {C * S, 1, S}, stor_cs[1] = {C * S};
    aclTensor *t_qt = g_cann.aclCreateTensor(qt_s, 3, ACL_FLOAT16, qt_st, 0, ACL_FORMAT_ND, stor_cs, 1, q_dev);
    aclTensor *t_k  = mk_t3d(k_dev, 1, C, S, ACL_FLOAT16);
    aclTensor *t_sc = mk_t3d(sc_dev, 1, S, S, ACL_FLOAT16);
    {
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        g_cann.aclnnBatchMatMulGetWorkspaceSize(t_qt, t_k, t_sc, 0, &ws, &ex);
        if (ws > *ws_cap_ptr_) { g_cann.aclrtSynchronizeStream(stream_); qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, ws); }
        g_cann.aclnnBatchMatMul(ws > 0 ? *ws_ptr_ : nullptr, ws, ex, stream_);
    }
    // Scale by 1 / sqrt(1152) + Softmax(dim=-1)
    float scale_v = 1.0f / std::sqrt(static_cast<float>(C));
    aclScalar *s_sc = g_cann.aclCreateScalar(&scale_v, ACL_FLOAT);
    {
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        g_cann.aclnnInplaceMulsGetWorkspaceSize(t_sc, s_sc, &ws, &ex);
        if (ws > *ws_cap_ptr_) { g_cann.aclrtSynchronizeStream(stream_); qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, ws); }
        g_cann.aclnnInplaceMuls(ws > 0 ? *ws_ptr_ : nullptr, ws, ex, stream_);
        ws = 0; ex = nullptr;
        g_cann.aclnnSoftmaxGetWorkspaceSize(t_sc, /*dim=*/2, t_sc, &ws, &ex);
        if (ws > *ws_cap_ptr_) { g_cann.aclrtSynchronizeStream(stream_); qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, ws); }
        g_cann.aclnnSoftmax(ws > 0 ? *ws_ptr_ : nullptr, ws, ex, stream_);
    }
    // 3. Out [1, C, S] = V [1, C, S] x Softmax^T [1, S, S] (where Softmax is [S_q, S_k], so Out[c, q] = sum_k V[c, k] * P[q, k]!)
    aclTensor *t_v = mk_t3d(v_dev, 1, C, S, ACL_FLOAT16);
    int64_t pt_s[3] = {1, S, S}, pt_st[3] = {S * S, 1, S}, stor_ss[1] = {S * S};
    aclTensor *t_pt = g_cann.aclCreateTensor(pt_s, 3, ACL_FLOAT16, pt_st, 0, ACL_FORMAT_ND, stor_ss, 1, sc_dev);
    aclTensor *t_ao = mk_t3d(ao_dev, 1, C, S, ACL_FLOAT16);
    {
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        g_cann.aclnnBatchMatMulGetWorkspaceSize(t_v, t_pt, t_ao, 0, &ws, &ex);
        if (ws > *ws_cap_ptr_) { g_cann.aclrtSynchronizeStream(stream_); qwen_cann::ensure_workspace(*ws_ptr_, *ws_cap_ptr_, ws); }
        g_cann.aclnnBatchMatMul(ws > 0 ? *ws_ptr_ : nullptr, ws, ex, stream_);
    }
    g_cann.aclDestroyScalar(s_sc);
    g_cann.aclDestroyTensor(t_qt); g_cann.aclDestroyTensor(t_k);
    g_cann.aclDestroyTensor(t_sc); g_cann.aclDestroyTensor(t_v);
    g_cann.aclDestroyTensor(t_pt); g_cann.aclDestroyTensor(t_ao);

    // 4. proj (1x1) -> buf_b_ + residual add into x!
    run_conv_(mid_attn_proj_, ao_dev, buf_b_, H, W);
    run_add_inplace_(x, buf_b_, static_cast<int64_t>(C) * S);
}

bool QwenImage21VAE::decode_to_rgb(const std::vector<float> &latents_seq_f32, int lat_H, int lat_W,
                                   std::vector<uint8_t> &rgb_out, double &ms_out) {
    if (!ready_) return false;
    auto t0 = std::chrono::high_resolution_clock::now();

    const int S_lat = lat_H * lat_W;
    const int out_H = lat_H * 16;
    const int out_W = lat_W * 16;
    const size_t E  = sizeof(uint16_t);

    // Allocate 3 activation ping-pong buffers big enough for peak [288, out_H, out_W] or [576, out_H/2, out_W/2]
    const size_t peak_elems = std::max(
        static_cast<size_t>(1152) * (lat_H * 4) * (lat_W * 4),
        static_cast<size_t>(288)  * out_H * out_W);
    if (!ensure_buf_(buf_a_,    cap_a_,    peak_elems * E) ||
        !ensure_buf_(buf_b_,    cap_b_,    peak_elems * E) ||
        !ensure_buf_(buf_c_,    cap_c_,    peak_elems * E) ||
        !ensure_buf_(buf_copy_, cap_copy_, peak_elems * E)) {
        return false;
    }

    // 1. Unpack [H*W, 64] -> [64, H, W] & denormalize z * std + mean -> F16 on NPU
    z16_host_.resize(static_cast<size_t>(64) * S_lat);
    __fp16 *zp = reinterpret_cast<__fp16 *>(z16_host_.data());
    for (int c = 0; c < 64; ++c) {
        const float std_c = latents_std_[c];
        const float mean_c = latents_mean_[c];
        for (int p = 0; p < S_lat; ++p) {
            zp[static_cast<size_t>(c) * S_lat + p] =
                static_cast<__fp16>(latents_seq_f32[static_cast<size_t>(p) * 64 + c] * std_c + mean_c);
        }
    }
    g_cann.aclrtMemcpyAsync(buf_a_, z16_host_.size() * E, z16_host_.data(), z16_host_.size() * E, ACL_MEMCPY_HOST_TO_DEVICE, stream_);

    auto run_vae_body = [&]() -> void * {
        void *x = buf_a_, *t1 = buf_b_, *t2 = buf_c_;
        int H = lat_H, W = lat_W;
        run_conv_(post_quant_conv_, x, t1, H, W);
        run_conv_(conv_in_, t1, x, H, W);
        run_resnet_(mid_res0_, x, t1, t2, H, W);
        run_mid_attn_(x, H, W);
        run_resnet_(mid_res1_, x, t1, t2, H, W);
        auto &aiv = Qimg21AivRuntime::for_device(dev_id_);
        for (int i = 0; i < 5; ++i) {
            const auto &ub = up_blocks_[i];
            const int prev_H = H, prev_W = W;
            if (ub.up_flag) {
                g_cann.aclrtMemcpyAsync(buf_copy_, static_cast<size_t>(ub.in_c) * H * W * E,
                                        x, static_cast<size_t>(ub.in_c) * H * W * E,
                                        ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
            }
            run_resnet_(ub.resnets[0], x, t1, t2, H, W);
            run_resnet_(ub.resnets[1], x, t1, t2, H, W);
            run_resnet_(ub.resnets[2], x, t1, t2, H, W);
            if (ub.up_flag) {
                aiv.launch_vae_nearest2x_f16(stream_, x, t1, ub.out_c, H, W);
                H *= 2; W *= 2;
                run_conv_(ub.upsample_conv, t1, x, H, W);
                aiv.launch_vae_dupup_add_f16(stream_, buf_copy_, x, ub.in_c, ub.out_c, prev_H, prev_W);
            }
        }
        aiv.launch_vae_rmsnorm_silu_f16(stream_, x, norm_out_g_, t1, 144, H * W, /*do_silu=*/true);
        run_conv_(conv_out_, t1, t2, H, W);
        return t2;
    };

    void *out_dev = nullptr;
    if (vae_graph_ && vae_graph_ws_ == *ws_ptr_ && vae_graph_H_ == lat_H && vae_graph_W_ == lat_W) {
        g_cann.aclmdlRIExecuteAsync(vae_graph_, stream_);
        out_dev = vae_graph_out_;
    } else if (g_cann.has_aclgraph()) {
        if (vae_graph_) { g_cann.aclmdlRIDestroy(vae_graph_); vae_graph_ = nullptr; }
        g_cann.aclrtSynchronizeStream(stream_);
        if (g_cann.aclmdlRICaptureBegin(stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
            out_dev = run_vae_body();
            if (g_cann.aclmdlRICaptureEnd(stream_, &vae_graph_) == ACL_SUCCESS && vae_graph_) {
                vae_graph_H_ = lat_H; vae_graph_W_ = lat_W; vae_graph_out_ = out_dev; vae_graph_ws_ = *ws_ptr_;
                g_cann.aclmdlRIExecuteAsync(vae_graph_, stream_);
            } else {
                vae_graph_ = nullptr;
                out_dev = run_vae_body();
            }
        } else {
            out_dev = run_vae_body();
        }
    } else {
        out_dev = run_vae_body();
    }
    g_cann.aclrtSynchronizeStream(stream_);

    // 6. Download [4, out_H, out_W] F16 -> RGB uint8 [out_H, out_W, 3]
    const size_t npix = static_cast<size_t>(out_H) * out_W;
    std::vector<uint16_t> rgba16(4 * npix);
    g_cann.aclrtMemcpy(rgba16.data(), rgba16.size() * E, out_dev, rgba16.size() * E, ACL_MEMCPY_DEVICE_TO_HOST);

    rgb_out.resize(npix * 3);
    const __fp16 *rp = reinterpret_cast<const __fp16 *>(rgba16.data());
#pragma omp parallel for schedule(static)
    for (size_t p = 0; p < npix; ++p) {
        for (int c = 0; c < 3; ++c) {
            float v = static_cast<float>(rp[static_cast<size_t>(c) * npix + p]);
            v = (v * 0.5f + 0.5f) * 255.0f;
            if (v < 0.0f) v = 0.0f;
            if (v > 255.0f) v = 255.0f;
            rgb_out[p * 3 + c] = static_cast<uint8_t>(std::lrintf(v));
        }
    }

    ms_out = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    fprintf(stderr, "[qimg21_vae] decoded [%d x %d] -> [%d x %d] RGB in %.1f ms\n",
            lat_H, lat_W, out_H, out_W, ms_out);
    return true;
}

bool QwenImage21VAE::ensure_mid_bcast_buf(int lat_H, int lat_W) {
    const size_t need = static_cast<size_t>(1152) * lat_H * lat_W * sizeof(uint16_t);
    return ensure_buf_(mid_bcast_dev_, cap_mid_bcast_, need);
}

bool QwenImage21VAE::encode_mid_async(const std::vector<float> &latents_seq_f32, int lat_H, int lat_W) {
    if (!ready_ || up_only_) return false;
    const int S_lat = lat_H * lat_W;
    const int out_H = lat_H * 16;
    const int out_W = lat_W * 16;
    const size_t E  = sizeof(uint16_t);

    // Pre-size activation buffers once so subsequent decode_up_strip_to_rgb never invalidates mid_graph_!
    const size_t peak_elems = std::max(
        static_cast<size_t>(1152) * (lat_H * 4) * (lat_W * 4),
        static_cast<size_t>(288)  * out_H * out_W);
    if (!ensure_buf_(buf_a_,    cap_a_,    peak_elems * E) ||
        !ensure_buf_(buf_b_,    cap_b_,    peak_elems * E) ||
        !ensure_buf_(buf_c_,    cap_c_,    peak_elems * E) ||
        !ensure_buf_(buf_copy_, cap_copy_, peak_elems * E) ||
        !ensure_mid_bcast_buf(lat_H, lat_W)) {
        return false;
    }

    // Ensure buf_attn_ is also pre-allocated before mid_graph_ capture!
    const size_t attn_need = (static_cast<size_t>(4 * 1152) * S_lat + static_cast<size_t>(S_lat) * S_lat) * E;
    if (!ensure_buf_(buf_attn_, cap_attn_, attn_need)) return false;

    z16_host_.resize(static_cast<size_t>(64) * S_lat);
    __fp16 *zp = reinterpret_cast<__fp16 *>(z16_host_.data());
    for (int c = 0; c < 64; ++c) {
        const float std_c = latents_std_[c];
        const float mean_c = latents_mean_[c];
        for (int p = 0; p < S_lat; ++p) {
            zp[static_cast<size_t>(c) * S_lat + p] =
                static_cast<__fp16>(latents_seq_f32[static_cast<size_t>(p) * 64 + c] * std_c + mean_c);
        }
    }
    g_cann.aclrtMemcpyAsync(buf_a_, z16_host_.size() * E, z16_host_.data(), z16_host_.size() * E, ACL_MEMCPY_HOST_TO_DEVICE, stream_);

    auto run_mid_body = [&]() {
        void *x = buf_a_, *t1 = buf_b_, *t2 = buf_c_;
        run_conv_(post_quant_conv_, x, t1, lat_H, lat_W);
        run_conv_(conv_in_, t1, x, lat_H, lat_W);
        run_resnet_(mid_res0_, x, t1, t2, lat_H, lat_W);
        run_mid_attn_(x, lat_H, lat_W);
        run_resnet_(mid_res1_, x, t1, t2, lat_H, lat_W);
        g_cann.aclrtMemcpyAsync(mid_bcast_dev_, static_cast<size_t>(1152) * S_lat * E,
                                x, static_cast<size_t>(1152) * S_lat * E,
                                ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
    };

    if (mid_graph_ && mid_graph_ws_ == *ws_ptr_ && mid_graph_H_ == lat_H && mid_graph_W_ == lat_W) {
        if (g_cann.aclmdlRIExecuteAsync(mid_graph_, stream_) == ACL_SUCCESS) return true;
        g_cann.aclmdlRIDestroy(mid_graph_); mid_graph_ = nullptr;
    }
    run_mid_body();
    if (g_cann.has_aclgraph()) {
        g_cann.aclrtSynchronizeStream(stream_);
        void *prev_ws = *ws_ptr_;
        if (g_cann.aclmdlRICaptureBegin(stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
            run_mid_body();
            aclmdlRI g = nullptr;
            if (g_cann.aclmdlRICaptureEnd(stream_, &g) == ACL_SUCCESS && g) {
                if (*ws_ptr_ == prev_ws) {
                    mid_graph_ = g; mid_graph_H_ = lat_H; mid_graph_W_ = lat_W; mid_graph_ws_ = *ws_ptr_;
                } else {
                    g_cann.aclmdlRIDestroy(g);
                }
            } else if (g) {
                g_cann.aclmdlRIDestroy(g);
            }
        }
    }
    return true;
}

bool QwenImage21VAE::decode_up_strip_to_rgb(int lat_H, int lat_W, int y_core0, int y_core1, int halo,
                                            uint8_t *rgb_dst) {
    if (!ready_ || !mid_bcast_dev_ || y_core1 <= y_core0) return false;
    const int y0 = std::max(0, y_core0 - halo);
    const int y1 = std::min(lat_H, y_core1 + halo);
    const int strip_h = y1 - y0;
    const int pad_top = y_core0 - y0;
    const int core_h  = y_core1 - y_core0;
    const int out_strip_h = strip_h * 16;
    const int out_core_h  = core_h * 16;
    const int out_W       = lat_W * 16;
    const size_t E        = sizeof(uint16_t);

    const size_t peak_elems = std::max(
        static_cast<size_t>(1152) * (strip_h * 4) * (lat_W * 4),
        static_cast<size_t>(288)  * out_strip_h * out_W);
    if (!ensure_buf_(buf_a_,    cap_a_,    peak_elems * E) ||
        !ensure_buf_(buf_b_,    cap_b_,    peak_elems * E) ||
        !ensure_buf_(buf_c_,    cap_c_,    peak_elems * E) ||
        !ensure_buf_(buf_copy_, cap_copy_, peak_elems * E)) {
        return false;
    }

    // Extract [1152, strip_h, lat_W] horizontal strip from mid_bcast_dev_ [1152, lat_H, lat_W] in ONE 2D DMA!
    const size_t row_bytes    = static_cast<size_t>(lat_W) * E;
    const size_t strip_bytes  = static_cast<size_t>(strip_h) * row_bytes;
    const size_t full_ch_bytes = static_cast<size_t>(lat_H) * row_bytes;
    aclrtMemcpy2dAsync(buf_a_, strip_bytes,
                       reinterpret_cast<uint8_t *>(mid_bcast_dev_) + static_cast<size_t>(y0) * row_bytes,
                       full_ch_bytes, strip_bytes, 1152, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);

    auto run_up_body = [&]() -> void * {
        void *x = buf_a_, *t1 = buf_b_, *t2 = buf_c_;
        int H = strip_h, W = lat_W;
        auto &aiv = Qimg21AivRuntime::for_device(dev_id_);
        for (int i = 0; i < 5; ++i) {
            const auto &ub = up_blocks_[i];
            const int prev_H = H, prev_W = W;
            if (ub.up_flag) {
                g_cann.aclrtMemcpyAsync(buf_copy_, static_cast<size_t>(ub.in_c) * H * W * E,
                                        x, static_cast<size_t>(ub.in_c) * H * W * E,
                                        ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
            }
            run_resnet_(ub.resnets[0], x, t1, t2, H, W);
            run_resnet_(ub.resnets[1], x, t1, t2, H, W);
            run_resnet_(ub.resnets[2], x, t1, t2, H, W);
            if (ub.up_flag) {
                aiv.launch_vae_nearest2x_f16(stream_, x, t1, ub.out_c, H, W);
                H *= 2; W *= 2;
                run_conv_(ub.upsample_conv, t1, x, H, W);
                aiv.launch_vae_dupup_add_f16(stream_, buf_copy_, x, ub.in_c, ub.out_c, prev_H, prev_W);
            }
        }
        aiv.launch_vae_rmsnorm_silu_f16(stream_, x, norm_out_g_, t1, 144, H * W, /*do_silu=*/true);
        run_conv_(conv_out_, t1, t2, H, W);
        return t2;
    };

    void *out_dev = nullptr;
    if (up_graph_ && up_graph_ws_ == *ws_ptr_ && up_graph_H_ == strip_h && up_graph_W_ == lat_W) {
        if (g_cann.aclmdlRIExecuteAsync(up_graph_, stream_) == ACL_SUCCESS) {
            out_dev = up_graph_out_;
        } else {
            g_cann.aclmdlRIDestroy(up_graph_); up_graph_ = nullptr;
        }
    }
    if (!out_dev) {
        out_dev = run_up_body();
        if (g_cann.has_aclgraph()) {
            g_cann.aclrtSynchronizeStream(stream_);
            void *prev_ws = *ws_ptr_;
            if (g_cann.aclmdlRICaptureBegin(stream_, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
                void *cap_out = run_up_body();
                aclmdlRI g = nullptr;
                if (g_cann.aclmdlRICaptureEnd(stream_, &g) == ACL_SUCCESS && g) {
                    if (*ws_ptr_ == prev_ws) {
                        up_graph_ = g; up_graph_H_ = strip_h; up_graph_W_ = lat_W; up_graph_out_ = cap_out; up_graph_ws_ = *ws_ptr_;
                    } else {
                        g_cann.aclmdlRIDestroy(g);
                    }
                } else if (g) {
                    g_cann.aclmdlRIDestroy(g);
                }
            }
        }
    }
    g_cann.aclrtSynchronizeStream(stream_);

    // Download ONLY the valid interior RGB rows [pad_top*16 .. pad_top*16 + out_core_h) for channels 0..2!
    const size_t strip_plane = static_cast<size_t>(out_strip_h) * out_W;
    const size_t core_plane  = static_cast<size_t>(out_core_h) * out_W;
    const size_t crop_off    = static_cast<size_t>(pad_top * 16) * out_W;
    std::vector<uint16_t> rgb16(3 * core_plane);
    for (int c = 0; c < 3; ++c) {
        g_cann.aclrtMemcpy(
            rgb16.data() + static_cast<size_t>(c) * core_plane, core_plane * E,
            reinterpret_cast<uint8_t *>(out_dev) + (static_cast<size_t>(c) * strip_plane + crop_off) * E,
            core_plane * E, ACL_MEMCPY_DEVICE_TO_HOST);
    }

    uint8_t *dst_base = rgb_dst + static_cast<size_t>(y_core0 * 16) * out_W * 3;
    const __fp16 *rp = reinterpret_cast<const __fp16 *>(rgb16.data());
    for (size_t p = 0; p < core_plane; ++p) {
        for (int c = 0; c < 3; ++c) {
            float v = static_cast<float>(rp[static_cast<size_t>(c) * core_plane + p]);
            v = (v * 0.5f + 0.5f) * 255.0f;
            if (v < 0.0f) v = 0.0f;
            if (v > 255.0f) v = 255.0f;
            dst_base[p * 3 + c] = static_cast<uint8_t>(std::lrintf(v));
        }
    }
    return true;
}

} // namespace qimg21
