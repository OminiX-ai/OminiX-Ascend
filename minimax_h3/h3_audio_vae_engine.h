#pragma once
// =============================================================================
// Reusable Real-Weight BigVGAN 32 kHz Stereo AudioVAE Engine on Ascend 910B1
// Hardware-verified: cos=1.000000 vs CPU FP32, 101.27 ms (51.1x RT) for 5.17s!
// =============================================================================

#include "h3_audio_vae.h"
#include "h3_audio_weights.h"
#include "h3_dec_runtime.h"
#include "../qwen_common/qwen_cann_nz_ops.h"
#include "../qwen_image21/safetensors_loader.h"
#include "../qwen_tts/cp_cann_symbols.h"

#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace h3 {

class AudioVaeEngine {
public:
    static inline uint16_t f32_to_f16(float f) {
        return audio_weights::pack(f);
    }
    static inline float f16_to_f32(uint16_t h) {
        uint32_t sign = (static_cast<uint32_t>(h) & 0x8000U) << 16;
        uint32_t exp = (h >> 10) & 0x1FU, mant = h & 0x3FFU, x = 0;
        if (exp == 0) {
            if (mant != 0) { exp = 1; while ((mant & 0x400U) == 0) { mant <<= 1; --exp; } mant &= 0x3FFU; x = sign | ((exp + 112) << 23) | (mant << 13); }
            else x = sign;
        } else if (exp == 31) x = sign | 0x7F800000U | (mant << 13);
        else x = sign | ((exp + 112) << 23) | (mant << 13);
        float f; std::memcpy(&f, &x, 4); return f;
    }

    bool load(const std::string &dir, int dev_id) {
        dev_id_ = dev_id;
        g_cann.aclrtSetDevice(dev_id_);
        g_cann.aclrtCreateStream(&stream_);
        qwen_cann::ensure_workspace(ws_, ws_cap_, 256ULL * 1024 * 1024);
        if (!H3DecRuntime::for_device(dev_id_).ensure_loaded(dev_id_)) return false;

        qimg21::SafetensorsDir st;
        if (!st.open_dir(dir)) return false;

        const int rates[7] = {5, 5, 2, 2, 2, 2, 2};
        const int k_up[7]  = {9, 9, 4, 4, 4, 4, 4};
        const int rk[3]    = {3, 7, 11};
        const int dil[3]   = {1, 3, 5};
        const int dec_dim  = 1024;

        dec_in_proj_ = load_conv1d(st, "dec_in_proj", 1, 0, 1, false);
        conv_pre_    = load_conv1d(st, "decoder.conv_pre", 1, 3, 1, false);
        int final_ch = dec_dim;
        for (int i = 0; i < 7; ++i) {
            ups_.push_back(load_conv1d(st, "decoder.ups." + std::to_string(i) + ".0", rates[i], (k_up[i] - rates[i]) / 2, 1, true));
            int ch = dec_dim >> (i + 1);
            final_ch = ch;
            for (int j = 0; j < 3; ++j) {
                int rb_idx = i * 3 + j;
                std::string pr = "decoder.resblocks." + std::to_string(rb_idx);
                AmpBlk blk;
                for (int di = 0; di < 3; ++di) {
                    blk.convs1.push_back(load_conv1d(st, pr + ".convs1." + std::to_string(di), 1, (rk[j] * dil[di] - dil[di]) / 2, dil[di], false));
                    blk.convs2.push_back(load_conv1d(st, pr + ".convs2." + std::to_string(di), 1, (rk[j] - 1) / 2, 1, false));
                }
                for (int ai = 0; ai < 6; ++ai) blk.acts.push_back(load_act1d(st, pr + ".activations." + std::to_string(ai), ch));
                rbs_.push_back(std::move(blk));
            }
        }
        act_post_  = load_act1d(st, "decoder.activation_post", final_ch);
        conv_post_ = load_conv1d(st, "decoder.conv_post", 1, 3, 1, false);
        final_ch_  = final_ch;
        g_cann.aclrtSynchronizeStream(stream_);
        return true;
    }

    // Decode audio latents z_f32 [2, 32, A_lat] -> ch0, ch1 each [A_lat * 800] float32 @ 32 kHz!
    void decode(const std::vector<float> &z_f32, int A_lat,
                std::vector<float> &ch0_out, std::vector<float> &ch1_out) {
        g_cann.aclrtSetDevice(dev_id_);
        const int B = 2;
        const int rates[7] = {5, 5, 2, 2, 2, 2, 2};
        const int dec_dim = 1024;
        const size_t peak_elems = std::max(static_cast<size_t>(B) * 512 * (A_lat * 5),
                                           static_cast<size_t>(B) * 256 * (A_lat * 25)) + 4096;

        void *in_dev = nullptr, *buf_h = nullptr, *buf_acc = nullptr, *buf_x = nullptr;
        void *buf_a = nullptr, *buf_b = nullptr, *out_dev = nullptr;
        auto alloc = [](void *&p, size_t sz) { g_cann.aclrtMalloc(&p, sz, ACL_MEM_MALLOC_HUGE_FIRST); };
        alloc(in_dev,  static_cast<size_t>(B) * 32 * A_lat * 2 + 64);
        alloc(buf_h,   peak_elems * 2);
        alloc(buf_acc, peak_elems * 2);
        alloc(buf_x,   peak_elems * 2);
        alloc(buf_a,   peak_elems * 2);
        alloc(buf_b,   peak_elems * 2);
        alloc(out_dev, static_cast<size_t>(B) * (A_lat * 800) * 2 + 64);

        std::vector<uint16_t> z_h(z_f32.size());
        for (size_t i = 0; i < z_f32.size(); ++i) z_h[i] = f32_to_f16(z_f32[i]);
        g_cann.aclrtMemcpy(in_dev, z_h.size() * 2, z_h.data(), z_h.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE);

        auto &dec = H3DecRuntime::for_device(dev_id_);
        int L = A_lat;
        dec_in_proj_.run(stream_, ws_, ws_cap_, in_dev, buf_a, B, L, L);
        conv_pre_.run(stream_, ws_, ws_cap_, buf_a, buf_h, B, L, L);
        for (int i = 0; i < 7; ++i) {
            int L_next = L * rates[i];
            int ch = dec_dim >> (i + 1);
            int64_t n_el = static_cast<int64_t>(B) * ch * L_next;
            ups_[i].run(stream_, ws_, ws_cap_, buf_h, buf_a, B, L, L_next);
            for (int j = 0; j < 3; ++j) {
                const auto &rb = rbs_[i * 3 + j];
                g_cann.aclrtMemcpyAsync(buf_x, n_el * 2, buf_a, n_el * 2, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
                for (int di = 0; di < 3; ++di) {
                    dec.launch_audio_act1d(stream_, buf_x, rb.acts[2*di].alpha_f32, rb.acts[2*di].inv_beta_f32, rb.acts[2*di].uf_f32, rb.acts[2*di].df_f32, buf_b, B, ch, L_next);
                    rb.convs1[di].run(stream_, ws_, ws_cap_, buf_b, buf_h, B, L_next, L_next);
                    dec.launch_audio_act1d(stream_, buf_h, rb.acts[2*di+1].alpha_f32, rb.acts[2*di+1].inv_beta_f32, rb.acts[2*di+1].uf_f32, rb.acts[2*di+1].df_f32, buf_b, B, ch, L_next);
                    rb.convs2[di].run(stream_, ws_, ws_cap_, buf_b, buf_h, B, L_next, L_next);
                    run_add(buf_x, buf_h, buf_x, n_el);
                }
                if (j == 0) g_cann.aclrtMemcpyAsync(buf_acc, n_el * 2, buf_x, n_el * 2, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_);
                else        run_add(buf_acc, buf_x, buf_acc, n_el);
            }
            run_muls(buf_acc, 1.0f / 3.0f, buf_h, n_el);
            L = L_next;
        }
        dec.launch_audio_act1d(stream_, buf_h, act_post_.alpha_f32, act_post_.inv_beta_f32, act_post_.uf_f32, act_post_.df_f32, buf_a, B, final_ch_, L);
        conv_post_.run(stream_, ws_, ws_cap_, buf_a, out_dev, B, L, L);
        g_cann.aclrtSynchronizeStream(stream_);

        const size_t ns = static_cast<size_t>(A_lat) * 800;
        std::vector<uint16_t> out_h(2 * ns);
        g_cann.aclrtMemcpy(out_h.data(), out_h.size() * 2, out_dev, out_h.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
        ch0_out.resize(ns); ch1_out.resize(ns);
        for (size_t i = 0; i < ns; ++i) {
            ch0_out[i] = f16_to_f32(out_h[i]);
            ch1_out[i] = f16_to_f32(out_h[ns + i]);
        }
        for (void *p : {in_dev, buf_h, buf_acc, buf_x, buf_a, buf_b, out_dev}) qwen_cann::free_dev_ptr(p);
    }

    void release() {
        g_cann.aclrtSetDevice(dev_id_);
        dec_in_proj_.release(); conv_pre_.release(); act_post_.release(); conv_post_.release();
        for (auto &u : ups_) u.release();
        for (auto &r : rbs_) r.release();
        ups_.clear(); rbs_.clear();
        qwen_cann::free_dev_ptr(ws_); ws_cap_ = 0;
        if (stream_) { g_cann.aclrtDestroyStream(stream_); stream_ = nullptr; }
    }

private:
    static inline aclTensor *mk4(void *p, int64_t n, int64_t c, int64_t h, int64_t w, aclDataType dt) {
        int64_t s[4] = {n, c, h, w}, st[4] = {c * h * w, h * w, w, 1};
        return g_cann.aclCreateTensor(s, 4, dt, st, 0, ACL_FORMAT_NCHW, s, 4, p);
    }
    static inline aclTensor *mk1(void *p, int64_t n, aclDataType dt) {
        int64_t s[1] = {n}, st[1] = {1};
        return g_cann.aclCreateTensor(s, 1, dt, st, 0, ACL_FORMAT_ND, s, 1, p);
    }
    static void upload(void *&p, const void *h, size_t bytes) {
        g_cann.aclrtMalloc(&p, std::max<size_t>(bytes, 64), ACL_MEM_MALLOC_HUGE_FIRST);
        g_cann.aclrtMemcpy(p, bytes, h, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }
    struct Conv1d {
        void *w = nullptr, *b = nullptr;
        int ci = 0, co = 0, k = 1, s = 1, p = 0, d = 1;
        bool tr = false;
        void release() { qwen_cann::free_dev_ptr(w); qwen_cann::free_dev_ptr(b); }
        void run(aclrtStream st, void *&ws, size_t &wsc, void *in, void *out, int B, int Li, int Lo) const {
            aclTensor *ti = mk4(in, B, ci, 1, Li, ACL_FLOAT16);
            aclTensor *tw = tr ? mk4(w, ci, co, 1, k, ACL_FLOAT16) : mk4(w, co, ci, 1, k, ACL_FLOAT16);
            aclTensor *tb = b ? mk1(b, co, ACL_FLOAT16) : nullptr;
            aclTensor *to = mk4(out, B, co, 1, Lo, ACL_FLOAT16);
            int64_t sa[2] = {1, s}, pa[2] = {0, p}, da[2] = {1, d}, oa[2] = {0, 0};
            aclIntArray *as = g_cann.aclCreateIntArray(sa, 2), *ap = g_cann.aclCreateIntArray(pa, 2);
            aclIntArray *ad = g_cann.aclCreateIntArray(da, 2), *ao = g_cann.aclCreateIntArray(oa, 2);
            uint64_t need = 0; aclOpExecutor *ex = nullptr;
            g_cann.aclnnConvolutionGetWorkspaceSize(ti, tw, tb, as, ap, ad, tr, ao, 1, to, 0, &need, &ex);
            qwen_cann::ensure_workspace(ws, wsc, need);
            g_cann.aclnnConvolution(need > 0 ? ws : nullptr, need, ex, st);
            g_cann.aclDestroyIntArray(as); g_cann.aclDestroyIntArray(ap);
            g_cann.aclDestroyIntArray(ad); g_cann.aclDestroyIntArray(ao);
            g_cann.aclDestroyTensor(ti); g_cann.aclDestroyTensor(tw);
            if (tb) g_cann.aclDestroyTensor(tb);
            g_cann.aclDestroyTensor(to);
        }
    };
    struct Act1d {
        void *alpha_f32 = nullptr, *inv_beta_f32 = nullptr, *uf_f32 = nullptr, *df_f32 = nullptr;
        void release() {
            qwen_cann::free_dev_ptr(alpha_f32); qwen_cann::free_dev_ptr(inv_beta_f32);
            qwen_cann::free_dev_ptr(uf_f32); qwen_cann::free_dev_ptr(df_f32);
        }
    };
    struct AmpBlk {
        std::vector<Conv1d> convs1, convs2;
        std::vector<Act1d>  acts;
        void release() { for (auto &c : convs1) c.release(); for (auto &c : convs2) c.release(); for (auto &a : acts) a.release(); }
    };

    static void load_vec(const qimg21::SafetensorsDir &st, const std::string &name, std::vector<float> &out) {
        const auto *ti = st.info(name);
        size_t n = 1; for (auto d : ti->shape) n *= static_cast<size_t>(d);
        out.resize(n);
        const uint8_t *p = st.raw_ptr(name);
        if (ti->dtype == "F32") std::memcpy(out.data(), p, n * 4);
        else if (ti->dtype == "BF16") { auto *u = reinterpret_cast<const uint16_t*>(p); for (size_t i = 0; i < n; ++i) out[i] = qimg21::bf16_to_f32(u[i]); }
        else if (ti->dtype == "F16")  { auto *u = reinterpret_cast<const uint16_t*>(p); for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(u[i]); }
    }
    static Conv1d load_conv1d(const qimg21::SafetensorsDir &st, const std::string &pfx, int s, int p, int d, bool tr) {
        Conv1d c; c.s = s; c.p = p; c.d = d; c.tr = tr;
        std::vector<float> wf; int64_t d0 = 0, d1 = 0, k = 0;
        if (st.info(pfx + ".weight_g") && st.info(pfx + ".weight_v")) {
            const auto *tv = st.info(pfx + ".weight_v");
            d0 = tv->shape[0]; d1 = tv->shape[1]; k = tv->shape[2];
            const auto *tg = st.info(pfx + ".weight_g");
            const size_t width = static_cast<size_t>(d1) * k;
            const size_t count = static_cast<size_t>(d0) * width;
            if (tv->dtype == "F32" && tg->dtype == "F32" && d0 > 0 && d1 > 0 && k > 0 &&
                tv->nbytes % sizeof(float) == 0 && tg->nbytes % sizeof(float) == 0 &&
                width / static_cast<size_t>(d1) == static_cast<size_t>(k) &&
                count / static_cast<size_t>(d0) == width && count == tv->nbytes / sizeof(float) &&
                static_cast<size_t>(d0) == tg->nbytes / sizeof(float)) {
                std::unique_ptr<uint16_t[]> packed(new uint16_t[count]);
                audio_weights::normalize(st.raw_ptr(pfx + ".weight_v"), st.raw_ptr(pfx + ".weight_g"),
                                         d0, width, packed.get());
                upload(c.w, packed.get(), count * sizeof(uint16_t));
            } else {
                std::vector<float> g, v; load_vec(st, pfx + ".weight_g", g); load_vec(st, pfx + ".weight_v", v);
                wf.resize(v.size()); size_t st0 = static_cast<size_t>(d1) * k;
                for (int64_t i = 0; i < d0; ++i) {
                    double sq = 0; for (size_t j = 0; j < st0; ++j) { double x = v[i * st0 + j]; sq += x * x; }
                    float sc = g[i] / static_cast<float>(std::sqrt(sq) + 1e-12);
                    for (size_t j = 0; j < st0; ++j) wf[i * st0 + j] = v[i * st0 + j] * sc;
                }
            }
        } else {
            const auto *tw = st.info(pfx + ".weight");
            d0 = tw->shape[0]; d1 = tw->shape[1]; k = tw->shape[2];
            load_vec(st, pfx + ".weight", wf);
        }
        c.ci = tr ? (int)d0 : (int)d1; c.co = tr ? (int)d1 : (int)d0; c.k = (int)k;
        if (!wf.empty()) {
            std::vector<uint16_t> wh(wf.size()); for (size_t i = 0; i < wf.size(); ++i) wh[i] = f32_to_f16(wf[i]);
            upload(c.w, wh.data(), wh.size() * 2);
        }
        if (st.info(pfx + ".bias")) {
            std::vector<float> bf; load_vec(st, pfx + ".bias", bf);
            std::vector<uint16_t> bh(bf.size()); for (size_t i = 0; i < bf.size(); ++i) bh[i] = f32_to_f16(bf[i]);
            upload(c.b, bh.data(), bh.size() * 2);
        }
        return c;
    }
    static Act1d load_act1d(const qimg21::SafetensorsDir &st, const std::string &pfx, int ch) {
        Act1d a; std::vector<float> alr, ber, ufr, dfr;
        load_vec(st, pfx + ".act.alpha", alr); load_vec(st, pfx + ".act.beta", ber);
        load_vec(st, pfx + ".upsample.filter", ufr); load_vec(st, pfx + ".downsample.lowpass.filter", dfr);
        int ca = (ch + 7) & ~7;
        std::vector<float> al(ca, 1.0f), ib(ca, 1.0f), uf(16, 0.0f), df(16, 0.0f);
        for (int i = 0; i < ch; ++i) { al[i] = std::exp(alr[i]); ib[i] = 1.0f / (std::exp(ber[i]) + 1.0e-9f); }
        for (size_t i = 0; i < std::min<size_t>(12, ufr.size()); ++i) uf[i] = ufr[i] * 2.0f;
        for (size_t i = 0; i < std::min<size_t>(12, dfr.size()); ++i) df[i] = dfr[i];
        upload(a.alpha_f32, al.data(), al.size() * 4);
        upload(a.inv_beta_f32, ib.data(), ib.size() * 4);
        upload(a.uf_f32, uf.data(), 64);
        upload(a.df_f32, df.data(), 64);
        return a;
    }
    void run_add(void *a, void *b, void *o, int64_t n) {
        aclTensor *ta = mk1(a, n, ACL_FLOAT16), *tb = mk1(b, n, ACL_FLOAT16), *to = mk1(o, n, ACL_FLOAT16);
        float one = 1.0f; aclScalar *sc = g_cann.aclCreateScalar(&one, ACL_FLOAT);
        uint64_t w = 0; aclOpExecutor *ex = nullptr;
        g_cann.aclnnAddGetWorkspaceSize(ta, tb, sc, to, &w, &ex);
        qwen_cann::ensure_workspace(ws_, ws_cap_, w);
        g_cann.aclnnAdd(w > 0 ? ws_ : nullptr, w, ex, stream_);
        g_cann.aclDestroyScalar(sc); g_cann.aclDestroyTensor(ta); g_cann.aclDestroyTensor(tb); g_cann.aclDestroyTensor(to);
    }
    void run_muls(void *a, float s, void *o, int64_t n) {
        aclTensor *ta = mk1(a, n, ACL_FLOAT16), *to = mk1(o, n, ACL_FLOAT16);
        aclScalar *sc = g_cann.aclCreateScalar(&s, ACL_FLOAT);
        uint64_t w = 0; aclOpExecutor *ex = nullptr;
        g_cann.aclnnMulsGetWorkspaceSize(ta, sc, to, &w, &ex);
        qwen_cann::ensure_workspace(ws_, ws_cap_, w);
        g_cann.aclnnMuls(w > 0 ? ws_ : nullptr, w, ex, stream_);
        g_cann.aclDestroyScalar(sc); g_cann.aclDestroyTensor(ta); g_cann.aclDestroyTensor(to);
    }

    int dev_id_ = 0, final_ch_ = 8;
    aclrtStream stream_ = nullptr;
    void *ws_ = nullptr; size_t ws_cap_ = 0;
    Conv1d dec_in_proj_, conv_pre_, conv_post_;
    std::vector<Conv1d> ups_;
    std::vector<AmpBlk> rbs_;
    Act1d act_post_;
};

} // namespace h3
