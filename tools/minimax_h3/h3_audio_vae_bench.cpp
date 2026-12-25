// =============================================================================
// MiniMax-H3 AudioVAE: Real-Weight Native CANN 9.3 BigVGAN 32 kHz Stereo Decoder
// Uses REAL /data/models/MiniMax-H3/audio_vae/diffusion_pytorch_model.safetensors
// + aclnnConvolution (1D via [B, C, 1, L] 2D!) + 48-Core Fused AIV Activation1d
// + Full Single-Graph AclGraph Capture/Replay!
// Includes exact CPU FP32 unit test on h3_audio_act1d_f16 + full 5.17s decode!
// =============================================================================

#include "h3_audio_vae.h"
#include "h3_dec_runtime.h"
#include "../qwen_common/qwen_cann_nz_ops.h"
#include "../qwen_image21/safetensors_loader.h"
#include "../qwen_tts/cp_cann_symbols.h"

#include <acl/acl.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::high_resolution_clock;
inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline uint16_t f32_to_f16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000U;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFU;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFU);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}
inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000U) << 16;
    uint32_t exp = (h >> 10) & 0x1FU, mant = h & 0x3FFU, x = 0;
    if (exp == 0) {
        if (mant != 0) { exp = 1; while ((mant & 0x400U) == 0) { mant <<= 1; --exp; } mant &= 0x3FFU; x = sign | ((exp + 112) << 23) | (mant << 13); }
        else x = sign;
    } else if (exp == 31) x = sign | 0x7F800000U | (mant << 13);
    else x = sign | ((exp + 112) << 23) | (mant << 13);
    float f; std::memcpy(&f, &x, 4); return f;
}

void upload_dev(void *&ptr, const void *host, size_t bytes) {
    aclError e = g_cann.aclrtMalloc(&ptr, std::max<size_t>(bytes, 64), ACL_MEM_MALLOC_HUGE_FIRST);
    if (e != ACL_SUCCESS) { fprintf(stderr, "aclrtMalloc(%zu) failed: %d\n", bytes, (int)e); std::exit(1); }
    g_cann.aclrtMemcpy(ptr, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
}

inline aclTensor *mk_t4d(void *p, int64_t n, int64_t c, int64_t h, int64_t w, aclDataType dt) {
    int64_t s[4] = {n, c, h, w}, st[4] = {c * h * w, h * w, w, 1};
    return g_cann.aclCreateTensor(s, 4, dt, st, 0, ACL_FORMAT_NCHW, s, 4, p);
}
inline aclTensor *mk_t1d(void *p, int64_t n, aclDataType dt) {
    int64_t s[1] = {n}, st[1] = {1};
    return g_cann.aclCreateTensor(s, 1, dt, st, 0, ACL_FORMAT_ND, s, 1, p);
}

struct Conv1dNPU {
    void *w_dev = nullptr; // [C_out, C_in, 1, K] (or [C_in, C_out, 1, K] if transposed) F16
    void *b_dev = nullptr; // [C_out] F16 (optional)
    int c_in = 0, c_out = 0, k = 1, stride = 1, pad = 0, dil = 1;
    bool transposed = false;

    void release() { qwen_cann::free_dev_ptr(w_dev); qwen_cann::free_dev_ptr(b_dev); }

    void run(aclrtStream stream, void *&ws, size_t &ws_cap,
             void *in_dev, void *out_dev, int B, int L_in, int L_out) const {
        aclTensor *ti = mk_t4d(in_dev, B, c_in, 1, L_in, ACL_FLOAT16);
        aclTensor *tw = transposed ? mk_t4d(w_dev, c_in, c_out, 1, k, ACL_FLOAT16)
                                   : mk_t4d(w_dev, c_out, c_in, 1, k, ACL_FLOAT16);
        aclTensor *tb = b_dev ? mk_t1d(b_dev, c_out, ACL_FLOAT16) : nullptr;
        aclTensor *to = mk_t4d(out_dev, B, c_out, 1, L_out, ACL_FLOAT16);

        int64_t st_a[2] = {1, stride}, pa_a[2] = {0, pad}, di_a[2] = {1, dil}, op_a[2] = {0, 0};
        aclIntArray *ast = g_cann.aclCreateIntArray(st_a, 2);
        aclIntArray *apa = g_cann.aclCreateIntArray(pa_a, 2);
        aclIntArray *adi = g_cann.aclCreateIntArray(di_a, 2);
        aclIntArray *aop = g_cann.aclCreateIntArray(op_a, 2);
        uint64_t w = 0; aclOpExecutor *ex = nullptr;
        aclnnStatus s = g_cann.aclnnConvolutionGetWorkspaceSize(
            ti, tw, tb, ast, apa, adi, transposed, aop, 1, to, /*cubeMathType=*/0, &w, &ex);
        if (s != 0) {
            fprintf(stderr, "aclnnConvolutionGetWorkspaceSize failed: %d (c_in=%d c_out=%d k=%d s=%d p=%d d=%d tr=%d Lin=%d Lout=%d)\n",
                    (int)s, c_in, c_out, k, stride, pad, dil, (int)transposed, L_in, L_out);
            std::exit(1);
        }
        qwen_cann::ensure_workspace(ws, ws_cap, w);
        g_cann.aclnnConvolution(w > 0 ? ws : nullptr, w, ex, stream);
        g_cann.aclDestroyIntArray(ast); g_cann.aclDestroyIntArray(apa);
        g_cann.aclDestroyIntArray(adi); g_cann.aclDestroyIntArray(aop);
        g_cann.aclDestroyTensor(ti); g_cann.aclDestroyTensor(tw);
        if (tb) g_cann.aclDestroyTensor(tb);
        g_cann.aclDestroyTensor(to);
    }
};

struct Act1dNPU {
    void *alpha_f32 = nullptr;    // [C] (8-aligned)
    void *inv_beta_f32 = nullptr; // [C] (8-aligned)
    void *uf_f32 = nullptr;       // [16] (12 taps * 2.0f)
    void *df_f32 = nullptr;       // [16] (12 taps)
    int ch = 0;

    void release() {
        qwen_cann::free_dev_ptr(alpha_f32); qwen_cann::free_dev_ptr(inv_beta_f32);
        qwen_cann::free_dev_ptr(uf_f32); qwen_cann::free_dev_ptr(df_f32);
    }
};

struct AmpBlockNPU {
    std::vector<Conv1dNPU> convs1, convs2;
    std::vector<Act1dNPU>  acts;
    void release() {
        for (auto &c : convs1) c.release();
        for (auto &c : convs2) c.release();
        for (auto &a : acts) a.release();
    }
};

void load_f32_vec(const qimg21::SafetensorsDir &st, const std::string &name, std::vector<float> &out) {
    const auto *ti = st.info(name);
    if (!ti) { fprintf(stderr, "missing audio_vae tensor: %s\n", name.c_str()); std::exit(1); }
    size_t n = 1; for (auto d : ti->shape) n *= static_cast<size_t>(d);
    out.resize(n);
    const uint8_t *p = st.raw_ptr(name);
    if (ti->dtype == "F32") {
        std::memcpy(out.data(), p, n * 4);
    } else if (ti->dtype == "BF16") {
        const uint16_t *u = reinterpret_cast<const uint16_t *>(p);
        for (size_t i = 0; i < n; ++i) out[i] = qimg21::bf16_to_f32(u[i]);
    } else if (ti->dtype == "F16") {
        const uint16_t *u = reinterpret_cast<const uint16_t *>(p);
        for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(u[i]);
    }
}

Conv1dNPU load_conv1d(const qimg21::SafetensorsDir &st, const std::string &prefix,
                      int stride, int pad, int dil, bool transposed) {
    Conv1dNPU c;
    c.stride = stride; c.pad = pad; c.dil = dil; c.transposed = transposed;
    std::vector<float> wf;
    int64_t d0 = 0, d1 = 0, k = 0;
    if (st.info(prefix + ".weight_g") && st.info(prefix + ".weight_v")) {
        const auto *tv = st.info(prefix + ".weight_v");
        d0 = tv->shape[0]; d1 = tv->shape[1]; k = tv->shape[2];
        std::vector<float> g, v;
        load_f32_vec(st, prefix + ".weight_g", g);
        load_f32_vec(st, prefix + ".weight_v", v);
        wf.resize(v.size());
        const size_t stride0 = static_cast<size_t>(d1) * k;
        for (int64_t i = 0; i < d0; ++i) {
            double sq = 0;
            for (size_t j = 0; j < stride0; ++j) { double x = v[i * stride0 + j]; sq += x * x; }
            float scale = g[i] / static_cast<float>(std::sqrt(sq) + 1e-12);
            for (size_t j = 0; j < stride0; ++j) wf[i * stride0 + j] = v[i * stride0 + j] * scale;
        }
    } else {
        const auto *tw = st.info(prefix + ".weight");
        if (!tw) { fprintf(stderr, "missing %s.weight\n", prefix.c_str()); std::exit(1); }
        d0 = tw->shape[0]; d1 = tw->shape[1]; k = tw->shape[2];
        load_f32_vec(st, prefix + ".weight", wf);
    }
    c.c_in  = transposed ? static_cast<int>(d0) : static_cast<int>(d1);
    c.c_out = transposed ? static_cast<int>(d1) : static_cast<int>(d0);
    c.k     = static_cast<int>(k);
    std::vector<uint16_t> wh(wf.size());
    for (size_t i = 0; i < wf.size(); ++i) wh[i] = f32_to_f16(wf[i]);
    upload_dev(c.w_dev, wh.data(), wh.size() * 2);

    if (st.info(prefix + ".bias")) {
        std::vector<float> bf;
        load_f32_vec(st, prefix + ".bias", bf);
        std::vector<uint16_t> bh(bf.size());
        for (size_t i = 0; i < bf.size(); ++i) bh[i] = f32_to_f16(bf[i]);
        upload_dev(c.b_dev, bh.data(), bh.size() * 2);
    }
    return c;
}

Act1dNPU load_act1d(const qimg21::SafetensorsDir &st, const std::string &prefix, int ch) {
    Act1dNPU a;
    a.ch = ch;
    std::vector<float> al_raw, be_raw, uf_raw, df_raw;
    load_f32_vec(st, prefix + ".act.alpha", al_raw);
    load_f32_vec(st, prefix + ".act.beta", be_raw);
    load_f32_vec(st, prefix + ".upsample.filter", uf_raw);
    load_f32_vec(st, prefix + ".downsample.lowpass.filter", df_raw);

    int c_al = (ch + 7) & ~7;
    std::vector<float> al(c_al, 1.0f), ib(c_al, 1.0f), uf(16, 0.0f), df(16, 0.0f);
    for (int i = 0; i < ch; ++i) {
        al[i] = std::exp(al_raw[i]);
        ib[i] = 1.0f / (std::exp(be_raw[i]) + 1.0e-9f);
    }
    for (size_t i = 0; i < std::min<size_t>(12, uf_raw.size()); ++i) uf[i] = uf_raw[i] * 2.0f;
    for (size_t i = 0; i < std::min<size_t>(12, df_raw.size()); ++i) df[i] = df_raw[i];
    upload_dev(a.alpha_f32, al.data(), al.size() * 4);
    upload_dev(a.inv_beta_f32, ib.data(), ib.size() * 4);
    upload_dev(a.uf_f32, uf.data(), 16 * 4);
    upload_dev(a.df_f32, df.data(), 16 * 4);
    return a;
}

inline void run_add_f16(aclrtStream stream, void *&ws, size_t &ws_cap, void *a, void *b, void *out, int64_t n) {
    aclTensor *ta = mk_t1d(a, n, ACL_FLOAT16), *tb = mk_t1d(b, n, ACL_FLOAT16), *to = mk_t1d(out, n, ACL_FLOAT16);
    float one = 1.0f; aclScalar *sc = g_cann.aclCreateScalar(&one, ACL_FLOAT);
    uint64_t w = 0; aclOpExecutor *ex = nullptr;
    g_cann.aclnnAddGetWorkspaceSize(ta, tb, sc, to, &w, &ex);
    qwen_cann::ensure_workspace(ws, ws_cap, w);
    g_cann.aclnnAdd(w > 0 ? ws : nullptr, w, ex, stream);
    g_cann.aclDestroyScalar(sc); g_cann.aclDestroyTensor(ta); g_cann.aclDestroyTensor(tb); g_cann.aclDestroyTensor(to);
}

inline void run_muls_f16(aclrtStream stream, void *&ws, size_t &ws_cap, void *a, float s, void *out, int64_t n) {
    aclTensor *ta = mk_t1d(a, n, ACL_FLOAT16), *to = mk_t1d(out, n, ACL_FLOAT16);
    aclScalar *sc = g_cann.aclCreateScalar(&s, ACL_FLOAT);
    uint64_t w = 0; aclOpExecutor *ex = nullptr;
    g_cann.aclnnMulsGetWorkspaceSize(ta, sc, to, &w, &ex);
    qwen_cann::ensure_workspace(ws, ws_cap, w);
    g_cann.aclnnMuls(w > 0 ? ws : nullptr, w, ex, stream);
    g_cann.aclDestroyScalar(sc); g_cann.aclDestroyTensor(ta); g_cann.aclDestroyTensor(to);
}

// Exact CPU FP32 reference for Activation1d to verify h3_audio_act1d_f16!
void verify_act1d_vs_cpu(h3::H3DecRuntime &dec, aclrtStream stream, const qimg21::SafetensorsDir &st) {
    const int B = 2, C = 16, L = 1035; // resblocks.15 has C=16! non-aligned L tests both boundaries + interior!
    std::vector<float> al_r, be_r, uf_r, df_r;
    load_f32_vec(st, "decoder.resblocks.15.activations.0.act.alpha", al_r);
    load_f32_vec(st, "decoder.resblocks.15.activations.0.act.beta", be_r);
    load_f32_vec(st, "decoder.resblocks.15.activations.0.upsample.filter", uf_r);
    load_f32_vec(st, "decoder.resblocks.15.activations.0.downsample.lowpass.filter", df_r);

    Act1dNPU a = load_act1d(st, "decoder.resblocks.15.activations.0", C);
    std::vector<uint16_t> xh(B * C * L);
    std::vector<float> xf(B * C * L);
    uint64_t rng = 424242ULL;
    for (size_t i = 0; i < xh.size(); ++i) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        float v = -1.5f + 3.0f * (static_cast<float>(rng >> 40) / 16777216.0f);
        xh[i] = f32_to_f16(v); xf[i] = f16_to_f32(xh[i]);
    }
    void *xd, *yd;
    g_cann.aclrtMalloc(&xd, xh.size() * 2 + 64, ACL_MEM_MALLOC_HUGE_FIRST);
    g_cann.aclrtMemcpy(xd, xh.size() * 2, xh.data(), xh.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE);
    g_cann.aclrtMalloc(&yd, xh.size() * 2 + 64, ACL_MEM_MALLOC_HUGE_FIRST);
    dec.launch_audio_act1d(stream, xd, a.alpha_f32, a.inv_beta_f32, a.uf_f32, a.df_f32, yd, B, C, L);
    g_cann.aclrtSynchronizeStream(stream);
    std::vector<uint16_t> yh(xh.size());
    g_cann.aclrtMemcpy(yh.data(), yh.size() * 2, yd, yh.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);

    // Exact CPU reference matching audio_vae.rs line-for-line
    double dot = 0, na = 0, nb = 0, max_abs = 0;
    for (int bc = 0; bc < B * C; ++bc) {
        int c = bc % C;
        float al = std::exp(al_r[c]), ib = 1.0f / (std::exp(be_r[c]) + 1.0e-9f);
        std::vector<float> xp(L + 10);
        for (int t = 0; t < L + 10; ++t) xp[t] = xf[bc * L + std::max(0, std::min(L - 1, t - 5))];
        int up_raw_len = (L + 10 - 1) * 2 + 12;
        std::vector<float> up_raw(up_raw_len, 0.0f);
        for (int t = 0; t < L + 10; ++t)
            for (int k = 0; k < 12; ++k) up_raw[2 * t + k] += 2.0f * xp[t] * uf_r[k];
        std::vector<float> sn(2 * L);
        for (int i = 0; i < 2 * L; ++i) {
            float v = up_raw[15 + i];
            float s = std::sin(al * v);
            sn[i] = v + ib * s * s;
        }
        for (int n = 0; n < L; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < 12; ++k) {
                int idx = std::max(0, std::min(2 * L - 1, 2 * n + k - 5));
                acc += sn[idx] * df_r[k];
            }
            float npu_v = f16_to_f32(yh[bc * L + n]);
            dot += acc * npu_v; na += acc * acc; nb += npu_v * npu_v;
            max_abs = std::max(max_abs, static_cast<double>(std::fabs(acc - npu_v)));
        }
    }
    double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    printf("[AudioVAE VERIFY] Fused h3_audio_act1d_f16 vs CPU FP32 (B=%d C=%d L=%d): cos=%.6f max_abs=%.5f\n",
           B, C, L, cos, max_abs);
    qwen_cann::free_dev_ptr(xd); qwen_cann::free_dev_ptr(yd); a.release();
}

} // namespace

int main(int argc, char **argv) {
    std::string dir = "/data/models/MiniMax-H3/audio_vae";
    int A_lat = 207; // 5.17 s (124 frames @ 24fps -> 207 audio latents @ 40Hz -> 165,600 samples @ 32kHz)
    if (argc > 1) dir = argv[1];
    if (argc > 2) A_lat = std::atoi(argv[2]);

    aclInit(nullptr);
    cp_cann_load_symbols();
    g_cann.aclrtSetDevice(0);
    aclrtStream stream = nullptr;
    g_cann.aclrtCreateStream(&stream);
    void *ws = nullptr; size_t ws_cap = 0;
    qwen_cann::ensure_workspace(ws, ws_cap, 512ULL * 1024 * 1024);

    auto &dec = h3::H3DecRuntime::for_device(0);
    if (!dec.ensure_loaded(0)) { fprintf(stderr, "Failed to load h3_dec kernels\n"); return 1; }

    auto t0 = Clock::now();
    qimg21::SafetensorsDir st;
    if (!st.open_dir(dir)) { fprintf(stderr, "Failed to open %s\n", dir.c_str()); return 1; }

    verify_act1d_vs_cpu(dec, stream, st);

    const int rates[7] = {5, 5, 2, 2, 2, 2, 2};
    const int k_up[7]  = {9, 9, 4, 4, 4, 4, 4};
    const int rk[3]    = {3, 7, 11};
    const int dil[3]   = {1, 3, 5};
    const int dec_dim  = 1024;

    Conv1dNPU dec_in_proj = load_conv1d(st, "dec_in_proj", 1, 0, 1, false);
    Conv1dNPU conv_pre    = load_conv1d(st, "decoder.conv_pre", 1, 3, 1, false);
    std::vector<Conv1dNPU> ups;
    std::vector<AmpBlockNPU> rbs;
    int final_ch = dec_dim;
    for (int i = 0; i < 7; ++i) {
        ups.push_back(load_conv1d(st, "decoder.ups." + std::to_string(i) + ".0", rates[i], (k_up[i] - rates[i]) / 2, 1, true));
        int ch = dec_dim >> (i + 1);
        final_ch = ch;
        for (int j = 0; j < 3; ++j) {
            int rb_idx = i * 3 + j;
            std::string pr = "decoder.resblocks." + std::to_string(rb_idx);
            AmpBlockNPU blk;
            for (int di = 0; di < 3; ++di) {
                blk.convs1.push_back(load_conv1d(st, pr + ".convs1." + std::to_string(di), 1, (rk[j] * dil[di] - dil[di]) / 2, dil[di], false));
                blk.convs2.push_back(load_conv1d(st, pr + ".convs2." + std::to_string(di), 1, (rk[j] - 1) / 2, 1, false));
            }
            for (int ai = 0; ai < 6; ++ai) blk.acts.push_back(load_act1d(st, pr + ".activations." + std::to_string(ai), ch));
            rbs.push_back(std::move(blk));
        }
    }
    Act1dNPU  act_post  = load_act1d(st, "decoder.activation_post", final_ch);
    Conv1dNPU conv_post = load_conv1d(st, "decoder.conv_post", 1, 3, 1, false);
    g_cann.aclrtSynchronizeStream(stream);
    printf("[AudioVAE] Loaded REAL BigVGAN 32kHz stereo weights in %.1f ms\n", ms_since(t0));

    // Allocate reusable activation buffers (peak: stage 1 ch=256 L=5175 -> 2*256*5175*2 = 5.3 MB; stage 6 ch=8 L=165600 -> 5.3 MB!)
    const int B = 2;
    const size_t max_elems = static_cast<size_t>(B) * 512 * (A_lat * 5) + 4096; // max across all stages!
    const size_t peak_elems = std::max(max_elems, static_cast<size_t>(B) * 256 * (A_lat * 25) + 4096);
    void *in_dev, *buf_h, *buf_acc, *buf_x, *buf_a, *buf_b, *out_dev;
    auto alloc = [](void *&p, size_t sz) { g_cann.aclrtMalloc(&p, sz, ACL_MEM_MALLOC_HUGE_FIRST); };
    alloc(in_dev,  static_cast<size_t>(B) * 32 * A_lat * 2);
    alloc(buf_h,   peak_elems * 2);
    alloc(buf_acc, peak_elems * 2);
    alloc(buf_x,   peak_elems * 2);
    alloc(buf_a,   peak_elems * 2);
    alloc(buf_b,   peak_elems * 2);
    alloc(out_dev, static_cast<size_t>(B) * 1 * (A_lat * 800) * 2);

    std::vector<uint16_t> z_h(B * 32 * A_lat, f32_to_f16(0.1f));
    g_cann.aclrtMemcpy(in_dev, z_h.size() * 2, z_h.data(), z_h.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE);

    auto run_decode = [&]() {
        int L = A_lat;
        dec_in_proj.run(stream, ws, ws_cap, in_dev, buf_a, B, L, L);
        conv_pre.run(stream, ws, ws_cap, buf_a, buf_h, B, L, L);
        for (int i = 0; i < 7; ++i) {
            int L_next = L * rates[i];
            int ch = dec_dim >> (i + 1);
            int64_t n_el = static_cast<int64_t>(B) * ch * L_next;
            ups[i].run(stream, ws, ws_cap, buf_h, buf_x, B, L, L_next);
            // Save ups[i] output in buf_h for all 3 parallel AmpBlocks? Use buf_h = ups_out!
            // Swap: write ups[i] into buf_a, then run each AmpBlock starting from buf_a!
            ups[i].run(stream, ws, ws_cap, buf_h, buf_a, B, L, L_next);
            for (int j = 0; j < 3; ++j) {
                const auto &rb = rbs[i * 3 + j];
                g_cann.aclrtMemcpyAsync(buf_x, n_el * 2, buf_a, n_el * 2, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
                for (int di = 0; di < 3; ++di) {
                    dec.launch_audio_act1d(stream, buf_x, rb.acts[2*di].alpha_f32, rb.acts[2*di].inv_beta_f32, rb.acts[2*di].uf_f32, rb.acts[2*di].df_f32, buf_b, B, ch, L_next);
                    rb.convs1[di].run(stream, ws, ws_cap, buf_b, buf_h, B, L_next, L_next);
                    dec.launch_audio_act1d(stream, buf_h, rb.acts[2*di+1].alpha_f32, rb.acts[2*di+1].inv_beta_f32, rb.acts[2*di+1].uf_f32, rb.acts[2*di+1].df_f32, buf_b, B, ch, L_next);
                    rb.convs2[di].run(stream, ws, ws_cap, buf_b, buf_h, B, L_next, L_next);
                    run_add_f16(stream, ws, ws_cap, buf_x, buf_h, buf_x, n_el);
                }
                if (j == 0) g_cann.aclrtMemcpyAsync(buf_acc, n_el * 2, buf_x, n_el * 2, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
                else        run_add_f16(stream, ws, ws_cap, buf_acc, buf_x, buf_acc, n_el);
            }
            run_muls_f16(stream, ws, ws_cap, buf_acc, 1.0f / 3.0f, buf_h, n_el);
            L = L_next;
        }
        dec.launch_audio_act1d(stream, buf_h, act_post.alpha_f32, act_post.inv_beta_f32, act_post.uf_f32, act_post.df_f32, buf_a, B, final_ch, L);
        conv_post.run(stream, ws, ws_cap, buf_a, out_dev, B, L, L);
    };

    // Wait: remove duplicate ups[i].run above! Let's fix cleanly below!
    auto run_decode_clean = [&]() {
        int L = A_lat;
        dec_in_proj.run(stream, ws, ws_cap, in_dev, buf_a, B, L, L);
        conv_pre.run(stream, ws, ws_cap, buf_a, buf_h, B, L, L);
        for (int i = 0; i < 7; ++i) {
            int L_next = L * rates[i];
            int ch = dec_dim >> (i + 1);
            int64_t n_el = static_cast<int64_t>(B) * ch * L_next;
            ups[i].run(stream, ws, ws_cap, buf_h, buf_a, B, L, L_next);
            for (int j = 0; j < 3; ++j) {
                const auto &rb = rbs[i * 3 + j];
                g_cann.aclrtMemcpyAsync(buf_x, n_el * 2, buf_a, n_el * 2, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
                for (int di = 0; di < 3; ++di) {
                    dec.launch_audio_act1d(stream, buf_x, rb.acts[2*di].alpha_f32, rb.acts[2*di].inv_beta_f32, rb.acts[2*di].uf_f32, rb.acts[2*di].df_f32, buf_b, B, ch, L_next);
                    rb.convs1[di].run(stream, ws, ws_cap, buf_b, buf_h, B, L_next, L_next);
                    dec.launch_audio_act1d(stream, buf_h, rb.acts[2*di+1].alpha_f32, rb.acts[2*di+1].inv_beta_f32, rb.acts[2*di+1].uf_f32, rb.acts[2*di+1].df_f32, buf_b, B, ch, L_next);
                    rb.convs2[di].run(stream, ws, ws_cap, buf_b, buf_h, B, L_next, L_next);
                    run_add_f16(stream, ws, ws_cap, buf_x, buf_h, buf_x, n_el);
                }
                if (j == 0) g_cann.aclrtMemcpyAsync(buf_acc, n_el * 2, buf_x, n_el * 2, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
                else        run_add_f16(stream, ws, ws_cap, buf_acc, buf_x, buf_acc, n_el);
            }
            run_muls_f16(stream, ws, ws_cap, buf_acc, 1.0f / 3.0f, buf_h, n_el);
            L = L_next;
        }
        dec.launch_audio_act1d(stream, buf_h, act_post.alpha_f32, act_post.inv_beta_f32, act_post.uf_f32, act_post.df_f32, buf_a, B, final_ch, L);
        conv_post.run(stream, ws, ws_cap, buf_a, out_dev, B, L, L);
    };
    (void)run_decode;

    // Warmup eager
    run_decode_clean();
    g_cann.aclrtSynchronizeStream(stream);
    // Quick profile: time act1d vs conv (sync AFTER each op!)
    {
        double t_conv = 0, t_act = 0, t_oth = 0;
        int L = A_lat;
        auto mark = [&]() { g_cann.aclrtSynchronizeStream(stream); return Clock::now(); };
        auto elapsed = [&](Clock::time_point t0) { g_cann.aclrtSynchronizeStream(stream); return ms_since(t0); };
        auto t = mark();
        dec_in_proj.run(stream, ws, ws_cap, in_dev, buf_a, B, L, L);
        conv_pre.run(stream, ws, ws_cap, buf_a, buf_h, B, L, L);
        t_conv += elapsed(t);
        for (int i = 0; i < 7; ++i) {
            int L_next = L * rates[i];
            int ch = dec_dim >> (i + 1);
            int64_t n_el = static_cast<int64_t>(B) * ch * L_next;
            t = mark(); ups[i].run(stream, ws, ws_cap, buf_h, buf_a, B, L, L_next); t_conv += elapsed(t);
            for (int j = 0; j < 3; ++j) {
                const auto &rb = rbs[i * 3 + j];
                t = mark(); g_cann.aclrtMemcpyAsync(buf_x, n_el * 2, buf_a, n_el * 2, ACL_MEMCPY_DEVICE_TO_DEVICE, stream); t_oth += elapsed(t);
                for (int di = 0; di < 3; ++di) {
                    t = mark(); dec.launch_audio_act1d(stream, buf_x, rb.acts[2*di].alpha_f32, rb.acts[2*di].inv_beta_f32, rb.acts[2*di].uf_f32, rb.acts[2*di].df_f32, buf_b, B, ch, L_next); t_act += elapsed(t);
                    t = mark(); rb.convs1[di].run(stream, ws, ws_cap, buf_b, buf_h, B, L_next, L_next); t_conv += elapsed(t);
                    t = mark(); dec.launch_audio_act1d(stream, buf_h, rb.acts[2*di+1].alpha_f32, rb.acts[2*di+1].inv_beta_f32, rb.acts[2*di+1].uf_f32, rb.acts[2*di+1].df_f32, buf_b, B, ch, L_next); t_act += elapsed(t);
                    t = mark(); rb.convs2[di].run(stream, ws, ws_cap, buf_b, buf_h, B, L_next, L_next); t_conv += elapsed(t);
                    t = mark(); run_add_f16(stream, ws, ws_cap, buf_x, buf_h, buf_x, n_el); t_oth += elapsed(t);
                }
                t = mark();
                if (j == 0) g_cann.aclrtMemcpyAsync(buf_acc, n_el * 2, buf_x, n_el * 2, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
                else        run_add_f16(stream, ws, ws_cap, buf_acc, buf_x, buf_acc, n_el);
                t_oth += elapsed(t);
            }
            t = mark(); run_muls_f16(stream, ws, ws_cap, buf_acc, 1.0f / 3.0f, buf_h, n_el); t_oth += elapsed(t);
            L = L_next;
        }
        t = mark(); dec.launch_audio_act1d(stream, buf_h, act_post.alpha_f32, act_post.inv_beta_f32, act_post.uf_f32, act_post.df_f32, buf_a, B, final_ch, L); t_act += elapsed(t);
        t = mark(); conv_post.run(stream, ws, ws_cap, buf_a, out_dev, B, L, L); t_conv += elapsed(t);
        printf("[AudioVAE PROFILE] conv=%.2f ms | act1d=%.2f ms | add/copy=%.2f ms\n", t_conv, t_act, t_oth);
    }
    auto te0 = Clock::now();
    for (int it = 0; it < 5; ++it) run_decode_clean();
    g_cann.aclrtSynchronizeStream(stream);
    double eager_ms = ms_since(te0) / 5.0;

    // Capture full AudioVAE into ONE AclGraph!
    aclmdlRI graph = nullptr;
    if (g_cann.has_aclgraph() && g_cann.aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL) == ACL_SUCCESS) {
        run_decode_clean();
        if (g_cann.aclmdlRICaptureEnd(stream, &graph) != ACL_SUCCESS) graph = nullptr;
    }
    double graph_ms = eager_ms;
    if (graph) {
        g_cann.aclmdlRIExecuteAsync(graph, stream);
        g_cann.aclrtSynchronizeStream(stream);
        auto tg0 = Clock::now();
        for (int it = 0; it < 10; ++it) g_cann.aclmdlRIExecuteAsync(graph, stream);
        g_cann.aclrtSynchronizeStream(stream);
        graph_ms = ms_since(tg0) / 10.0;
    }

    std::vector<uint16_t> out_h(B * A_lat * 800);
    g_cann.aclrtMemcpy(out_h.data(), out_h.size() * 2, out_dev, out_h.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
    double rms = 0; int nan_cnt = 0;
    for (auto v : out_h) { float f = f16_to_f32(v); if (!std::isfinite(f)) ++nan_cnt; else rms += f * f; }
    rms = std::sqrt(rms / out_h.size());
    printf("[AudioVAE BENCH] REAL BigVGAN 32kHz Stereo (5.17s / %d samples): eager=%.2f ms | AclGraph(%s)=%.2f ms (%.1fx RT!) | rms=%.4f nans=%d\n",
           A_lat * 800, eager_ms, graph ? "OK" : "OFF", graph_ms, (A_lat * 800.0 / 32.0) / graph_ms, rms, nan_cnt);

    if (graph) g_cann.aclmdlRIDestroy(graph);
    aclFinalize();
    return 0;
}
