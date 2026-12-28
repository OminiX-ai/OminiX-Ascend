#pragma once

#include "../qwen_common/qwen_cann_weight_loader.h"
#include "qimg21_aiv_runtime.h"
#include <nlohmann/json.hpp>
#include <acl/acl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <cmath>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

namespace qimg21 {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct TensorInfo {
    int shard_idx = -1;
    std::string dtype; // "BF16", "F32", "F16"
    std::vector<int64_t> shape;
    size_t data_offset = 0; // byte offset from start of file
    size_t nbytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
};

class SafetensorsDir {
public:
    ~SafetensorsDir() { close(); }

    void close() {
        for (auto &s : shards_) {
            if (s.base && s.base != MAP_FAILED) munmap(s.base, s.size);
            if (s.fd >= 0) ::close(s.fd);
        }
        shards_.clear();
        tensors_.clear();
    }

    bool open_dir(const std::string &dir) {
        close();
        DIR *d = opendir(dir.c_str());
        if (!d) {
            fprintf(stderr, "[safetensors] cannot open dir: %s\n", dir.c_str());
            return false;
        }
        std::vector<std::string> files;
        while (auto *ent = readdir(d)) {
            std::string n = ent->d_name;
            if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") {
                files.push_back(dir + "/" + n);
            }
        }
        closedir(d);
        std::sort(files.begin(), files.end());
        if (files.empty()) {
            fprintf(stderr, "[safetensors] no .safetensors files in %s\n", dir.c_str());
            return false;
        }
        for (const auto &fp : files) {
            if (!add_file_(fp)) return false;
        }
        return true;
    }

    bool has(const std::string &name) const {
        return tensors_.find(name) != tensors_.end();
    }

    const TensorInfo *info(const std::string &name) const {
        auto it = tensors_.find(name);
        return (it == tensors_.end()) ? nullptr : &it->second;
    }

    const uint8_t *raw_ptr(const std::string &name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) return nullptr;
        return static_cast<const uint8_t *>(shards_[it->second.shard_idx].base) + it->second.data_offset;
    }

    // Read a contiguous slice into caller-owned staging without faulting
    // a second copy of every projection into the process page tables.
    bool read_bytes(const TensorInfo &ti, size_t offset, size_t bytes, void *out) const {
        if (ti.shard_idx < 0 || static_cast<size_t>(ti.shard_idx) >= shards_.size() ||
            offset > ti.nbytes || bytes > ti.nbytes - offset || (bytes && !out)) return false;
        const auto &s = shards_[ti.shard_idx];
        if (ti.data_offset > s.size || ti.nbytes > s.size - ti.data_offset) return false;
        auto *p = static_cast<uint8_t *>(out);
        for (size_t done = 0; done < bytes;) {
            ssize_t n = pread(s.fd, p + done, bytes - done, ti.data_offset + offset + done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            done += static_cast<size_t>(n);
        }
        return true;
    }

    bool read_f32(const std::string &name, std::vector<float> &out) const {
        const TensorInfo *ti = info(name);
        if (!ti) {
            fprintf(stderr, "[safetensors] missing tensor: %s\n", name.c_str());
            return false;
        }
        const uint8_t *p = raw_ptr(name);
        const int64_t n = ti->numel();
        out.resize(static_cast<size_t>(n));
        if (ti->dtype == "F32") {
            std::memcpy(out.data(), p, static_cast<size_t>(n) * sizeof(float));
        } else if (ti->dtype == "BF16") {
            const uint16_t *src = reinterpret_cast<const uint16_t *>(p);
#pragma omp parallel for schedule(static) if (n >= 65536)
            for (int64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
        } else if (ti->dtype == "F16") {
            const __fp16 *src = reinterpret_cast<const __fp16 *>(p);
#pragma omp parallel for schedule(static) if (n >= 65536)
            for (int64_t i = 0; i < n; ++i) out[i] = static_cast<float>(src[i]);
        } else {
            fprintf(stderr, "[safetensors] unsupported dtype %s for %s\n", ti->dtype.c_str(), name.c_str());
            return false;
        }
        return true;
    }

    bool upload_f32_dev(const std::string &name, void *&dev_ptr, float add_bias = 0.0f, float mul_scale = 1.0f) const {
        std::vector<float> h;
        if (!read_f32(name, h)) return false;
        if (add_bias != 0.0f || mul_scale != 1.0f) {
            for (auto &v : h) v = (v + add_bias) * mul_scale;
        }
        const size_t bytes = h.size() * sizeof(float);
        if (g_cann.aclrtMalloc(&dev_ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return false;
        return g_cann.aclrtMemcpy(dev_ptr, bytes, h.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
    }

    bool upload_f16_dev(const std::string &name, void *&dev_ptr, bool transpose_2d = false) const {
        const TensorInfo *ti = info(name);
        if (!ti) {
            fprintf(stderr, "[safetensors] missing tensor: %s\n", name.c_str());
            return false;
        }
        const int64_t n = ti->numel();
        std::vector<uint16_t> h16(static_cast<size_t>(n));
        __fp16 *dst = reinterpret_cast<__fp16 *>(h16.data());
        const uint8_t *p = raw_ptr(name);

        if (!transpose_2d) {
            if (ti->dtype == "BF16") {
                const uint16_t *src = reinterpret_cast<const uint16_t *>(p);
#pragma omp parallel for schedule(static) if (n >= 65536)
                for (int64_t i = 0; i < n; ++i) dst[i] = static_cast<__fp16>(bf16_to_f32(src[i]));
            } else if (ti->dtype == "F32") {
                const float *src = reinterpret_cast<const float *>(p);
#pragma omp parallel for schedule(static) if (n >= 65536)
                for (int64_t i = 0; i < n; ++i) dst[i] = static_cast<__fp16>(src[i]);
            } else if (ti->dtype == "F16") {
                std::memcpy(h16.data(), p, static_cast<size_t>(n) * 2);
            }
        } else {
            // [N, K] -> [K, N] F16 for aclnnMm([M, K], [K, N]) with 64x64 cache-blocked transpose
            if (ti->shape.size() != 2) return false;
            const int64_t N = ti->shape[0], K = ti->shape[1];
            constexpr int64_t BLK = 64;
            if (ti->dtype == "BF16") {
                const uint16_t *src = reinterpret_cast<const uint16_t *>(p);
#pragma omp parallel for schedule(static)
                for (int64_t r0 = 0; r0 < N; r0 += BLK) {
                    const int64_t r1 = std::min(r0 + BLK, N);
                    for (int64_t c0 = 0; c0 < K; c0 += BLK) {
                        const int64_t c1 = std::min(c0 + BLK, K);
                        for (int64_t r = r0; r < r1; ++r) {
                            const uint16_t *sr = src + r * K;
                            for (int64_t c = c0; c < c1; ++c) {
                                dst[c * N + r] = static_cast<__fp16>(bf16_to_f32(sr[c]));
                            }
                        }
                    }
                }
            } else if (ti->dtype == "F32") {
                const float *src = reinterpret_cast<const float *>(p);
#pragma omp parallel for schedule(static)
                for (int64_t r0 = 0; r0 < N; r0 += BLK) {
                    const int64_t r1 = std::min(r0 + BLK, N);
                    for (int64_t c0 = 0; c0 < K; c0 += BLK) {
                        const int64_t c1 = std::min(c0 + BLK, K);
                        for (int64_t r = r0; r < r1; ++r) {
                            const float *sr = src + r * K;
                            for (int64_t c = c0; c < c1; ++c) {
                                dst[c * N + r] = static_cast<__fp16>(sr[c]);
                            }
                        }
                    }
                }
            }
        }
        const size_t bytes = static_cast<size_t>(n) * sizeof(uint16_t);
        if (g_cann.aclrtMalloc(&dev_ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return false;
        return g_cann.aclrtMemcpy(dev_ptr, bytes, h16.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
    }

    // Quantize one or more row-major [N_i, K] tensors (optionally row- or col-sharded for TP) -> [K_l, sum(N_il)] INT8 FRACTAL_NZ!
    bool upload_concat_w8a8_nz_slice(
        aclrtStream stream, void *&ws, size_t &ws_cap,
        const std::vector<std::string> &names,
        qwen_cann::W8A8Weight &w_out,
        int row_rank, int row_world, int col_rank, int col_world) const {
        if (names.empty() || row_rank < 0 || row_rank >= row_world ||
            col_rank < 0 || col_rank >= col_world) return false;
        int64_t K_full = -1;
        int64_t N_tot = 0;
        bool bf16 = true;
        std::vector<const TensorInfo *> tis;
        for (const auto &nm : names) {
            const TensorInfo *ti = info(nm);
            if (!ti || ti->shape.size() != 2) {
                fprintf(stderr, "[safetensors] bad 2D tensor for W8A8: %s\n", nm.c_str());
                return false;
            }
            if (K_full < 0) K_full = ti->shape[1];
            else if (ti->shape[1] != K_full) return false;
            if (ti->shape[0] % row_world != 0 || K_full % col_world != 0) return false;
            if (ti->shape[0] <= 0 || K_full <= 0 || K_full > INT32_MAX ||
                (ti->dtype != "BF16" && ti->dtype != "F32" && ti->dtype != "F16")) return false;
            const size_t row_bytes = size_t(K_full) * (ti->dtype == "F32" ? 4 : 2);
            if (ti->nbytes / row_bytes != size_t(ti->shape[0]) || ti->nbytes % row_bytes) return false;
            bf16 &= ti->dtype == "BF16";
            const int64_t rows = ti->shape[0] / row_world;
            if (rows > INT32_MAX - N_tot) return false;
            N_tot += rows;
            tis.push_back(ti);
        }
        const int64_t K = K_full / col_world;
        const int64_t c_lo = static_cast<int64_t>(col_rank) * K;

        if (bf16 && Qimg21AivRuntime::instance().is_ready()) {
            std::vector<qwen_cann::WeightRows> parts;
            for (size_t i = 0; i < names.size(); ++i) {
                const int64_t rows = tis[i]->shape[0] / row_world;
                const size_t off = static_cast<size_t>(row_rank) * rows * K_full * 2;
                parts.push_back({raw_ptr(names[i]) + off, rows});
            }
            auto &aiv = Qimg21AivRuntime::instance();
            auto convert = [&](auto... args) { return aiv.launch_weight_quant_bf16_i8(args...); };
            if (qwen_cann::try_quantized_upload(stream, ws, ws_cap, parts,
                    K, K_full, c_lo, 2, false, w_out, convert)) return true;
        }

        std::vector<int8_t> w_nk(static_cast<size_t>(N_tot) * static_cast<size_t>(K));
        std::vector<int8_t> w_kn(static_cast<size_t>(K) * static_cast<size_t>(N_tot));
        std::vector<float>  sc(static_cast<size_t>(N_tot), 1.0e-8f);

        int64_t n_off = 0;
        for (size_t idx = 0; idx < names.size(); ++idx) {
            const TensorInfo *ti = tis[idx];
            const int64_t Ni = ti->shape[0] / row_world;
            const int64_t r_lo = static_cast<int64_t>(row_rank) * Ni;
            const uint8_t *p = raw_ptr(names[idx]);
            const bool is_bf16 = (ti->dtype == "BF16");
            const uint16_t *src_bf = reinterpret_cast<const uint16_t *>(p);
            const float *src_f3 = reinterpret_cast<const float *>(p);
            std::vector<float> fp32;
            if (ti->dtype == "F16") {
                if (!read_f32(names[idx], fp32)) return false;
                src_f3 = fp32.data();
            }

            // Step 1: Sequential row-major quantization into w_nk [N_tot, K] (100% L1-friendly!)
#pragma omp parallel for schedule(static)
            for (int64_t r = 0; r < Ni; ++r) {
                const int64_t gr = r_lo + r;
                const int64_t dst_row = n_off + r;
                int8_t *dst_p = w_nk.data() + static_cast<size_t>(dst_row) * static_cast<size_t>(K);
                float amax = 0.0f;
                if (is_bf16) {
                    const uint16_t *sr = src_bf + gr * K_full + c_lo;
                    for (int64_t c = 0; c < K; ++c) {
                        float av = std::fabs(bf16_to_f32(sr[c]));
                        if (av > amax) amax = av;
                    }
                    float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0e-8f;
                    float inv_s = 1.0f / s;
                    sc[dst_row] = s;
                    for (int64_t c = 0; c < K; ++c) {
                        int q = static_cast<int>(std::lrintf(bf16_to_f32(sr[c]) * inv_s));
                        if (q > 127) q = 127;
                        else if (q < -127) q = -127;
                        dst_p[c] = static_cast<int8_t>(q);
                    }
                } else {
                    const float *sr = src_f3 + gr * K_full + c_lo;
                    for (int64_t c = 0; c < K; ++c) {
                        float av = std::fabs(sr[c]);
                        if (av > amax) amax = av;
                    }
                    float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0e-8f;
                    float inv_s = 1.0f / s;
                    sc[dst_row] = s;
                    for (int64_t c = 0; c < K; ++c) {
                        int q = static_cast<int>(std::lrintf(sr[c] * inv_s));
                        if (q > 127) q = 127;
                        else if (q < -127) q = -127;
                        dst_p[c] = static_cast<int8_t>(q);
                    }
                }
            }
            n_off += Ni;
        }

        // Step 2: 64x64 cache-blocked parallel transpose [N_tot, K] -> [K, N_tot]!
        constexpr int64_t BLK = 64;
#pragma omp parallel for schedule(static)
        for (int64_t r0 = 0; r0 < N_tot; r0 += BLK) {
            const int64_t r1 = std::min(r0 + BLK, N_tot);
            for (int64_t c0 = 0; c0 < K; c0 += BLK) {
                const int64_t c1 = std::min(c0 + BLK, K);
                for (int64_t r = r0; r < r1; ++r) {
                    const int8_t *sr = w_nk.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
                    for (int64_t c = c0; c < c1; ++c) {
                        w_kn[static_cast<size_t>(c) * static_cast<size_t>(N_tot) + static_cast<size_t>(r)] = sr[c];
                    }
                }
            }
        }
        return w_out.upload_from_i8_kn(stream, ws, ws_cap, w_kn.data(), sc.data(), K, N_tot, /*want_nz=*/true);
    }

    // Quantize one or more row-major [N_i, K] tensors (concatenated along N) -> [K, sum(N_i)] INT8 FRACTAL_NZ!
    bool upload_concat_w8a8_nz(
        aclrtStream stream, void *&ws, size_t &ws_cap,
        const std::vector<std::string> &names,
        qwen_cann::W8A8Weight &w_out) const {
        return upload_concat_w8a8_nz_slice(stream, ws, ws_cap, names, w_out, 0, 1, 0, 1);
    }

private:
    struct Shard {
        int fd = -1;
        void *base = nullptr;
        size_t size = 0;
    };
    std::vector<Shard> shards_;
    std::unordered_map<std::string, TensorInfo> tensors_;

    bool add_file_(const std::string &path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 16) { ::close(fd); return false; }
        void *base = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { ::close(fd); return false; }

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base, 8);
        if (hdr_len > static_cast<uint64_t>(st.st_size) - 8) {
            munmap(base, static_cast<size_t>(st.st_size)); ::close(fd); return false;
        }
        int sidx = static_cast<int>(shards_.size());
        shards_.push_back({fd, base, static_cast<size_t>(st.st_size)});

        auto j = nlohmann::json::parse(static_cast<const char *>(base) + 8,
                                       static_cast<const char *>(base) + 8 + hdr_len);
        const size_t data_base = 8 + static_cast<size_t>(hdr_len);
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            TensorInfo ti;
            ti.shard_idx = sidx;
            ti.dtype = it.value().at("dtype").get<std::string>();
            ti.shape = it.value().at("shape").get<std::vector<int64_t>>();
            auto offs = it.value().at("data_offsets").get<std::vector<size_t>>();
            if (offs.size() != 2 || offs[0] > offs[1] ||
                offs[1] > static_cast<size_t>(st.st_size) - data_base) return false;
            ti.data_offset = data_base + offs[0];
            ti.nbytes = offs[1] - offs[0];
            tensors_[it.key()] = std::move(ti);
        }
        return true;
    }
};

} // namespace qimg21
