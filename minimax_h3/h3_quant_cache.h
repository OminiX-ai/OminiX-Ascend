#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace h3 {
// The cache contains about 18 GiB of INT8 data. Keep these matrices
// file-backed until all eight ranks have completed their weight uploads.
struct Int8Matrix {
    std::vector<int8_t> owned;
    const int8_t *mapped = nullptr;
    size_t count = 0;
    const int8_t *data() const { return mapped ? mapped : owned.data(); }
    size_t size() const { return mapped ? count : owned.size(); }
};

struct BlockCPUQuant {
    std::vector<uint16_t> norm1, norm2, qn, kn;
    std::vector<uint16_t> sh1, sc1, g1, sh2, sc2, g2;
    Int8Matrix qkv_i8, out_i8, fc1_i8, fc2_i8;
    std::vector<float> qkv_sc, out_sc, fc1_sc, fc2_sc;
};

class QuantCache {
    void *mapping_ = MAP_FAILED;
    size_t size_ = 0;
    static constexpr uint64_t magic = 0x4833514341434845ULL;

public:
    QuantCache() = default;
    QuantCache(const QuantCache &) = delete;
    QuantCache &operator=(const QuantCache &) = delete;
    ~QuantCache() { release(); }
    void release() {
        if (mapping_ != MAP_FAILED) munmap(mapping_, size_);
        mapping_ = MAP_FAILED;
    }

    // The uploader eventually touches every matrix on every cold load.
    // Issue bounded hints while the device group and text encoder start.
    void prefetch() const {
#ifdef MADV_WILLNEED
        if (mapping_ == MAP_FAILED) return;
        constexpr size_t window = 2u << 20;
        auto *p = static_cast<uint8_t *>(mapping_);
        for (size_t offset = 0; offset < size_; offset += window)
            if (madvise(p + offset, std::min(window, size_ - offset), MADV_WILLNEED) != 0) break;
#endif
    }

    bool load(const std::string &path, std::vector<BlockCPUQuant> &blocks,
              int D, int hidden, int HD, int FFN) {
        // Parse into temporary storage. A short file must not leave the
        // caller with borrowed pointers into a partially mapped cache.
        QuantCache next;
        if (!next.map_file(path)) return false;
        const auto *bytes = static_cast<const int8_t *>(next.mapping_);
        const size_t length = next.size_;
        if (std::memcmp(bytes, &magic, sizeof(magic))) return false;
        size_t pos = sizeof(magic);
        auto copy = [&](auto &dst, size_t count) {
            const size_t len = count * sizeof(dst[0]);
            if (len > length - pos) return false;
            dst.resize(count);
            std::memcpy(dst.data(), bytes + pos, len);
            pos += len;
            return true;
        };
        auto matrix = [&](Int8Matrix &w, std::vector<float> &scales, size_t k, size_t n) {
            if (k * n > length - pos) return false;
            w.mapped = bytes + pos;
            w.count = k * n;
            pos += w.count;
            return copy(scales, n);
        };
        std::vector<BlockCPUQuant> parsed(blocks.size());
        for (auto &b : parsed) {
            if (!copy(b.norm1, D) || !copy(b.norm2, D) || !copy(b.qn, HD) || !copy(b.kn, HD) ||
                !matrix(b.qkv_i8, b.qkv_sc, D, 3 * hidden) || !matrix(b.out_i8, b.out_sc, hidden, D) ||
                !matrix(b.fc1_i8, b.fc1_sc, D, 2 * FFN) || !matrix(b.fc2_i8, b.fc2_sc, FFN, D)) return false;
        }
        if (pos != length) return false;
        blocks.swap(parsed);
        std::swap(mapping_, next.mapping_);
        std::swap(size_, next.size_);
        return true;
    }

    // Publish complete files by rename. Truncating a file mapped by
    // another inference process would invalidate that reader's pages.
    static bool save(const std::string &path, const std::vector<BlockCPUQuant> &blocks) {
        struct Slice {
            const void *data;
            size_t offset;
            size_t bytes;
        };
        std::vector<Slice> plan{{&magic, 0, sizeof(magic)}};
        size_t length = sizeof(magic);
        auto append = [&](const auto &v) {
            if (!v.size()) return;
            const size_t n = v.size() * sizeof(*v.data());
            plan.push_back({v.data(), length, n});
            length += n;
        };
        for (const auto &b : blocks) {
            append(b.norm1); append(b.norm2); append(b.qn); append(b.kn);
            append(b.qkv_i8); append(b.qkv_sc); append(b.out_i8); append(b.out_sc);
            append(b.fc1_i8); append(b.fc1_sc); append(b.fc2_i8); append(b.fc2_sc);
        }

        std::string temp = path + ".XXXXXX";
        const int fd = mkstemp(temp.data());
        if (fd < 0) return false;
        bool written = false;
#if defined(__linux__) && defined(O_DIRECT)
        // The usual H3 file is 18 GiB. Stage aligned chunks and write
        // disjoint offsets so NVMe can drain more than one request at once.
        // Skip the page cache for this one-time write. Keep the legacy
        // format, including its 8-byte header and unaligned file length.
        constexpr size_t chunk = 8u << 20;
        constexpr size_t align = 4096;
        const size_t rounded = (length + align - 1) & ~(align - 1);
        const int flags = fcntl(fd, F_GETFL);
        if (length >= 8 * chunk && flags >= 0 &&
            fcntl(fd, F_SETFL, flags | O_DIRECT) == 0) {
            if (posix_fallocate(fd, 0, static_cast<off_t>(rounded)) == 0) {
                int errors = 0;
#ifdef _OPENMP
#pragma omp parallel num_threads(8) reduction(+:errors)
#endif
                {
                    void *mem = nullptr;
                    if (posix_memalign(&mem, align, chunk) != 0) ++errors;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                    for (size_t off = 0; off < rounded; off += chunk) {
                        if (!mem) continue;
                        const size_t n = std::min(chunk, rounded - off);
                        auto *dst = static_cast<uint8_t *>(mem);
                        for (const auto &p : plan) {
                            if (p.offset >= off + n) break;
                            if (p.offset + p.bytes <= off) continue;
                            const auto *src = static_cast<const uint8_t *>(p.data);
                            const size_t first = std::max(p.offset, off);
                            const size_t end = std::min(p.offset + p.bytes, off + n);
                            std::memcpy(dst + (first - off), src + (first - p.offset), end - first);
                        }
                        if (off + n > length)
                            std::memset(dst + (length - off), 0, off + n - length);
                        if (pwrite(fd, mem, n, off) != static_cast<ssize_t>(n)) ++errors;
                    }
                    std::free(mem);
                }
                written = errors == 0 && ftruncate(fd, static_cast<off_t>(length)) == 0;
            }
            // Short or unsupported direct writes leave only our private
            // file. Reset it before a normal buffered retry at offset zero.
            if (!written && (fcntl(fd, F_SETFL, flags) != 0 || ftruncate(fd, 0) != 0)) {
                close(fd);
                unlink(temp.c_str());
                return false;
            }
        }
#endif
        if (!written) {
            // pwrite leaves the descriptor's sequential offset at zero.
            written = true;
            for (const auto &part : plan) {
                auto *src = static_cast<const uint8_t *>(part.data);
                for (size_t done = 0; done < part.bytes;) {
                    ssize_t n = write(fd, src + done, part.bytes - done);
                    if (n < 0 && errno == EINTR) continue;
                    if (n <= 0) { written = false; break; }
                    done += static_cast<size_t>(n);
                }
                if (!written) break;
            }
        }
        if (close(fd) == 0 && written && std::rename(temp.c_str(), path.c_str()) == 0) return true;
        unlink(temp.c_str());
        return false;
    }

private:
    bool map_file(const std::string &path) {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= static_cast<off_t>(sizeof(magic))) {
            size_ = static_cast<size_t>(st.st_size);
            mapping_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        }
        close(fd);
        return mapping_ != MAP_FAILED;
    }
};
} // namespace h3
