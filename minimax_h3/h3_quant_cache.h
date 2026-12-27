#pragma once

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
        std::string temp = path + ".XXXXXX";
        const int fd = mkstemp(temp.data());
        if (fd < 0) return false;
        FILE *file = fdopen(fd, "wb");
        if (!file) {
            close(fd);
            unlink(temp.c_str());
            return false;
        }
        bool ok = std::fwrite(&magic, sizeof(magic), 1, file) == 1;
        auto wr = [&](const auto &v) {
            if (ok) ok = std::fwrite(v.data(), sizeof(*v.data()), v.size(), file) == v.size();
        };
        for (const auto &b : blocks) {
            wr(b.norm1); wr(b.norm2); wr(b.qn); wr(b.kn);
            wr(b.qkv_i8); wr(b.qkv_sc); wr(b.out_i8); wr(b.out_sc);
            wr(b.fc1_i8); wr(b.fc1_sc); wr(b.fc2_i8); wr(b.fc2_sc);
        }
        if (std::fclose(file) == 0 && ok && std::rename(temp.c_str(), path.c_str()) == 0) return true;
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
