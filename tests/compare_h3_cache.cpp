// Check the binary format, failed reads, and concurrent-reader lifetime.
#include "../minimax_h3/h3_quant_cache.h"
#include <fstream>
#include <iterator>
#include <stdexcept>

#ifdef H3_INJECT_SHORT_WRITE
#include <atomic>
extern "C" ssize_t __real_pwrite(int, const void *, size_t, off_t);
extern "C" ssize_t __wrap_pwrite(int fd, const void *p, size_t size, off_t off) {
    static std::atomic<int> calls{0};
    if (++calls == 3 && size >= 8192) {
        std::fputs("Injecting a short direct write\n", stderr);
        return __real_pwrite(fd, p, 4096, off);
    }
    return __real_pwrite(fd, p, size, off);
}
#endif


namespace {
void check(bool condition, const char *what) {
    if (!condition) throw std::runtime_error(what);
}
}

int main() {
    const char *root = std::getenv("TMPDIR");
    std::string temp = std::string(root && *root ? root : "/tmp") + "/h3-cache.XXXXXX";
    check(mkdtemp(temp.data()) != nullptr, "mkdtemp");
    const auto path = temp + "/weights";
    try {
        constexpr size_t D = 7, H = 9, HD = 3, FF = 11;
        std::vector<h3::BlockCPUQuant> blocks(2), loaded(2);
        const uint64_t magic = 0x4833514341434845ULL;
        std::vector<char> legacy(sizeof(magic));
        std::memcpy(legacy.data(), &magic, sizeof(magic));
        int v = 0;
        auto fill = [&](auto &vec, size_t count) {
            vec.resize(count);
            for (auto &x : vec) x = (++v % 127);
            const char *p = reinterpret_cast<const char *>(vec.data());
            legacy.insert(legacy.end(), p, p + count * sizeof(vec[0]));
        };
        for (auto &b : blocks) {
            fill(b.norm1, D); fill(b.norm2, D); fill(b.qn, HD); fill(b.kn, HD);
            fill(b.qkv_i8.owned, D * 3 * H); fill(b.qkv_sc, 3 * H);
            fill(b.out_i8.owned, H * D); fill(b.out_sc, D);
            fill(b.fc1_i8.owned, D * 2 * FF); fill(b.fc1_sc, 2 * FF);
            fill(b.fc2_i8.owned, FF * D); fill(b.fc2_sc, D);
        }
        h3::QuantCache cache;
        auto load = [&] { return cache.load(path, loaded, D, H, HD, FF); };
        check(!load(), "missing file");
        check(h3::QuantCache::save(path, blocks), "write");
        std::ifstream in(path, std::ios::binary);
        std::vector<char> bytes(std::istreambuf_iterator<char>{in}, {});
        check(bytes == legacy, "legacy bytes");
        check(load(), "load");
        check(loaded.back().fc2_sc == blocks.back().fc2_sc, "scale");
        check(loaded.front().qkv_i8.owned.empty(), "weights copied");
        const auto *first = loaded[0].qkv_i8.data();
        const int old = first[0];
        blocks[0].qkv_i8.owned.front() = -7;
        check(h3::QuantCache::save(path, blocks), "replace");
        check(first[0] == old, "live reader invalidated");
        for (size_t n : {size_t(0), size_t(9), legacy.size() / 2, legacy.size() - 1}) {
            check(truncate(path.c_str(), n) == 0, "truncate");
            check(!load(), "accepted truncated cache");
            check(loaded[0].qkv_i8.data() == first && first[0] == old, "partial state");
        }
        legacy[0] ^= 0x7f;
        std::ofstream(path, std::ios::binary).write(legacy.data(), legacy.size());
        check(!load(), "bad magic");
        check(h3::QuantCache::save(path, blocks) && load(), "reload");
        check(loaded.front().qkv_i8.data()[0] == -7, "stale contents");
        check(h3::QuantCache::save(path, loaded), "save borrowed data");
        check(load() && loaded.back().fc2_sc == blocks.back().fc2_sc, "final scales");

        // Cross the parallel writer threshold, an 8 MiB chunk boundary
        // inside a tensor and a partial 4 KiB final sector.
        {
            constexpr int dim = 2049, heads = 2047, head_dim = 3, ffn = 4098;
            std::vector<h3::BlockCPUQuant> large(2), view(2);
            unsigned seed = 0;
            auto init = [&](auto &dst, size_t count) {
                dst.resize(count, ++seed);
                for (size_t i = 0; i < count; i += 4093) dst[i] = (i + seed) % 123;
                dst.back() = 126;
            };
            for (auto &b : large) {
                init(b.norm1, dim); init(b.norm2, dim); init(b.qn, head_dim); init(b.kn, head_dim);
                init(b.qkv_i8.owned, dim * 3 * heads); init(b.qkv_sc, 3 * heads);
                init(b.out_i8.owned, heads * dim); init(b.out_sc, dim);
                init(b.fc1_i8.owned, dim * 2 * ffn); init(b.fc1_sc, 2 * ffn);
                init(b.fc2_i8.owned, ffn * dim); init(b.fc2_sc, dim);
            }
            h3::QuantCache mapped;
            check(h3::QuantCache::save(path, large), "large save");
            check(mapped.load(path, view, dim, heads, head_dim, ffn), "large load");
            mapped.prefetch();
            auto equal = [&](const h3::Int8Matrix &a, const h3::Int8Matrix &b) {
                return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()) == 0;
            };
            for (size_t i = 0; i < large.size(); ++i) {
                const auto &a = large[i], &b = view[i];
                check(a.norm1 == b.norm1 && a.norm2 == b.norm2 && a.qn == b.qn && a.kn == b.kn, "large norms");
                check(equal(a.qkv_i8, b.qkv_i8) && a.qkv_sc == b.qkv_sc, "large qkv");
                check(equal(a.out_i8, b.out_i8) && a.out_sc == b.out_sc, "large out");
                check(equal(a.fc1_i8, b.fc1_i8) && a.fc1_sc == b.fc1_sc, "large up");
                check(equal(a.fc2_i8, b.fc2_i8) && a.fc2_sc == b.fc2_sc, "large down");
            }
            check(loaded.front().qkv_i8.data()[0] == -7, "large save changed old mapping");
        }
    } catch (...) {
        unlink(path.c_str());
        rmdir(temp.c_str());
        throw;
    }
    check(unlink(path.c_str()) == 0 && rmdir(temp.c_str()) == 0, "cleanup");
    std::puts("PASS legacy format, truncation, replacement and reload");
}
