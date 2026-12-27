// Check the binary format, failed reads, and concurrent-reader lifetime.
#include "../minimax_h3/h3_quant_cache.h"
#include <fstream>
#include <iterator>
#include <stdexcept>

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
    } catch (...) {
        unlink(path.c_str());
        rmdir(temp.c_str());
        throw;
    }
    check(unlink(path.c_str()) == 0 && rmdir(temp.c_str()) == 0, "cleanup");
    std::puts("PASS legacy format, truncation, replacement and reload");
}
