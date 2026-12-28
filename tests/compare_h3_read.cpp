// Verify the contiguous reads used by the H3 text encoder. No ACL device calls.
#include "../qwen_image21/safetensors_loader.h"
#include <array>
#include <atomic>
#include <cassert>
#include <fstream>
#include <thread>

static std::atomic<unsigned> attempts{0};
extern "C" ssize_t __real_pread(int, void *, size_t, off_t);

extern "C" ssize_t __wrap_pread(int fd, void *p, size_t count, off_t offset) {
    if (attempts.fetch_add(1) % 17 == 0) {
        errno = EINTR;
        return -1;
    }
    return __real_pread(fd, p, std::min<size_t>(count, 13), offset);
}

// With glibc fortification enabled, a caller that knows the destination
// length can be routed through the checked symbol before reaching pread.
extern "C" ssize_t __wrap___pread_chk(int fd, void *p, size_t count, off_t offset, size_t capacity) {
    assert(count <= capacity);
    return __wrap_pread(fd, p, count, offset);
}

int main() {
    // The test script runs in a new directory. Keep bytes on both sides
    // of the target so reading from a neighbouring tensor is detectable.
    const char *filename = "read.safetensors";
    std::string meta = R"({"a":{"dtype":"BF16","shape":[8],"data_offsets":[0,16]},"b":{"dtype":"BF16","shape":[32,16],"data_offsets":[16,1040]},"c":{"dtype":"BF16","shape":[8],"data_offsets":[1040,1056]}})";
    while (meta.size() % 8) meta += ' ';
    const uint64_t len = meta.size();
    std::array<uint8_t, 1056> bytes{};
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = uint8_t(i * 7 + i / 255);
    {
        std::ofstream out(filename, std::ios::binary);
        out.write(reinterpret_cast<const char *>(&len), sizeof(len));
        out << meta;
        out.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
        assert(out.good());
    }
    qimg21::SafetensorsDir store;
    assert(store.open_dir("."));
    const auto *b = store.info("b");
    assert(b && b->nbytes == 1024);
    std::array<std::thread, 8> readers;
    for (size_t rank = 0; rank < readers.size(); ++rank) {
        readers[rank] = std::thread([&, rank] {
            std::array<uint8_t, 130> buf{};
            for (int i = 0; i < 5; ++i) {
                buf.fill(0xa5);
                assert(store.read_bytes(*b, rank * 128, 128, buf.data() + 1));
                assert(!std::memcmp(buf.data() + 1, bytes.data() + 16 + rank * 128, 128));
                assert(buf.front() == 0xa5 && buf.back() == 0xa5);
            }
        });
    }
    for (auto &thread : readers) thread.join();
    assert(attempts.load() > 400);
    uint8_t value = 0;
    assert(store.read_bytes(*b, b->nbytes, 0, nullptr));
    assert(!store.read_bytes(*b, b->nbytes, 1, &value));
    assert(!store.read_bytes(*b, SIZE_MAX, 1, &value));
    assert(!store.read_bytes(*b, 1, SIZE_MAX, &value));
    assert(!store.read_bytes(*b, 1, 1, nullptr));
    auto invalid = *b;
    invalid.shard_idx = -1;
    assert(!store.read_bytes(invalid, 0, 1, &value));
    invalid = *b;
    invalid.data_offset = SIZE_MAX;
    assert(!store.read_bytes(invalid, 0, 1, &value));
    invalid = *b;
    invalid.nbytes = SIZE_MAX;
    assert(!store.read_bytes(invalid, 0, 1, &value));
    invalid = *b;
    store.close();
    assert(!store.read_bytes(invalid, 0, 1, &value));
    std::puts("Passed 40 concurrent slice checks, EINTR, short reads and range guards");
}
