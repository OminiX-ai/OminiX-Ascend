#pragma once

#include "ggml.h"
#include "gguf.h"
#include <cstdint>
#include <string>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace qwen_cann {

// Read-only tensors stay valid for the duration of a synchronous weight
// upload. This avoids reading the entire decoder again just for token_embd.
class GgufReader {
    gguf_context *metadata_ = nullptr;
    ggml_context *tensors_ = nullptr;
#if defined(__linux__)
    void *base_ = MAP_FAILED;
    size_t size_ = 0;

    enum class Result { ready, copy, invalid };

    Result map(int fd, size_t bytes) {
        // Parse the same open file even if its path is replaced during load.
        const std::string path = "/proc/self/fd/" + std::to_string(fd);
        gguf_init_params p{};
        p.no_alloc = true;
        p.ctx = &tensors_;
        metadata_ = gguf_init_from_file(path.c_str(), p);
        if (!metadata_ || !tensors_) return Result::copy;
        const size_t start = gguf_get_data_offset(metadata_);
        const size_t alignment = gguf_get_alignment(metadata_);
        if (start > bytes || !alignment) return Result::invalid;
        base_ = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base_ == MAP_FAILED) return Result::copy;
        size_ = bytes;
        for (int64_t i = 0; i < gguf_get_n_tensors(metadata_); ++i) {
            auto *t = ggml_get_tensor(tensors_, gguf_get_tensor_name(metadata_, i));
            const size_t off = gguf_get_tensor_offset(metadata_, i);
            if (!t || off > bytes - start) return Result::invalid;
            const size_t available = bytes - start - off;
            // The copied reader requires padding after the last tensor too.
            if (ggml_nbytes(t) > available - available % alignment) return Result::invalid;
            t->data = static_cast<uint8_t *>(base_) + start + off;
        }
        return Result::ready;
    }
#endif

public:
    explicit GgufReader(const std::string &path) {
#if defined(__linux__)
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            struct stat st{};
            Result result = Result::copy;
            if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
                result = map(fd, static_cast<size_t>(st.st_size));
            }
            close(fd);
            if (result == Result::ready) return;
            reset();
            if (result == Result::invalid) return;
        }
#endif
        gguf_init_params p{};
        p.ctx = &tensors_;
        metadata_ = gguf_init_from_file(path.c_str(), p);
    }
    GgufReader(const GgufReader &) = delete;
    GgufReader &operator=(const GgufReader &) = delete;
    ~GgufReader() { reset(); }

    gguf_context *metadata() const { return metadata_; }
    ggml_context *tensors() const { return tensors_; }

    void reset() {
        if (metadata_) gguf_free(metadata_);
        if (tensors_) ggml_free(tensors_);
        metadata_ = nullptr;
        tensors_ = nullptr;
#if defined(__linux__)
        if (base_ != MAP_FAILED) munmap(base_, size_);
        base_ = MAP_FAILED;
#endif
    }
};

} // namespace qwen_cann
