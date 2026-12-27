// Pass an empty scratch directory. Run against the same ggml-base as the CLIs.
#include "../qwen_common/qwen_gguf_reader.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const std::string path = std::string(argv[1]) + "/reader.gguf";
    const std::string cut = path + ".short";
    auto *ctx = ggml_init({1024 * 1024, nullptr, false});
    auto *metadata = gguf_init_empty();
    assert(ctx && metadata);
    gguf_set_val_u32(metadata, "reader.tag", 42);
    auto *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 257, 13);
    auto *y = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 7);
    ggml_set_name(x, "test.x");
    ggml_set_name(y, "test.y");
    for (auto *tensor : {x, y}) {
        for (size_t i = 0; i < ggml_nbytes(tensor); ++i) {
            static_cast<unsigned char *>(tensor->data)[i] = static_cast<unsigned char>(i * 23);
        }
        gguf_add_tensor(metadata, tensor);
    }
    if (!gguf_write_to_file(metadata, path.c_str(), false)) return 1;
    gguf_free(metadata);
    for (int i = 0; i < 5; ++i) {
        qwen_cann::GgufReader r(path);
        assert(r.metadata() && r.tensors());
        assert(gguf_get_val_u32(r.metadata(), gguf_find_key(r.metadata(), "reader.tag")) == 42);
        for (auto *src : {x, y}) {
            auto *t = ggml_get_tensor(r.tensors(), ggml_get_name(src));
            assert(t && t->type == src->type && ggml_nbytes(t) == ggml_nbytes(src));
            assert(std::memcmp(t->data, src->data, ggml_nbytes(src)) == 0);
        }
        r.reset();
        assert(!r.metadata() && !r.tensors());
    }
    ggml_free(ctx);
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    std::vector<char> bytes(static_cast<size_t>(file.tellg()));
    file.seekg(0);
    file.read(bytes.data(), bytes.size());
    for (size_t n : {size_t(6), bytes.size() / 2, bytes.size() - 1}) {
        std::ofstream(cut, std::ios::binary).write(bytes.data(), n);
        qwen_cann::GgufReader r(cut);
        assert(!r.metadata() && !r.tensors());
    }
    std::puts("GGUF reader passed metadata, F16/F32 payload, reset and truncation checks");
}
