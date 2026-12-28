// CPU-only check of the exact weight-normalized convolution payload.
#include "../minimax_h3/h3_audio_weights.h"
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using Bytes = std::unique_ptr<uint16_t[]>;

static uint16_t reference_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0)
        return static_cast<uint16_t>(sign);
    if (exp >= 31)
        return static_cast<uint16_t>(sign | 0x7bffu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

static Bytes before(const uint8_t *raw, const uint8_t *gain, size_t rows, size_t width) {
    const size_t n = rows * width;
    std::vector<float> g(rows), v(n), w(n);
    std::memcpy(g.data(), gain, rows * sizeof(float));
    std::memcpy(v.data(), raw, n * sizeof(float));
    for (size_t r = 0; r < rows; ++r) {
        double sq = 0;
        for (size_t j = 0; j < width; ++j) {
            double x = v[r * width + j];
            sq += x * x;
        }
        float scale = g[r] / static_cast<float>(std::sqrt(sq) + 1e-12);
        for (size_t j = 0; j < width; ++j)
            w[r * width + j] = v[r * width + j] * scale;
    }
    Bytes out(new uint16_t[n]());
    for (size_t i = 0; i < n; ++i)
        out[i] = reference_half(w[i]);
    return out;
}

static bool check_tails() {
    uint32_t state = 43;
    auto next = [&]() {
        state = state * 1664525u + 1013904223u;
        return std::ldexp((float(state >> 8) / 8388608.0f) - 1, int(state % 41) - 20);
    };
    size_t cases = 0;
    for (size_t rows : {1, 2, 7, 8, 9, 15, 16, 17, 31, 64, 65}) {
        for (size_t width : {1, 2, 3, 4, 5, 7, 15, 16, 17, 129, 2048, 2049, 8193}) {
            const size_t n = width * rows;
            std::vector<uint8_t> data(n * 4 + 1), gains(rows * 4 + 1);
            for (size_t j = 0; j < n; ++j) {
                float x = j / width == 1 ? 0.0f : next();
                std::memcpy(data.data() + 1 + 4 * j, &x, 4);
            }
            for (size_t i = 0; i < rows; ++i) {
                float g = next();
                std::memcpy(gains.data() + 1 + 4 * i, &g, 4);
            }
            const auto *v = data.data() + 1;
            const auto *g = gains.data() + 1;
            auto expected = before(v, g, rows, width);
            std::vector<uint16_t> actual(n + 2, 0xc5a3u);
            h3::audio_weights::normalize(v, g, rows, width, actual.data() + 1);
            if (actual.front() != 0xc5a3u || actual.back() != 0xc5a3u ||
                !std::equal(actual.begin() + 1, actual.end() - 1, expected.get()))
                return false;
            ++cases;
        }
    }
    std::cerr << "tail_cases=" << cases << '\n';
    return true;
}

int main(int argc, char **argv) {
    if (argc == 2 && std::string(argv[1]) == "--shapes")
        return check_tails() ? 0 : 10;
    if (argc != 3)
        return 2;
    std::ifstream model(argv[1], std::ios::binary);
    if (!model)
        return 2;
    if (!check_tails()) return 10;
    size_t checked = 0;
    for (uint32_t top = 0; top < 65536; ++top) {
        for (uint32_t low : {0u, 1u, 4095u, 4096u, 8191u, 32767u, 65535u}) {
            const uint32_t bits = (top << 16) | low;
            float f;
            std::memcpy(&f, &bits, 4);
            if (reference_half(f) != h3::audio_weights::pack(f))
                return 3;
            ++checked;
        }
    }
    std::cerr << "half_cases=" << checked << '\n';
    std::string name;
    size_t v_start, g_start, rows, width;
    int trials = std::stoi(argv[2]);
    if (trials < 1 || trials > 31)
        return 4;
    size_t tensors = 0;
    std::cout << "name,rows,width,bytes,iteration,first,old_us,new_us,differences\n";
    while (std::cin >> name >> rows >> width >> v_start >> g_start) {
        if (!rows || !width || rows > 8192 || width > 262144)
            return 5;
        ++tensors;
        const size_t n = rows * width;
        std::vector<uint8_t> raw(n * 4 + 1), gain(rows * 4 + 1);
        uint8_t *v = raw.data() + 1;
        uint8_t *g = gain.data() + 1;
        // Unaligned byte spans verify that neither path needs a float view.
        model.seekg(v_start);
        if (!model.read(reinterpret_cast<char *>(v), n * 4))
            return 6;
        model.seekg(g_start);
        if (!model.read(reinterpret_cast<char *>(g), rows * 4))
            return 7;
        for (int trial = 0; trial <= trials; ++trial) {
            std::array<Bytes, 2> outputs;
            double us[2] = {};
            int first = int((tensors + trial) & 1);
            for (int i : {first, 1 - first}) {
                auto start = Clock::now();
                if (i == 1) {
                    outputs[i].reset(new uint16_t[n]);
                    h3::audio_weights::normalize(v, g, rows, width, outputs[i].get());
                } else {
                    outputs[i] = before(v, g, rows, width);
                }
                us[i] = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            }
            size_t different = 0;
            for (size_t j = 0; j < n; ++j)
                different += outputs[0][j] != outputs[1][j];
            if (trial || different)
                std::printf("%s,%zu,%zu,%zu,%d,%d,%.3f,%.3f,%zu\n", name.c_str(), rows, width, n * 2,
                            trial, first, us[0], us[1], different);
            if (different)
                return 8;
        }
    }
    return tensors ? 0 : 9;
}
