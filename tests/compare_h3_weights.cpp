// g++ -O3 -std=c++17 -fopenmp tests/compare_h3_weights.cpp -o /tmp/check-h3-weights
#include "../minimax_h3/h3_cpu_weights.h"
#include <chrono>
#include <cstring>
#include <cstdio>
#include <random>

using Clock = std::chrono::steady_clock;

int main() {
    std::mt19937 rng(2041);
    std::uniform_real_distribution<float> rnd(-.5f, .5f);
    struct Matrix { int n, k, gap; bool parallel; };
    const Matrix cases[] = {{1, 1, 0, false}, {17, 33, 65, true}, {32, 32, 0, false},
                            {511, 189, 205, false}, {768, 2048, 0, false},
                            {2048, 256, 1792, false}, {1536, 2048, 0, false},
                            {3072, 2048, 0, true}, {8192, 5376, 0, true}};
    std::puts("output,input,gap,parallel,bytes,mismatches,trials,base_ms,new_ms,speedup");
    for (auto [n, k, gap, parallel] : cases) {
        int stride = k + gap;
        std::vector<float> x(n * stride), scales[2];
        for (auto &a : x) a = rnd(rng);
        for (int j = 0; j < k; ++j) x[j] = 0;
        if (n > 1 && k >= 5) {
            // Force ties and a known scale.
            float t[] = {127.f, -.5f, .5f, 1.5f, -2.5f};
            std::copy(t, t + 5, x.data() + stride);
        }
        auto row = [&](int64_t i) { return x.data() + i * stride; };
        std::vector<int8_t> packed[2];
        std::vector<double> ms[2];
        for (int i = -1; i < 5; ++i) {
            for (int z = 0; z < 2; ++z) {
                const int side = (i + z + 2) % 2;
                const auto start = Clock::now();
                if (side) {
                    h3::pack_int8(n, k, row, packed[1], scales[1], parallel);
                } else {
                    packed[0].resize(n * k);
                    scales[0].resize(n);
                    #pragma omp parallel for schedule(static) if(parallel)
                    for (int r = 0; r < n; ++r) {
                        float peak = 0;
                        for (int c = 0; c < k; ++c) peak = std::max(peak, std::fabs(row(r)[c]));
                        scales[0][r] = std::max(peak / 127.0f, 1.e-8f);
                        float inv = 1.f / scales[0][r];
                        for (int c = 0; c < k; ++c) {
                            const int q = static_cast<int>(std::lrintf(row(r)[c] * inv));
                            packed[0][c * n + r] = static_cast<int8_t>(std::clamp(q, -127, 127));
                        }
                    }
                }
                if (i >= 0) ms[side].push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
            }
            if (packed[0] != packed[1] || std::memcmp(scales[0].data(), scales[1].data(), n * sizeof(float))) {
                std::fprintf(stderr, "INT8 weight or scale mismatch for %d x %d\n", n, k);
                return 1;
            }
        }
        for (auto &times : ms) std::sort(times.begin(), times.end());
        std::printf("%d,%d,%d,%d,%zu,0,5,%.5f,%.5f,%.3f\n", n, k, gap, parallel,
                    packed[0].size() + n * sizeof(float), ms[0][2], ms[1][2], ms[0][2] / ms[1][2]);
    }
}
