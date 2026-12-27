// Compare ordered double accumulation on the actual CPU projection shapes.
#include "../minimax_h3/h3_cpu_linear.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>

namespace {
using Vec = std::vector<float>;
using Clock = std::chrono::steady_clock;
void original(const Vec &x, const Vec &w, const Vec *b, int M, int K, int N, Vec &y) {
    y.resize(static_cast<size_t>(M) * N);
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const float *xp = &x[static_cast<size_t>(m) * K];
        float *op = &y[static_cast<size_t>(m) * N];
        for (int n = 0; n < N; ++n) {
            const float *wp = &w[static_cast<size_t>(n) * K];
            double acc = b ? (*b)[n] : 0.0;
            for (int k = 0; k < K; ++k) acc += static_cast<double>(xp[k]) * wp[k];
            op[n] = static_cast<float>(acc);
        }
    }
}
} // namespace

int main() {
    struct Shape { int m, k, n; bool bias; };
    const Shape shapes[] = {{3, 8, 10752, true}, {7, 17, 40, false}, {13, 65, 31, true},
                            {5, 513, 32, true}, {515, 17, 40, false}, {576, 128, 128, true}, {11, 256, 256, false}, {186, 32, 5376, true},
                            {186, 5376, 32, true}, {54, 5120, 5376, true}, {54, 5376, 7168, false},
                            {5712, 96, 5376, true}, {5712, 5376, 96, true},
                            {4095, 96, 5376, true}, {4097, 32, 5376, false},
                            {37296, 96, 5376, true}, {37296, 5376, 96, true}};
    std::mt19937 rng(9073);
    std::uniform_real_distribution<float> dist(-3.f, 3.f);
    std::puts("rows,input,output,bias,bytes,mismatches,trials,base_ms,new_ms,speedup");
    for (const auto &s : shapes) {
        Vec x(s.m * s.k), w(s.n * s.k), b(s.n), y[2];
        for (Vec *t : {&x, &w, &b}) for (auto &v : *t) v = dist(rng);
        std::vector<double> times[2];
        for (int i = -1; i < 5; ++i) {
            for (int j = 0; j < 2; ++j) {
                int side = (i + j + 2) % 2;
                const auto t0 = Clock::now();
                (side ? h3::cpu_linear_f32 : original)(x, w, s.bias ? &b : nullptr, s.m, s.k, s.n, y[side]);
                double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                if (i >= 0) times[side].push_back(ms);
            }
            if (y[0].size() != y[1].size() ||
                std::memcmp(y[0].data(), y[1].data(), y[0].size() * sizeof(float))) {
                std::fprintf(stderr, "projection mismatch M=%d K=%d N=%d trial=%d\n", s.m, s.k, s.n, i);
                return 1;
            }
        }
        for (auto &v : times) std::sort(v.begin(), v.end());
        std::printf("%d,%d,%d,%d,%zu,0,5,%.5f,%.5f,%.3f\n", s.m, s.k, s.n, s.bias,
                    y[0].size() * sizeof(float), times[0][2], times[1][2], times[0][2] / times[1][2]);
        std::fflush(stdout);
    }
}
