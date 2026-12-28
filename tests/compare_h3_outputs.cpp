// Compile with -Ithird_party -Iminimax_h3 -pthread. Supply a private
// directory containing a matching stereo audio.wav and a frame count.
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "h3_lanczos_sr.h"
#include <chrono>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    const std::string d(argv[1]);
    const int n = std::atoi(argv[2]);
    if (n < 1 || n > 128) return 2;
    const int w = n > 10 ? 768 : 128, h = n > 10 ? 448 : 96;
    std::vector<uint8_t> pixels(static_cast<size_t>(w) * h * 3 * n);
    for (int f = 0; f < n; ++f) {
        for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
            auto a = ((f * h + y) * w + x) * 3;
            pixels[a] = (x + 13 * f) % 256;
            pixels[a+1] = (y + 17 * f) % 256;
            pixels[a+2] = (x * y + 3 * f) % 256;
        }
    }
    auto start = std::chrono::steady_clock::now();
    bool ok = h3::write_png_and_storyboard(pixels, n, h, w, d+"/audio.wav", d+"/video.mp4",
                                           d+"/storyboard.png", d+"/frame0.png", d+"/frame_mid.png");
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
    std::cout << "H3_OUT," << n << "," << ok << "," << ms << "\n";
    return ok ? 0 : 1;
}
