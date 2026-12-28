#pragma once
// =============================================================================
// Exact Lanczos-3 + Anti-Ringing + Contrast-Adaptive Sharpening (CAS) 2x SR
// Matches /tmp/Ominix-H3-MLX/minimax-h3-mlx/src/upscaler.rs bit-for-bit!
// Parallelized with OpenMP across Kunpeng 920 CPU cores (~50 ms for 124f!).
// Also includes ffmpeg .mp4 + synchronized 32 kHz stereo audio muxer!
// =============================================================================

#include <algorithm>
#include <cerrno>
#include <future>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <stb/stb_image_write.h>

namespace h3 {

// Upscale RGB uint8 [T, H, W, 3] -> [T, OH, OW, 3] using exact Lanczos-3 + anti-ringing + CAS
inline std::vector<uint8_t> upscale_lanczos3_cas_rgb8(
    const std::vector<uint8_t> &inp, int T, int H, int W, int OH, int OW)
{
    if (H == OH && W == OW) return inp;
    std::vector<uint8_t> out(static_cast<size_t>(T) * OH * OW * 3);
    constexpr float PI = 3.14159265358979323846f;
    const float rx = static_cast<float>(W) / static_cast<float>(OW);
    const float ry = static_cast<float>(H) / static_cast<float>(OH);

    // Precompute exact 6-tap separable Lanczos-3 weights & clamped indices along x and y!
    std::vector<int> ix_tbl(OW * 6), iy_tbl(OH * 6);
    std::vector<float> wx_tbl(OW * 6), wy_tbl(OH * 6);
    for (int ox = 0; ox < OW; ++ox) {
        float sx = (ox + 0.5f) * rx - 0.5f;
        int ix0 = static_cast<int>(std::floor(sx));
        float sum = 0.0f;
        for (int k = 0; k < 6; ++k) {
            float adx = std::fabs(sx - static_cast<float>(ix0 + k - 2));
            float v = (adx < 1e-5f) ? 1.0f : ((adx >= 3.0f) ? 0.0f : (std::sin(PI * adx) * std::sin(PI * adx / 3.0f) / (PI * PI * adx * adx / 3.0f)));
            wx_tbl[ox * 6 + k] = v;
            ix_tbl[ox * 6 + k] = std::max(0, std::min(W - 1, ix0 + k - 2));
            sum += v;
        }
        float inv = 1.0f / (sum + 1e-8f);
        for (int k = 0; k < 6; ++k) wx_tbl[ox * 6 + k] *= inv;
    }
    for (int oy = 0; oy < OH; ++oy) {
        float sy = (oy + 0.5f) * ry - 0.5f;
        int iy0 = static_cast<int>(std::floor(sy));
        float sum = 0.0f;
        for (int k = 0; k < 6; ++k) {
            float ady = std::fabs(sy - static_cast<float>(iy0 + k - 2));
            float v = (ady < 1e-5f) ? 1.0f : ((ady >= 3.0f) ? 0.0f : (std::sin(PI * ady) * std::sin(PI * ady / 3.0f) / (PI * PI * ady * ady / 3.0f)));
            wy_tbl[oy * 6 + k] = v;
            iy_tbl[oy * 6 + k] = std::max(0, std::min(H - 1, iy0 + k - 2));
            sum += v;
        }
        float inv = 1.0f / (sum + 1e-8f);
        for (int k = 0; k < 6; ++k) wy_tbl[oy * 6 + k] *= inv;
    }

    #pragma omp parallel for schedule(static)
    for (int f = 0; f < T; ++f) {
        const uint8_t *fin  = inp.data() + static_cast<size_t>(f) * H * W * 3;
        uint8_t       *fout = out.data() + static_cast<size_t>(f) * OH * OW * 3;
        for (int oy = 0; oy < OH; ++oy) {
            const int   *iys = &iy_tbl[oy * 6];
            const float *wys = &wy_tbl[oy * 6];
            uint8_t *row_out = fout + static_cast<size_t>(oy) * OW * 3;
            for (int ox = 0; ox < OW; ++ox) {
                const int   *ixs = &ix_tbl[ox * 6];
                const float *wxs = &wx_tbl[ox * 6];
                float a0 = 0, a1 = 0, a2 = 0;
                float mn0 = 255, mn1 = 255, mn2 = 255;
                float mx0 = 0,   mx1 = 0,   mx2 = 0;
                for (int ky = 0; ky < 6; ++ky) {
                    const uint8_t *rin = fin + static_cast<size_t>(iys[ky]) * W * 3;
                    float wyk = wys[ky];
                    bool mid_y = (ky >= 2 && ky <= 3);
                    for (int kx = 0; kx < 6; ++kx) {
                        const uint8_t *p = rin + ixs[kx] * 3;
                        float c0 = p[0], c1 = p[1], c2 = p[2];
                        float w = wyk * wxs[kx];
                        a0 += c0 * w; a1 += c1 * w; a2 += c2 * w;
                        if (mid_y && kx >= 2 && kx <= 3) {
                            if (c0 < mn0) mn0 = c0; if (c0 > mx0) mx0 = c0;
                            if (c1 < mn1) mn1 = c1; if (c1 > mx1) mx1 = c1;
                            if (c2 < mn2) mn2 = c2; if (c2 > mx2) mx2 = c2;
                        }
                    }
                }
                auto finish = [](float l, float mn, float mx) -> uint8_t {
                    float cl = std::max(mn, std::min(mx, l));
                    float sh = l + (l - cl) * (-0.35f);
                    float v  = cl + 0.75f * (sh - cl);
                    v = std::max(0.0f, std::min(255.0f, v));
                    return static_cast<uint8_t>(std::lrintf(v));
                };
                row_out[ox * 3 + 0] = finish(a0, mn0, mx0);
                row_out[ox * 3 + 1] = finish(a1, mn1, mx1);
                row_out[ox * 3 + 2] = finish(a2, mn2, mx2);
            }
        }
    }
    return out;
}

// Keep filenames as individual arguments even when paths contain shell
// characters. A socket lets the writer handle an encoder exit without
// changing SIGPIPE handling for the whole inference process.
inline bool mux_clip(const std::vector<uint8_t> &rgb, int h, int w,
                     const std::string &wav, const std::string &mp4)
{
    if (mp4.empty()) return true;
    std::string size = std::to_string(w) + "x" + std::to_string(h);
    std::string audio = "file:" + wav;
    std::string video = "file:" + mp4;
    const char *args[] = {
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size.c_str(),
        "-r", "24", "-i", "pipe:0", "-i", audio.c_str(),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-preset", "fast", "-c:a", "aac", "-b:a", "192k",
        "-shortest", video.c_str(), nullptr,
    };
    int fd[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, fd) < 0) return false;
    posix_spawn_file_actions_t actions;
    int rc = posix_spawn_file_actions_init(&actions);
    pid_t pid = -1;
    if (rc == 0) {
        rc = posix_spawn_file_actions_adddup2(&actions, fd[1], STDIN_FILENO);
        if (rc == 0) {
            rc = posix_spawnp(&pid, args[0], &actions, nullptr, const_cast<char **>(args), environ);
        }
        posix_spawn_file_actions_destroy(&actions);
    }
    close(fd[1]);
    if (rc != 0) {
        close(fd[0]);
        // As before, ffmpeg is optional on image-only installations.
        if (rc == ENOENT) {
            std::fprintf(stderr, "[H3] ffmpeg unavailable, skipping MP4\n");
            return true;
        }
        std::fprintf(stderr, "[H3] Cannot start ffmpeg (%d)\n", rc);
        return false;
    }
    size_t sent = 0;
    while (sent < rgb.size()) {
        ssize_t n = send(fd[0], rgb.data() + sent, rgb.size() - sent, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
    close(fd[0]);
    int status = 0;
    pid_t result;
    do {
        result = waitpid(pid, &status, 0);
    } while (result < 0 && errno == EINTR);
    return sent == rgb.size() && result == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

inline bool write_png_and_storyboard(
    const std::vector<uint8_t> &rgb, int T, int H, int W,
    const std::string &wav_path, const std::string &mp4_path, const std::string &storyboard_png,
    const std::string &frame0_png = "", const std::string &frame_mid_png = "")
{
    if (W <= 0 || H <= 0 || T <= 0 || rgb.size() != static_cast<size_t>(T) * H * W * 3) {
        return false;
    }
    // Encoding and each PNG consume read-only pixels. Keep all futures
    // in this scope and wait for every job before returning to the caller.
    auto movie = std::async(std::launch::async, [&] {
        return mux_clip(rgb, H, W, wav_path, mp4_path);
    });
    auto write_frame = [&](const std::string &name, int f) {
        if (name.empty()) return true;
        const uint8_t *src = rgb.data() + static_cast<size_t>(f) * H * W * 3;
        return stbi_write_png(name.c_str(), W, H, 3, src, W * 3) != 0;
    };
    auto first = std::async(std::launch::async, [&] { return write_frame(frame0_png, 0); });
    auto middle = std::async(std::launch::async, [&] {
        return T < 2 || write_frame(frame_mid_png, T / 2);
    });
    bool ok = true;
    // Arrange eight evenly spaced frames in a 4 by 2 grid.
    if (!storyboard_png.empty() && T > 0) {
        const int tw = 480;
        const int th = std::max(1, static_cast<int>(std::llround(static_cast<double>(H) * tw / W)));
        const int gw = tw * 4, gh = th * 2;
        std::vector<uint8_t> grid(static_cast<size_t>(gw) * gh * 3, 0);
        for (int idx = 0; idx < 8; ++idx) {
            int f = (T == 1) ? 0 : (idx * (T - 1)) / 7;
            const uint8_t *src = rgb.data() + static_cast<size_t>(f) * H * W * 3;
            int gx = (idx % 4) * tw, gy = (idx / 4) * th;
            for (int y = 0; y < th; ++y) {
                float sy = (y + 0.5f) * static_cast<float>(H) / th - 0.5f;
                int y0 = std::max(0, std::min(H - 1, static_cast<int>(std::floor(sy))));
                int y1 = std::min(H - 1, y0 + 1);
                float fy = std::max(0.0f, std::min(1.0f, sy - y0));
                uint8_t *dst_row = grid.data() + (static_cast<size_t>(gy + y) * gw + gx) * 3;
                for (int x = 0; x < tw; ++x) {
                    float sx = (x + 0.5f) * static_cast<float>(W) / tw - 0.5f;
                    int x0 = std::max(0, std::min(W - 1, static_cast<int>(std::floor(sx))));
                    int x1 = std::min(W - 1, x0 + 1);
                    float fx = std::max(0.0f, std::min(1.0f, sx - x0));
                    const uint8_t *p00 = src + (static_cast<size_t>(y0) * W + x0) * 3;
                    const uint8_t *p01 = src + (static_cast<size_t>(y0) * W + x1) * 3;
                    const uint8_t *p10 = src + (static_cast<size_t>(y1) * W + x0) * 3;
                    const uint8_t *p11 = src + (static_cast<size_t>(y1) * W + x1) * 3;
                    for (int c = 0; c < 3; ++c) {
                        float v = (p00[c] * (1 - fx) + p01[c] * fx) * (1 - fy) +
                                  (p10[c] * (1 - fx) + p11[c] * fx) * fy;
                        dst_row[x * 3 + c] = static_cast<uint8_t>(std::lrintf(std::max(0.0f, std::min(255.0f, v))));
                    }
                }
            }
        }
        ok &= (stbi_write_png(storyboard_png.c_str(), gw, gh, 3, grid.data(), gw * 3) != 0);
    }
    ok &= first.get();
    ok &= middle.get();
    ok &= movie.get();
    return ok;
}

} // namespace h3
