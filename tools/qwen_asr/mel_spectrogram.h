#pragma once

#include <string>
#include <vector>

// Whisper-style mel spectrogram extraction for Qwen3-ASR
// Parameters: sr=16000, n_fft=400, hop_length=160, n_mels=128
//
// Normalization follows WhisperFeatureExtractor:
//   log_spec = log10(max(mel, 1e-10))
//   log_spec = max(log_spec, max(log_spec) - 8.0)
//   log_spec = (log_spec + 4.0) / 4.0
//
// Optimized path:
//   - Cached kiss_fftr_cfg (allocated once, reused across calls)
//   - Sparse non-zero mel filterbank index (~64x fewer MACs, bit-exact)
//   - ARM64 NEON vectorized windowing, power spectrum, and normalization

class MelSpectrogram {
public:
    MelSpectrogram(int sample_rate = 16000, int n_fft = 400,
                   int hop_length = 160, int n_mels = 128);
    ~MelSpectrogram();

    MelSpectrogram(const MelSpectrogram &) = delete;
    MelSpectrogram &operator=(const MelSpectrogram &) = delete;

    // Compute mel spectrogram from audio samples
    // audio: PCM float samples (mono, at sample_rate)
    // output: (n_mels, num_frames) in row-major
    // num_frames: output frame count
    // Returns true on success
    bool compute(const std::vector<float> &audio,
                 std::vector<float> &output, int &num_frames);

    // Reference dense implementation retained for CPU parity benchmarking.
    bool compute_dense_ref(const std::vector<float> &audio,
                           std::vector<float> &output, int &num_frames);

    int get_n_mels() const { return n_mels_; }
    int get_sample_rate() const { return sample_rate_; }

    // Load mel filterbank from a numpy .npy file (for exact match with Python)
    bool load_mel_filterbank(const std::string &npy_path);

private:
    struct SparseMelBin {
        int f_start = 0;
        int f_end   = 0;
        int offset  = 0;  // start offset in sparse_weights_
    };

    int sample_rate_;
    int n_fft_;
    int hop_length_;
    int n_mels_;
    std::vector<float> hann_window_;
    std::vector<float> mel_filterbank_; // (n_freqs, n_mels) row-major
    std::vector<SparseMelBin> sparse_bins_;
    std::vector<float> sparse_weights_; // contiguous non-zero weights per bin
    void *fft_cfg_ = nullptr;           // cached kiss_fftr_cfg

    void init_hann_window();
    void init_mel_filterbank();
    void build_sparse_filterbank();
};
