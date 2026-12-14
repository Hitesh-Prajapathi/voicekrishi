// Exact ESP32 log-mel feature extractor matching scripts/kws_features.py.
#pragma once
#include <math.h>
#include <stdint.h>

namespace voicekrishi {

constexpr int kNfft = 512;
constexpr int kBins = kNfft / 2 + 1;  // 257
constexpr float kFminHz = 80.0f;
constexpr float kFmaxHz = 7600.0f;
constexpr float kPeakGate = 1200.0f;
constexpr float kMaxGainOverFull = 10.0f;
constexpr float kLogEps = 1e-6f;

struct MelExtractor {
  float hann[kNfft];
  int mel_left[40];
  int mel_center[40];
  int mel_right[40];
  bool initialized = false;

  static inline float hzToMel(float hz) {
    return 2595.0f * log10f(1.0f + hz / 700.0f);
  }
  static inline float melToHz(float mel) {
    return 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f);
  }

  void init(int sample_rate, int n_mels) {
    if (initialized) return;
    for (int n = 0; n < kNfft; ++n) {
      hann[n] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * n / (float)kNfft));
    }
    int bins[42];
    float m0 = hzToMel(kFminHz);
    float m1 = hzToMel(kFmaxHz);
    for (int i = 0; i < n_mels + 2; ++i) {
      float m = m0 + (m1 - m0) * (float)i / (float)(n_mels + 1);
      float hz = melToHz(m);
      bins[i] = (int)floorf((float)(kNfft + 1) * hz / (float)sample_rate);
    }
    for (int m = 1; m <= n_mels; ++m) {
      int l = bins[m - 1];
      int c = bins[m];
      int r = bins[m + 1];
      if (c <= l) c = l + 1;
      if (r <= c) r = c + 1;
      mel_left[m - 1] = l;
      mel_center[m - 1] = c;
      mel_right[m - 1] = r;
    }
    initialized = true;
  }

  // In-place iterative radix-2 Cooley-Tukey FFT (N = 512)
  static void fft512(float* real, float* imag) {
    int j = 0;
    for (int i = 0; i < kNfft; ++i) {
      if (i < j) {
        float tr = real[i]; real[i] = real[j]; real[j] = tr;
        float ti = imag[i]; imag[i] = imag[j]; imag[j] = ti;
      }
      int m = kNfft >> 1;
      while (m >= 1 && j >= m) {
        j -= m;
        m >>= 1;
      }
      j += m;
    }
    for (int len = 2; len <= kNfft; len <<= 1) {
      float ang = -2.0f * (float)M_PI / (float)len;
      float wlen_r = cosf(ang);
      float wlen_i = sinf(ang);
      for (int i = 0; i < kNfft; i += len) {
        float wr = 1.0f;
        float wi = 0.0f;
        int half = len >> 1;
        for (int k = 0; k < half; ++k) {
          int idx1 = i + k;
          int idx2 = idx1 + half;
          float ur = real[idx1];
          float ui = imag[idx1];
          float vr = real[idx2] * wr - imag[idx2] * wi;
          float vi = real[idx2] * wi + imag[idx2] * wr;
          real[idx1] = ur + vr;
          imag[idx1] = ui + vi;
          real[idx2] = ur - vr;
          imag[idx2] = ui - vi;
          float next_wr = wr * wlen_r - wi * wlen_i;
          wi = wr * wlen_i + wi * wlen_r;
          wr = next_wr;
        }
      }
    }
  }

  void extractInt8(const int16_t* pcm, int num_samples, int hop, int n_frames, int n_mels,
                   float feat_mean, float feat_std, float in_scale, int in_zp,
                   int8_t* out_int8) {
    init(16000, n_mels);
    int32_t peak = 0;
    for (int i = 0; i < num_samples; ++i) {
      int32_t v = pcm[i] < 0 ? -(int32_t)pcm[i] : (int32_t)pcm[i];
      if (v > peak) peak = v;
    }
    float scale = 1.0f / 32768.0f;
    if ((float)peak >= kPeakGate) {
      float capped = kMaxGainOverFull / 32768.0f;
      float target = 0.8f / (float)peak;
      scale = (target < capped) ? target : capped;
    }

    float real[kNfft];
    float imag[kNfft];
    float power[kBins];

    for (int f = 0; f < n_frames; ++f) {
      int start = f * hop;
      for (int n = 0; n < kNfft; ++n) {
        float s = (start + n < num_samples) ? (float)pcm[start + n] * scale : 0.0f;
        real[n] = s * hann[n];
        imag[n] = 0.0f;
      }
      fft512(real, imag);
      for (int k = 0; k < kBins; ++k) {
        power[k] = real[k] * real[k] + imag[k] * imag[k];
      }
      for (int m = 0; m < n_mels; ++m) {
        int l = mel_left[m];
        int c = mel_center[m];
        int r = mel_right[m];
        float acc = 0.0f;
        int k0 = l < 0 ? 0 : l;
        int k1 = c > kBins ? kBins : c;
        for (int k = k0; k < k1; ++k) {
          acc += power[k] * ((float)(k - l) / (float)(c - l));
        }
        int k2 = c < 0 ? 0 : c;
        int k3 = r > kBins ? kBins : r;
        for (int k = k2; k < k3; ++k) {
          acc += power[k] * ((float)(r - k) / (float)(r - c));
        }
        float logm = logf(acc > kLogEps ? acc : kLogEps);
        float norm = (logm - feat_mean) / feat_std;
        long q = lrintf(norm / in_scale) + in_zp;
        if (q < -128) q = -128;
        if (q > 127) q = 127;
        out_int8[f * n_mels + m] = (int8_t)q;
      }
    }
  }
};

}  // namespace voicekrishi
