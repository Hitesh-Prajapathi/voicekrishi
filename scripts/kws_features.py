"""Shared audio windowing and 49x40 log-mel feature extraction for VoiceKrishi."""
from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
N_FFT = 512
N_MELS = 40
N_FRAMES = 49
FMIN_HZ = 80.0
FMAX_HZ = 7600.0
LOG_EPS = 1e-6
PEAK_GATE = 1200.0  # Below this (~ -29 dBFS), do not boost ambient rustle/noise
MAX_GAIN_OVER_FULL = 10.0  # Cap amplification so soft non-speech isn't boosted to shouting level

CMD_SAMPLES = 32000  # 2.0 s window for START / STOP / other
CMD_HOP = 640        # 40 ms hop -> 48*640 + 512 = 31232 <= 32000

WAKE_SAMPLES = 19200  # 1.2 s window for "VoiceKrishi" wake word
WAKE_HOP = 384        # 24 ms hop -> 48*384 + 512 = 18944 <= 19200


def load_pcm16(path: str | Path) -> np.ndarray:
    """Load a mono 16 kHz 16-bit PCM WAV as float32 samples in [-32768, 32767]."""
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getsampwidth(), w.getnchannels()) != (SAMPLE_RATE, 2, 1):
            raise ValueError(f"{path}: expected mono 16kHz 16-bit WAV")
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32)


def extract_active_window(pcm: np.ndarray, target_len: int) -> np.ndarray:
    """Select the target_len slice with maximum speech energy, zero-padding if shorter."""
    n = len(pcm)
    if n == target_len:
        return pcm.copy()
    if n < target_len:
        out = np.zeros(target_len, dtype=np.float32)
        start = (target_len - n) // 2
        out[start : start + n] = pcm
        return out
    # Sliding 20 ms block energy to find highest-energy target_len span in 10 ms steps
    step = 160
    sq = pcm.astype(np.float64) ** 2
    cs = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(0, n - target_len + 1, step)
    energies = cs[starts + target_len] - cs[starts]
    best = int(starts[int(np.argmax(energies))])
    return pcm[best : best + target_len].copy()


def normalize_pcm(pcm: np.ndarray) -> np.ndarray:
    """Scale int16-range float PCM to [-1, 1] with gated, capped gain."""
    peak = float(np.max(np.abs(pcm))) if len(pcm) else 0.0
    if peak >= PEAK_GATE:
        scale = min(0.8 / peak, MAX_GAIN_OVER_FULL / 32768.0)
        return (pcm * scale).astype(np.float32)
    return (pcm / 32768.0).astype(np.float32)


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def build_mel_filterbank() -> np.ndarray:
    """Return (40, 257) triangular mel filterbank matrix matching ESP32 C++ implementation."""
    mels = np.linspace(hz_to_mel(FMIN_HZ), hz_to_mel(FMAX_HZ), N_MELS + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((N_FFT + 1) * hz / SAMPLE_RATE).astype(int)
    fb = np.zeros((N_MELS, N_FFT // 2 + 1), dtype=np.float32)
    for m in range(1, N_MELS + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for k in range(max(0, left), min(N_FFT // 2 + 1, center)):
            fb[m - 1, k] = (k - left) / (center - left)
        for k in range(max(0, center), min(N_FFT // 2 + 1, right)):
            fb[m - 1, k] = (right - k) / (right - center)
    return fb


_HANN = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(N_FFT) / N_FFT))).astype(np.float32)
_MEL_FB = build_mel_filterbank()


def compute_log_mel(pcm: np.ndarray, target_len: int, hop: int) -> np.ndarray:
    """Compute unnormalized (49, 40) log-mel spectrogram from int16-scale PCM."""
    win_pcm = normalize_pcm(extract_active_window(pcm, target_len))
    frames = np.lib.stride_tricks.sliding_window_view(win_pcm, N_FFT)[::hop][:N_FRAMES]
    spec = np.fft.rfft(frames * _HANN, n=N_FFT, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel = power @ _MEL_FB.T
    return np.log(np.maximum(mel, LOG_EPS)).astype(np.float32)
