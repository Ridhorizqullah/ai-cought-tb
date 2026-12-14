"""Log-mel spectrogram 64 pita (100-8000 Hz)."""
import numpy as np

from praproses_audio.konstanta import F_MAKS, F_MIN, HOP, N_FFT, N_MEL, SR, WIN


def _filterbank():
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(hz2mel(F_MIN), hz2mel(F_MAKS), N_MEL + 2))
    f = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    fb = np.zeros((N_MEL, len(f)))
    for i in range(N_MEL):
        l, c, r = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.maximum(0, np.minimum((f - l) / (c - l), (r - f) / (r - c)))
    return fb


FB = _filterbank()
HANN = np.hanning(WIN).astype(np.float32)


def logmel(x):
    """x: audio mono 16 kHz -> log-mel (64, T)."""
    if len(x) < WIN:
        x = np.pad(x, (0, WIN - len(x)))
    n = 1 + (len(x) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    P = np.abs(np.fft.rfft(x[idx] * HANN, N_FFT, axis=1)) ** 2
    return (10 * np.log10(P @ FB.T + 1e-10)).T
