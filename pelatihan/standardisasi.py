"""Standardisasi fitur per sumber data (negara/perangkat)."""
import numpy as np


def standardisasi_per_sumber(X, sumber):
    """Z-score per kolom, dihitung terpisah untuk tiap sumber. Tidak memakai label, jadi tidak membocorkan kelas.

    Kolom konstan di satu sumber hanya dikurangi rata-rata (tidak dibagi nol).
    """
    X, sumber = np.asarray(X, float), np.asarray(sumber)
    Z = np.empty_like(X)
    for s in np.unique(sumber):
        m = sumber == s
        sd = X[m].std(0)
        Z[m] = (X[m] - X[m].mean(0)) / np.where(sd > 1e-9, sd, 1.0)
    return Z


def cmvn_klip(L):
    """Per-clip Cepstral/Spectral Mean-Variance Normalization (z-score per pita frekuensi sepanjang waktu).

    Menghilangkan bias EQ/kanal mikrofon statis per rekaman tanpa butuh statistik batch domain target.
    L: (..., F, T) -> (..., F, T) float32.
    """
    L = np.asarray(L, np.float32)
    sd = L.std(axis=-1, keepdims=True)
    return (L - L.mean(axis=-1, keepdims=True)) / np.where(sd > 1e-6, sd, 1.0)
