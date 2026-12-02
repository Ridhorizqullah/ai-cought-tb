"""MFCC + delta, dihitung dari log-mel 64 pita yang sama (supaya perbandingan MFCC vs Mel adil)."""
import numpy as np

from konfigurasi.config import N_MFCC


def dct_matriks(n_mel=64, n_mfcc=N_MFCC):
    """DCT-II ortonormal (n_mfcc, n_mel)."""
    n = np.arange(n_mel)
    D = np.cos(np.pi / n_mel * (n + 0.5)[None, :] * np.arange(n_mfcc)[:, None]) * np.sqrt(2.0 / n_mel)
    D[0] /= np.sqrt(2.0)
    return D.astype(np.float32)


def delta(F, lebar=2):
    """Turunan waktu (regresi), sumbu terakhir = waktu. Tepi diperpanjang dengan nilai tepi."""
    P = np.pad(F, [(0, 0)] * (F.ndim - 1) + [(lebar, lebar)], mode="edge")
    T = F.shape[-1]
    pembilang = sum(n * (P[..., lebar + n:lebar + n + T] - P[..., lebar - n:lebar - n + T]) for n in range(1, lebar + 1))
    return pembilang / (2 * sum(n * n for n in range(1, lebar + 1)))


def mfcc_delta(L, n_mfcc=N_MFCC):
    """L: log-mel (..., 64, T) -> (..., 2*n_mfcc, T): MFCC lalu delta-nya."""
    c = np.einsum("mf,...ft->...mt", dct_matriks(L.shape[-2], n_mfcc), np.asarray(L, np.float32))
    return np.concatenate([c, delta(c)], axis=-2).astype(np.float32)
