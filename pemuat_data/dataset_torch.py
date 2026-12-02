"""Dataset torch: klip log-mel (64, T) -> log-mel atau MFCC+delta, 100 frame, terstandardisasi per baris fitur."""
import numpy as np
import torch
from torch.utils.data import Dataset

from konfigurasi.config import N_FRAME
from praproses_audio.fitur_mfcc import mfcc_delta


def potong_atau_pad(x, n_frame=N_FRAME):
    """Sumbu terakhir (waktu) dipotong atau di-pad nol sampai n_frame."""
    T = x.shape[-1]
    if T >= n_frame:
        return x[..., :n_frame]
    return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, n_frame - T)])


def ubah_fitur(L, jenis):
    """L: (B, 64, T) log-mel -> (B, F, 100). jenis: 'mel' (F=64) atau 'mfcc' (F=40: 20 MFCC + 20 delta)."""
    L = potong_atau_pad(np.asarray(L, np.float32))
    return L if jenis == "mel" else mfcc_delta(L)


def hitung_statistik(X, idx, jenis, maks=3000, seed=0):
    """Rata-rata dan simpangan baku per baris fitur, dari sampel klip latih. Bentuk (F, 1)."""
    pilih = np.random.default_rng(seed).permutation(idx)[:maks]
    Z = ubah_fitur(X[np.sort(pilih)], jenis)
    return Z.mean((0, 2))[:, None], Z.std((0, 2))[:, None] + 1e-6


class KlipDataset(Dataset):
    """Klip -> tensor [1, F, 100]. `ambil(idx)` mengambil satu batch sekaligus (jauh lebih cepat daripada per item)."""

    def __init__(self, X, y, jenis, mu, sd):
        self.X, self.y, self.jenis, self.mu, self.sd = X, y, jenis, mu, sd

    def __len__(self):
        return len(self.y)

    def ambil(self, idx):
        idx = np.asarray(idx)
        z = (ubah_fitur(self.X[idx], self.jenis) - self.mu) / self.sd
        return torch.from_numpy(z.astype(np.float32)).unsqueeze(1), torch.from_numpy(self.y[idx].astype(np.float32))

    def __getitem__(self, i):
        x, y = self.ambil(np.array([i]))
        return x[0], y[0]
