"""Ketidakpastian skor pasien."""
import numpy as np


def dari_klip(p_sd, n_klip):
    """Galat baku rata-rata skor atas klip batuk: sebaran antar klip / akar jumlah klip. 0 klip -> tak hingga."""
    p_sd, n = np.asarray(p_sd, float), np.asarray(n_klip, float)
    return np.where(n > 0, p_sd / np.sqrt(np.maximum(n, 1)), np.inf)


def dari_ensemble(P):
    """P: (n_model, n_pasien) skor dari model-model lipatan -> simpangan baku antar model (dipakai saat aplikasi
    menjalankan kelima model; pada evaluasi dalam-dataset hanya satu model yang belum melihat pasien, jadi tak dipakai)."""
    return np.asarray(P, float).std(0)
