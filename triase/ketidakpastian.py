"""Ketidakpastian skor pasien (klip, ensemble, dan level keputusan / Conformal Prediction)."""
import numpy as np


def dari_klip(p_sd, n_klip):
    """Galat baku rata-rata skor atas klip batuk: sebaran antar klip / akar jumlah klip.

    0 atau 1 klip -> tak hingga (sebaran tidak bisa diukur), jadi pasien itu otomatis masuk Kuning.
    """
    p_sd, n = np.asarray(p_sd, float), np.asarray(n_klip, float)
    return np.where(n > 1, p_sd / np.sqrt(np.maximum(n, 1)), np.inf)


def dari_ensemble(P):
    """P: (n_model, n_pasien) skor dari model-model lipatan -> simpangan baku antar model."""
    return np.asarray(P, float).std(0)


def dari_keputusan(p):
    """Ketidakpastian pada level keputusan akhir (mis. p_fusi terkalibrasi): 1 - |2p - 1| in [0, 1].

    Nilai mendekati 1 saat skor di sekitar 0,5 (paling ragu) dan mendekati 0 saat mendekati 0 atau 1.
    """
    p = np.asarray(p, float)
    return np.where(np.isfinite(p), 1.0 - np.abs(2.0 * np.clip(p, 0.0, 1.0) - 1.0), np.inf)


def conformal_ambang(p_cal, y_cal, alpha=0.10):
    """Split Conformal Prediction (Kafentzis & Selisios, 2026) pada probabilitas terkalibrasi.

    Mengembalikan (t_hijau_cp, t_merah_cp): skor di antaranya termasuk prediction set {0, 1} (ragu/Kuning)
    dengan jaminan tingkat kesalahan marjinal <= alpha pada data kalibrasi yang exchangeable.
    """
    p_cal, y_cal = np.asarray(p_cal, float), np.asarray(y_cal, int)
    s = np.where(y_cal == 1, 1.0 - p_cal, p_cal)
    n = len(s)
    q = float(np.quantile(s, min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)))
    t_bawah = float(np.clip(1.0 - q, 0.0, 1.0))
    t_atas = float(np.clip(q, t_bawah, 1.0))
    return t_bawah, t_atas
