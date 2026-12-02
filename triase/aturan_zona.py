"""Aturan 3 zona (Hijau / Kuning / Merah) dengan target sensitivitas >= 0,90."""
from dataclasses import dataclass

import numpy as np

from konfigurasi.config import PENAFIAN, TARGET_SENS, TARGET_SPES, TEKS_ZONA


@dataclass
class AturanZona:
    t_hijau: float            # skor < t_hijau -> Hijau
    t_merah: float            # skor >= t_merah -> Merah
    u_maks: float = np.inf    # ketidakpastian di atas ini -> Kuning
    min_klip: int = 5         # klip batuk kurang dari ini -> Kuning (ulangi rekaman)


def cari_ambang(p, y, target_sens=TARGET_SENS, target_spes=TARGET_SPES, u=None, kuantil_u=0.95, min_klip=5):
    """Ambang dari data kalibrasi (skor terkalibrasi p, label y).

    t_hijau: terbesar yang masih menjaring >= target_sens pasien TB (skor >= t_hijau = dirujuk).
    t_merah: persentil target_spes skor non-TB, jadi paling banyak (1 - target_spes) non-TB berada di Merah.
    """
    p, y = np.asarray(p, float), np.asarray(y)
    pos = np.sort(p[y == 1])
    t_hijau = float(pos[int(np.floor((1 - target_sens) * len(pos)))])
    t_merah = max(float(np.quantile(p[y == 0], target_spes)), t_hijau)
    u_maks = float(np.quantile(np.asarray(u, float)[np.isfinite(u)], kuantil_u)) if u is not None else np.inf
    return AturanZona(t_hijau, t_merah, u_maks, min_klip)


def tentukan_zona(p, u, n_klip, aturan):
    """Satu pasien -> 'hijau' | 'kuning' | 'merah'.

    Aturan klinis aman:
    1. Jika klip < min_klip atau skor kosong -> 'kuning' (ulangi rekaman).
    2. Jika p >= t_merah -> SELALU 'merah' (pasien risiko tinggi tidak boleh tertunda rujukan karena u > u_maks).
    3. Jika u > u_maks (untuk p < t_merah) -> 'kuning' (jangan loloskan ke hijau bila ragu).
    """
    if n_klip < aturan.min_klip or p is None or not np.isfinite(p):
        return "kuning"
    if p >= aturan.t_merah:
        return "merah"
    if u > aturan.u_maks:
        return "kuning"
    return "hijau" if p < aturan.t_hijau else "kuning"


def ringkas_segmen(rentang_detik):
    """rentang_detik: [(mulai, akhir), ...] dari deteksi_batuk(rentang=True)."""
    r = [[round(float(a), 2), round(float(b), 2)] for a, b in rentang_detik]
    return dict(n_segmen=len(r), total_detik=round(sum(b - a for a, b in r), 2), rentang_detik=r)


def keluaran_triase(p, u, n_klip, aturan, rentang_detik=()):
    """Keluaran alat untuk satu rekaman/pasien (dapat langsung di-JSON-kan)."""
    zona = tentukan_zona(p, u, n_klip, aturan)
    ada = n_klip > 0 and p is not None and np.isfinite(p)
    return dict(skor_persen=round(100 * float(p), 1) if ada else None,
                ketidakpastian_persen=round(100 * float(u), 1) if ada and np.isfinite(u) else None,
                zona=zona, saran=TEKS_ZONA[zona], segmen_batuk=ringkas_segmen(rentang_detik), penafian=PENAFIAN)
