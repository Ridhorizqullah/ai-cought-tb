"""Deteksi batuk berbasis energi pada rekaman panjang."""
import numpy as np
from scipy.signal import butter, sosfilt

from praproses_audio.konstanta import CREST_MIN, GAP, HOP, HPF_HZ, MAKS_SEG, MIN_SEG, PAD, RENTANG_DB, SR, WIN


def _runs(b):
    d = np.diff(np.concatenate([[0], b.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))     # (mulai, selesai-eksklusif)


def deteksi_batuk(x, ambang_db=12.0, rentang=False):
    """Mengembalikan (daftar potongan <=1 detik, statistik).

    Energi per frame (dB) dibandingkan dengan lantai derau (persentil 10) + ambang_db.
    Bagian aktif berdekatan digabung, lalu dipotong per 1 detik (seperti TBscreen).
    Ini deteksi sederhana: bisa menangkap suara non-batuk (bicara, benturan). Cek lewat --contoh.

    rentang=True: statistik berisi juga `rentang_detik` = [(mulai, akhir), ...] tiap klip (untuk ringkasan di aplikasi).
    """
    st = dict(n_segmen=0, n_pendek=0, n_panjang=0, n_klip=0)
    if len(x) < 4 * WIN:
        return [], st
    y = sosfilt(butter(4, HPF_HZ, "highpass", fs=SR, output="sos"), x)
    c = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
    mulai = np.arange(0, len(y) - WIN, HOP)
    db = 10 * np.log10((c[mulai + WIN] - c[mulai]) / WIN + 1e-12)
    ambang = max(np.percentile(db, 10) + ambang_db, np.percentile(db, 99.5) - RENTANG_DB)
    gabung = []
    for s, e in _runs(db > ambang):
        if gabung and s - gabung[-1][1] < GAP:
            gabung[-1] = (gabung[-1][0], e)
        else:
            gabung.append((s, e))
    klip, rg, kandidat = [], [], []
    for s, e in gabung:
        a, b = max(0, s * HOP - PAD), min(len(x), e * HOP + WIN + PAD)
        st["n_segmen"] += 1
        if b - a < MIN_SEG:
            st["n_pendek"] += 1
        elif b - a > MAKS_SEG:
            st["n_panjang"] += 1
        else:
            for i in range(a, b, SR):
                potong = x[i:min(i + SR, b)]
                if len(potong) >= int(0.3 * SR) or i == a:
                    rms = float(np.sqrt(np.mean(potong.astype(np.float64) ** 2)) + 1e-12)
                    crest = float(np.abs(potong).max() / rms)
                    r_tup = (i / SR, min(i + SR, b) / SR)
                    kandidat.append((crest, potong, r_tup))
                    if crest >= CREST_MIN:            # saring suara stasioner/bicara (crest rendah) tanpa membuang batuk impulsif
                        klip.append(potong)
                        rg.append(r_tup)
    if not klip and kandidat:                   # jamin tidak ada pasien terbuang jika semua klip di bawah ambang crest
        _, p_best, r_best = max(kandidat, key=lambda t: t[0])
        klip, rg = [p_best], [r_best]
    st["n_klip"] = len(klip)
    if rentang:
        st["rentang_detik"] = rg
    return klip, st
