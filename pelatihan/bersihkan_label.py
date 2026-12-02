"""Pembersihan noisy label -- HANYA untuk data latih tiap lipatan (data uji selalu memakai label asli).

Dua sumber kecurigaan label di Zambia:
  1. Klinis (type_tb / hasil lab): pasien 'clinical dx' berlabel negatif (ground_truth_tb hanya menghitung TB terkonfirmasi
     bakteriologis), dan pasien berlabel positif yang kulturnya 'no tb'.
  2. Confident learning (Northcutt dkk., 2021) pada skor pasien out-of-fold DI DALAM data latih.
Kolom type_tb/hasil lab dipakai di sini hanya untuk MEMBERSIHKAN label latih, tidak pernah sebagai fitur model.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from pelatihan.model import model


def tandai_klinis(meta):
    """meta: baris per pasien (indeks 'ZAM_<barcode>'). Mengembalikan DataFrame bool: dx_klinis_neg, lab_tak_cocok_pos."""
    dx = meta["type_tb"].fillna("").str.strip().str.lower() == "clinical dx"
    pos = meta["ground_truth_tb"].fillna("").str.strip().str.lower() == "pos"
    kultur_neg = meta["culture_results"].fillna("").str.strip().str.lower().isin(["no tb", "ntm"])
    return pd.DataFrame({"dx_klinis_neg": dx & ~pos, "lab_tak_cocok_pos": pos & kultur_neg}, index=meta.index)


def bersihkan_klinis(tr, y, g, tanda, strategi="buang"):
    """strategi 'buang': klip pasien mencurigakan dibuang dari data latih.
    'balik': pasien 'clinical dx' berlabel negatif diganti positif (diduga TB tak terkonfirmasi); yang lain tetap dibuang.
    Mengembalikan (tr_baru, y_latih); y_latih salinan penuh y dengan perubahan hanya pada indeks di tr.
    """
    t = tanda.reindex(g[tr]).fillna(False)
    dx, tak_cocok = t["dx_klinis_neg"].values, t["lab_tak_cocok_pos"].values
    y_latih = y.copy()
    if strategi == "balik":
        y_latih[tr[dx]] = 1
        simpan = ~tak_cocok
    else:
        simpan = ~(dx | tak_cocok)
    return tr[simpan], y_latih


def pasien_berisiko_cl(skor_oof, y_pasien, maks_frac=0.2):
    """Confident learning biner pada skor pasien. Mengembalikan mask bool: pasien yang labelnya diduga salah.

    Ambang per kelas = rata-rata P(kelas) pada pasien berlabel kelas itu; pasien dicurigai bila P(kelas lain)
    melewati ambang kelas lain. Paling banyak `maks_frac` pasien (margin terbesar) yang ditandai.
    """
    p1, y = np.asarray(skor_oof, float), np.asarray(y_pasien)
    t1, t0 = p1[y == 1].mean(), (1 - p1)[y == 0].mean()
    margin = np.where(y == 0, p1 - t1, (1 - p1) - t0)             # > 0: skor lebih mirip kelas lawan
    curiga = margin > 0
    batas = int(np.floor(maks_frac * len(y)))
    if curiga.sum() > batas:
        ambang = np.sort(margin)[::-1][batas - 1] if batas > 0 else np.inf
        curiga &= margin >= ambang
    return curiga


def bersihkan_cl(tr, X_stat, y, g, k=5, maks_frac=0.2, seed=0):
    """Confident learning di data latih: HistGradientBoosting pada fitur statistik, skor pasien out-of-fold (CV per pasien
    di dalam data latih), lalu buang klip pasien yang dicurigai. Mengembalikan (tr_baru, y_latih=y)."""
    gt, yt = g[tr], y[tr]
    oof = np.full(len(tr), np.nan)
    for a, b in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(tr)), yt, gt):
        oof[b] = model().fit(X_stat[tr[a]], yt[a]).predict_proba(X_stat[tr[b]])[:, 1]
    d = pd.DataFrame({"g": gt, "y": yt, "p": oof}).groupby("g").agg(y=("y", "first"), p=("p", "mean"))
    curiga = pd.Series(pasien_berisiko_cl(d["p"].values, d["y"].values, maks_frac), index=d.index)
    return tr[~curiga.reindex(gt).values], y
