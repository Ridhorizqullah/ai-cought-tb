"""
Fase 1: bukti metodologi di atas cache fitur (--dataset tbscreen|zambia, default tbscreen; baseline HistGradientBoosting, fitur statistik log-mel).

    python eksperimen/e0_bukti_bocor_dan_perangkat.py [--dataset zambia]

  A. Split ACAK per klip (StratifiedKFold) vs split per PASIEN (StratifiedGroupKFold):
     pada split acak, klip pasien yang sama ada di data latih DAN uji (kebocoran) -> AUC menggelembung.
  B. AUC pasien per jenis perangkat (cfg.perangkat), dengan dua cara:
     - 'oof_gabungan'  : latih pada semua perangkat (CV per pasien), AUC dihitung terpisah per perangkat
     - 'dalam_perangkat': latih dan uji hanya pada perangkat itu (CV per pasien di dalam perangkat)
     Pasien yang sama direkam di beberapa perangkat, jadi TIDAK ada uji latih-di-A-uji-di-B (itu bocor).
Keluaran: hasil/csv/progres1_bocor_dan_perangkat.csv (baris per dataset; dataset lain dipertahankan)
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # akar proyek
from evaluasi.auc_ci import auc_ci
from evaluasi.sens_spes import sens_spes
from evaluasi.simpan_hasil import simpan_per_dataset
from praproses_audio.konstanta import VERSI_PRAPROSES
from evaluasi.skor_pasien import skor_pasien
from konfigurasi.dataset_config import ambil_config
from konfigurasi.jalur import HASIL_CSV
from pelatihan.cv_oof import cv_oof
from pelatihan.model import model

warnings.filterwarnings("ignore")


def oof_acak_klip(X, y, k, seed=0):
    """CV acak per klip -- SENGAJA salah (bocor), hanya untuk pembanding."""
    oof = np.full(len(y), np.nan)
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y):
        oof[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return oof


def baris(nama, kelompok, g, y, p):
    s = skor_pasien(g, y, p)
    a, lo, hi = auc_ci(s["y"], s["p"])
    sens, spes = sens_spes(s)
    ak = float(np.nan) if len(set(y)) < 2 else __import__("sklearn.metrics", fromlist=["x"]).roc_auc_score(y, p)
    print(f"{nama:34s} {kelompok:10s} klip={len(y):6,} pasien={len(s):3d} (TB={int(s['y'].sum()):2d}) | "
          f"AUC klip={ak:.3f}  AUC pasien={a:.3f} [{lo:.3f}-{hi:.3f}] | sens={sens:.3f} spes={spes:.3f}")
    return dict(pengujian=nama, kelompok=kelompok, n_klip=len(y), n_pasien=len(s), n_tb=int(s["y"].sum()),
                auc_klip=ak, auc_pasien=a, ci_bawah=lo, ci_atas=hi, sens=sens, spes=spes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["tbscreen", "zambia"], default="tbscreen")
    ap.add_argument("--lipatan", type=int, default=5)
    ap.add_argument("--ambang-db", type=float, default=12.0)
    a = ap.parse_args()
    cfg = ambil_config(a.dataset)
    X, m = cfg.muat_stat(ambang_db=a.ambang_db)
    y, g = m["y"].values, m["grup"].values
    print(f"{cfg.nama}: {len(m):,} klip, {m.grup.nunique()} pasien\n")

    hasil = []
    print("[A] split acak per klip vs split per pasien")
    oof_k = oof_acak_klip(X, y, a.lipatan)
    hasil.append(baris("A. split ACAK per klip (bocor)", "semua", g, y, oof_k))
    oof_p = cv_oof(X, y, g, a.lipatan)
    hasil.append(baris("A. split per PASIEN (benar)", "semua", g, y, oof_p))
    print(f"   -> selisih AUC pasien (acak - per pasien) = {hasil[0]['auc_pasien'] - hasil[1]['auc_pasien']:+.3f}")

    print("\n[B] AUC pasien per perangkat")
    for dev in cfg.perangkat:
        mk = (m["perangkat"] == dev).values
        if mk.any():
            hasil.append(baris("B. oof_gabungan", dev, g[mk], y[mk], oof_p[mk]))
    for dev in cfg.perangkat:
        mk = (m["perangkat"] == dev).values
        if mk.any() and len(np.unique(y[mk])) > 1:
            oof_d = cv_oof(X[mk], y[mk], g[mk], a.lipatan)
            hasil.append(baris("B. dalam_perangkat", dev, g[mk], y[mk], oof_d))

    os.makedirs(HASIL_CSV, exist_ok=True)
    f = os.path.join(HASIL_CSV, "progres1_bocor_dan_perangkat.csv")
    simpan_per_dataset(pd.DataFrame(hasil), f, a.dataset, versi=VERSI_PRAPROSES)
    print(f"\nTersimpan: {f}")


if __name__ == "__main__":
    main()
