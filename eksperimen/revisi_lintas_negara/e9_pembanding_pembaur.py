"""
PEMBANDING PEMBAUR (Progres 12): seberapa jauh TB / asal dataset bisa ditebak TANPA isi batuk.

    python eksperimen/revisi_lintas_negara/e9_pembanding_pembaur.py

Tiga baris hasil -> hasil/csv/progres12_pembanding_pembaur.csv (kolom pembanding, dataset, n_pasien, auc):
  - tebak kohort (tbscreen): skor pasien = proporsi TB di kohort TBscreen pasien itu (kohort C tanpa TB).
  - tebak klinik (zambia)  : skor pasien = proporsi TB di klinik Zambia pasien itu.
  - tebak asal dataset (gabungan): HGB menebak "Zambia vs Kenya" dari fitur audio, CV 5-fold per pasien.

Cara membaca:
  - Pasien sama persis dengan model audio (pemuat dan argumen sama dengan e1_lintas_negara, cache fitur dipakai ulang):
    TBscreen = 123 pasien yang punya wav (bukan 149 pasien di e0_baseline_tbscreen), Zambia = 364 pasien.
  - Pembanding kohort/klinik dihitung in-sample dan sengaja sederhana: AUC model audio harus jelas di atas angka ini.
  - AUC asal dataset ~1,0 berarti fitur membawa jejak perangkat/lokasi; hasil gabungan dua dataset harus dibaca hati-hati.
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # akar proyek
from evaluasi.auc import auc
from evaluasi.pembanding import auc_tebak_kelompok
from evaluasi.skor_pasien import skor_pasien
from konfigurasi.jalur import HASIL_CSV
from pelatihan.cv_oof import cv_oof
from pemuat_data.tbscreen import muat_tbscreen
from pemuat_data.zambia import muat_zambia
from praproses_audio.konstanta import VERSI_PRAPROSES

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lipatan", type=int, default=5)
    ap.add_argument("--pekerja", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--ambang-db", type=float, default=12.0)
    a = ap.parse_args()
    # argumen sama dengan e1_lintas_negara -> cache fitur yang sama
    a.batas_file, a.segarkan, a.contoh, a.contoh_per_grup = 0, False, False, 5

    Xz, mz = muat_zambia(a)
    Xt, mt = muat_tbscreen(a)

    hasil = []
    a_t, n_t = auc_tebak_kelompok(mt["grup"].values, mt["kohort"].values, mt["y"].values)
    hasil.append(dict(pembanding="tebak kohort", dataset="tbscreen", n_pasien=n_t, auc=a_t))
    a_z, n_z = auc_tebak_kelompok(mz["grup"].values, mz["kohort"].values, mz["y"].values)
    hasil.append(dict(pembanding="tebak klinik", dataset="zambia", n_pasien=n_z, auc=a_z))

    X = np.vstack([Xt, Xz])
    g = np.concatenate([mt["grup"].values, mz["grup"].values])
    asal = np.array([x.startswith("ZAM_") for x in g]).astype(int)
    oof = cv_oof(X, asal, g, a.lipatan)
    sd = skor_pasien(g, asal, oof)
    hasil.append(dict(pembanding="tebak asal dataset", dataset="gabungan", n_pasien=len(sd), auc=auc(sd["y"], sd["p"])))

    d = pd.DataFrame(hasil)
    print(d.to_string(index=False))
    os.makedirs(HASIL_CSV, exist_ok=True)
    out = os.path.join(HASIL_CSV, "progres12_pembanding_pembaur.csv")
    d["versi_praproses"] = VERSI_PRAPROSES
    d.to_csv(out, index=False)
    print(f"\nTersimpan: {out}")


if __name__ == "__main__":
    main()
