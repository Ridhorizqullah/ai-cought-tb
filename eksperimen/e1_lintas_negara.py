"""
Uji LINTAS NEGARA (Progres 3): latih di satu negara, uji di negara lain.

    python eksperimen/e1_lintas_negara.py

Delapan baris hasil -> hasil/csv/progres3_lintas_negara.csv:
  - kenya -> zambia, zambia -> kenya            (lintas negara)
  - kenya -> kenya, zambia -> zambia (CV 5-fold per pasien; pembanding di dalam dataset)
  masing-masing tanpa standardisasi dan dengan standardisasi per sumber.

Cara membaca:
  - Kenya = TBscreen (123 pasien yang punya wav), Zambia = CIDRZ (364 pasien). Fitur dari cache skrip e0_baseline_gabungan.
  - Fitur bisa menebak negara (AUC ~1,0), jadi model lintas negara belajar dari perbedaan perangkat/prevalensi.
    Standardisasi per sumber menghilangkan perbedaan level rata-rata/skala, bukan perbedaan label.
  - Prevalensi TB berbeda (Kenya ~70%, Zambia ~16%): AUC tidak terpengaruh, tetapi sens/spes pada ambang 0,5 sangat terpengaruh.
  - Standardisasi memakai statistik fitur sumber uji (tanpa label): setara dengan adaptasi domain tanpa label.
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # akar proyek
from evaluasi.auc_ci import auc_ci
from evaluasi.sens_spes import sens_spes
from evaluasi.skor_pasien import skor_pasien
from konfigurasi.jalur import HASIL_CSV
from pelatihan.cv_oof import cv_oof
from pelatihan.model import model
from pelatihan.standardisasi import standardisasi_per_sumber
from pemuat_data.tbscreen import muat_tbscreen
from pemuat_data.zambia import muat_zambia

warnings.filterwarnings("ignore")


def baris(skenario, latih, uji, standar, grup, y, p):
    s = skor_pasien(grup, y, p)
    a, lo, hi = auc_ci(s["y"], s["p"])
    sens, spes = sens_spes(s)
    print(f"{skenario:24s} standardisasi={standar:5s} pasien uji={len(s):3d} (TB={int(s['y'].sum()):3d}) | "
          f"AUC pasien={a:.3f} [{lo:.3f}-{hi:.3f}] | sens={sens:.3f} spes={spes:.3f}")
    return dict(skenario=skenario, latih=latih, uji=uji, standardisasi=standar, n_pasien_uji=len(s),
                n_tb_uji=int(s["y"].sum()), auc=a, ci_bawah=lo, ci_atas=hi, sens=sens, spes=spes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lipatan", type=int, default=5)
    ap.add_argument("--pekerja", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--ambang-db", type=float, default=12.0)
    a = ap.parse_args()
    # muat_* membaca argumen ini; nilai default = cache jalan penuh e0_baseline_gabungan
    a.batas_file, a.segarkan, a.contoh, a.contoh_per_grup = 0, False, False, 5

    Xz, mz = muat_zambia(a)
    Xt, mt = muat_tbscreen(a)
    X = np.vstack([Xt, Xz])
    m = pd.concat([mt, mz], ignore_index=True)
    sumber = np.array(["kenya"] * len(mt) + ["zambia"] * len(mz))
    y, g = m["y"].values, m["grup"].values
    print(f"\nKenya: {mt.grup.nunique()} pasien ({int(mt.groupby('grup').y.first().sum())} TB) | "
          f"Zambia: {mz.grup.nunique()} pasien ({int(mz.groupby('grup').y.first().sum())} TB)\n")

    hasil = []
    for standar in ("tidak", "ya"):
        Z = standardisasi_per_sumber(X, sumber) if standar == "ya" else X
        for latih, uji in (("kenya", "zambia"), ("zambia", "kenya")):
            tr, te = sumber == latih, sumber == uji
            p = model().fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
            hasil.append(baris(f"{latih} -> {uji}", latih, uji, standar, g[te], y[te], p))
        for nama in ("kenya", "zambia"):
            mk = sumber == nama
            oof = cv_oof(Z[mk], y[mk], g[mk], a.lipatan)
            hasil.append(baris(f"{nama} -> {nama} (CV)", nama, nama, standar, g[mk], y[mk], oof))

    os.makedirs(HASIL_CSV, exist_ok=True)
    out = os.path.join(HASIL_CSV, "progres3_lintas_negara.csv")
    pd.DataFrame(hasil).to_csv(out, index=False)
    print(f"\nTersimpan: {out}")


if __name__ == "__main__":
    main()
