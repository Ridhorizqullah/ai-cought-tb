"""
SKRIP 1 - Baseline deteksi TB dari DATASET UTAMA (TBscreen, Kenya).
Fitur siap pakai dari dataset: mel-spectrogram + VGGish (semua 149 pasien).

    python eksperimen/e0_baseline_tbscreen.py                 # batuk passive, CV 5-fold per pasien
    python eksperimen/e0_baseline_tbscreen.py --jenis forced  # batuk forced (hanya 50 pasien, hasil tidak stabil)
    python eksperimen/e0_baseline_tbscreen.py --acak          # uji sanity: label pasien diacak, AUC harus ~0.5
    python eksperimen/e0_baseline_tbscreen.py --segarkan      # muat ulang fitur dari disk (abaikan cache)

Prinsip akurasi:
  - split SELALU per pasien (subject), tidak pernah per klip -> tidak ada kebocoran data
  - metrik di level klip DAN level pasien (rata-rata probabilitas semua batuk pasien)
  - AUC level pasien dilengkapi interval kepercayaan 95% (bootstrap atas pasien)
  - AUC per perangkat dihitung dari prediksi out-of-fold (bukan latih/uji lintas perangkat,
    karena pasien yang sama direkam di semua perangkat -> itu akan bocor)
  - pembanding "kohort saja": kohort C hanya berisi non-TB, jadi tebakan dari kohort pun sudah
    menghasilkan AUC tinggi. AUC model harus dibaca dengan pembanding ini.
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # akar proyek
from evaluasi.auc import auc
from evaluasi.auc_ci import auc_ci
from evaluasi.sens_spes import sens_spes
from evaluasi.skor_pasien import skor_pasien
from pelatihan.cv_oof import cv_oof
from pemuat_data.tbscreen import muat

warnings.filterwarnings("ignore")


def lapor(df, y, p, judul):
    s = skor_pasien(df["subject"], y, p)
    print(f"{judul:28s} AUC klip={auc(y, p):.3f}  AUC pasien={auc(s['y'], s['p']):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jenis", choices=["passive", "forced"], default="passive")
    ap.add_argument("--lipatan", type=int, default=5)
    ap.add_argument("--segarkan", action="store_true", help="abaikan cache, muat ulang fitur dari disk")
    ap.add_argument("--acak", action="store_true", help="acak label per pasien (uji sanity, AUC ~0.5)")
    a = ap.parse_args()

    X, y, df = muat(a.jenis, segarkan=a.segarkan)
    if len(df) == 0:
        sys.exit("Belum ada fitur yang terunduh. Tunggu unduhan selesai.")

    if a.acak:
        lab = df.groupby("subject")["Label"].first()
        acak = pd.Series(np.random.default_rng(0).permutation(lab.values), index=lab.index)
        y = (df["subject"].map(acak) == "TB").astype(int).values
        print(">>> MODE ACAK: label TB diacak per pasien. AUC yang wajar adalah ~0.5.")

    # --- CV per pasien ---
    k = [0]
    def per_lipatan(te, p):
        k[0] += 1
        lapor(df.iloc[te], y[te], p, f"lipatan {k[0]}")
    oof = cv_oof(X, y, df["subject"].values, a.lipatan, per_lipatan)
    print("-" * 70)
    lapor(df, y, oof, "GABUNGAN (out-of-fold)")

    s = skor_pasien(df["subject"], y, oof)
    _, lo, hi = auc_ci(s["y"], s["p"])
    sens, spes = sens_spes(s)
    print(f"AUC pasien 95% CI      : {lo:.3f} - {hi:.3f}  ({len(s)} pasien: "
          f"{int(s['y'].sum())} TB, {int((1 - s['y']).sum())} non-TB)")
    print(f"Pasien (ambang 0.5)    : sensitivitas={sens:.3f}  spesifisitas={spes:.3f}")

    # --- AUC per perangkat (dari prediksi out-of-fold) ---
    print("-" * 70)
    print("AUC per perangkat (prediksi out-of-fold, bukan latih/uji lintas perangkat):")
    for dev in sorted(df["device"].dropna().unique()):
        mk = (df["device"] == dev).values
        sp = skor_pasien(df.loc[mk, "subject"], y[mk], oof[mk])
        print(f"  {dev:8s} klip={mk.sum():6,}  AUC klip={auc(y[mk], oof[mk]):.3f}  "
              f"AUC pasien={auc(sp['y'], sp['p']):.3f}")

    # --- pembanding: tebak dari kohort saja (tanpa audio) ---
    if "cohort" in df and df["cohort"].nunique() > 1:
        print("-" * 70)
        kohort = df.groupby("subject")["cohort"].first()
        kh = kohort.reindex(s.index)
        skor = kh.map(s["y"].groupby(kh).mean())      # skor = proporsi TB di kohort pasien itu
        print("Kohort per kelas (pasien):")
        print(pd.crosstab(kh, s["y"].map({1: "TB", 0: "non-TB"})).to_string())
        print(f"Pembanding 'tebak dari kohort saja' -> AUC pasien={auc(s['y'], skor):.3f} "
              "(tanpa mendengar audio; bandingkan dengan AUC model di atas)")
        print("Catatan: uji latih-di-satu-kohort dihapus karena kohort C tidak punya TB sama sekali.")


if __name__ == "__main__":
    main()
