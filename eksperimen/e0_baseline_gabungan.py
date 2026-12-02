"""
SKRIP 2 - Baseline GABUNGAN: TBscreen (Kenya) + CIDRZ Zambia, dari AUDIO MENTAH.

Tahap:
  1. Deteksi batuk pada rekaman Zambia (rekaman ~50 detik) -> potongan batuk <= 1 detik
  2. Ekstrak fitur yang SAMA untuk kedua dataset (log-mel 64 pita: mean/std/max/min)
     - TBscreen: hanya klip yang punya .wav (27.343 klip, 123 pasien); 26 pasien tidak punya audio
     - Zambia  : hanya pasien yang punya audio DAN label di metadata (364 pasien)
  3. Baseline per pasien (StratifiedGroupKFold): TBscreen saja, Zambia saja, dan gabungan
  4. Pemeriksaan: seberapa mudah fitur membedakan ASAL DATASET (kalau AUC ~1.0, model gabungan
     bisa "menebak negara", bukan mendengar TB)

Uji lintas-negara (latih Kenya -> uji Zambia dan sebaliknya) BUKAN di skrip ini (Progres 3).

    python eksperimen/e0_baseline_gabungan.py --batas-file 40 --lipatan 2   # uji cepat dulu (beberapa menit)
    python eksperimen/e0_baseline_gabungan.py --ekstrak-saja --contoh       # ekstraksi + simpan contoh batuk
    python eksperimen/e0_baseline_gabungan.py                               # penuh
    python eksperimen/e0_baseline_gabungan.py --segarkan                    # abaikan cache, ekstrak ulang

Ekstraksi audio Zambia membaca +-80 GB: jalan pertama bisa lama. Hasilnya di-cache di .cache_fitur\
sehingga jalan berikutnya cepat. Ubah --ambang-db => pakai cache baru otomatis.
Dengarkan contoh di hasil/contoh_batuk/ (opsi --contoh) untuk memastikan deteksinya benar-benar batuk.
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
from pemuat_data.tbscreen import muat_tbscreen
from pemuat_data.zambia import muat_zambia

warnings.filterwarnings("ignore")


def lapor(judul, grup, y, p, rinci=True):
    s = skor_pasien(grup, y, p)
    _, lo, hi = auc_ci(s["y"], s["p"])
    sens, spes = sens_spes(s)
    print(f"{judul:34s} klip={len(y):6,} pasien={len(s):3d} (TB={int(s['y'].sum())}) | "
          f"AUC klip={auc(y, p):.3f}  AUC pasien={auc(s['y'], s['p']):.3f} [{lo:.3f}-{hi:.3f}]"
          + (f" | sens={sens:.3f} spes={spes:.3f}" if rinci else ""))


def per_perangkat(judul, meta, p):
    for dev in sorted(meta["perangkat"].unique()):
        mk = (meta["perangkat"] == dev).values
        s = skor_pasien(meta.loc[mk, "grup"], meta.loc[mk, "y"], p[mk])
        print(f"    {judul} / {dev:9s} klip={mk.sum():6,} pasien={len(s):3d}  AUC pasien={auc(s['y'], s['p']):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lipatan", type=int, default=5)
    ap.add_argument("--pekerja", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--ambang-db", type=float, default=12.0, help="ambang deteksi batuk di atas lantai derau (dB)")
    ap.add_argument("--segarkan", action="store_true", help="abaikan cache, ekstrak ulang")
    ap.add_argument("--contoh", action="store_true", help="simpan contoh potongan batuk Zambia ke contoh_batuk\\")
    ap.add_argument("--contoh-per-grup", type=int, default=5, help="jumlah file contoh per perangkat x label (dengan --contoh)")
    ap.add_argument("--ekstrak-saja", action="store_true", help="berhenti setelah ekstraksi + ringkasan deteksi")
    ap.add_argument("--batas-file", type=int, default=0, help="uji cepat: pakai sampel acak N file Zambia (TBscreen 10N klip)")
    a = ap.parse_args()

    Xz, mz = muat_zambia(a)
    Xt, mt = muat_tbscreen(a)
    if a.ekstrak_saja:
        return
    print("\n" + "=" * 100)
    print(f"TBscreen (wav): {mt.grup.nunique()} pasien, {len(mt):,} klip | Zambia: {mz.grup.nunique()} pasien, {len(mz):,} klip")

    print("\n[1] BASELINE PER DATASET (CV per pasien; [..] = 95% CI bootstrap atas pasien)")
    oof_t = cv_oof(Xt, mt["y"].values, mt["grup"].values, a.lipatan)
    lapor("TBscreen saja", mt["grup"], mt["y"], oof_t)
    per_perangkat("TBscreen", mt, oof_t)
    oof_z = cv_oof(Xz, mz["y"].values, mz["grup"].values, a.lipatan)
    lapor("Zambia saja", mz["grup"], mz["y"], oof_z)
    per_perangkat("Zambia", mz, oof_z)

    print("\n[2] BASELINE GABUNGAN (CV per pasien atas kedua dataset)")
    X = np.vstack([Xt, Xz])
    m = pd.concat([mt, mz], ignore_index=True)
    y, g = m["y"].values, m["grup"].values
    oof = cv_oof(X, y, g, a.lipatan)
    lapor("Gabungan (semua)", g, y, oof)
    asal = np.array([x.startswith("ZAM_") for x in g])
    lapor("  ...hanya pasien TBscreen", g[~asal], y[~asal], oof[~asal])
    lapor("  ...hanya pasien Zambia", g[asal], y[asal], oof[asal])

    print("\n[3] PEMERIKSAAN ASAL DATASET (bisakah fitur menebak negara?)")
    oof_d = cv_oof(X, asal.astype(int), g, a.lipatan)
    sd = skor_pasien(g, asal.astype(int), oof_d)
    print(f"AUC menebak 'Zambia vs Kenya' (level pasien) = {auc(sd['y'], sd['p']):.3f}  "
          "(~1.0 = dataset sangat mudah dibedakan -> hati-hati membaca hasil gabungan)")

    print("\nCatatan: prevalensi TB berbeda (TBscreen ~70% pasien TB, Zambia ~16%); CI Zambia lebar "
          "karena hanya ~60 pasien TB. Hasil per dataset ([1]) adalah hasil utama, [2] pelengkap.")


if __name__ == "__main__":
    main()
