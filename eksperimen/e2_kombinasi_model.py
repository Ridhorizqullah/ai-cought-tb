"""
Fase 2: 2 fitur (Mel, MFCC+delta) x 3 model (CNN, ResNet, BiLSTM) di Zambia, CV 5 lipatan per pasien.

    python eksperimen/e2_kombinasi_model.py                               # 6 kombinasi (berjam-jam di CPU)
    python eksperimen/e2_kombinasi_model.py --kombinasi mel:cnn mfcc:cnn  # sebagian saja
    python eksperimen/e2_kombinasi_model.py --epoch 2 --maks-klip 5 --lipatan 2 --kombinasi mel:cnn   # uji cepat

Memakai cache log-mel Zambia (.cache_fitur/zam_mel_a12.0_0_*; dibuat oleh e2_cnn.py). MFCC dihitung dari log-mel yang
sama. Tiap lipatan disimpan ke hasil/bobot/ dan dilewati kalau sudah ada (--lanjut), jadi bisa dilanjutkan setelah terputus.
Keluaran: hasil/csv/progres4_kombinasi_model.csv, hasil/csv/oof_<fitur>_<model>.csv (skor pasien out-of-fold),
          hasil/lipatan/lipatan_zambia.csv, hasil/bobot/<fitur>_<model>_<tag>_lipatan{0..4}.pt
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # akar proyek
from evaluasi.auc_ci import auc_ci
from evaluasi.sens_spes import sens_spes
from evaluasi.skor_pasien import skor_pasien
from konfigurasi.dataset_config import ambil_config
from konfigurasi.jalur import CACHE, HASIL_CSV
from pelatihan.latih_audio import cv_audio, jumlah_parameter, simpan_lipatan

warnings.filterwarnings("ignore")
SEMUA = [f"{f}:{m}" for f in ("mel", "mfcc") for m in ("cnn", "resnet", "bilstm")]


def muat_mel(ambang_db=12.0, dataset="tbscreen"):
    return ambil_config(dataset).muat_mel(ambang_db=ambang_db)


def skor_pasien_lengkap(g, y, p):
    """Per pasien: y, p (rata-rata klip), p_sd (sebaran antar klip), n_klip. Dipakai kalibrasi/ketidakpastian."""
    d = pd.DataFrame({"g": g, "y": y, "p": p}).dropna()
    return d.groupby("g").agg(y=("y", "first"), p=("p", "mean"), p_sd=("p", "std"), n_klip=("p", "size")).fillna(0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["tbscreen", "zambia"], default="tbscreen")
    ap.add_argument("--kombinasi", nargs="+", default=SEMUA, help="fitur:model, mis. mel:cnn")
    ap.add_argument("--lipatan", type=int, default=5)
    ap.add_argument("--epoch", type=int, default=15)
    ap.add_argument("--sabar", type=int, default=4)
    ap.add_argument("--maks-klip", type=int, default=30, help="klip per pasien per epoch (diundi ulang tiap epoch)")
    ap.add_argument("--tag-keluaran", default="progres4_kombinasi_model.csv")
    ap.add_argument("--ulang", action="store_true", help="latih ulang walau bobot lipatan sudah ada")
    a = ap.parse_args()

    cfg = ambil_config(a.dataset)
    X, m = cfg.muat_mel()
    y, g = m["y"].values, m["grup"].values
    simpan_lipatan(y, g, a.lipatan, cfg.file_lipatan)
    print(f"{cfg.nama}: {len(m):,} klip, {m.grup.nunique()} pasien ({int(m.groupby('grup').y.first().sum())} TB)\n")

    f_csv = os.path.join(HASIL_CSV, a.tag_keluaran)
    hasil = pd.read_csv(f_csv).to_dict("records") if os.path.exists(f_csv) and not a.ulang else []
    selesai = {(r["fitur"], r["model"]) for r in hasil}
    for komb in a.kombinasi:
        jenis, nama = komb.split(":")
        if (jenis, nama) in selesai:
            print(f"== {komb}: sudah ada di {a.tag_keluaran}, dilewati (pakai --ulang untuk mengulang)")
            continue
        t0 = time.time()
        print(f"== {komb} ({jumlah_parameter(nama, jenis):,} parameter)", flush=True)
        tag = f"{cfg.nama}_e{a.epoch}m{a.maks_klip}"
        oof, info = cv_audio(nama, jenis, X, y, g, a.lipatan, a.epoch, a.sabar, a.maks_klip, tag=tag, lanjut=not a.ulang)
        sp = skor_pasien_lengkap(g, y, oof)
        auc, lo, hi = auc_ci(sp["y"], sp["p"])
        sens, spes = sens_spes(sp)
        os.makedirs(HASIL_CSV, exist_ok=True)
        sp.reset_index().rename(columns={"g": "grup"}).to_csv(os.path.join(HASIL_CSV, f"oof_{jenis}_{nama}.csv"), index=False)
        hasil.append(dict(fitur=jenis, model=nama, n_parameter=jumlah_parameter(nama, jenis), n_pasien=len(sp),
                          n_tb=int(sp["y"].sum()), auc=auc, ci_bawah=lo, ci_atas=hi, sens=sens, spes=spes,
                          epoch_terbaik_median=float(np.median([i["epoch_terbaik"] for i in info])),
                          epoch=a.epoch, maks_klip=a.maks_klip, detik=round(time.time() - t0)))
        pd.DataFrame(hasil).to_csv(f_csv, index=False)          # ditulis tiap kombinasi (aman bila terputus)
        print(f"   {komb}: AUC pasien={auc:.3f} [{lo:.3f}-{hi:.3f}] | sens={sens:.3f} spes={spes:.3f} | "
              f"{time.time() - t0:.0f} dtk\n", flush=True)

    d = pd.DataFrame(hasil)
    if len(d):
        print("\nRingkasan (urut AUC pasien):")
        print(d.sort_values("auc", ascending=False)[["fitur", "model", "n_parameter", "auc", "ci_bawah", "ci_atas",
                                                    "sens", "spes"]].round(3).to_string(index=False))
        print(f"\nTersimpan: {f_csv}")


if __name__ == "__main__":
    main()
