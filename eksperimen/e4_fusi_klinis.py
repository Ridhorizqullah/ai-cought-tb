"""
Fase 4a: gejala klinis saja vs audio saja vs fusi (stacking) di Zambia.

    python eksperimen/e4_fusi_klinis.py                      # sumber audio: baseline HGB + model terbaik Fase 2 (kalau ada)
    python eksperimen/e4_fusi_klinis.py --sumber hgb         # hanya baseline HGB

Semua skor out-of-fold dengan lipatan pasien yang sama. Variabel klinis: 9 gejala (KOLOM_GEJALA); kolom label, hasil lab,
dan keluaran rontgen Google (tb_predictions, abn_predictions, dst.) TIDAK dipakai.
Keluaran: hasil/csv/progres7_fusi_klinis.csv, hasil/csv/oof_fusi_<sumber>.csv, hasil/android/fusi.json (fit penuh, sumber terbaik)
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # akar proyek
from evaluasi.auc_ci import auc_ci
from evaluasi.sens_spes import sens_spes
from konfigurasi.dataset_config import ambil_config
from konfigurasi.jalur import HASIL, HASIL_CSV
from model.fusi import Fusi
from model.model_klinis import ModelKlinis
from pelatihan.cv_oof import cv_oof
from pelatihan.latih_fusi import oof_fusi, oof_klinis

warnings.filterwarnings("ignore")


def skor_pasien_lengkap(g, y, p):
    d = pd.DataFrame({"g": g, "y": y, "p": p}).dropna()
    return d.groupby("g").agg(y=("y", "first"), p=("p", "mean"), p_sd=("p", "std"), n_klip=("p", "size")).fillna(0.0)


def sumber_hgb(cfg, ambang_db=12.0):
    f = os.path.join(HASIL_CSV, f"oof_hgb_stat_{cfg.nama}.csv")
    if os.path.exists(f):
        return pd.read_csv(f, index_col="grup")
    X, m = cfg.muat_stat(ambang_db=ambang_db)
    sp = skor_pasien_lengkap(m["grup"].values, m["y"].values, cv_oof(X, m["y"].values, m["grup"].values, 5))
    sp.index.name = "grup"
    sp.to_csv(f)
    return sp


def baris(sumber, skenario, y, p, **ekstra):
    a, lo, hi = auc_ci(y, p)
    s = pd.DataFrame({"y": y, "p": p})
    sens, spes = sens_spes(s)
    print(f"{sumber:10s} {skenario:14s} pasien={len(y)} (TB={int(np.sum(y))}) | AUC={a:.3f} [{lo:.3f}-{hi:.3f}] | "
          f"sens={sens:.3f} spes={spes:.3f}", flush=True)
    return dict(sumber_audio=sumber, skenario=skenario, n_pasien=len(y), n_tb=int(np.sum(y)), auc=a, ci_bawah=lo,
                ci_atas=hi, sens=sens, spes=spes, **ekstra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["tbscreen", "zambia"], default="tbscreen")
    ap.add_argument("--sumber", nargs="+", default=None, help="hgb dan/atau <fitur>_<model> (mis. mel_cnn)")
    a = ap.parse_args()

    cfg = ambil_config(a.dataset)
    fold = cfg.peta_lipatan()
    sumber = {}
    nama_sumber = a.sumber
    if nama_sumber is None:
        nama_sumber = ["hgb"]
        f4 = os.path.join(HASIL_CSV, "progres4_kombinasi_model.csv")
        if os.path.exists(f4):
            r = pd.read_csv(f4).sort_values("auc", ascending=False).iloc[0]
            nama_sumber.append(f"{r['fitur']}_{r['model']}")
    for n in nama_sumber:
        sumber[n] = sumber_hgb(cfg) if n == "hgb" else pd.read_csv(os.path.join(HASIL_CSV, f"oof_{n}.csv"), index_col="grup")

    pasien = sorted(set.intersection(*[set(s.index) for s in sumber.values()]))
    G = cfg.muat_gejala(pasien)
    y = next(iter(sumber.values())).loc[pasien, "y"].values.astype(int)
    lip = fold.reindex(pasien).values
    pk = oof_klinis(G, y, lip)
    print(f"Pasien: {len(pasien)} (TB={int(y.sum())}); gejala klinis ada nilai kosong pada "
          f"{int(G.isna().any(axis=1).sum())} pasien\n")

    hasil, fusi_terbaik = [baris("-", "klinis saja", y, pk)], None
    for n, s in sumber.items():
        s = s.loc[pasien]
        pf = oof_fusi(s["p"].values, pk, y, lipatan=lip)
        hasil += [baris(n, "audio saja", y, s["p"].values), baris(n, "fusi", y, pf)]
        pd.DataFrame({"grup": pasien, "y": y, "p_audio": s["p"].values, "p_klinis": pk, "p_fusi": pf,
                      "p_sd": s["p_sd"].values, "n_klip": s["n_klip"].values}).to_csv(
            os.path.join(HASIL_CSV, f"oof_fusi_{n}.csv"), index=False)
        if fusi_terbaik is None or hasil[-1]["auc"] > fusi_terbaik[1]:
            fusi_terbaik = (n, hasil[-1]["auc"], s["p"].values)

    n, _, pa = fusi_terbaik                                   # fit penuh untuk aplikasi (bukan untuk evaluasi)
    fusi = Fusi().fit(pa, pk, y)
    os.makedirs(os.path.join(HASIL, "android"), exist_ok=True)
    with open(os.path.join(HASIL, "android", "fusi.json"), "w", encoding="utf-8") as f:
        json.dump(dict(sumber_audio=n, klinis=ModelKlinis().fit(G, y).parameter(), fusi=fusi.parameter(),
                       catatan="Parameter fit penuh pada 364 pasien Zambia; skor audio masukan = skor out-of-fold."), f, indent=2)
    pd.DataFrame(hasil).to_csv(os.path.join(HASIL_CSV, "progres7_fusi_klinis.csv"), index=False)
    print(f"\nTersimpan: hasil/csv/progres7_fusi_klinis.csv, oof_fusi_*.csv, hasil/android/fusi.json (fusi: {n})")


if __name__ == "__main__":
    main()
