"""
Fase 3: pengaruh pembersihan NOISY LABEL (hanya data latih) pada model terbaik, di Zambia.

    python eksperimen/e3_pembersihan_label.py                      # model terbaik dari progres4_kombinasi_model.csv
    python eksperimen/e3_pembersihan_label.py --kombinasi mel:cnn
    python eksperimen/e3_pembersihan_label.py --tanpa-nn           # hanya HistGradientBoosting (cepat)

Variasi (lipatan per pasien SAMA dengan Fase 2, jadi sebanding):
  tanpa        : label asli (hasil Fase 2)
  klinis_buang : buang pasien 'clinical dx' berlabel negatif dan pasien berlabel positif tapi kultur 'no tb'/'ntm'
  klinis_balik : 'clinical dx' berlabel negatif diganti positif; ketidakcocokan lain dibuang
  cl_buang     : confident learning pada skor out-of-fold di dalam data latih
Pengujian SELALU memakai label asli. Keluaran: hasil/csv/progres5_noisy_label.csv
"""
import argparse
import os
import sys
import warnings
from functools import partial

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # akar proyek
from evaluasi.auc_ci import auc_ci
from evaluasi.lipatan_pasien import lipatan_pasien
from evaluasi.sens_spes import sens_spes
from evaluasi.skor_pasien import skor_pasien
from konfigurasi.dataset_config import ambil_config
from konfigurasi.jalur import HASIL_CSV
from pelatihan.bersihkan_label import bersihkan_cl, bersihkan_klinis, tandai_klinis
from pelatihan.latih_audio import cv_audio
from pelatihan.model import model
from pemuat_data.metadata_zambia import muat_metadata_zambia

warnings.filterwarnings("ignore")
VARIASI = ["klinis_buang", "klinis_balik", "cl_buang"]


def pembersih_untuk(variasi, X_stat, y, g, tanda, catat):
    def f(tr, te):
        if variasi.startswith("klinis"):
            tr2, y2 = bersihkan_klinis(tr, y, g, tanda, "balik" if variasi == "klinis_balik" else "buang")
        else:
            tr2, y2 = bersihkan_cl(tr, X_stat, y, g)
        catat.append(dict(pasien_latih=len(set(g[tr])), pasien_dibuang=len(set(g[tr])) - len(set(g[tr2])),
                          pasien_dibalik=len(set(g[tr2][y2[tr2] != y[tr2]]))))
        return tr2, y2
    return f


def cv_hgb(X, y, g, k, pembersih=None):
    oof = np.full(len(y), np.nan)
    for tr, te in lipatan_pasien(y, g, k):
        y_latih = y
        if pembersih:
            tr, y_latih = pembersih(tr, te)
        assert set(g[tr]).isdisjoint(set(g[te])) and (y_latih[te] == y[te]).all()
        oof[te] = model().fit(X[tr], y_latih[tr]).predict_proba(X[te])[:, 1]
    return oof


def baris(nama, variasi, g, y, oof, catat):
    s = skor_pasien(g, y, oof)
    a, lo, hi = auc_ci(s["y"], s["p"])
    sens, spes = sens_spes(s)
    dibuang = float(np.mean([c["pasien_dibuang"] for c in catat])) if catat else 0.0
    print(f"{nama:12s} {variasi:13s} pasien uji={len(s)} | AUC pasien={a:.3f} [{lo:.3f}-{hi:.3f}] | "
          f"sens={sens:.3f} spes={spes:.3f} | pasien latih dibuang/lipatan={dibuang:.1f}", flush=True)
    return dict(model=nama, variasi=variasi, n_pasien_uji=len(s), n_tb=int(s["y"].sum()), auc=a, ci_bawah=lo,
                ci_atas=hi, sens=sens, spes=spes, pasien_latih_dibuang_rata2=dibuang)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["tbscreen", "zambia"], default="tbscreen")
    ap.add_argument("--kombinasi", default=None, help="fitur:model; default = terbaik di progres4_kombinasi_model.csv")
    ap.add_argument("--variasi", nargs="+", default=None)
    ap.add_argument("--lipatan", type=int, default=5)
    ap.add_argument("--tanpa-nn", action="store_true")
    ap.add_argument("--tag-keluaran", default="progres5_noisy_label.csv")
    a = ap.parse_args()

    cfg = ambil_config(a.dataset)
    Xs, m = cfg.muat_stat()
    y, g = m["y"].values, m["grup"].values
    variasi = a.variasi or (["cl_buang"] if cfg.nama == "tbscreen" else VARIASI)
    tanda = tandai_klinis(muat_metadata_zambia()) if cfg.nama == "zambia" else None
    if tanda is not None:
        t = tanda.reindex(pd.unique(g)).fillna(False)
        print(f"Pasien dicurigai (dari {m.grup.nunique()}): clinical dx berlabel negatif={int(t['dx_klinis_neg'].sum())}, "
              f"positif tapi kultur 'no tb'/'ntm'={int(t['lab_tak_cocok_pos'].sum())}\n")

    hasil = []
    for v in ["tanpa"] + variasi:
        catat = []
        pb = None if v == "tanpa" else pembersih_untuk(v, Xs, y, g, tanda, catat)
        hasil.append(baris("hgb", v, g, y, cv_hgb(Xs, y, g, a.lipatan, pb), catat))

    if not a.tanpa_nn:
        f4 = os.path.join(HASIL_CSV, "progres4_kombinasi_model.csv")
        d4 = pd.read_csv(f4)
        if a.kombinasi:
            jenis, nama = a.kombinasi.split(":")
            r = d4[(d4.fitur == jenis) & (d4.model == nama)].iloc[0]
        else:
            r = d4.sort_values("auc", ascending=False).iloc[0]
            jenis, nama = r["fitur"], r["model"]
        ep, mk = int(r["epoch"]), int(r["maks_klip"])
        print(f"\nModel terbaik Fase 2 ({cfg.nama}): {jenis}:{nama} (epoch={ep}, maks_klip={mk})\n")
        XM, mm = cfg.muat_mel()
        assert (mm["grup"].values == g).all()
        for v in ["tanpa"] + variasi:
            catat = []
            pb = None if v == "tanpa" else pembersih_untuk(v, Xs, y, g, tanda, catat)
            tag = f"{cfg.nama}_e{ep}m{mk}" + ("" if v == "tanpa" else f"_{v}")
            oof, _ = cv_audio(nama, jenis, XM, y, g, a.lipatan, ep, 4, mk, tag=tag, pembersih=pb)
            hasil.append(baris(f"{jenis}:{nama}", v, g, y, oof, catat))

    d = pd.DataFrame(hasil)
    d["selisih_auc_vs_tanpa"] = d["auc"] - d.groupby("model")["auc"].transform("first")
    os.makedirs(HASIL_CSV, exist_ok=True)
    f = os.path.join(HASIL_CSV, a.tag_keluaran)
    d.to_csv(f, index=False)
    print(f"\nTersimpan: {f}")


if __name__ == "__main__":
    main()
