"""
Baseline Zambia dengan penyaringan klip memakai skor `p_cough` PANNs (butuh e6_skor_klip_panns.py dulu).

    python eksperimen/e7_baseline_saring.py

Skema (lipatan per pasien SAMA dengan baseline, jadi sebanding):
  semua           : latih semua klip, uji semua klip                      (baseline asli, AUC pasien 0,699)
  latih-bersih    : latih hanya klip p_cough >= ambang, uji SEMUA klip    (pembersihan hanya data latih; kebaruan 2)
  latih+uji-bersih: latih dan uji hanya klip p_cough >= ambang            (penyaring sebagai bagian pipeline;
                    pasien tanpa klip tersisa tidak punya skor -> n pasien berkurang; pembanding 'semua' dihitung
                    pada pasien yang sama)
Keluaran: hasil/csv/progres6_saring_panns.csv
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # akar proyek
from evaluasi.auc_ci import auc_ci
from evaluasi.lipatan_pasien import lipatan_pasien
from evaluasi.sens_spes import sens_spes
from evaluasi.skor_pasien import skor_pasien
from konfigurasi.jalur import CACHE, HASIL_CSV
from praproses_audio.konstanta import VERSI_PRAPROSES
from pelatihan.model import model

warnings.filterwarnings("ignore")


def oof(X, y, g, boleh_latih, boleh_uji, k=5):
    """Prediksi out-of-fold; klip yang tidak boleh diuji diberi NaN."""
    p = np.full(len(y), np.nan)
    for tr, te in lipatan_pasien(y, g, k):
        tr, te = tr[boleh_latih[tr]], te[boleh_uji[te]]
        if len(te) and len(np.unique(y[tr])) == 2:
            p[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def ringkas(g, y, p, skenario, ambang, n_klip, n_klip_total, pasien_acuan=None):
    s = skor_pasien(g, y, p)
    if pasien_acuan is not None:
        s = s.loc[s.index.isin(pasien_acuan)]
    a, lo, hi = auc_ci(s["y"], s["p"])
    sens, spes = sens_spes(s)
    return dict(skenario=skenario, ambang_p_cough=ambang, klip_latih_uji=n_klip, klip_total=n_klip_total,
                n_pasien=len(s), n_tb=int(s["y"].sum()), auc=a, ci_bawah=lo, ci_atas=hi, sens=sens, spes=spes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ambang", type=float, nargs="+", default=[0.1, 0.3])
    ap.add_argument("--ambang-db", type=float, default=12.0)
    ap.add_argument("--lipatan", type=int, default=5)
    a = ap.parse_args()

    from konfigurasi.dataset_config import ambil_config
    X, m = ambil_config("zambia").muat_stat(ambang_db=a.ambang_db)
    sk = pd.read_csv(os.path.join(CACHE, f"zam_panns_a{a.ambang_db}_{VERSI_PRAPROSES}.csv"))
    assert len(sk) == len(m) == len(X), "skor PANNs tidak sejajar dengan cache fitur"
    y, g, pc = m["y"].values, m["grup"].values, sk["p_cough"].values
    semua = np.ones(len(y), bool)
    baris = []

    print("Skema: semua klip (acuan)...", flush=True)
    p0 = oof(X, y, g, semua, semua, a.lipatan)
    r = ringkas(g, y, p0, "semua", np.nan, len(y), len(y))
    baris.append(r)
    print(f"  AUC pasien {r['auc']:.3f} [{r['ci_bawah']:.3f}-{r['ci_atas']:.3f}] | {r['n_pasien']} pasien ({r['n_tb']} TB)")

    for t in a.ambang:
        bersih = pc >= t
        print(f"\nAmbang p_cough >= {t}: {bersih.sum():,} dari {len(y):,} klip tersisa ({100 * bersih.mean():.1f}%)", flush=True)
        p1 = oof(X, y, g, bersih, semua, a.lipatan)
        r = ringkas(g, y, p1, "latih-bersih", t, int(bersih.sum()), len(y))
        baris.append(r)
        print(f"  latih-bersih     : AUC {r['auc']:.3f} [{r['ci_bawah']:.3f}-{r['ci_atas']:.3f}] "
              f"sens={r['sens']:.3f} spes={r['spes']:.3f} | {r['n_pasien']} pasien")
        p2 = oof(X, y, g, bersih, bersih, a.lipatan)
        ada = skor_pasien(g, y, p2).index                     # pasien yang masih punya klip uji
        r2 = ringkas(g, y, p2, "latih+uji-bersih", t, int(bersih.sum()), len(y))
        rb = ringkas(g, y, p0, "semua (pasien sama)", t, len(y), len(y), pasien_acuan=set(ada))
        baris += [r2, rb]
        print(f"  latih+uji-bersih : AUC {r2['auc']:.3f} [{r2['ci_bawah']:.3f}-{r2['ci_atas']:.3f}] "
              f"sens={r2['sens']:.3f} spes={r2['spes']:.3f} | {r2['n_pasien']} pasien ({r2['n_tb']} TB)")
        print(f"  pembanding 'semua' pada pasien yang sama: AUC {rb['auc']:.3f} [{rb['ci_bawah']:.3f}-{rb['ci_atas']:.3f}]")

    os.makedirs(HASIL_CSV, exist_ok=True)
    pd.DataFrame(baris).to_csv(os.path.join(HASIL_CSV, "progres6_saring_panns.csv"), index=False)
    print("\nTersimpan: hasil/csv/progres6_saring_panns.csv")


if __name__ == "__main__":
    main()
