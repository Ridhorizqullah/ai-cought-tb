"""
Uji ketahanan terhadap DERAU (Task 5): derau ESC-50 ditambahkan ke klip UJI pada SNR 20, 10, 5, 0 dB.

    python eksperimen/e3_derau.py                       # Zambia (dataset utama)
    python eksperimen/e3_derau.py --dataset tbscreen
    python eksperimen/e3_derau.py --batas-file 60       # uji cepat

Alur: CV 5-fold per pasien. Model dilatih pada klip BERSIH pasien latih, lalu diuji pada klip bersih dan klip berderau
milik pasien uji. Model = baseline HistGradientBoosting pada fitur statistik log-mel (CNN belum dibandingkan).
Satu derau per klip (dipilih tetap dari isi klip), diskala ke tiap SNR, jadi perbedaan antar SNR hanya soal tingkat derau.

Batasan:
  - ESC-50 tidak punya kelas percakapan/keramaian: derau = lalu lintas, langkah kaki, peralatan rumah tangga.
    Percakapan (derau lain yang paling umum di klinik) TIDAK diuji.
  - Derau ditambahkan ke klip yang sudah dipotong; deteksi batuk pada rekaman berderau tidak diuji.
Ekstraksi pertama untuk Zambia membaca +-80 GB lagi (hasilnya di-cache). Keluaran: hasil/csv/progres5_derau.csv
"""
import argparse
import os
import sys
import warnings
import zlib
from functools import partial

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # akar proyek
from evaluasi.auc_ci import auc_ci
from evaluasi.lipatan_pasien import lipatan_pasien
from evaluasi.sens_spes import sens_spes
from evaluasi.skor_pasien import skor_pasien
from konfigurasi.jalur import HASIL_CSV
from pelatihan.model import model
from pemuat_data.tbscreen import muat_tbscreen
from pemuat_data.zambia import muat_zambia
from praproses_audio.fitur_derau import KATEGORI, SNR, fitur_derau

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["zambia", "tbscreen"], default="zambia")
    ap.add_argument("--lipatan", type=int, default=5)
    ap.add_argument("--pekerja", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--ambang-db", type=float, default=12.0)
    ap.add_argument("--batas-file", type=int, default=0, help="uji cepat: sampel acak N file")
    ap.add_argument("--segarkan", action="store_true", help="abaikan cache, ekstrak ulang")
    ap.add_argument("--kategori", nargs="+", default=list(KATEGORI), help="kategori ESC-50 sebagai derau")
    a = ap.parse_args()
    a.contoh, a.contoh_per_grup = False, 5          # dibaca oleh pemuat_data

    fn = partial(fitur_derau, kategori=tuple(a.kategori), snr=SNR)
    nama = f"_derau{zlib.crc32(repr((a.kategori, SNR)).encode()) % 10**6}"     # cache beda untuk derau berbeda
    if a.dataset == "zambia":
        X, m = muat_zambia(a, fn, (1 + len(SNR), 256), nama)
    else:
        X, m = muat_tbscreen(a, fn, nama)
    y, g = m["y"].values, m["grup"].values
    kondisi = ["bersih"] + list(SNR)                 # X[:, i, :] = fitur pada kondisi ke-i
    print(f"\n{a.dataset}: {len(m):,} klip, {m.grup.nunique()} pasien ({int(m.groupby('grup').y.first().sum())} TB) | "
          f"derau ESC-50: {', '.join(a.kategori)}\n")

    oof = np.full((len(kondisi), len(y)), np.nan)
    for tr, te in lipatan_pasien(y, g, a.lipatan):
        mdl = model().fit(X[tr, 0], y[tr])           # latih HANYA pada klip bersih
        for i in range(len(kondisi)):
            oof[i, te] = mdl.predict_proba(X[te, i])[:, 1]

    baris = []
    for i, k in enumerate(kondisi):
        s = skor_pasien(g, y, oof[i])
        auc, lo, hi = auc_ci(s["y"], s["p"])
        sens, spes = sens_spes(s)
        baris.append(dict(snr_db=k, n_pasien=len(s), n_tb=int(s["y"].sum()), auc=auc, ci_bawah=lo, ci_atas=hi,
                          sens=sens, spes=spes))
        print(f"SNR {(str(k) + ' dB') if k != 'bersih' else 'bersih':>9s}  AUC pasien={auc:.3f} [{lo:.3f}-{hi:.3f}] | sens={sens:.3f} spes={spes:.3f}")

    out = pd.DataFrame(baris)
    out["selisih_auc_vs_bersih"] = out["auc"] - out.loc[0, "auc"]
    os.makedirs(HASIL_CSV, exist_ok=True)
    f = os.path.join(HASIL_CSV, "progres5_derau.csv" if a.dataset == "zambia" else "progres5_derau_tbscreen.csv")
    out.to_csv(f, index=False)
    print(f"\nTersimpan: {f}")


if __name__ == "__main__":
    main()
