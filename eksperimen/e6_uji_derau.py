"""
Fase 5a: ketahanan model neural terbaik terhadap derau ESC-50 (derau HANYA pada data uji), SNR 20, 10, 5, 0 dB.

    python eksperimen/e6_uji_derau.py                         # model terbaik Fase 2 (progres4_kombinasi_model.csv)
    python eksperimen/e6_uji_derau.py --kombinasi mel:cnn

Memakai bobot tiap lipatan dari Fase 2 dan lipatan pasien yang sama: klip pasien uji lipatan k dinilai oleh model lipatan k
(yang tidak pernah melihat pasien itu). Ekstraksi pertama membaca +-80 GB Zambia lagi (log-mel klip bersih dan 4 versi
berderau, +-2 GB, di-cache). Derau ESC-50: lalu lintas, langkah kaki, peralatan rumah tangga (tanpa percakapan).
Keluaran: hasil/csv/progres9_derau_nn.csv
"""
import argparse
import os
import sys
import warnings
import zlib
from functools import partial

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # akar proyek
from evaluasi.auc_ci import auc_ci
from evaluasi.sens_spes import sens_spes
from evaluasi.skor_pasien import skor_pasien
from konfigurasi.dataset_config import ambil_config
from konfigurasi.jalur import HASIL, HASIL_CSV
from pelatihan.latih_audio import buat_model, prediksi
from pemuat_data.dataset_torch import KlipDataset
from pemuat_data.tbscreen import muat_tbscreen
from pemuat_data.zambia import muat_zambia
from praproses_audio.fitur_derau import KATEGORI, SNR
from praproses_audio.logmel_derau import logmel_derau

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["tbscreen", "zambia"], default="tbscreen")
    ap.add_argument("--kombinasi", default=None)
    ap.add_argument("--pekerja", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--ambang-db", type=float, default=12.0)
    ap.add_argument("--kategori", nargs="+", default=list(KATEGORI))
    a = ap.parse_args()
    a.batas_file, a.segarkan, a.contoh, a.contoh_per_grup = 0, False, False, 5

    cfg = ambil_config(a.dataset)
    d4 = pd.read_csv(os.path.join(HASIL_CSV, "progres4_kombinasi_model.csv"))
    if a.kombinasi:
        jenis, nama = a.kombinasi.split(":")
        r = d4[(d4.fitur == jenis) & (d4.model == nama)].iloc[0]
    else:
        r = d4.sort_values("auc", ascending=False).iloc[0]
        jenis, nama = r["fitur"], r["model"]
    tag = f"{cfg.nama}_e{int(r['epoch'])}m{int(r['maks_klip'])}"
    print(f"Dataset: {cfg.nama} | Model: {jenis}:{nama} (bobot {tag})\n")

    fn = partial(logmel_derau, kategori=tuple(a.kategori), snr=SNR)
    nama_cache = f"_melderau{zlib.crc32(repr((a.kategori, SNR)).encode()) % 10**6}"
    X, m = (muat_tbscreen(a, fn=fn, nama=nama_cache) if cfg.nama == "tbscreen"
            else muat_zambia(a, fn, (1 + len(SNR), 64, 100), nama_cache))
    y, g = m["y"].values, m["grup"].values
    fold = cfg.peta_lipatan(ambang_db=a.ambang_db).reindex(g).values
    kondisi = ["bersih"] + list(SNR)

    oof = np.full((len(kondisi), len(y)), np.nan)
    for k in range(int(fold.max()) + 1):
        d = torch.load(os.path.join(HASIL, "bobot", f"{jenis}_{nama}_{tag}_lipatan{k}.pt"), weights_only=False)
        model = buat_model(nama, jenis)
        model.load_state_dict(d["state"])
        te = np.flatnonzero(fold == k)
        for i in range(len(kondisi)):
            oof[i, te] = prediksi(model, KlipDataset(X[:, i], y, jenis, d["mu"], d["sd"]), te)
        print(f"lipatan {k + 1}: {len(te):,} klip dinilai pada {len(kondisi)} kondisi", flush=True)

    baris = []
    for i, c in enumerate(kondisi):
        s = skor_pasien(g, y, oof[i])
        auc, lo, hi = auc_ci(s["y"], s["p"])
        sens, spes = sens_spes(s)
        baris.append(dict(model=f"{jenis}:{nama}", snr_db=c, n_pasien=len(s), n_tb=int(s["y"].sum()), auc=auc,
                          ci_bawah=lo, ci_atas=hi, sens=sens, spes=spes))
        print(f"SNR {(str(c) + ' dB') if c != 'bersih' else 'bersih':>9s}  AUC pasien={auc:.3f} [{lo:.3f}-{hi:.3f}] | "
              f"sens={sens:.3f} spes={spes:.3f}")
    out = pd.DataFrame(baris)
    out["selisih_auc_vs_bersih"] = out["auc"] - out.loc[0, "auc"]
    f = os.path.join(HASIL_CSV, "progres9_derau_nn.csv")
    out.to_csv(f, index=False)
    print(f"\nTersimpan: {f}")


if __name__ == "__main__":
    main()
