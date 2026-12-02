"""
CNN kecil pada log-mel (Task 4): CV 5-fold per pasien pada satu dataset.

    python eksperimen/e2_cnn.py --dataset zambia                # dataset utama (usulan)
    python eksperimen/e2_cnn.py --dataset tbscreen
    python eksperimen/e2_cnn.py --dataset zambia --epoch 2 --batas-file 60 --lipatan 2     # uji cepat

Alur: log-mel klip (64 x 100) diekstrak dari wav dan di-cache (jalan pertama untuk Zambia membaca +-80 GB lagi,
sama seperti ekstraksi fitur statistik), lalu CNN dilatih per lipatan dan diuji pada pasien yang belum pernah dilihat.

Catatan metode (beda dari plan, supaya hasil tidak optimistis):
  - Early stopping memakai ~1/6 pasien dari DATA LATIH sebagai validasi, bukan lipatan uji.
  - Model akhir (hasil/bobot/) dilatih ulang pada SEMUA pasien dengan cara yang sama; AUC CV adalah estimasi kinerjanya.
  - CNN tidak wajib menang atas HistGradientBoosting (Zambia: AUC pasien 0,699); hasil apa pun dilaporkan.
Keluaran: hasil/csv/progres4_cnn.csv, hasil/bobot/cnn_terbaik.pt (zambia) atau cnn_tbscreen.pt
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # akar proyek
from evaluasi.auc_ci import auc_ci
from evaluasi.lipatan_pasien import lipatan_pasien
from evaluasi.sens_spes import sens_spes
from evaluasi.skor_pasien import skor_pasien
from konfigurasi.jalur import HASIL, HASIL_CSV
from model.cnn_kecil import CNNKecil
from pelatihan.latih_cnn import latih_satu, prediksi
from praproses_audio.logmel_klip import logmel_klip
from pemuat_data.tbscreen import muat_tbscreen
from pemuat_data.zambia import muat_zambia

warnings.filterwarnings("ignore")


def batasi(idx, grup, maks, seed=0):
    """Maksimal `maks` klip per pasien (hanya untuk data latih; maks=0 = tanpa batas)."""
    if not maks:
        return idx
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"i": idx, "g": grup[idx]}).sample(frac=1, random_state=int(rng.integers(1e9)))
    return np.sort(d.groupby("g").head(maks)["i"].values)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["zambia", "tbscreen"], default="zambia")
    ap.add_argument("--lipatan", type=int, default=5)
    ap.add_argument("--epoch", type=int, default=30)
    ap.add_argument("--sabar", type=int, default=5, help="early stopping: berhenti setelah N epoch tanpa perbaikan")
    ap.add_argument("--maks-klip", type=int, default=0, help="batas klip per pasien saat melatih (0 = semua)")
    ap.add_argument("--pekerja", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--ambang-db", type=float, default=12.0)
    ap.add_argument("--batas-file", type=int, default=0, help="uji cepat: sampel acak N file")
    ap.add_argument("--segarkan", action="store_true", help="abaikan cache, ekstrak ulang log-mel")
    a = ap.parse_args()
    a.contoh, a.contoh_per_grup = False, 5          # dibaca oleh pemuat_data

    X, m = (muat_zambia(a, logmel_klip, (64, 100), "_mel") if a.dataset == "zambia"
         else muat_tbscreen(a, logmel_klip, "_mel"))
    y, g = m["y"].values, m["grup"].values
    n_par = sum(p.numel() for p in CNNKecil().parameters())
    print(f"\n{a.dataset}: {len(m):,} klip, {m.grup.nunique()} pasien "
          f"({int(m.groupby('grup').y.first().sum())} TB) | CNN {n_par:,} parameter\n")

    oof, ep_terbaik, t0 = np.full(len(y), np.nan), [], time.time()
    for k, (tr, te) in enumerate(lipatan_pasien(y, g, a.lipatan), 1):
        print(f"Lipatan {k}/{a.lipatan}: latih {len(tr):,} klip, uji {len(te):,} klip", flush=True)
        tr = batasi(tr, g, a.maks_klip)
        model, mu, sd, ep, va = latih_satu(X[tr], y[tr], g[tr], a.epoch, a.sabar)
        oof[te] = prediksi(model, X[te], mu, sd)
        ep_terbaik.append(ep)
        s = skor_pasien(g[te], y[te], oof[te])
        print(f"  -> epoch terbaik {ep} (validasi {va:.3f}) | AUC pasien uji lipatan = "
              f"{auc_ci(s['y'], s['p'], n=1)[0]:.3f} | {time.time() - t0:.0f} dtk", flush=True)

    s = skor_pasien(g, y, oof)
    a_, lo, hi = auc_ci(s["y"], s["p"])
    sens, spes = sens_spes(s)
    print(f"\nCNN {a.dataset} (CV per pasien): pasien={len(s)} (TB={int(s['y'].sum())}) | "
          f"AUC pasien={a_:.3f} [{lo:.3f}-{hi:.3f}] | sens={sens:.3f} spes={spes:.3f}")

    os.makedirs(HASIL_CSV, exist_ok=True)
    pd.DataFrame([dict(skenario=f"{a.dataset} -> {a.dataset} (CV, CNN)", latih=a.dataset, uji=a.dataset,
                       standardisasi="global", n_pasien_uji=len(s), n_tb_uji=int(s["y"].sum()), auc=a_,
                       ci_bawah=lo, ci_atas=hi, sens=sens, spes=spes, n_parameter=n_par,
                       epoch_terbaik_median=float(np.median(ep_terbaik)))]
                 ).to_csv(os.path.join(HASIL_CSV, "progres4_cnn.csv"), index=False)

    print("\nMelatih model akhir pada semua pasien...", flush=True)
    semua = batasi(np.arange(len(y)), g, a.maks_klip)
    model, mu, sd, ep, va = latih_satu(X[semua], y[semua], g[semua], a.epoch, a.sabar)
    os.makedirs(os.path.join(HASIL, "bobot"), exist_ok=True)
    nama = "cnn_terbaik.pt" if a.dataset == "zambia" else "cnn_tbscreen.pt"
    torch.save(dict(state=model.state_dict(), mu=mu, sd=sd, n_frame=100), os.path.join(HASIL, "bobot", nama))
    print(f"Tersimpan: hasil/csv/progres4_cnn.csv dan hasil/bobot/{nama}")


if __name__ == "__main__":
    main()
