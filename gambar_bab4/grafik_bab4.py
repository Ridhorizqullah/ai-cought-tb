"""Grafik Bab 4 dari hasil/csv (grafik yang CSV-nya belum ada dilewati)."""
import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from konfigurasi.jalur import BASE, HASIL_CSV

DIR = os.path.join(BASE, "gambar_bab4")
BIRU, ORANYE, ABU, HIJAU, KUNING, MERAH = "#2f78b0", "#d98a2b", "#8a8a8a", "#4c9a52", "#e2b63a", "#c4493f"


def _baca(nama):
    f = os.path.join(HASIL_CSV, nama)
    return pd.read_csv(f) if os.path.exists(f) else None


def _simpan(fig, nama):
    fig.tight_layout()
    fig.savefig(os.path.join(DIR, nama), dpi=200)
    plt.close(fig)
    return nama


def g_kombinasi():
    d = _baca("progres4_kombinasi_model.csv")
    if d is None:
        return None
    d = d.sort_values("auc")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    y = range(len(d))
    ax.barh(y, d["auc"], xerr=[d["auc"] - d["ci_bawah"], d["ci_atas"] - d["auc"]], color=BIRU, alpha=0.85, capsize=3)
    ax.set_yticks(y, d["fitur"] + " + " + d["model"])
    ax.axvline(0.5, color=ABU, ls="--", lw=1)
    ax.set_xlabel("AUC pasien (CI 95%)")
    ax.set_title("Fitur x model, Zambia (CV per pasien)", fontsize=10, loc="left")
    return _simpan(fig, "g2_kombinasi_model.png")


def g_lintas_negara():
    d = _baca("progres3_lintas_negara.csv")
    if d is None:
        return None
    d = d[d["standardisasi"] == "tidak"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    y = range(len(d))
    ax.barh(y, d["auc"], xerr=[d["auc"] - d["ci_bawah"], d["ci_atas"] - d["auc"]],
            color=[BIRU if a == b else ORANYE for a, b in zip(d["latih"], d["uji"])], capsize=3)
    ax.set_yticks(y, d["skenario"])
    ax.axvline(0.5, color=ABU, ls="--", lw=1)
    ax.set_xlabel("AUC pasien (CI 95%)")
    ax.set_title("Di dalam dataset (biru) vs lintas negara (oranye)", fontsize=10, loc="left")
    return _simpan(fig, "g3_lintas_negara.png")


def g_derau():
    a, b = _baca("progres5_derau.csv"), _baca("progres9_derau_nn.csv")
    if a is None and b is None:
        return None
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for d, nama, w in ((a, "HistGradientBoosting", BIRU), (b, "model neural", ORANYE)):
        if d is None:
            continue
        x = [30 if str(s) == "bersih" else float(s) for s in d["snr_db"]]
        ax.errorbar(x, d["auc"], yerr=[d["auc"] - d["ci_bawah"], d["ci_atas"] - d["auc"]], marker="o", color=w, label=nama, capsize=3)
    ax.set_xticks([30, 20, 10, 5, 0], ["bersih", "20", "10", "5", "0"])
    ax.invert_xaxis()
    ax.axhline(0.5, color=ABU, ls="--", lw=1)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("AUC pasien")
    ax.legend(fontsize=8)
    return _simpan(fig, "g5_derau.png")


def g_zona():
    d = _baca("progres8_zona.csv")
    if d is None:
        return None
    fig, ax = plt.subplots(figsize=(5, 3.2))
    bawah = 0 * d["persen_hijau"]
    for kol, w, nm in (("persen_hijau", HIJAU, "Hijau"), ("persen_kuning", KUNING, "Kuning"), ("persen_merah", MERAH, "Merah")):
        ax.bar(d["skor"], 100 * d[kol], bottom=100 * bawah, color=w, label=nm)
        bawah += d[kol]
    ax.set_ylabel("% pasien")
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    return _simpan(fig, "g6_zona.png")


def buat_semua():
    os.makedirs(DIR, exist_ok=True)
    return [n for n in (g_kombinasi(), g_lintas_negara(), g_derau(), g_zona()) if n]
