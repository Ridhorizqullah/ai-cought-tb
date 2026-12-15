"""
Visualisasi otomatis seluruh hasil eksperimen Bab 4 (PNG 300 dpi, SVG, PDF) di hasil/grafik/.

    python eksperimen/e7_visualisasi.py

Membaca CSV nyata dari hasil/csv/. Jika sebagian CSV belum tersedia, skrip memberi peringatan
dan tetap membuat seluruh grafik yang datanya sudah ada (tanpa data dummy).
CSV yang kolom `versi_praproses`-nya tidak sama dengan VERSI_PRAPROSES sekarang (atau tidak punya kolom itu) DILEWATI,
supaya angka dari pipeline lama tidak tercampur. Kolom itu ditulis oleh alat/jalankan_semua.py.
"""
import glob
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc as sk_auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from konfigurasi.jalur import HASIL, HASIL_CSV
from praproses_audio.konstanta import VERSI_PRAPROSES
from triase.kalibrasi import brier, ece, kalibrasi_oof

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)

DIR_GRAFIK = os.path.join(HASIL, "grafik")
FORMATS = ("png", "svg", "pdf")
PAL = {"biru": "#2b6cb0", "oranye": "#dd6b20", "hijau": "#2f855a", "kuning": "#d69e2e", "merah": "#c53030", "abu": "#718096"}


def _versi_cocok(d, nama):
    v = set(d["versi_praproses"].astype(str)) if "versi_praproses" in d else set()
    if v != {VERSI_PRAPROSES}:
        print(f"[WARN] {nama}: versi praproses {sorted(v) or 'tidak tercatat'} != {VERSI_PRAPROSES} — dilewati "
              f"(jalankan ulang lewat alat/jalankan_semua.py).")
        return False
    return True


def _baca(nama):
    f = os.path.join(HASIL_CSV, nama)
    if not os.path.exists(f):
        print(f"[WARN] {nama} belum tersedia — grafik terkait dilewati.")
        return None
    d = pd.read_csv(f)
    if not _versi_cocok(d, nama):
        return None
    if d.empty:
        print(f"[WARN] {nama} kosong — grafik terkait dilewati.")
        return None
    return d


def _simpan(fig, nama_dasar):
    fig.tight_layout()
    for ext in FORMATS:
        sub = os.path.join(DIR_GRAFIK, ext)
        os.makedirs(sub, exist_ok=True)
        kw = {"dpi": 300} if ext == "png" else {}
        fig.savefig(os.path.join(sub, f"{nama_dasar}.{ext}"), bbox_inches="tight", **kw)
    plt.close(fig)
    return f"{nama_dasar}.png"


def _yerr(d, col="auc"):
    return [np.maximum(0, d[col] - d["ci_bawah"]), np.maximum(0, d["ci_atas"] - d[col])]


def _label_bar(ax, bars, fmt="{:.3f}", offset=0.015):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + offset, fmt.format(h), ha="center", va="bottom", fontsize=9)


# ---- RQ1 ----
def _label_dataset(d):
    """Nama dataset untuk grafik; CSV lama tanpa kolom `dataset` hanya berisi TBscreen."""
    if "dataset" not in d:
        return pd.Series(["TBscreen"] * len(d), index=d.index)
    return d["dataset"].map({"tbscreen": "TBscreen", "zambia": "Zambia"}).fillna(d["dataset"])


def g1_leakage():
    d = _baca("progres1_bocor_dan_perangkat.csv")
    if d is None:
        return None
    sub = d[d["pengujian"].str.startswith("A.")].copy()
    if sub.empty:
        return None
    sub["ds"] = _label_dataset(sub)
    sub["acak"] = sub["pengujian"].str.contains("ACAK", case=False)
    daftar_ds = list(dict.fromkeys(sub["ds"]))
    x = np.arange(len(daftar_ds))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for i, (acak, nama, warna) in enumerate(((True, "Random Split (Bocor Pasien)", PAL["merah"]),
                                              (False, "GroupKFold (Per Pasien)", PAL["biru"]))):
        r = sub[sub["acak"] == acak].set_index("ds").reindex(daftar_ds)
        bars = ax.bar(x + (i - 0.5) * w, r["auc_pasien"], width=w, yerr=_yerr(r, "auc_pasien"), capsize=4,
                      color=warna, alpha=0.9, label=nama)
        for b, (_, rr) in zip(bars, r.iterrows()):
            ax.text(b.get_x() + b.get_width() / 2, rr["ci_atas"] + 0.02, f"{rr['auc_pasien']:.3f}",
                    ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.axhline(0.5, color=PAL["abu"], ls="--", lw=1)
    ax.set_xticks(x, daftar_ds)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Patient-Level ROC-AUC (95% CI)")
    ax.set_title("Dampak Speaker Leakage terhadap Performa Model")
    ax.legend(loc="lower right", frameon=True)
    return _simpan(fig, "grafik_leakage")


def g2_perangkat():
    d = _baca("progres1_bocor_dan_perangkat.csv")
    if d is None:
        return None
    sub = d[d["pengujian"].str.startswith("B.")].copy()
    if sub.empty:
        return None
    sub["ds"] = _label_dataset(sub)
    sub["skema"] = np.where(sub["pengujian"].str.contains("oof_gabungan"), "OOF Gabungan", "Dalam Perangkat")
    daftar_ds = list(dict.fromkeys(sub["ds"]))
    fig, axes = plt.subplots(1, len(daftar_ds), figsize=(4.6 * len(daftar_ds), 4.2), squeeze=False, sharey=True)
    w = 0.36
    for ax, ds in zip(axes[0], daftar_ds):
        p = sub[sub["ds"] == ds].pivot(index="kelompok", columns="skema", values="auc_pasien")
        x = np.arange(len(p.index))
        for i, (kol, w_col) in enumerate(zip(p.columns, [PAL["oranye"], PAL["biru"]])):
            bars = ax.bar(x + (i - 0.5) * w, p[kol].values, width=w, label=kol, color=w_col, alpha=0.9)
            _label_bar(ax, bars, offset=0.012)
        ax.axhline(0.5, color=PAL["abu"], ls="--", lw=1)
        ax.set_xticks(x, [str(k).title() for k in p.index])
        ax.set_ylim(0, 1.0)
        ax.set_title(ds)
    axes[0][0].set_ylabel("Patient-Level ROC-AUC")
    axes[0][0].legend(frameon=True)
    fig.suptitle("Performa Model per Perangkat Perekam")
    return _simpan(fig, "grafik_perangkat")


# ---- RQ2 ----
def g3_heatmap_model_fitur():
    d = _baca("progres4_kombinasi_model.csv")
    if d is None:
        return None
    piv = d.pivot(index="fitur", columns="model", values="auc")
    piv.index = [{"mfcc": "MFCC", "mel": "Mel-Spectrogram"}.get(i, i) for i in piv.index]
    piv = piv.rename(columns={"cnn": "CNN", "resnet": "ResNet", "bilstm": "BiLSTM"})
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    sns.heatmap(piv, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.45, vmax=max(0.85, float(piv.max().max()) + 0.05),
                linewidths=0.5, ax=ax, cbar_kws={"label": "ROC-AUC"})
    ax.set_title("Perbandingan ROC-AUC: Fitur Akustik vs Arsitektur Model")
    ax.set_xlabel("Arsitektur Model")
    ax.set_ylabel("Representasi Fitur")
    return _simpan(fig, "heatmap_model_vs_fitur")


def g4_ranking_model():
    d = _baca("progres4_kombinasi_model.csv")
    if d is None:
        return None
    d = d.sort_values("auc", ascending=True).copy()
    d["nama"] = d["fitur"].str.upper() + " + " + d["model"].str.upper()
    fig, ax = plt.subplots(figsize=(6.8, max(3.4, 0.65 * len(d) + 1.2)))
    bars = ax.barh(d["nama"], d["auc"], xerr=_yerr(d), capsize=4, color=PAL["biru"], alpha=0.9)
    ax.axvline(0.5, color=PAL["abu"], ls="--", lw=1)
    ax.set_xlim(0.35, 1.0)
    ax.set_xlabel("Patient-Level ROC-AUC (95% CI)")
    ax.set_title("Peringkat Seluruh Kombinasi Fitur dan Model")
    for b, (_, r) in zip(bars, d.iterrows()):
        ax.text(r["ci_atas"] + 0.012, b.get_y() + b.get_height() / 2, f"{r['auc']:.3f}", va="center", fontsize=9)
    return _simpan(fig, "perbandingan_semua_model")


# ---- RQ3 ----
def _data_lintas(d):
    """Baris tanpa standardisasi, urut per negara latih: dalam negara (CV) lalu lintas negara."""
    nama = {"kenya": "TBscreen", "zambia": "Zambia"}
    sub = d[d["standardisasi"] == "tidak"].copy()
    sub["cv"] = sub["latih"] == sub["uji"]
    sub["label"] = (sub["latih"].map(nama) + " -> " + sub["uji"].map(nama)
                    + np.where(sub["cv"], " (CV)", ""))
    sub["urut_latih"] = sub["latih"].map({"kenya": 0, "zambia": 1})
    return sub.sort_values(["urut_latih", "cv"], ascending=[True, False]).reset_index(drop=True)


def g5_cross_country():
    d = _baca("progres3_lintas_negara.csv")
    if d is None:
        return None
    sub = _data_lintas(d)
    if sub.empty:
        return None
    warna = [PAL["biru"] if cv else PAL["oranye"] for cv in sub["cv"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bars = ax.bar(sub["label"].str.replace(" -> ", "\n-> ", regex=False), sub["auc"], yerr=_yerr(sub), capsize=5,
                  color=warna, width=0.6, alpha=0.9)
    ax.axhline(0.5, color=PAL["merah"], ls="--", lw=1.2, label="Random Guessing (AUC = 0.5)")
    ax.bar([0], [0], color=PAL["biru"], label="Dalam negara (CV per pasien)")
    ax.bar([0], [0], color=PAL["oranye"], label="Lintas negara (zero-refit)")
    ax.set_ylim(0.3, 0.95)
    ax.set_ylabel("Patient-Level ROC-AUC (95% CI)")
    ax.set_title("Dalam Negara vs Lintas Negara (Tanpa Adaptasi Domain)")
    ax.legend(loc="upper right", fontsize=8)
    for b, (_, r) in zip(bars, sub.iterrows()):
        ax.text(b.get_x() + b.get_width() / 2, r["ci_atas"] + 0.015, f"{r['auc']:.3f}", ha="center", fontweight="bold")
    return _simpan(fig, "cross_country")


def g15_pembanding_pembaur():
    d = _baca("progres12_pembanding_pembaur.csv")
    if d is None:
        return None
    nama = {"tebak kohort": "Kohort saja\n(TBscreen)", "tebak klinik": "Klinik saja\n(Zambia)",
            "tebak asal dataset": "Asal dataset\n(Kenya vs Zambia)"}
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar(d["pembanding"].map(nama).fillna(d["pembanding"]), d["auc"],
                  color=[PAL["merah"], PAL["hijau"], PAL["abu"]][:len(d)], width=0.55, alpha=0.9)
    _label_bar(ax, bars, offset=0.015)
    ax.axhline(0.5, color=PAL["abu"], ls="--", lw=1)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Patient-Level ROC-AUC (tanpa audio / tebak asal)")
    ax.set_title("Pembanding Pembaur: Seberapa Mudah Ditebak Tanpa Sinyal TB")
    return _simpan(fig, "pembanding_pembaur")


def g6_fusi_klinis():
    d = _baca("progres7_fusi_klinis.csv")
    if d is None:
        return None
    klinis = d[d["skenario"] == "klinis saja"].iloc[:1]
    best_fusi = d[d["skenario"] == "fusi"].sort_values("auc", ascending=False).iloc[:1]
    sumber = best_fusi["sumber_audio"].iloc[0] if not best_fusi.empty else "hgb"
    audio = d[(d["skenario"] == "audio saja") & (d["sumber_audio"] == sumber)].iloc[:1]
    sub = pd.concat([audio, klinis, best_fusi], ignore_index=True)
    sub["label"] = sub["skenario"].replace({"audio saja": f"Audio ({sumber})", "klinis saja": "Clinical", "fusi": "Fusion"})
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    bars = ax.bar(sub["label"], sub["auc"], yerr=_yerr(sub), capsize=5,
                  color=[PAL["biru"], PAL["oranye"], PAL["hijau"]], width=0.5, alpha=0.9)
    ax.axhline(0.5, color=PAL["abu"], ls="--", lw=1)
    ax.set_ylim(0.4, 0.95)
    ax.set_ylabel("Patient-Level ROC-AUC (95% CI)")
    ax.set_title("Perbandingan Audio vs Gejala Klinis vs Fusi Multimodal")
    for b, (_, r) in zip(bars, sub.iterrows()):
        ax.text(b.get_x() + b.get_width() / 2, r["ci_atas"] + 0.015, f"{r['auc']:.3f}", ha="center", fontweight="bold")
    return _simpan(fig, "audio_vs_clinical_vs_fusion")


# ---- RQ4 ----
def g7_noisy_label():
    d = _baca("progres5_noisy_label.csv")
    if d is None:
        d = _baca("progres5_noisy_label_hgb.csv")
    if d is None:
        return None
    m_best = d[d["variasi"] == "tanpa"].sort_values("auc", ascending=False).iloc[0]["model"]
    sub = d[d["model"] == m_best].copy()
    peta = {"tanpa": "Original", "klinis_buang": "Clinical Filter", "klinis_balik": "Clinical Flip", "cl_buang": "Confident Learning"}
    sub["label"] = sub["variasi"].map(lambda v: peta.get(v, v))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar(sub["label"], sub["auc"], yerr=_yerr(sub), capsize=5, color=PAL["biru"], width=0.52, alpha=0.9)
    ax.axhline(0.5, color=PAL["abu"], ls="--", lw=1)
    ax.set_ylim(0.4, 0.95)
    ax.set_ylabel("Patient-Level ROC-AUC (95% CI)")
    ax.set_title(f"Pengaruh Pembersihan Noisy Label ({m_best})")
    for b, (_, r) in zip(bars, sub.iterrows()):
        ax.text(b.get_x() + b.get_width() / 2, r["ci_atas"] + 0.015, f"{r['auc']:.3f}", ha="center", fontweight="bold")
    return _simpan(fig, "noise_label_cleaning")


# ---- KALIBRASI ----
def _muat_oof_terbaik():
    """Fusi terbaik menurut progres7 (sumber yang sama dengan yang dipakai e5), bukan file pertama menurut abjad."""
    d7 = _baca("progres7_fusi_klinis.csv")
    if d7 is None or not (d7.skenario == "fusi").any():
        return None, None, None
    sumber = d7[d7.skenario == "fusi"].sort_values("auc", ascending=False).iloc[0]["sumber_audio"]
    nama = f"oof_fusi_{sumber}.csv"
    d = _baca(nama)
    if d is None:
        return None, None, None
    return d["y"].values.astype(int), d["p_fusi"].values, nama


def g8_reliability():
    y, p, sumber = _muat_oof_terbaik()
    if y is None:
        print("[WARN] Tidak ada oof_*.csv — reliability_before_after dilewati.")
        return None
    p_cal = kalibrasi_oof(p, y, "platt")
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Kalibrasi Sempurna")
    for prob, nama, w in ((p, f"Before (ECE={ece(y, p):.3f}, Brier={brier(y, p):.3f})", PAL["merah"]),
                          (p_cal, f"After Platt (ECE={ece(y, p_cal):.3f}, Brier={brier(y, p_cal):.3f})", PAL["biru"])):
        fp, mp = calibration_curve(y, np.clip(prob, 0, 1), n_bins=8, strategy="quantile")
        ax.plot(mp, fp, marker="o", lw=2, color=w, label=nama)
    ax.set_xlabel("Probabilitas Prediksi Rata-rata")
    ax.set_ylabel("Fraksi Positif Sebenarnya (TB)")
    ax.set_title(f"Reliability Diagram ({sumber})")
    ax.legend(loc="upper left", fontsize=8.5)
    return _simpan(fig, "reliability_before_after")


def g9_ece_comparison():
    d = _baca("progres8_kalibrasi.csv")
    if d is None:
        return None
    sub = d[d["kalibrasi"].isin(["tanpa", "platt"])].copy()
    piv = sub.pivot(index="skor", columns="kalibrasi", values="ece").reindex(["audio", "klinis", "fusi"]).dropna(how="all")
    piv.index = [{"audio": "Audio", "klinis": "Clinical", "fusi": "Fusion"}.get(i, i) for i in piv.index]
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    x = np.arange(len(piv.index))
    w = 0.35
    b1 = ax.bar(x - w / 2, piv["tanpa"].values, width=w, label="Before Calibration", color=PAL["merah"], alpha=0.88)
    b2 = ax.bar(x + w / 2, piv["platt"].values, width=w, label="After Platt Scaling", color=PAL["biru"], alpha=0.88)
    _label_bar(ax, b1, offset=0.005)
    _label_bar(ax, b2, offset=0.005)
    ax.set_xticks(x, piv.index)
    ax.set_ylabel("Expected Calibration Error (ECE)")
    ax.set_title("Perbandingan ECE Sebelum vs Sesudah Platt Scaling")
    ax.legend()
    return _simpan(fig, "ece_comparison")


# ---- TRIASE ----
def g10_triage_pie():
    d = _baca("progres8_zona.csv")
    if d is None:
        return None
    r = d[d["skor"] == "fusi"].iloc[0] if (d["skor"] == "fusi").any() else d.iloc[0]
    vals = [r["persen_hijau"], r["persen_kuning"], r["persen_merah"]]
    fig, ax = plt.subplots(figsize=(5.0, 4.5))
    ax.pie(vals, labels=["Hijau (Pantau)", "Kuning (Ulangi/Konsul)", "Merah (BTA/GeneXpert)"],
           autopct="%1.1f%%", startangle=90, colors=[PAL["hijau"], PAL["kuning"], PAL["merah"]],
           wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    ax.set_title(f"Distribusi Zona Triase Pasien ({r['skor'].title()})")
    return _simpan(fig, "triage_zone_distribution")


def g11_triage_stacked():
    d = _baca("progres8_zona.csv")
    if d is None:
        return None
    d7 = _baca("progres7_fusi_klinis.csv")
    r = d[d["skor"] == "fusi"].iloc[0] if (d["skor"] == "fusi").any() else d.iloc[0]
    n_tot = int(d7["n_pasien"].iloc[0]) if d7 is not None else 100
    n_tb = int(d7["n_tb"].iloc[0]) if d7 is not None else int(round(r["tb_di_kuning"] / max(r["persen_kuning"], 1e-6)))
    tb_h, tb_k = int(r["fn_hijau"]), int(r["tb_di_kuning"])
    tb_m = max(0, n_tb - tb_h - tb_k)
    tot_h = int(round(r["persen_hijau"] * n_tot))
    tot_k = int(round(r["persen_kuning"] * n_tot))
    ntb_h, ntb_k, ntb_m = max(0, tot_h - tb_h), max(0, tot_k - tb_k), int(r["fp_merah"])
    zona = ["Hijau", "Kuning", "Merah"]
    tb = np.array([tb_h, tb_k, tb_m])
    ntb = np.array([ntb_h, ntb_k, ntb_m])
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    ax.bar(zona, tb, label="TB Positif", color=PAL["merah"], alpha=0.9)
    ax.bar(zona, ntb, bottom=tb, label="Non-TB", color=PAL["biru"], alpha=0.85)
    for i in range(3):
        ax.text(i, tb[i] + ntb[i] + 2, f"TB={tb[i]}\nNon-TB={ntb[i]}", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylabel("Jumlah Pasien")
    ax.set_title("Komposisi Pasien TB vs Non-TB per Zona Triase")
    ax.legend()
    return _simpan(fig, "triage_zone_stacked")


# ---- EKSTRA JURNAL (ROC, PR, CONFUSION MATRIX) ----
def _kumpul_oof():
    out = {}
    for p in sorted(glob.glob(os.path.join(HASIL_CSV, "oof_*.csv"))):
        nm = os.path.basename(p).replace("oof_", "").replace(".csv", "")
        df = pd.read_csv(p)
        if not _versi_cocok(df, os.path.basename(p)):
            continue
        if {"y", "p"}.issubset(df.columns):
            out[nm] = (df["y"].values.astype(int), df["p"].values)
        elif {"y", "p_fusi"}.issubset(df.columns):
            out[nm] = (df["y"].values.astype(int), df["p_fusi"].values)
    return out


def g12_roc_curves():
    oof = _kumpul_oof()
    if not oof:
        print("[WARN] Tidak ada oof_*.csv — roc_curves dilewati.")
        return None
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for nm, (y, p) in oof.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, lw=1.8, label=f"{nm} (AUC={sk_auc(fpr, tpr):.3f})")
    ax.set_xlabel("False Positive Rate (1 - Spesifisitas)")
    ax.set_ylabel("True Positive Rate (Sensitivitas)")
    ax.set_title("Kurva ROC Model Out-of-Fold")
    ax.legend(loc="lower right", fontsize=8)
    return _simpan(fig, "roc_curves")


def g13_pr_curves():
    oof = _kumpul_oof()
    if not oof:
        print("[WARN] Tidak ada oof_*.csv — pr_curves dilewati.")
        return None
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    for nm, (y, p) in oof.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        ax.plot(rec, prec, lw=1.8, label=f"{nm} (AP={ap:.3f})")
    ax.set_xlabel("Recall (Sensitivitas)")
    ax.set_ylabel("Precision (PPV)")
    ax.set_title("Kurva Precision-Recall Model Out-of-Fold")
    ax.legend(loc="best", fontsize=8)
    return _simpan(fig, "pr_curves")


def g14_confusion_matrix():
    y, p, sumber = _muat_oof_terbaik()
    if y is None:
        print("[WARN] Tidak ada oof_*.csv — confusion_matrix dilewati.")
        return None
    cm = confusion_matrix(y, (p >= 0.5).astype(int))
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Non-TB", "TB"], yticklabels=["Non-TB", "TB"], ax=ax)
    ax.set_xlabel("Prediksi (Ambang 0.5)")
    ax.set_ylabel("Label Sebenarnya")
    ax.set_title(f"Confusion Matrix ({sumber})")
    return _simpan(fig, "confusion_matrix")


def main():
    os.makedirs(DIR_GRAFIK, exist_ok=True)
    fungsi = [
        g1_leakage, g2_perangkat, g3_heatmap_model_fitur, g4_ranking_model,
        g5_cross_country, g6_fusi_klinis, g7_noisy_label,
        g8_reliability, g9_ece_comparison, g10_triage_pie, g11_triage_stacked,
        g12_roc_curves, g13_pr_curves, g14_confusion_matrix, g15_pembanding_pembaur,
    ]
    dibuat = [res for fn in fungsi if (res := fn()) is not None]
    print(f"\nSelesai: {len(dibuat)}/{len(fungsi)} grafik dibuat di {DIR_GRAFIK}\\{{png,svg,pdf}}:")
    for n in dibuat:
        print(" -", n)


if __name__ == "__main__":
    main()
