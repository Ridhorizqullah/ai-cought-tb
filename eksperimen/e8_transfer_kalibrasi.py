"""
Evaluasi transfer kalibrasi & triase 3 zona: TBscreen (latih/kalibrasi) -> Zambia (validasi eksternal murni).

    python eksperimen/e8_transfer_kalibrasi.py

Tidak ada parameter model, kalibrator Platt, maupun ambang zona yang di-fit ulang di Zambia.
Membandingkan transfer langsung vs Prior-Odds Adjustment (Saerens dkk., 2002) ke prevalensi Zambia.
Zona SELALU ditentukan dari skor sebelum penyesuaian dengan ambang TBscreen; Prior-Odds hanya mengubah angka persen
yang ditampilkan dan ECE/Brier (jadi zona kedua baris Zambia identik).
Keluaran: hasil/csv/progres11_transfer_kalibrasi.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluasi.auc import auc
from konfigurasi.dataset_config import ambil_config
from konfigurasi.jalur import HASIL_CSV
from model.fusi import Fusi
from model.model_klinis import ModelKlinis
from pelatihan.cv_oof import cv_oof
from pelatihan.latih_fusi import oof_klinis
from pelatihan.model import model
from triase.aturan_zona import cari_ambang, tentukan_zona
from triase.kalibrasi import Platt, brier, ece, sesuaikan_prior
from triase.ketidakpastian import dari_klip

warnings.filterwarnings("ignore")


def _skor_pasien(g, y, p):
    d = pd.DataFrame({"g": g, "y": y, "p": p}).dropna()
    return d.groupby("g").agg(y=("y", "first"), p=("p", "mean"), p_sd=("p", "std"), n_klip=("p", "size"))


def _evaluasi(nama, y, p_zona, p_cal, sp, atr):
    """p_zona: skor untuk keputusan zona (sebelum prior-odds); p_cal: skor yang ditampilkan (untuk ECE/Brier/AUC)."""
    n_klip = sp["n_klip"].values
    u = dari_klip(sp["p_sd"].values, n_klip)
    z = np.array([tentukan_zona(p_zona[i], u[i], n_klip[i], atr) for i in range(len(y))], dtype=object)
    h, k, m, tb = z == "hijau", z == "kuning", z == "merah", y == 1
    return dict(
        skenario=nama, n_pasien=len(y), n_tb=int(tb.sum()), prevalensi=float(tb.mean()),
        roc_auc=auc(y, p_cal), pr_auc=float(average_precision_score(y, p_cal)),
        ece=ece(y, p_cal), brier=brier(y, p_cal),
        npv_hijau=float((y[h] == 0).mean()) if h.any() else np.nan,
        ppv_merah=float((y[m] == 1).mean()) if m.any() else np.nan,
        sens_dirujuk=float((~h & tb).sum() / tb.sum()),
        spes_hijau=float((h & ~tb).sum() / (~tb).sum()),
        persen_hijau=float(h.mean()), persen_kuning=float(k.mean()), persen_merah=float(m.mean()),
    )


def main():
    tbs, zam = ambil_config("tbscreen"), ambil_config("zambia")
    Xt, mt = tbs.muat_stat()
    Xz, mz = zam.muat_stat()

    # 1. Latih penuh di TBscreen (audio HGB, klinis 6 gejala umum, Fusi, Platt, AturanZona)
    lip_tbs = tbs.peta_lipatan()
    sp_tbs_oof = _skor_pasien(mt["grup"].values, mt["y"].values, cv_oof(Xt, mt["y"].values, mt["grup"].values, 5))
    pasien_t = list(sp_tbs_oof.index)
    yt = sp_tbs_oof["y"].values.astype(int)
    Gt = tbs.muat_gejala(pasien_t)
    pk_tbs_oof = oof_klinis(Gt, yt, lip_tbs.reindex(pasien_t).values)
    fusi = Fusi().fit(sp_tbs_oof["p"].values, pk_tbs_oof, yt)
    pf_tbs_oof = fusi.predict_proba(sp_tbs_oof["p"].values, pk_tbs_oof)
    platt = Platt().fit(pf_tbs_oof, yt)
    pc_tbs = platt.predict(pf_tbs_oof)
    atr_tbs = cari_ambang(pc_tbs, yt, u=dari_klip(sp_tbs_oof["p_sd"].values, sp_tbs_oof["n_klip"].values))

    m_audio = model().fit(Xt, mt["y"].values)
    m_klinis = ModelKlinis().fit(Gt, yt)

    # 2. Terapkan langsung ke Zambia TANPA refit apa pun
    sp_zam = _skor_pasien(mz["grup"].values, mz["y"].values, m_audio.predict_proba(Xz)[:, 1])
    pasien_z = list(sp_zam.index)
    yz = sp_zam["y"].values.astype(int)
    Gz = zam.muat_gejala(pasien_z)
    pk_z = m_klinis.predict_proba(Gz)
    pf_z = fusi.predict_proba(sp_zam["p"].values, pk_z)
    pc_z_langsung = platt.predict(pf_z)

    pi_src, pi_tgt = float(yt.mean()), float(yz.mean())
    pc_z_prior = sesuaikan_prior(pc_z_langsung, pi_src, pi_tgt)

    hasil = [
        _evaluasi("TBscreen (internal OOF)", yt, pc_tbs, pc_tbs, sp_tbs_oof, atr_tbs),
        _evaluasi("Zambia (tanpa prior-odds)", yz, pc_z_langsung, pc_z_langsung, sp_zam, atr_tbs),
        _evaluasi("Zambia (dengan prior-odds)", yz, pc_z_langsung, pc_z_prior, sp_zam, atr_tbs),
    ]
    df = pd.DataFrame(hasil)
    print(df.round(3).to_string(index=False))
    os.makedirs(HASIL_CSV, exist_ok=True)
    out = os.path.join(HASIL_CSV, "progres11_transfer_kalibrasi.csv")
    df.to_csv(out, index=False)
    print(f"\nTersimpan: {out}")


if __name__ == "__main__":
    main()
