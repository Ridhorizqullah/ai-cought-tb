"""
Fase 4b: kalibrasi, ketidakpastian, dan triase 3 zona (target sensitivitas >= 0,90) di Zambia.

    python eksperimen/e5_kalibrasi_triase.py                  # sumber = fusi terbaik di progres7_fusi_klinis.csv
    python eksperimen/e5_kalibrasi_triase.py --sumber hgb

Langkah:
  1. ECE dan Brier skor audio / klinis / fusi: mentah vs Platt vs isotonic (kalibrator dilatih pada pasien lain, out-of-fold).
  2. Ambang zona dicari pada pasien LAIN (cross-fitting, 5 lipatan) lalu dipakai pada pasien lipatan ini.
     Hijau: skor < t_hijau (t_hijau menjaring >= 90% TB di data kalibrasi); Merah: skor >= t_merah (paling banyak 30% non-TB);
     Kuning: di antaranya, atau klip < 5, atau ketidakpastian (galat baku skor atas klip) di atas persentil ke-95.
  3. Kesalahan rujukan: keputusan biner (rujuk bila skor >= t_hijau) vs 3 zona (Kuning ditunda: rekam ulang/konsultasi).
Ketidakpastian = dari_klip: sebaran skor antar klip / akar jumlah klip (1 klip -> tak hingga -> Kuning). Sebaran antar 5 model lipatan baru bermakna saat
aplikasi menjalankan kelimanya (triase/ketidakpastian.dari_ensemble).
Keluaran: hasil/csv/progres8_kalibrasi.csv, progres8_zona.csv, hasil/android/triase.json, hasil/contoh_triase.json
"""
import argparse
import json
import os
import sys
import warnings
from dataclasses import asdict

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # akar proyek
from evaluasi.auc import auc
from konfigurasi.jalur import HASIL, HASIL_CSV
from triase.aturan_zona import AturanZona, cari_ambang, keluaran_triase, tentukan_zona
from triase.kalibrasi import METODE, brier, ece, kalibrasi_oof, sesuaikan_prior
from triase.ketidakpastian import conformal_ambang, dari_klip

warnings.filterwarnings("ignore")


def metrik_zona(z, y):
    z, y = np.asarray(z), np.asarray(y)
    h, k, m, tb = z == "hijau", z == "kuning", z == "merah", y == 1
    return dict(persen_hijau=h.mean(), persen_kuning=k.mean(), persen_merah=m.mean(),
                sens_dirujuk=float((~h & tb).sum() / tb.sum()), sens_merah=float((m & tb).sum() / tb.sum()),
                npv_hijau=float((y[h] == 0).mean()) if h.any() else np.nan,
                ppv_merah=float((y[m] == 1).mean()) if m.any() else np.nan,
                tb_di_kuning=int((k & tb).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["tbscreen", "zambia"], default="tbscreen")
    ap.add_argument("--sumber", default=None, help="hgb atau <fitur>_<model>; default = fusi terbaik di progres7")
    ap.add_argument("--metode", choices=list(METODE), default="platt", help="kalibrator untuk zona")
    a = ap.parse_args()

    from konfigurasi.dataset_config import ambil_config
    cfg = ambil_config(a.dataset)
    sumber = a.sumber
    if sumber is None:
        d7 = pd.read_csv(os.path.join(HASIL_CSV, "progres7_fusi_klinis.csv"))
        sumber = d7[d7.skenario == "fusi"].sort_values("auc", ascending=False).iloc[0]["sumber_audio"]
    d = pd.read_csv(os.path.join(HASIL_CSV, f"oof_fusi_{sumber}.csv"))
    y = d["y"].values.astype(int)
    skor = {"audio": d["p_audio"].values, "klinis": d["p_klinis"].values, "fusi": d["p_fusi"].values}
    print(f"Dataset: {cfg.nama} | Sumber audio: {sumber} | {len(d)} pasien (TB={y.sum()})\n")

    lip = cfg.peta_lipatan().reindex(d["grup"].values).values
    u = dari_klip(d["p_sd"].values, d["n_klip"].values)       # per pasien, tidak bergantung label -> bebas bocor

    # ---- 1. kalibrasi (memakai lipatan pasien yang sama dengan model tingkat 1)
    kal = []
    for nama, p in skor.items():
        for metode in ["tanpa"] + list(METODE):
            pc = p if metode == "tanpa" else kalibrasi_oof(p, y, metode, lipatan=lip)
            kal.append(dict(skor=nama, kalibrasi=metode, ece=ece(y, pc), brier=brier(y, pc), auc=auc(y, pc)))
    kal = pd.DataFrame(kal)
    print("[1] Kalibrasi (ECE 10 bin; n kecil, jadi bacalah arah, bukan selisih tipis)")
    print(kal.round(3).to_string(index=False))

    # ---- 2. zona, kalibrator DAN ambang + uncertainty level keputusan dicari strictly out-of-fold (nested)
    zona_baris = []
    for nama, p in skor.items():
        z_tpp, r_tpp = np.empty(len(y), dtype=object), np.zeros(len(y), bool)
        z_cp, r_cp = np.empty(len(y), dtype=object), np.zeros(len(y), bool)
        pc_oof = np.zeros(len(y))
        for f in np.unique(lip):
            tr, te = lip != f, lip == f
            kal_f = METODE[a.metode]().fit(p[tr], y[tr])
            pc_tr, pc_te = kal_f.predict(p[tr]), kal_f.predict(p[te])
            pc_oof[te] = pc_te
            u_tr, u_te = u[tr], u[te]
            atr = cari_ambang(pc_tr, y[tr], u=u_tr)
            cp_lo, cp_hi = conformal_ambang(pc_tr, y[tr], alpha=0.10)
            atr_cp = AturanZona(cp_lo, cp_hi)
            for j, i in enumerate(np.flatnonzero(te)):
                nk = d["n_klip"].values[i]
                z_tpp[i] = tentukan_zona(pc_te[j], u_te[j], nk, atr)
                r_tpp[i] = pc_te[j] >= atr.t_hijau
                z_cp[i] = tentukan_zona(pc_te[j], 0.0, nk, atr_cp)
                r_cp[i] = pc_te[j] >= atr_cp.t_hijau
        ece_val, brier_val = ece(y, pc_oof), brier(y, pc_oof)
        for nm_met, zz, ruj in (("tpp", z_tpp, r_tpp), ("conformal_a10", z_cp, r_cp)):
            m = metrik_zona(zz, y)
            fp_biner, fn_biner = int((ruj & (y == 0)).sum()), int((~ruj & (y == 1)).sum())
            fp_merah, fn_hijau = int(((zz == "merah") & (y == 0)).sum()), int(((zz == "hijau") & (y == 1)).sum())
            m.update(skor=nama, metode_zona=nm_met, kalibrasi=a.metode, ece=ece_val, brier=brier_val,
                     fp_biner=fp_biner, fp_merah=fp_merah,
                     penurunan_fp_persen=100 * (1 - fp_merah / fp_biner) if fp_biner else np.nan,
                     fn_biner=fn_biner, fn_hijau=fn_hijau, spes_biner=float((~ruj & (y == 0)).sum() / (y == 0).sum()))
            zona_baris.append(m)
    zona = pd.DataFrame(zona_baris)[["skor", "metode_zona", "kalibrasi", "ece", "brier", "persen_hijau", "persen_kuning",
                                     "persen_merah", "sens_dirujuk", "sens_merah", "npv_hijau", "ppv_merah",
                                     "tb_di_kuning", "fp_biner", "fp_merah", "penurunan_fp_persen", "fn_biner",
                                     "fn_hijau", "spes_biner"]]
    print("\n[2] Triase 3 zona OOF: TPP vs Split Conformal (alpha=0.10)")
    print(zona.round(3).to_string(index=False))

    os.makedirs(HASIL_CSV, exist_ok=True)
    kal.to_csv(os.path.join(HASIL_CSV, "progres8_kalibrasi.csv"), index=False)
    zona.to_csv(os.path.join(HASIL_CSV, "progres8_zona.csv"), index=False)

    # ---- 3. fit penuh untuk aplikasi + contoh keluaran (dengan uncertainty level keputusan + prior-odds info)
    pf = skor["fusi"]
    kalib = METODE[a.metode]().fit(pf, y)
    pc = kalib.predict(pf)
    u_fusi = u
    aturan = cari_ambang(pc, y, u=u_fusi)
    cp_bawah, cp_atas = conformal_ambang(pc, y, alpha=0.10)
    pi_src = float(y.mean())
    pc_zambia_prior = sesuaikan_prior(pc, pi_src, 0.165)
    print(f"\n[3] Conformal set (alpha=0.10): [{cp_bawah:.3f}, {cp_atas:.3f}] | "
          f"Rata-rata skor setelah Prior-Odds ke prevalensi 16,5%: {pc.mean():.3f} -> {pc_zambia_prior.mean():.3f}")
    os.makedirs(os.path.join(HASIL, "android"), exist_ok=True)
    with open(os.path.join(HASIL, "android", "triase.json"), "w", encoding="utf-8") as f:
        json.dump(dict(dataset=cfg.nama, sumber_audio=sumber, prevalensi_sumber=pi_src,
                       kalibrasi=kalib.parameter(), aturan=asdict(aturan),
                       conformal_alpha10=[cp_bawah, cp_atas],
                       catatan=f"Ambang fit penuh pada {len(y)} pasien {cfg.nama} (bukan estimasi kinerja)."), f, indent=2)

    contoh = {}
    from praproses_audio.baca_audio import baca_audio
    from praproses_audio.deteksi_batuk import deteksi_batuk
    zz = np.array([tentukan_zona(pc[i], u_fusi[i], d["n_klip"].values[i], aturan) for i in range(len(y))], dtype=object)
    if cfg.nama == "zambia":
        from pemuat_data.zambia import daftar_zambia
        berkas = daftar_zambia()
        cari_path = lambda g_id: berkas[berkas.barcode == g_id.replace("ZAM_", "")]["path"].iloc[0]
    else:
        from konfigurasi.jalur import TBSCREEN
        df_tbs = pd.read_csv(os.path.join(TBSCREEN, "Passive_coughs", "Passive_coughs.csv"), low_memory=False)
        ada = {f[:-4] for f in os.listdir(os.path.join(TBSCREEN, "Passive_coughs", "Audio_files")) if f.endswith(".wav")}
        df_tbs = df_tbs[df_tbs["path"].isin(ada)]
        cari_path = lambda g_id: os.path.join(TBSCREEN, "Passive_coughs", "Audio_files",
                                              df_tbs[df_tbs["subject"].astype(str) == g_id.replace("TBS_", "")]["path"].iloc[0] + ".wav")
    for zn in ("hijau", "kuning", "merah"):
        idx = np.flatnonzero(zz == zn)
        if not len(idx):
            continue
        i = idx[0]
        pasien_id = d["grup"].iloc[i].replace(cfg.prefix_grup, "")
        _, st = deteksi_batuk(baca_audio(cari_path(d["grup"].iloc[i])), rentang=True)
        contoh[zn] = dict(pasien=pasien_id, label_sebenarnya="TB" if y[i] else "non-TB",
                          **keluaran_triase(pc[i], u_fusi[i], d["n_klip"].values[i], aturan, st["rentang_detik"][:5]))
    contoh["tanpa_batuk"] = keluaran_triase(None, np.inf, 0, aturan)
    with open(os.path.join(HASIL, "contoh_triase.json"), "w", encoding="utf-8") as f:
        json.dump(contoh, f, indent=2, ensure_ascii=False)
    print("\nTersimpan: progres8_kalibrasi.csv, progres8_zona.csv, hasil/android/triase.json, hasil/contoh_triase.json")


if __name__ == "__main__":
    main()
