"""Pemuat Zambia (CIDRZ): daftar wav berlabel, deteksi batuk, fitur. `a` = hasil argparse skrip pemanggil."""
import os
import re
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.io import wavfile

from konfigurasi.jalur import CACHE, CONTOH, HASIL_CSV, META_ZAMBIA, ZAMBIA
from praproses_audio.baca_audio import baca_audio
from praproses_audio.deteksi_batuk import deteksi_batuk
from praproses_audio.fitur_klip import fitur_klip
from praproses_audio.konstanta import N_MEL, SR, VERSI_PRAPROSES

ZAM, META_ZAM = ZAMBIA, META_ZAMBIA


def kerja_zambia(path, ambang_db, simpan_dir=None, awalan="", fn=fitur_klip, bentuk=(4 * N_MEL,)):
    try:
        x = baca_audio(path)
        klip, st = deteksi_batuk(x, ambang_db)
        st["durasi"] = len(x) / SR
        feats = [fn(k) for k in klip]
        if simpan_dir and klip:      # simpan_dir hanya diisi untuk file contoh terpilih
            os.makedirs(simpan_dir, exist_ok=True)
            for j, k in enumerate(klip[:3]):
                nama = awalan + re.sub(r"[^\w\-]+", "_", os.path.basename(path))
                wavfile.write(os.path.join(simpan_dir, f"{nama}_{j}.wav"), SR,
                              (k / (np.abs(k).max() + 1e-9) * 30000).astype(np.int16))
        return (np.stack(feats) if feats else np.zeros((0,) + bentuk, np.float32)), st
    except Exception as e:
        return np.zeros((0,) + bentuk, np.float32), dict(n_segmen=0, n_pendek=0, n_panjang=0, n_klip=0,
                                                         durasi=0.0, galat=str(e)[:80])


def daftar_zambia():
    m = pd.read_csv(META_ZAM, encoding="utf-8-sig", low_memory=False)
    label = dict(zip(m["barcode"].astype(str), (m["ground_truth_tb"].astype(str).str.strip().str.lower() == "pos").astype(int)))
    baris = []
    for d in sorted(os.listdir(ZAM)):
        if not (d.startswith("Audio-Recorder") or "Phone" in d):
            continue
        perangkat = "recorder" if d.startswith("Audio") else "phone" + d.split("Phone ")[1][0]
        klinik = d.replace("Audio-Recorder-", "").split(" Phone")[0]
        for r, _, fs in os.walk(os.path.join(ZAM, d)):
            for f in fs:
                b = re.match(r"(\d\d-399-\d{4})", f)
                if f.lower().endswith(".wav") and b and b.group(1) in label:
                    baris.append((os.path.join(r, f), b.group(1), perangkat, klinik, label[b.group(1)]))
    return pd.DataFrame(baris, columns=["path", "barcode", "perangkat", "klinik", "y"])


def pilih_contoh(fl, n):
    """n file acak (seed tetap) per kombinasi perangkat x label -> {path: awalan nama file}."""
    pilih = fl.groupby(["perangkat", "y"], group_keys=False).apply(lambda g: g.sample(min(n, len(g)), random_state=0))
    return {r.path: f"{r.perangkat}_{'TB' if r.y else 'nonTB'}_{r.klinik}_" for r in pilih.itertuples()}


def muat_zambia(a, fn=fitur_klip, bentuk=(4 * N_MEL,), nama=""):
    """fn(klip)->array berbentuk `bentuk` per klip (default: fitur statistik (256,)). nama = akhiran cache."""
    tag = f"zam{nama}_a{a.ambang_db}_{a.batas_file}_{VERSI_PRAPROSES}"
    f_x, f_m = os.path.join(CACHE, tag + "_X.npy"), os.path.join(CACHE, tag + "_meta.csv")
    f_s = os.path.join(HASIL_CSV, "statistik_deteksi_zambia.csv")
    os.makedirs(os.path.dirname(f_s), exist_ok=True)
    if os.path.exists(f_x) and not a.segarkan:
        print(f"Zambia: dimuat dari cache ({f_x})")
        return np.load(f_x), pd.read_csv(f_m)
    fl = daftar_zambia()
    print(f"Zambia: {len(fl)} file wav berlabel dari {fl.barcode.nunique()} pasien")
    if a.batas_file:
        fl = fl.sample(min(a.batas_file, len(fl)), random_state=0).reset_index(drop=True)
    print(f"Zambia: deteksi batuk + fitur pada {len(fl)} file ({a.pekerja} proses)...", flush=True)
    t0 = time.time()
    contoh = pilih_contoh(fl, a.contoh_per_grup) if a.contoh else {}
    if contoh:
        os.makedirs(CONTOH, exist_ok=True)
        for f in os.listdir(CONTOH):          # buang contoh lama supaya tidak tercampur
            if f.endswith(".wav"):
                os.remove(os.path.join(CONTOH, f))
        print(f"Contoh batuk: {len(contoh)} file dipilih ({a.contoh_per_grup} per perangkat x label) -> {CONTOH}")
    hasil = Parallel(n_jobs=a.pekerja, verbose=5)(
        delayed(kerja_zambia)(p, a.ambang_db, CONTOH if p in contoh else None, contoh.get(p, ""),
                              fn, bentuk)
        for p in fl["path"])
    stat = pd.DataFrame([h[1] for h in hasil])
    stat.insert(0, "file", fl["path"].map(os.path.basename))
    stat["perangkat"], stat["barcode"], stat["y"] = fl["perangkat"], fl["barcode"], fl["y"]
    stat.to_csv(f_s, index=False)
    parts, meta = [], []
    for h, (_, r) in zip(hasil, fl.iterrows()):
        if len(h[0]):
            parts.append(h[0])
            meta.append(pd.DataFrame({"grup": "ZAM_" + r.barcode, "y": r.y, "perangkat": r.perangkat,
                                      "kohort": r.klinik}, index=range(len(h[0]))))
    X, meta = np.concatenate(parts), pd.concat(meta, ignore_index=True)
    os.makedirs(CACHE, exist_ok=True)
    np.save(f_x, X)
    meta.to_csv(f_m, index=False)
    ringkas_deteksi(stat)
    print(f"Zambia selesai: {len(meta):,} klip, {meta.grup.nunique()} pasien, {time.time() - t0:.0f} dtk")
    return X, meta


def ringkas_deteksi(stat):
    print("\n--- Ringkasan deteksi batuk Zambia (statistik per file: statistik_deteksi_zambia.csv) ---")
    print(f"file diproses={len(stat)} | tanpa klip sama sekali={(stat.n_klip == 0).sum()} | "
          f"galat baca={stat['galat'].notna().sum() if 'galat' in stat else 0}")
    q = stat["n_klip"].quantile([.1, .5, .9]).values
    print(f"klip per file: p10={q[0]:.0f}  median={q[1]:.0f}  p90={q[2]:.0f} | "
          f"segmen dibuang: pendek={stat.n_pendek.sum()}  panjang={stat.n_panjang.sum()}")
    print(stat.groupby("perangkat").agg(file=("file", "size"), klip=("n_klip", "sum"),
                                        median_klip=("n_klip", "median")).to_string())
    print("Kalau median klip per file sangat besar/kecil, cek contoh (--contoh) dan atur --ambang-db.\n")
