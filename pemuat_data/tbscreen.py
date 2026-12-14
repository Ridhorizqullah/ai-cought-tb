"""Pemuat TBscreen: (a) fitur siap pakai dataset (mel+VGGish), (b) fitur dari wav mentah."""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from konfigurasi.jalur import CACHE, TBSCREEN
from praproses_audio.baca_audio import baca_audio
from praproses_audio.fitur_klip import fitur_klip
from praproses_audio.konstanta import VERSI_PRAPROSES

TBS = os.path.join(TBSCREEN, "Passive_coughs")        # batuk pasif (dipakai skrip gabungan)
ROOT = TBSCREEN


def fitur_satu(jenis_dir, nama):
    mel = os.path.join(jenis_dir, "Melspectrogram_numpy", "pytorch_embeddings", nama + ".npy")
    vgg = os.path.join(jenis_dir, "Melspectrogram_numpy", "Vggish_embeddings", nama + ".npy")
    if not (os.path.exists(mel) and os.path.exists(vgg)):
        return None
    try:
        m = np.load(mel)                       # (64, T)
        v = np.load(vgg).reshape(-1, 64)       # (96, 64)
    except Exception:
        return None
    return np.concatenate([m.mean(1), m.std(1), m.max(1), m.min(1), v.mean(0), v.std(0)])


def muat(jenis, segarkan=False, pekerja=8):
    d = os.path.join(ROOT, "Passive_coughs" if jenis == "passive" else "Forced_coughs")
    df = pd.read_csv(os.path.join(d, f"{'Passive' if jenis == 'passive' else 'Forced'}_coughs.csv"),
                     low_memory=False)
    total_csv = len(df)
    cache = os.path.join(CACHE, f"fitur_{jenis}.npz")

    X = None
    if os.path.exists(cache) and not segarkan:
        z = np.load(cache)
        if int(z["n_csv"]) == total_csv:
            print(f"Fitur dimuat dari cache: {cache}")
            X, idx = z["X"], z["idx"]
        else:
            print("Cache tidak cocok dengan CSV, memuat ulang dari disk...")

    if X is None:
        namas = list(df["path"])
        print(f"Memuat fitur {total_csv:,} klip dari disk ({pekerja} thread)...", flush=True)
        t0 = time.time()
        hasil = []
        with ThreadPoolExecutor(max_workers=pekerja) as ex:
            for i, f in enumerate(ex.map(lambda n: fitur_satu(d, n), namas), 1):
                hasil.append(f)
                if i % 2000 == 0 or i == total_csv:
                    print(f"  {i:,}/{total_csv:,} klip | {time.time() - t0:.0f} dtk", flush=True)
        idx = np.array([i for i, f in enumerate(hasil) if f is not None])
        X = np.vstack([hasil[i] for i in idx])
        os.makedirs(CACHE, exist_ok=True)
        np.savez(cache, X=X, idx=idx, n_csv=total_csv)
        print(f"Fitur disimpan ke cache: {cache}")

    df = df.iloc[idx].reset_index(drop=True)
    ada = df["Label"].isin(["TB", "NTB"]).values          # buang klip tanpa label
    if not ada.all():
        print(f"{(~ada).sum()} klip tanpa label dibuang")
        X, df = X[ada], df[ada].reset_index(drop=True)
    y = (df["Label"] == "TB").astype(int).values
    print(f"{len(df):,} batuk dimuat dari {total_csv:,} baris CSV | "
          f"{df['subject'].nunique()} pasien | TB={y.sum():,} non-TB={(1-y).sum():,}")
    return X, y, df


def kerja_tbscreen(nama, fn=fitur_klip):
    try:
        x = baca_audio(os.path.join(TBS, "Audio_files", nama + ".wav"))
        nz = np.flatnonzero(np.abs(x) > 1e-6)              # buang padding nol TBscreen
        return fn(x[nz[0]:nz[-1] + 1]) if len(nz) else None
    except Exception:
        return None


def muat_tbscreen(a, fn=fitur_klip, nama=""):
    """fn(klip)->array per klip (default: fitur statistik (256,)). nama = akhiran cache, beda untuk tiap fn."""
    tag = f"tbs_wav{nama}_{a.batas_file}_{VERSI_PRAPROSES}"
    f_x, f_m = os.path.join(CACHE, f"{tag}_X.npy"), os.path.join(CACHE, f"{tag}_meta.csv")
    if os.path.exists(f_x) and not a.segarkan:
        print(f"TBscreen: dimuat dari cache ({f_x})")
        return np.load(f_x), pd.read_csv(f_m)
    df = pd.read_csv(os.path.join(TBS, "Passive_coughs.csv"), low_memory=False)
    ada = {f[:-4] for f in os.listdir(os.path.join(TBS, "Audio_files")) if f.endswith(".wav")}
    df = df[df["path"].isin(ada) & df["Label"].isin(["TB", "NTB"])].reset_index(drop=True)
    if a.batas_file:
        df = df.sample(min(a.batas_file * 10, len(df)), random_state=0).reset_index(drop=True)
    print(f"TBscreen: mengekstrak fitur {len(df):,} klip dari wav ({a.pekerja} proses)...", flush=True)
    t0 = time.time()
    hasil = Parallel(n_jobs=a.pekerja, batch_size=64, verbose=5)(delayed(kerja_tbscreen)(n, fn) for n in df["path"])
    ok = np.array([h is not None for h in hasil])
    X, df = np.stack([h for h in hasil if h is not None]), df[ok].reset_index(drop=True)
    meta = pd.DataFrame({"grup": "TBS_" + df["subject"].astype(str), "y": (df["Label"] == "TB").astype(int),
                         "perangkat": df["device"], "kohort": df["cohort"]})
    os.makedirs(CACHE, exist_ok=True)
    np.save(f_x, X)
    meta.to_csv(f_m, index=False)
    print(f"TBscreen selesai: {len(meta):,} klip, {meta.grup.nunique()} pasien, {time.time() - t0:.0f} dtk")
    return X, meta
