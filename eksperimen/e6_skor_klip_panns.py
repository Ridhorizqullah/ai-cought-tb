"""
Skor PANNs untuk SEMUA klip Zambia, disejajarkan baris-per-baris dengan cache fitur (.cache_fitur/zam_a12.0_0_*).

    python eksperimen/e6_skor_klip_panns.py

Urutan klip sama dengan muat_zambia (daftar_zambia -> file berurutan -> klip berurutan), dan diperiksa terhadap
jumlah klip per pasien di meta cache. Keluaran: .cache_fitur/zam_panns_a12.0.csv (satu baris per klip).
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # akar proyek
from e5_cek_batuk_panns import klip_dari_file, nilai_panns
from konfigurasi.jalur import CACHE
from praproses_audio.konstanta import VERSI_PRAPROSES
from pemuat_data.zambia import daftar_zambia

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ambang-db", type=float, default=12.0)
    ap.add_argument("--pekerja", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--potong", type=int, default=80, help="file per potongan (menghemat memori)")
    a = ap.parse_args()

    from panns_inference import AudioTagging, labels
    kelas = {l: i for i, l in enumerate(labels)}
    kelas["_nama"] = labels
    at = AudioTagging(checkpoint_path=None, device="cpu")

    fl = daftar_zambia()
    from konfigurasi.dataset_config import ambil_config
    _, meta = ambil_config("zambia").muat_stat(ambang_db=a.ambang_db)
    print(f"{len(fl)} file Zambia; cache fitur: {len(meta):,} klip. Menilai dengan PANNs...", flush=True)
    t0, hasil, n_klip_file = time.time(), [], []
    for i in range(0, len(fl), a.potong):
        sub = fl.iloc[i:i + a.potong]
        per_file = Parallel(n_jobs=a.pekerja)(delayed(klip_dari_file)(p, a.ambang_db) for p in sub["path"])
        klip = [k for ks in per_file for k in ks]
        n_klip_file += [len(ks) for ks in per_file]
        if klip:
            hasil.append(nilai_panns(klip, at, kelas))
        print(f"  {min(i + a.potong, len(fl))}/{len(fl)} file | {sum(len(h) for h in hasil):,} klip | "
              f"{time.time() - t0:.0f} dtk", flush=True)

    sk = pd.concat(hasil, ignore_index=True)
    ok = len(sk) == len(meta)
    print(f"\nJumlah klip: PANNs={len(sk):,} cache={len(meta):,} -> {'SAMA' if ok else 'BEDA!'}")
    if ok:   # periksa urutan pasien juga
        grup = np.repeat(("ZAM_" + fl["barcode"]).values, n_klip_file)
        ok = bool((grup == meta["grup"].values).all())
        print(f"Urutan pasien sejajar dengan cache: {'YA' if ok else 'TIDAK!'}")
    if not ok:
        raise SystemExit("Skor tidak sejajar dengan cache fitur; tidak disimpan.")
    sk.to_csv(os.path.join(CACHE, f"zam_panns_a{a.ambang_db}_{VERSI_PRAPROSES}.csv"), index=False)
    print(f"Tersimpan: .cache_fitur/zam_panns_a{a.ambang_db}.csv ({time.time() - t0:.0f} dtk)")


if __name__ == "__main__":
    main()
