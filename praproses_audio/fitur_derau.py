"""Fitur klip bersih + beberapa versi berderau ESC-50 (dipanggil per klip oleh pemuat_data)."""
import os
import zlib
from functools import lru_cache

import numpy as np
import pandas as pd

from konfigurasi.jalur import ESC50
from praproses_audio.baca_audio import baca_audio
from praproses_audio.campur_derau import campur_derau
from praproses_audio.fitur_klip import fitur_klip
from praproses_audio.konstanta import SR

# ESC-50 tidak punya kelas percakapan/keramaian; ini pengganti lingkungan ramai (lalu lintas, langkah kaki, rumah tangga).
KATEGORI = ("car_horn", "engine", "siren", "footsteps", "vacuum_cleaner", "washing_machine")
SNR = (20, 10, 5, 0)


@lru_cache(maxsize=None)
def bank_derau(kategori=KATEGORI):
    """Daftar audio derau 16 kHz untuk kategori terpilih (dimuat sekali per proses)."""
    e = pd.read_csv(os.path.join(ESC50, "meta", "esc50.csv"))
    return [baca_audio(os.path.join(ESC50, "audio", f)) for f in e[e["category"].isin(kategori)]["filename"]]


def potong_derau(d, n, rng, coba=10):
    """Jendela sepanjang n dari klip derau d; pilih yang tidak diam (klip ESC-50 sering berisi jeda hening)."""
    if len(d) <= n:
        return d
    terbaik, daya = None, -1.0
    for _ in range(coba):
        o = int(rng.integers(0, len(d) - n + 1))
        w = d[o:o + n]
        p = float(np.mean(w ** 2))
        if p > daya:
            terbaik, daya = w, p
        if p > 1e-6:
            break
    return terbaik


def fitur_derau(klip, kategori=KATEGORI, snr=SNR, seed=0):
    """(1 + len(snr), 256): baris 0 = bersih, lalu satu baris per SNR. Derau dipilih deterministik dari isi klip."""
    rng = np.random.default_rng(zlib.crc32(klip.tobytes()) ^ seed)
    bank = bank_derau(tuple(kategori))
    n = potong_derau(bank[int(rng.integers(len(bank)))], len(klip), rng)
    return np.stack([fitur_klip(klip)] + [fitur_klip(campur_derau(klip, n, s)) for s in snr])
