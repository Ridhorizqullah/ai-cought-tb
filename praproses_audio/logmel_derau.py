"""Log-mel klip bersih + versi berderau ESC-50 (untuk uji ketahanan model neural). Satu derau per klip, deterministik."""
import zlib

import numpy as np

from praproses_audio.campur_derau import campur_derau
from praproses_audio.fitur_derau import KATEGORI, SNR, bank_derau, potong_derau
from praproses_audio.logmel_klip import logmel_klip


def logmel_derau(klip, kategori=KATEGORI, snr=SNR, seed=0):
    """(1 + len(snr), 64, 100) float16: indeks 0 = bersih, lalu satu per SNR (dB)."""
    rng = np.random.default_rng(zlib.crc32(klip.tobytes()) ^ seed)
    bank = bank_derau(tuple(kategori))
    n = potong_derau(bank[int(rng.integers(len(bank)))], len(klip), rng)
    return np.stack([logmel_klip(klip)] + [logmel_klip(campur_derau(klip, n, s)) for s in snr])
