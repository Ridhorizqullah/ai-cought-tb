"""Parameter audio bersama. Ubah di sini, berlaku untuk semua modul praproses_audio."""
import zlib

import numpy as np

SR = 16000                       # semua audio di-resample ke 16 kHz mono
WIN, HOP = 400, 160              # 25 ms / 10 ms
N_FFT, N_MEL = 1024, 64
F_MIN, F_MAKS = 100.0, 8000.0    # rentang pita log-mel (Hz)
GAP = 15                         # gabungkan bagian aktif yang berjarak < 150 ms
PAD = int(0.05 * SR)             # konteks 50 ms di kiri/kanan batuk
MIN_SEG, MAKS_SEG = int(0.10 * SR), int(3.0 * SR)   # segmen <0,1 dtk atau >3 dtk dibuang
HPF_HZ = 100                     # high-pass sebelum menghitung energi deteksi batuk
RENTANG_DB = 35.0                # ambang deteksi minimal (puncak persentil 99,5 - RENTANG_DB)
CREST_MIN = 3.0                  # klip dengan crest factor di bawah ini dianggap bukan batuk (bicara/stasioner)

# Versi praproses: berubah otomatis bila salah satu parameter di atas berubah. Dipakai di nama cache dan di CSV hasil,
# supaya cache/angka dari pengaturan lama tidak pernah tercampur dengan yang baru.
VERSI_PRAPROSES = "v%06d" % (zlib.crc32(repr((SR, WIN, HOP, N_FFT, N_MEL, F_MIN, F_MAKS, GAP, PAD, MIN_SEG, MAKS_SEG,
                                              HPF_HZ, RENTANG_DB, CREST_MIN)).encode()) % 10 ** 6)
