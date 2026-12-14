"""Cek keterlacakan angka di hasil/rekap_hasil.md: setiap angka `0,ddd` di dalam backtick
harus ada (dibulatkan 3 desimal) di salah satu hasil/csv/*.csv (subfolder _arsip_zambia tidak dihitung).

    python alat/cek_rekap.py      -> cetak angka yang tak tertelusur; exit 1 bila ada
"""
import glob
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from konfigurasi.jalur import HASIL, HASIL_CSV

ABAIKAN: set[str] = set()   # angka turunan (mis. selisih) yang memang tidak ada di CSV

_BACKTICK = re.compile(r"`([^`]*)`")
_ANGKA = re.compile(r"-?\b0,\d{3}\b")


def _nilai_csv(folder_csv):
    nilai = set()
    for jalur in glob.glob(os.path.join(folder_csv, "*.csv")):   # non-rekursif
        df = pd.read_csv(jalur)
        for kolom in df.columns:
            angka = pd.to_numeric(df[kolom], errors="coerce").dropna()
            nilai.update(round(float(v), 3) for v in angka)
    return nilai


def angka_tak_tertelusur(teks_md: str, folder_csv: str, abaikan: set[str]) -> list[str]:
    nilai = _nilai_csv(folder_csv)
    hasil = []
    for isi in _BACKTICK.findall(teks_md):
        for s in _ANGKA.findall(isi):
            if s in abaikan or s in hasil:
                continue
            if round(float(s.replace(",", ".")), 3) not in nilai:
                hasil.append(s)
    return hasil


if __name__ == "__main__":
    with open(os.path.join(HASIL, "rekap_hasil.md"), encoding="utf-8") as f:
        sisa = angka_tak_tertelusur(f.read(), HASIL_CSV, ABAIKAN)
    print("\n".join(sisa))
    sys.exit(1 if sisa else 0)
