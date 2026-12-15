"""Cek keterlacakan angka di hasil/rekap_hasil.md: setiap angka `0,ddd` di dalam backtick
harus ada (dibulatkan 3 desimal) di CSV sumbernya (subfolder _arsip_zambia tidak dihitung).
Setelah baris "Sumber: ... x.csv, y.csv", angka hanya dicocokkan dengan CSV yang disebut di baris itu,
sampai baris Sumber berikutnya atau judul "## " berikutnya. Di luar itu, semua hasil/csv/*.csv dipakai.

    python alat/cek_rekap.py      -> cetak angka yang tak tertelusur; exit 1 bila ada
"""
import glob
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from konfigurasi.jalur import HASIL, HASIL_CSV

# Angka turunan yang memang tidak ada di CSV (selisih dua angka yang masing-masing tertelusur):
ABAIKAN: set[str] = {
    "-0,224", "0,224",   # RQ1 TBscreen: 0,974 - 0,750 (progres1)
    "-0,169", "0,169",   # RQ1 Zambia: 0,915 - 0,746 (progres1)
    "-0,065", "-0,077", "-0,097",   # RQ4B derau: AUC per SNR - AUC bersih 0,683 (progres9)
}

_BACKTICK = re.compile(r"`([^`]*)`")
_ANGKA = re.compile(r"-?\b0,\d{3}\b")
_CSV = re.compile(r"[\w/]+\.csv")


def _nilai_csv(folder_csv):
    """{nama file: set nilai numerik dibulatkan 3 desimal}"""
    nilai = {}
    for jalur in glob.glob(os.path.join(folder_csv, "*.csv")):   # non-rekursif
        df = pd.read_csv(jalur)
        isi = set()
        for kolom in df.columns:
            angka = pd.to_numeric(df[kolom], errors="coerce").dropna()
            isi.update(round(float(v), 3) for v in angka)
        nilai[os.path.basename(jalur)] = isi
    return nilai


def angka_tak_tertelusur(teks_md: str, folder_csv: str, abaikan: set[str]) -> list[str]:
    per_file = _nilai_csv(folder_csv)
    semua = set().union(*per_file.values()) if per_file else set()
    boleh = semua
    hasil = []
    for baris in teks_md.splitlines():
        if baris.startswith("## "):
            boleh = semua
        elif baris.startswith("Sumber:"):
            nama = [os.path.basename(n) for n in _CSV.findall(baris)]
            boleh = set().union(*(per_file.get(n, set()) for n in nama)) if nama else semua
        for isi in _BACKTICK.findall(baris):
            for s in _ANGKA.findall(isi):
                if s in abaikan or s in hasil:
                    continue
                if round(float(s.replace(",", ".")), 3) not in boleh:
                    hasil.append(s)
    return hasil


if __name__ == "__main__":
    with open(os.path.join(HASIL, "rekap_hasil.md"), encoding="utf-8") as f:
        sisa = angka_tak_tertelusur(f.read(), HASIL_CSV, ABAIKAN)
    print("\n".join(sisa))
    sys.exit(1 if sisa else 0)
