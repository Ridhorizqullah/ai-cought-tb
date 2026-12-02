"""Satu-satunya tempat jalur folder. Semua modul lain mengimpor dari sini."""
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # akar proyek


def _ada(*kandidat):
    # shortcut: pilih jalur pertama yang ada (unduhan sering membuat folder bersarang ganda)
    for k in kandidat:
        if os.path.isdir(k):
            return k
    return kandidat[0]


TBSCREEN = _ada(os.path.join(BASE, "data", "tbscreen", "tbscreen", "TBscreen_Dataset"),
                os.path.join(BASE, "data", "tbscreen", "TBscreen_Dataset"))
ZAMBIA = os.path.join(BASE, "data", "zambia", "Dataset Zambia")
META_ZAMBIA = os.path.join(ZAMBIA, "Metadata and Codebook", "Metadata and Codebook", "GHAI_Final_Data_2023.csv")
ESC50 = os.path.join(BASE, "data", "esc50", "ESC-50", "ESC-50-master")
COUGHVID = os.path.join(BASE, "data", "coughvid", "coughvid_20211012")

CACHE = os.path.join(BASE, ".cache_fitur")
HASIL = os.path.join(BASE, "hasil")
HASIL_CSV = os.path.join(HASIL, "csv")
CONTOH = os.path.join(HASIL, "contoh_batuk")
