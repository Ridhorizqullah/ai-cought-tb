"""Simpan CSV hasil per dataset: baris dataset lain dipertahankan, baris dataset yang sama diganti."""
import os

import pandas as pd


def simpan_per_dataset(baru: pd.DataFrame, jalur: str, dataset: str, versi: str | None = None) -> pd.DataFrame:
    """versi = VERSI_PRAPROSES yang menghasilkan baris baru (dicatat di kolom versi_praproses)."""
    baru = baru.assign(dataset=dataset)
    if versi is not None:
        baru = baru.assign(versi_praproses=versi)
    gabung = baru
    if os.path.exists(jalur):
        lama = pd.read_csv(jalur)
        if "dataset" not in lama:
            lama.insert(0, "dataset", "tbscreen")   # CSV lama (sebelum kolom dataset) hanya berisi TBscreen
        gabung = pd.concat([lama[lama["dataset"] != dataset], baru], ignore_index=True)
    gabung = gabung[["dataset"] + [k for k in gabung.columns if k != "dataset"]].reset_index(drop=True)
    gabung.to_csv(jalur, index=False)
    return gabung
