"""Gejala klinis Zambia (9 variabel) -> tabel numerik. Kolom terlarang (label/rontgen Google/lab) tidak pernah dimuat."""
import os

import numpy as np
import pandas as pd

from konfigurasi.config import KOLOM_GEJALA, KOLOM_TERLARANG
from konfigurasi.jalur import TBSCREEN
from pemuat_data.metadata_zambia import muat_metadata_zambia

LAMA_BATUK = {"no cough": 0, "<1wk": 1, "1-2wks": 2, "3-4wks": 3, ">4weeks": 4}
YA_TIDAK = {"yes": 1, "no": 0}


def _minggu_ke_ordinal(v):
    if pd.isna(v):
        return np.nan
    v = float(v)
    return 0.0 if v <= 0 else (1.0 if v < 1 else (2.0 if v <= 2 else (3.0 if v <= 4 else 4.0)))


def _gejala_tbscreen(grup):
    m = pd.read_csv(os.path.join(TBSCREEN, "Metadata.csv"))
    m["grup"] = "TBS_" + m["subject"].astype(str)
    m = m.drop_duplicates("grup").set_index("grup").reindex(list(grup))
    out = pd.DataFrame(index=m.index, columns=KOLOM_GEJALA, dtype=float)
    out["coughdur"] = m["cough_drtn"].map(_minggu_ke_ordinal)
    out["haemoptysis"] = pd.to_numeric(m["cough_bld"], errors="coerce")
    out["fever"] = pd.to_numeric(m["fever"], errors="coerce")
    out["ngtsweats"] = pd.to_numeric(m["nght_swts"], errors="coerce")
    out["weightloss"] = pd.to_numeric(m["un_wght_loss"], errors="coerce")
    out["prev_tb"] = (pd.to_numeric(m["prev_tb"], errors="coerce") > 0).astype(float).where(m["prev_tb"].notna())
    return out


def muat_gejala(grup, meta=None, dataset="zambia"):
    """grup: ID 'TBS_<subject>' atau 'ZAM_<barcode>'. Mengembalikan DataFrame (indeks = grup, kolom = KOLOM_GEJALA)."""
    assert not set(KOLOM_GEJALA) & set(KOLOM_TERLARANG)
    if dataset == "tbscreen":
        out = _gejala_tbscreen(grup)
        assert set(out.columns) == set(KOLOM_GEJALA)
        return out
    meta = muat_metadata_zambia() if meta is None else meta
    d = meta.reindex(list(grup))[KOLOM_GEJALA]                       # hanya kolom gejala yang diambil dari metadata
    out = pd.DataFrame(index=d.index)
    for c in KOLOM_GEJALA:
        s = d[c].astype("string").str.strip().str.lower()
        out[c] = s.map(LAMA_BATUK if c == "coughdur" else YA_TIDAK).astype(float)
    assert set(out.columns) == set(KOLOM_GEJALA)
    return out
