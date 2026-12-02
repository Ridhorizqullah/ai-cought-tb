"""Metadata pasien Zambia (GHAI_Final_Data_2023.csv), diindeks dengan ID grup 'ZAM_<barcode>'."""
import pandas as pd

from konfigurasi.jalur import META_ZAMBIA


def muat_metadata_zambia():
    m = pd.read_csv(META_ZAMBIA, encoding="utf-8-sig", low_memory=False)
    m["barcode"] = m["barcode"].astype(str)
    for c in m.select_dtypes("object"):
        m[c] = m[c].str.strip()
    return m.drop_duplicates("barcode").set_index("ZAM_" + m.drop_duplicates("barcode")["barcode"])
