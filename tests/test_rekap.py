import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gambar_bab4.rekap_tabel import bangun_rekap


def test_rekap_menggabungkan_dan_melaporkan_csv_yang_belum_ada(tmp_path):
    pd.DataFrame([dict(skenario="kenya -> zambia", latih="kenya", uji="zambia", standardisasi="tidak", n_pasien_uji=364,
                       n_tb_uji=60, auc=0.56, ci_bawah=0.47, ci_atas=0.63, sens=0.7, spes=0.37)]).to_csv(
        tmp_path / "progres3_lintas_negara.csv", index=False)
    tabel, hilang = bangun_rekap(str(tmp_path))
    assert len(tabel) == 1 and tabel.loc[0, "auc"] == 0.56 and tabel.loc[0, "n_pasien"] == 364
    assert "progres4_kombinasi_model.csv" in hilang and "progres3_lintas_negara.csv" not in hilang


def test_rekap_memuat_pembanding_pembaur(tmp_path):
    pd.DataFrame([dict(pembanding="tebak kohort", dataset="tbscreen", n_pasien=123, auc=0.9)]).to_csv(
        tmp_path / "progres12_pembanding_pembaur.csv", index=False)
    tabel, hilang = bangun_rekap(str(tmp_path))
    assert "progres12_pembanding_pembaur.csv" not in hilang
    assert tabel.loc[0, "auc"] == 0.9 and tabel.loc[0, "n_pasien"] == 123
