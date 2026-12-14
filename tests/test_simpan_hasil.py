import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluasi.simpan_hasil import simpan_per_dataset


def test_baris_dataset_lain_dipertahankan(tmp_path):
    f = tmp_path / "p1.csv"
    pd.DataFrame({"pengujian": ["A"], "auc_pasien": [0.75]}).to_csv(f, index=False)   # lama, tanpa kolom dataset
    out = simpan_per_dataset(pd.DataFrame({"pengujian": ["A"], "auc_pasien": [0.70]}), str(f), "zambia")
    assert sorted(out["dataset"]) == ["tbscreen", "zambia"]


def test_jalan_ulang_mengganti_baris_dataset_sama(tmp_path):
    f = tmp_path / "p1.csv"
    simpan_per_dataset(pd.DataFrame({"pengujian": ["A"], "auc_pasien": [0.70]}), str(f), "zambia")
    out = simpan_per_dataset(pd.DataFrame({"pengujian": ["A"], "auc_pasien": [0.71]}), str(f), "zambia")
    assert len(out) == 1 and out.loc[0, "auc_pasien"] == 0.71


def test_versi_praproses_dicatat_pada_baris_baru(tmp_path):
    f = tmp_path / "p1.csv"
    out = simpan_per_dataset(pd.DataFrame({"pengujian": ["A"], "auc_pasien": [0.70]}), str(f), "zambia", versi="v123")
    assert out.loc[0, "versi_praproses"] == "v123"
    assert pd.read_csv(f).loc[0, "versi_praproses"] == "v123"
