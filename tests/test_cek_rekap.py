import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alat.cek_rekap import angka_tak_tertelusur


def test_angka_yang_ada_di_csv_lolos(tmp_path):
    pd.DataFrame({"auc": [0.7500000001]}).to_csv(tmp_path / "a.csv", index=False)
    assert angka_tak_tertelusur("AUC `0,750` dan `0,999`", str(tmp_path), set()) == ["0,999"]


def test_angka_turunan_di_abaikan_lolos(tmp_path):
    pd.DataFrame({"auc": [0.5]}).to_csv(tmp_path / "a.csv", index=False)
    assert angka_tak_tertelusur("selisih `-0,224`", str(tmp_path), {"-0,224"}) == []


def test_csv_arsip_tidak_dihitung(tmp_path):
    (tmp_path / "_arsip_zambia").mkdir()
    pd.DataFrame({"auc": [0.699]}).to_csv(tmp_path / "_arsip_zambia" / "x.csv", index=False)
    assert angka_tak_tertelusur("`0,699`", str(tmp_path), set()) == ["0,699"]


def test_beberapa_angka_dalam_satu_backtick(tmp_path):
    pd.DataFrame({"lo": [0.655], "hi": [0.841]}).to_csv(tmp_path / "a.csv", index=False)
    assert angka_tak_tertelusur("CI `[0,655–0,841]` `0,123`", str(tmp_path), set()) == ["0,123"]


def test_angka_hanya_dicocokkan_dengan_csv_di_baris_sumber(tmp_path):
    pd.DataFrame({"auc": [0.746]}).to_csv(tmp_path / "progres3.csv", index=False)
    pd.DataFrame({"sens": [0.699]}).to_csv(tmp_path / "progres8.csv", index=False)
    teks = "## RQ1\nSumber: `hasil/csv/progres3.csv`\n\nAUC `0,746` dan `0,699`\n\n## Lain\nAUC `0,699`\n"
    assert angka_tak_tertelusur(teks, str(tmp_path), set()) == ["0,699"]


def test_bagian_baru_tanpa_sumber_memakai_semua_csv(tmp_path):
    pd.DataFrame({"auc": [0.746]}).to_csv(tmp_path / "progres3.csv", index=False)
    pd.DataFrame({"sens": [0.699]}).to_csv(tmp_path / "progres8.csv", index=False)
    teks = "Sumber: `progres3.csv`\n`0,746`\n## Bab baru\n`0,699`\n"
    assert angka_tak_tertelusur(teks, str(tmp_path), set()) == []
