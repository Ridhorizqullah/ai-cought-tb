import importlib.util
import os

import pandas as pd
import pytest

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = "v448432"


@pytest.fixture
def vis(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("e7_visualisasi", os.path.join(AKAR, "eksperimen", "e7_visualisasi.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "HASIL_CSV", str(tmp_path))
    monkeypatch.setattr(m, "DIR_GRAFIK", str(tmp_path / "grafik"))
    monkeypatch.setattr(m, "VERSI_PRAPROSES", V)
    return m


def _progres1(tmp_path):
    baris = []
    for ds, dev in (("tbscreen", "pixel"), ("zambia", "recorder")):
        for uji, auc in (("A. split ACAK per klip (bocor)", 0.95), ("A. split per PASIEN (benar)", 0.75)):
            baris.append(dict(dataset=ds, pengujian=uji, kelompok="semua", auc_pasien=auc, ci_bawah=auc - 0.05, ci_atas=auc + 0.05))
        for uji in ("B. oof_gabungan", "B. dalam_perangkat"):
            baris.append(dict(dataset=ds, pengujian=uji, kelompok=dev, auc_pasien=0.7, ci_bawah=0.6, ci_atas=0.8))
    pd.DataFrame(baris).assign(versi_praproses=V).to_csv(tmp_path / "progres1_bocor_dan_perangkat.csv", index=False)


def test_label_dataset_dengan_dan_tanpa_kolom(vis):
    assert list(vis._label_dataset(pd.DataFrame({"dataset": ["zambia", "tbscreen"]}))) == ["Zambia", "TBscreen"]
    assert list(vis._label_dataset(pd.DataFrame({"x": [1]}))) == ["TBscreen"]


def test_grafik_rq1_dibuat_untuk_dua_dataset(vis, tmp_path):
    _progres1(tmp_path)
    assert vis.g1_leakage() == "grafik_leakage.png"
    assert vis.g2_perangkat() == "grafik_perangkat.png"


def test_lintas_negara_memuat_batang_dalam_negara(vis):
    d = pd.DataFrame(dict(latih=["kenya", "zambia", "kenya", "zambia"], uji=["zambia", "kenya", "kenya", "zambia"],
                          standardisasi="tidak", auc=[0.57, 0.61, 0.75, 0.746], ci_bawah=0.5, ci_atas=0.8))
    sub = vis._data_lintas(d)
    assert list(sub["label"]) == ["TBscreen -> TBscreen (CV)", "TBscreen -> Zambia", "Zambia -> Zambia (CV)", "Zambia -> TBscreen"]


def test_grafik_pembanding_pembaur(vis, tmp_path):
    pd.DataFrame(dict(pembanding=["tebak kohort", "tebak klinik", "tebak asal dataset"], dataset=["tbscreen", "zambia", "gabungan"],
                      n_pasien=[123, 364, 487], auc=[0.917, 0.612, 1.0], versi_praproses=V)).to_csv(
        tmp_path / "progres12_pembanding_pembaur.csv", index=False)
    assert vis.g15_pembanding_pembaur() == "pembanding_pembaur.png"
    assert (tmp_path / "grafik" / "png" / "pembanding_pembaur.png").exists()
