import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from konfigurasi.config import KOLOM_GEJALA, KOLOM_TERLARANG
from model.fusi import Fusi
from model.model_klinis import ModelKlinis
from pemuat_data.gejala_klinis import muat_gejala
from triase.kalibrasi import Isotonic, Platt, ece, kalibrasi_oof


def test_kolom_terlarang_tidak_ada_di_gejala():
    assert not set(KOLOM_GEJALA) & set(KOLOM_TERLARANG)
    assert {"tb_predictions", "abn_predictions"} <= set(KOLOM_TERLARANG)


def test_muat_gejala_data_sungguhan_nilai_kosong_aman():
    g = ["ZAM_01-399-0818", "ZAM_tidak-ada"]
    d = muat_gejala(g)
    assert list(d.columns) == KOLOM_GEJALA and d.shape == (2, 9)
    assert d.iloc[1].isna().all() and not d.iloc[0].isna().all()


def test_model_klinis_menolak_kolom_terlarang_dan_toleran_nan():
    X = pd.DataFrame(np.random.default_rng(0).integers(0, 2, (60, 9)).astype(float), columns=KOLOM_GEJALA)
    X.iloc[0, 0] = np.nan
    y = (X["fever"].fillna(0).values > 0).astype(int)
    p = ModelKlinis().fit(X, y).predict_proba(X)
    assert p.shape == (60,) and np.isfinite(p).all()
    with pytest.raises(AssertionError):
        ModelKlinis().fit(X.assign(tb_predictions=0.5), y)


def test_fusi_dan_kalibrasi():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    pa = np.clip(0.5 + 0.2 * (y - 0.5) + rng.normal(0, 0.15, 300), 0.01, 0.99)
    pk = np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.15, 300), 0.01, 0.99)
    pf = Fusi().fit(pa, pk, y).predict_proba(pa, pk)
    assert pf.shape == (300,) and ((pf > 0) & (pf < 1)).all()
    for cls in (Platt, Isotonic):
        assert ((cls().fit(pa, y).predict(pa) >= 0) & (cls().fit(pa, y).predict(pa) <= 1)).all()
    assert ece(y, kalibrasi_oof(pa, y, "platt")) < ece(y, np.clip(pa * 0.3, 0, 1))      # kalibrasi memperbaiki skor miring
