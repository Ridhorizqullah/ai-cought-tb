import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pelatihan.bersihkan_label import bersihkan_cl, bersihkan_klinis, pasien_berisiko_cl, tandai_klinis


def _meta():
    return pd.DataFrame({
        "type_tb": ["No TBdx", "clinical dx", "bact.conf", "bact.conf"],
        "ground_truth_tb": ["neg", "neg", "pos", "pos"],
        "culture_results": ["no tb", "no tb", "tb", "no tb"]}, index=["ZAM_a", "ZAM_b", "ZAM_c", "ZAM_d"])


def test_tandai_klinis():
    t = tandai_klinis(_meta())
    assert list(t["dx_klinis_neg"]) == [False, True, False, False]
    assert list(t["lab_tak_cocok_pos"]) == [False, False, False, True]


def _data():
    g = np.repeat(["ZAM_a", "ZAM_b", "ZAM_c", "ZAM_d"], 3)
    y = np.repeat([0, 0, 1, 1], 3)
    return g, y


def test_bersihkan_klinis_buang_hanya_menyentuh_data_latih():
    g, y = _data()
    tr = np.arange(0, 9)                                  # pasien a, b, c; pasien d = data uji
    tr2, y2 = bersihkan_klinis(tr, y, g, tandai_klinis(_meta()), "buang")
    assert set(g[tr2]) == {"ZAM_a", "ZAM_c"}              # b (clinical dx) dibuang
    assert np.isin(tr2, tr).all() and (y2 == y).all()
    assert (y2[9:] == y[9:]).all()                        # label uji tidak berubah


def test_bersihkan_klinis_balik_mengubah_label_hanya_di_data_latih():
    g, y = _data()
    tr = np.arange(0, 9)
    tr2, y2 = bersihkan_klinis(tr, y, g, tandai_klinis(_meta()), "balik")
    assert (y2[g == "ZAM_b"] == 1).all()                  # clinical dx -> positif
    assert (y2[9:] == y[9:]).all()                        # pasien d (uji, kultur tak cocok) tidak disentuh
    assert set(g[tr2]) == {"ZAM_a", "ZAM_b", "ZAM_c"}


def test_confident_learning_menandai_label_terbalik():
    rng = np.random.default_rng(0)
    y = np.array([0] * 40 + [1] * 40)
    p = np.where(y == 1, rng.uniform(0.6, 0.95, 80), rng.uniform(0.05, 0.4, 80))
    p[3], p[45] = 0.95, 0.05                              # dua label salah jelas
    curiga = pasien_berisiko_cl(p, y, maks_frac=0.2)
    assert curiga[3] and curiga[45] and curiga.sum() <= 16


def test_bersihkan_cl_subset_data_latih(monkeypatch):
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(30), 4)
    y = np.repeat(np.arange(30) % 2, 4)
    X = rng.normal(size=(len(g), 5)) + y[:, None]
    tr = np.arange(0, 80)
    tr2, y2 = bersihkan_cl(tr, X, y, g, k=3)
    assert np.isin(tr2, tr).all() and (y2 == y).all()
