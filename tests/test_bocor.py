import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluasi.auc import auc
from evaluasi.skor_pasien import skor_pasien
from pelatihan.cv_oof import cv_oof
from eksperimen.e0_bukti_bocor_dan_perangkat import oof_acak_klip


def _data_identitas(n_pasien=60, klip=20, seed=0):
    """Label diacak PER PASIEN dan fitur = tanda pengenal pasien: tidak ada sinyal penyakit sama sekali."""
    rng = np.random.default_rng(seed)
    ident = rng.normal(size=(n_pasien, 8))
    label = np.arange(n_pasien) % 2
    g = np.repeat(np.arange(n_pasien), klip)
    X = ident[g] + rng.normal(scale=0.3, size=(len(g), 8))
    return X, label[g], g


def test_split_acak_per_klip_bocor_split_per_pasien_tidak():
    X, y, g = _data_identitas()
    s_bocor = skor_pasien(g, y, oof_acak_klip(X, y, 5))
    s_benar = skor_pasien(g, y, cv_oof(X, y, g, 5))
    assert auc(s_bocor["y"], s_bocor["p"]) > 0.85          # model menghafal pasien
    assert auc(s_benar["y"], s_benar["p"]) < 0.7           # tanpa sinyal asli -> sekitar 0,5
