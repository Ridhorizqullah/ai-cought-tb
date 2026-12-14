import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluasi.pembanding import auc_tebak_kelompok


def test_kelompok_memisahkan_sempurna():
    g = np.array(["a", "a", "b", "c"]); k = np.array(["A", "A", "A", "C"]); y = np.array([1, 1, 1, 0])
    assert auc_tebak_kelompok(g, k, y) == (1.0, 3)


def test_kelompok_tanpa_informasi():
    g = np.array(["a", "b", "c", "d"]); k = np.array(["A"] * 4); y = np.array([1, 0, 1, 0])
    assert auc_tebak_kelompok(g, k, y) == (0.5, 4)
