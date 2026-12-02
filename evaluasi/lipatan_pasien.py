"""Pembagian validasi silang per pasien (tanpa kebocoran)."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def lipatan_pasien(y, grup, k, seed=0):
    """[(idx_latih, idx_uji)] -- tidak ada pasien yang muncul di latih dan uji sekaligus."""
    y = np.asarray(y)
    return list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
                .split(np.zeros(len(y)), y, groups=np.asarray(grup)))
