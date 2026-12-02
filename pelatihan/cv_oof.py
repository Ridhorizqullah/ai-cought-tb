"""Prediksi out-of-fold dengan validasi silang per pasien."""
import numpy as np

from evaluasi.lipatan_pasien import lipatan_pasien
from pelatihan.model import model


def cv_oof(X, y, grup, k, per_lipatan=None):
    """per_lipatan(idx_uji, p_uji) dipanggil tiap lipatan (opsional)."""
    oof = np.full(len(y), np.nan)
    for tr, te in lipatan_pasien(y, grup, k):
        oof[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        if per_lipatan:
            per_lipatan(te, oof[te])
    return oof
