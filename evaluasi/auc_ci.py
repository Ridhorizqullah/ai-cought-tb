"""AUC level pasien + interval kepercayaan bootstrap."""
import numpy as np
from sklearn.metrics import roc_auc_score

from evaluasi.auc import auc


def auc_ci(y, p, n=1000, seed=0):
    """(AUC, bawah, atas); CI 95% bootstrap: ambil ulang pasien dengan pengembalian. y, p sudah level pasien."""
    y, p = np.asarray(y), np.asarray(p)
    rng, h = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            h.append(roc_auc_score(y[i], p[i]))
    lo, hi = np.percentile(h, [2.5, 97.5]) if h else (float("nan"), float("nan"))
    return auc(y, p), lo, hi
