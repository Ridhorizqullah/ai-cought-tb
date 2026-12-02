"""Kalibrasi probabilitas (Platt / isotonic) dan ECE."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from model.fusi import logit


def ece(y, p, bins=10):
    """Expected Calibration Error: bin lebar sama, selisih rata-rata |frekuensi TB - rata-rata skor| dibobot jumlah."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((b == i).sum() / len(y) * abs(y[b == i].mean() - p[b == i].mean()) for i in range(bins) if (b == i).any()))


def brier(y, p):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


class Platt:
    def fit(self, p, y):
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y)
        return self

    def predict(self, p):
        return self.lr.predict_proba(logit(p)[:, None])[:, 1]

    def parameter(self):
        return dict(metode="platt", a=float(self.lr.coef_[0][0]), b=float(self.lr.intercept_[0]))


class Isotonic:
    def fit(self, p, y):
        self.iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y)
        return self

    def predict(self, p):
        return self.iso.predict(p)

    def parameter(self):
        return dict(metode="isotonic", x=self.iso.X_thresholds_.tolist(), y=self.iso.y_thresholds_.tolist())


METODE = {"platt": Platt, "isotonic": Isotonic}


def kalibrasi_oof(p, y, metode="platt", k=5, seed=1, lipatan=None):
    """Skor terkalibrasi out-of-fold: kalibrator dilatih pada pasien lain, diterapkan pada pasien lipatan ini."""
    p, y = np.asarray(p, float), np.asarray(y)
    out = np.zeros(len(p))
    if lipatan is not None:
        lip = np.asarray(lipatan)
        splits = [(lip != f, lip == f) for f in np.unique(lip)]
    else:
        splits = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(p, y))
    for tr, te in splits:
        out[te] = METODE[metode]().fit(p[tr], y[tr]).predict(p[te])
    return out
