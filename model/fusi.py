"""Fusi (stacking) skor audio dan skor klinis: regresi logistik atas logit kedua skor."""
import numpy as np
from sklearn.linear_model import LogisticRegression


def logit(p, eps=1e-4):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


class Fusi:
    def __init__(self):
        self.lr = LogisticRegression(class_weight="balanced", max_iter=1000)

    def _z(self, p_audio, p_klinis):
        return np.column_stack([logit(p_audio), logit(p_klinis)])

    def fit(self, p_audio, p_klinis, y):
        self.lr.fit(self._z(p_audio, p_klinis), y)
        return self

    def predict_proba(self, p_audio, p_klinis):
        return self.lr.predict_proba(self._z(p_audio, p_klinis))[:, 1]

    def parameter(self):
        return dict(koef_audio=float(self.lr.coef_[0][0]), koef_klinis=float(self.lr.coef_[0][1]),
                    intersep=float(self.lr.intercept_[0]))
