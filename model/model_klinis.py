"""Regresi logistik atas 9 gejala klinis (imputasi median untuk nilai kosong)."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from konfigurasi.config import KOLOM_GEJALA, KOLOM_TERLARANG


class ModelKlinis:
    def __init__(self, C=1.0):
        self.pipa = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                                  LogisticRegression(C=C, class_weight="balanced", max_iter=1000))

    @staticmethod
    def _cek(X):
        kol = set(getattr(X, "columns", KOLOM_GEJALA))
        assert not kol & set(KOLOM_TERLARANG), f"kolom terlarang: {kol & set(KOLOM_TERLARANG)}"
        assert kol <= set(KOLOM_GEJALA), f"kolom di luar daftar gejala: {kol - set(KOLOM_GEJALA)}"

    def fit(self, X, y):
        self._cek(X)
        self.pipa.fit(np.asarray(X, float), y)
        return self

    def predict_proba(self, X):
        self._cek(X)
        return self.pipa.predict_proba(np.asarray(X, float))[:, 1]

    def parameter(self):
        """Untuk diekspor ke aplikasi (median imputasi, rata-rata, simpangan baku, koefisien, intersep)."""
        imp, sk, lr = self.pipa.steps[0][1], self.pipa.steps[1][1], self.pipa.steps[2][1]
        return dict(kolom=KOLOM_GEJALA, median=imp.statistics_.tolist(), rata=sk.mean_.tolist(),
                    simpangan=sk.scale_.tolist(), koef=lr.coef_[0].tolist(), intersep=float(lr.intercept_[0]))
