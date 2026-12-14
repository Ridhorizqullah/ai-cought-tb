"""Pembanding pembaur: tebak TB hanya dari kelompok pasien (kohort/klinik), tanpa audio."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def auc_tebak_kelompok(grup: np.ndarray, kelompok: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Input per klip/baris. Skor pasien = proporsi pasien TB di kelompoknya (in-sample, sengaja sederhana).
    Mengembalikan (AUC level pasien, jumlah pasien)."""
    d = pd.DataFrame({"g": np.asarray(grup), "k": np.asarray(kelompok), "y": np.asarray(y)})
    p = d.groupby("g").agg(k=("k", "first"), y=("y", "first"))
    skor = p["k"].map(p.groupby("k")["y"].mean())
    return float(roc_auc_score(p["y"], skor)), len(p)
