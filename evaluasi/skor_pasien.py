"""Agregasi klip -> pasien."""
import numpy as np
import pandas as pd


def skor_pasien(grup, y, p):
    """Satu baris per pasien (kolom y, p = rata-rata probabilitas klip). Pasien tanpa skor valid dibuang."""
    d = pd.DataFrame({"g": np.asarray(grup), "y": np.asarray(y), "p": np.asarray(p, float)})
    d = d.dropna(subset=["p"])
    return d.groupby("g").agg(y=("y", "first"), p=("p", "mean"))
