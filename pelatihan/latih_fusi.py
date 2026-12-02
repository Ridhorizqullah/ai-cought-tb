"""Model klinis dan fusi dengan lipatan pasien yang SAMA dengan model audio (supaya skor out-of-fold sebanding)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from konfigurasi.jalur import CACHE
from model.fusi import Fusi
from model.model_klinis import ModelKlinis
from pelatihan.latih_audio import simpan_lipatan


def peta_lipatan(k=5, ambang_db=12.0, dataset="tbscreen"):
    """Series grup -> nomor lipatan, identik dengan lipatan yang dipakai model audio (juga disimpan ke hasil/lipatan/)."""
    from konfigurasi.dataset_config import ambil_config
    return ambil_config(dataset).peta_lipatan(k=k, ambang_db=ambang_db)


def oof_klinis(G, y, lipatan):
    """G: DataFrame gejala (indeks = pasien), y dan lipatan sejajar dengan G. Skor TB out-of-fold per pasien."""
    G, y, lipatan = G.reset_index(drop=True), np.asarray(y), np.asarray(lipatan)
    oof = np.zeros(len(y))
    for f in np.unique(lipatan):
        te = lipatan == f
        oof[te] = ModelKlinis().fit(G[~te], y[~te]).predict_proba(G[te])
    return oof


def oof_fusi(p_audio, p_klinis, y, k=5, seed=1, lipatan=None):
    """Stacking tingkat 2 dengan lipatan pasien yang sama dengan model tingkat 1 (bebas kebocoran antar-lipatan)."""
    p_audio, p_klinis, y = np.asarray(p_audio), np.asarray(p_klinis), np.asarray(y)
    oof = np.zeros(len(y))
    if lipatan is not None:
        lip = np.asarray(lipatan)
        splits = [(lip != f, lip == f) for f in np.unique(lip)]
    else:
        splits = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(p_audio, y))
    for tr, te in splits:
        oof[te] = Fusi().fit(p_audio[tr], p_klinis[tr], y[tr]).predict_proba(p_audio[te], p_klinis[te])
    return oof
