"""Vektor fitur 256 dimensi per klip: mean/std/max/min log-mel per pita."""
import numpy as np

from praproses_audio.logmel import logmel


def fitur_klip(x):
    """Level dinormalkan per klip supaya sama antar perangkat. -> (256,) float32."""
    L = logmel(x / (np.abs(x).max() + 1e-9)).T
    return np.concatenate([L.mean(0), L.std(0), L.max(0), L.min(0)]).astype(np.float32)
