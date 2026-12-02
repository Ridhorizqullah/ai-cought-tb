"""Mencampur derau ke audio pada SNR tertentu."""
import numpy as np


def campur_derau(x, derau, snr_db):
    """x + derau yang diulang/dipotong sepanjang x dan diskala sehingga 10*log10(P_x / P_derau) = snr_db."""
    x, derau = np.asarray(x, np.float32), np.asarray(derau, np.float32)
    if len(derau) == 0 or not np.any(derau):
        return x.copy()                                   # derau diam: tidak bisa diskala
    d = np.tile(derau, int(np.ceil(len(x) / len(derau))))[:len(x)]
    px, pd_ = np.mean(x ** 2), np.mean(d ** 2)
    if pd_ == 0:                                          # potongan derau yang terpilih diam
        return x.copy()
    return (x + d * np.sqrt(px / (pd_ * 10 ** (snr_db / 10)))).astype(np.float32)
