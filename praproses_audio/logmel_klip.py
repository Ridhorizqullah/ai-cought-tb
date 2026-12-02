"""Log-mel satu klip dengan bentuk tetap (64, 100) untuk CNN."""
import numpy as np

from praproses_audio.logmel import logmel


def logmel_klip(x, n_frame=100):
    """Level dinormalkan per klip. Klip <=1 detik = 98 frame -> di-pad ke 100 dengan nilai minimum. float16 (hemat memori)."""
    L = logmel(x / (np.abs(x).max() + 1e-9))
    if L.shape[1] >= n_frame:
        L = L[:, :n_frame]
    else:
        L = np.pad(L, ((0, 0), (0, n_frame - L.shape[1])), constant_values=L.min())
    return L.astype(np.float16)
