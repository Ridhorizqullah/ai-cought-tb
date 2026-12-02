"""Pelatihan CNN kecil: pos_weight untuk kelas tidak seimbang, early stopping pada AUC pasien data validasi."""
import copy

import numpy as np
import torch
from torch import nn

from evaluasi.auc import auc
from evaluasi.lipatan_pasien import lipatan_pasien
from evaluasi.skor_pasien import skor_pasien
from model.cnn_kecil import CNNKecil


def _tensor(X, idx, mu, sd):
    return torch.from_numpy((X[idx].astype(np.float32) - mu) / sd).unsqueeze(1)


@torch.no_grad()
def prediksi(model, X, mu, sd, batch=512):
    """Probabilitas TB per klip."""
    model.eval()
    return np.concatenate([torch.sigmoid(model(_tensor(X, np.arange(i, min(i + batch, len(X))), mu, sd))).numpy()
                           for i in range(0, len(X), batch)])


def latih_satu(X, y, grup, epoch=30, sabar=5, batch=128, lr=1e-3, seed=0):
    """Latih satu model. Early stopping memakai ~1/6 pasien dari DATA LATIH sebagai validasi (bukan data uji).

    Mengembalikan (model terbaik, mu, sd, epoch terbaik, AUC pasien validasi).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va = lipatan_pasien(y, grup, 6, seed)[0]
    mu, sd = float(X[tr][::20].astype(np.float32).mean()), float(X[tr][::20].astype(np.float32).std() + 1e-6)
    model = CNNKecil()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    pos_w = torch.tensor((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), dtype=torch.float32)
    kriteria = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    terbaik, state, ep_terbaik, tunggu = -1.0, None, 0, 0
    for ep in range(1, epoch + 1):
        model.train()
        urut = rng.permutation(tr)
        for i in range(0, len(urut), batch):
            b = urut[i:i + batch]
            if len(b) < 2:                          # BatchNorm butuh >1 contoh
                continue
            opt.zero_grad()
            kriteria(model(_tensor(X, b, mu, sd)), torch.from_numpy(y[b].astype(np.float32))).backward()
            opt.step()
        s = skor_pasien(grup[va], y[va], prediksi(model, X[va], mu, sd))
        a = auc(s["y"], s["p"])
        a = -1.0 if np.isnan(a) else a
        print(f"    epoch {ep:2d}  AUC pasien validasi={a:.3f}", flush=True)
        if a > terbaik:
            terbaik, state, ep_terbaik, tunggu = a, copy.deepcopy(model.state_dict()), ep, 0
        else:
            tunggu += 1
            if tunggu >= sabar:
                break
    model.load_state_dict(state)
    return model, mu, sd, ep_terbaik, terbaik
