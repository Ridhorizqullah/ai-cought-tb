"""Pelatihan model audio (CNN / ResNet / BiLSTM) dengan CV per pasien, bobot tiap lipatan disimpan."""
import copy
import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from evaluasi.auc import auc
from evaluasi.lipatan_pasien import lipatan_pasien
from evaluasi.skor_pasien import skor_pasien
from konfigurasi.config import MAKS_PARAM
from konfigurasi.jalur import HASIL
from model.bilstm import BiLSTM
from model.cnn_kecil import CNNKecil
from model.resnet_kecil import ResNetKecil
from pemuat_data.dataset_torch import KlipDataset, hitung_statistik

N_FITUR = {"mel": 64, "mfcc": 40}


def buat_model(nama, jenis):
    m = {"cnn": lambda: CNNKecil(), "resnet": lambda: ResNetKecil(), "bilstm": lambda: BiLSTM(N_FITUR[jenis])}[nama]()
    assert sum(p.numel() for p in m.parameters()) <= MAKS_PARAM
    return m


def jumlah_parameter(nama, jenis):
    return sum(p.numel() for p in buat_model(nama, jenis).parameters())


def batasi_per_pasien(idx, g, maks, rng):
    """Maksimal `maks` klip acak per pasien (diundi ulang tiap panggilan)."""
    if not maks:
        return idx
    d = pd.DataFrame({"i": idx, "g": g[idx]}).sample(frac=1, random_state=int(rng.integers(1 << 30)))
    return d.groupby("g").head(maks)["i"].values


@torch.no_grad()
def prediksi(model, ds, idx, batch=512):
    """Probabilitas TB per klip untuk indeks idx (urutan sama dengan idx)."""
    model.eval()
    idx = np.asarray(idx)
    return np.concatenate([torch.sigmoid(model(ds.ambil(idx[i:i + batch])[0])).numpy()
                           for i in range(0, len(idx), batch)])


def spec_augment(xb, rng, max_f=8, max_t=15):
    """SpecAugment (Park et al. 2019): mask pita frekuensi & rentang waktu acak hanya saat latih."""
    xb = xb.clone()
    _, _, F, T = xb.shape
    f0 = int(rng.integers(0, max(1, F - max_f)))
    t0 = int(rng.integers(0, max(1, T - max_t)))
    xb[:, :, f0:f0 + int(rng.integers(1, min(max_f, F) + 1)), :] = 0.0
    xb[:, :, :, t0:t0 + int(rng.integers(1, min(max_t, T) + 1))] = 0.0
    return xb


def latih_satu(nama, jenis, X, y, g, idx_tr, epoch=20, sabar=5, batch=128, lr=1e-3, maks_klip=60,
               seed=0, min_epoch=4, cetak=print):
    """Latih satu model pada klip idx_tr.

    Early stopping stabil: ~1/5 pasien dari DATA LATIH jadi validasi; kriteria = rata-rata AUC pasien validasi pada
    3 epoch terakhir (bukan satu epoch), bobot dipulihkan ke epoch dengan kriteria terbaik. Klip per pasien diundi
    ulang tiap epoch (maks_klip) supaya pasien yang batuknya banyak tidak mendominasi.
    Mengembalikan (model, mu, sd, info).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx_tr = np.asarray(idx_tr)
    sub_tr, sub_va = lipatan_pasien(y[idx_tr], g[idx_tr], 5, seed)[0]
    tr, va = idx_tr[sub_tr], idx_tr[sub_va]
    va = batasi_per_pasien(va, g, 40, np.random.default_rng(seed))
    mu, sd = hitung_statistik(X, tr, jenis)
    ds = KlipDataset(X, y, jenis, mu, sd)
    model = buat_model(nama, jenis)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epoch)
    pos_w = torch.tensor((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), dtype=torch.float32)
    kriteria = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    riwayat, terbaik, state, ep_terbaik, tunggu = [], -1.0, None, 0, 0
    for ep in range(1, epoch + 1):
        model.train()
        urut = rng.permutation(batasi_per_pasien(tr, g, maks_klip, rng))
        for i in range(0, len(urut), batch):
            b = urut[i:i + batch]
            if len(b) < 2:                          # BatchNorm butuh > 1 contoh
                continue
            xb, yb = ds.ambil(b)
            xb = spec_augment(xb, rng)
            opt.zero_grad()
            kriteria(model(xb), yb).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        s = skor_pasien(g[va], y[va], prediksi(model, ds, va))
        a = auc(s["y"], s["p"])
        riwayat.append(0.5 if np.isnan(a) else a)
        halus = float(np.mean(riwayat[-3:]))
        cetak(f"    epoch {ep:2d}  AUC pasien validasi={riwayat[-1]:.3f}  (halus 3 epoch={halus:.3f})")
        if ep >= min_epoch and halus > terbaik:
            terbaik, state, ep_terbaik, tunggu = halus, copy.deepcopy(model.state_dict()), ep, 0
        elif ep >= min_epoch:
            tunggu += 1
            if tunggu >= sabar:
                break
    if state is None:                               # tidak pernah mencapai min_epoch
        state, ep_terbaik, terbaik = copy.deepcopy(model.state_dict()), len(riwayat), riwayat[-1]
    model.load_state_dict(state)
    return model, mu, sd, dict(epoch_terbaik=ep_terbaik, auc_validasi=terbaik)


def jalur_bobot(jenis, nama, tag, k):
    """Bobot satu lipatan; VERSI_PRAPROSES di nama file agar bobot dari praproses lama tidak dipakai ulang."""
    from praproses_audio.konstanta import VERSI_PRAPROSES
    return os.path.join(HASIL, "bobot", f"{jenis}_{nama}_{tag}_{VERSI_PRAPROSES}_lipatan{k}.pt")


def simpan_lipatan(y, g, k, nama_berkas="lipatan_zambia.csv"):
    """Daftar pasien per lipatan (agar eksperimen bisa diulang dan dipakai ulang oleh skrip lain)."""
    lip = np.full(len(y), -1)
    for i, (_, te) in enumerate(lipatan_pasien(y, g, k)):
        lip[te] = i
    d = pd.DataFrame({"grup": g, "lipatan": lip}).drop_duplicates()
    os.makedirs(os.path.join(HASIL, "lipatan"), exist_ok=True)
    d.to_csv(os.path.join(HASIL, "lipatan", nama_berkas), index=False)
    return d


def cv_audio(nama, jenis, X, y, g, k=5, epoch=15, sabar=4, maks_klip=30, tag=None, lanjut=True, cetak=print,
             pembersih=None):
    """CV per pasien. Bobot tiap lipatan -> jalur_bobot(...) = hasil/bobot/{jenis}_{nama}_{tag}_{versi}_lipatan{i}.pt.

    lanjut=True: lipatan yang bobotnya sudah ada dimuat, bukan dilatih ulang (bisa dilanjutkan setelah terputus).
    pembersih(tr, te) -> (tr_baru, y_latih): hanya untuk DATA LATIH. tr_baru harus himpunan bagian dari tr dan y_latih
    hanya dipakai melatih; pengujian selalu memakai label asli y.
    Mengembalikan (oof per klip, daftar info per lipatan).
    """
    tag = tag or f"e{epoch}m{maks_klip}"
    oof, info, t0 = np.full(len(y), np.nan), [], time.time()
    os.makedirs(os.path.join(HASIL, "bobot"), exist_ok=True)
    for i, (tr, te) in enumerate(lipatan_pasien(y, g, k)):
        y_latih = y
        if pembersih:
            tr_asli = tr
            tr, y_latih = pembersih(tr_asli, te)
            assert np.isin(tr, tr_asli).all(), "pembersih menambah sampel di luar data latih"
            assert (y_latih[te] == y[te]).all(), "pembersih mengubah label data uji"
        assert set(g[tr]).isdisjoint(set(g[te])), "pasien yang sama di data latih dan uji"
        f = jalur_bobot(jenis, nama, tag, i)
        if lanjut and os.path.exists(f):
            d = torch.load(f, weights_only=False)
            model = buat_model(nama, jenis)
            model.load_state_dict(d["state"])
            mu, sd, inf = d["mu"], d["sd"], d["info"]
            cetak(f"  lipatan {i + 1}/{k}: bobot dimuat dari {os.path.basename(f)}")
        else:
            cetak(f"  lipatan {i + 1}/{k}: latih {len(tr):,} klip, uji {len(te):,} klip")
            model, mu, sd, inf = latih_satu(nama, jenis, X, y_latih, g, tr, epoch, sabar, maks_klip=maks_klip, seed=i, cetak=cetak)
            torch.save(dict(state=model.state_dict(), mu=mu, sd=sd, info=inf, jenis=jenis, nama=nama, tag=tag), f)
        oof[te] = prediksi(model, KlipDataset(X, y, jenis, mu, sd), te)
        info.append(inf)
        s = skor_pasien(g[te], y[te], oof[te])
        cetak(f"    -> epoch terbaik {inf['epoch_terbaik']} | AUC pasien uji lipatan={auc(s['y'], s['p']):.3f} | "
              f"{time.time() - t0:.0f} dtk")
    return oof, info
