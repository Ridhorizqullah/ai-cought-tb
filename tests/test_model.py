import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pelatihan.latih_audio import N_FITUR, buat_model, cv_audio, jumlah_parameter
from pemuat_data.dataset_torch import KlipDataset, hitung_statistik, potong_atau_pad, ubah_fitur
from praproses_audio.fitur_mfcc import mfcc_delta


@pytest.mark.parametrize("nama", ["cnn", "resnet", "bilstm"])
@pytest.mark.parametrize("jenis", ["mel", "mfcc"])
def test_bentuk_keluaran_dan_batas_parameter(nama, jenis):
    m = buat_model(nama, jenis)
    assert m(torch.zeros(4, 1, N_FITUR[jenis], 100)).shape == (4,)
    assert jumlah_parameter(nama, jenis) <= 100_000


def test_mfcc_delta_bentuk():
    assert mfcc_delta(np.random.default_rng(0).normal(size=(3, 64, 100))).shape == (3, 40, 100)


def test_potong_atau_pad_100_frame():
    assert potong_atau_pad(np.ones((64, 98))).shape == (64, 100)
    assert potong_atau_pad(np.ones((64, 130))).shape == (64, 100)
    assert potong_atau_pad(np.ones((64, 98)))[:, -2:].sum() == 0          # di-pad nol


def test_dataset_torch_bentuk_dan_standardisasi():
    rng = np.random.default_rng(0)
    X, y = rng.normal(5, 3, size=(40, 64, 98)).astype(np.float16), np.arange(40) % 2
    for jenis, f in (("mel", 64), ("mfcc", 40)):
        mu, sd = hitung_statistik(X, np.arange(40), jenis)
        xb, yb = KlipDataset(X, y, jenis, mu, sd).ambil(np.arange(40))
        assert xb.shape == (40, 1, f, 100) and yb.shape == (40,)
        assert abs(float(xb.mean())) < 0.3


@pytest.mark.parametrize("nama,jenis", [("cnn", "mel"), ("resnet", "mfcc"), ("bilstm", "mfcc"), ("bilstm", "mel")])
def test_cv_audio_tanpa_kebocoran_dan_nol_klip_aman(tmp_path, monkeypatch, nama, jenis):
    import pelatihan.latih_audio as la
    monkeypatch.setattr(la, "HASIL", str(tmp_path))                  # bobot uji tidak masuk hasil/ sungguhan
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(30), 6)
    y = np.repeat(np.arange(30) % 2, 6)
    X = rng.normal(size=(len(g), 64, 98)).astype(np.float16)
    oof, info = cv_audio(nama, jenis, X, y, g, k=3, epoch=1, sabar=1, maks_klip=4, lanjut=False, cetak=lambda *_: None)
    assert not np.isnan(oof).any() and len(info) == 3
    assert len(list((tmp_path / "bobot").glob("*.pt"))) == 3          # satu bobot per lipatan
