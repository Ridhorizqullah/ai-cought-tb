import os
import sys

import numpy as np
import pytest
from scipy.io import wavfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluasi.auc_ci import auc_ci
from evaluasi.lipatan_pasien import lipatan_pasien
from evaluasi.skor_pasien import skor_pasien
from konfigurasi import jalur
from praproses_audio.baca_audio import baca_audio
from praproses_audio.deteksi_batuk import deteksi_batuk
from praproses_audio.fitur_klip import fitur_klip


def test_deteksi_batuk_menemukan_ledakan():
    x = np.zeros(16000 * 3, np.float32)
    x[16000:16000 + 4000] = 0.5 * np.random.default_rng(0).standard_normal(4000)
    klip, st = deteksi_batuk(x)
    assert st["n_klip"] == len(klip) == 1


def test_fitur_klip_bentuk_256():
    assert fitur_klip(np.random.default_rng(0).standard_normal(8000).astype(np.float32)).shape == (256,)


def test_baca_audio_stereo_dan_44k(tmp_path):
    path = tmp_path / "a.WAV"
    wavfile.write(str(path), 44100, (np.random.default_rng(0).standard_normal((44100, 2)) * 3000).astype(np.int16))
    x = baca_audio(str(path))
    assert x.ndim == 1 and abs(len(x) - 16000) <= 1


def test_lipatan_tanpa_tumpang_tindih():
    grup = np.repeat(np.arange(40), 5)
    y = np.repeat(np.arange(40) % 2, 5)
    for latih, uji in lipatan_pasien(y, grup, k=5):
        assert set(grup[latih]).isdisjoint(set(grup[uji]))


def test_agregasi_pasien_tanpa_klip():
    df = skor_pasien(np.array(["a", "a", "b"]), np.array([1, 1, 0]), np.array([0.9, 0.7, np.nan]))
    assert list(df.index) == ["a"]
    assert df.loc["a", "p"] == pytest.approx(0.8)


def test_auc_ci_mengapit_nilai():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 80)
    auc, lo, hi = auc_ci(y, y + rng.normal(0, 1, 80))
    assert lo <= auc <= hi


def test_jalur_data_ada():
    assert os.path.isdir(jalur.TBSCREEN) and os.path.isdir(jalur.ZAMBIA)


def test_standardisasi_per_sumber():
    from pelatihan.standardisasi import standardisasi_per_sumber
    X = np.vstack([np.full((5, 3), 10.0), np.full((5, 3), -4.0)]) + np.random.default_rng(0).normal(size=(10, 3))
    s = np.array(["kenya"] * 5 + ["zambia"] * 5)
    Z = standardisasi_per_sumber(X, s)
    for nama in ["kenya", "zambia"]:
        assert np.allclose(Z[s == nama].mean(0), 0, atol=1e-6)
    assert np.isfinite(standardisasi_per_sumber(np.ones((4, 2)), np.array(list("aabb")))).all()   # kolom konstan


def test_cmvn_klip():
    from pelatihan.standardisasi import cmvn_klip
    L = np.random.default_rng(0).normal(5.0, 2.0, (2, 64, 100)).astype(np.float32)
    Z = cmvn_klip(L)
    assert np.allclose(Z.mean(-1), 0.0, atol=1e-5)
    assert np.allclose(Z.std(-1), 1.0, atol=1e-5)


def test_oof_fusi_dan_kalibrasi_dengan_lipatan():
    from pelatihan.latih_fusi import oof_fusi
    from triase.kalibrasi import kalibrasi_oof
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 25)
    lip = np.repeat(np.arange(5), 10)
    p1, p2 = rng.uniform(0.1, 0.9, 50), rng.uniform(0.1, 0.9, 50)
    pf = oof_fusi(p1, p2, y, lipatan=lip)
    pc = kalibrasi_oof(pf, y, "platt", lipatan=lip)
    assert pf.shape == (50,) and pc.shape == (50,) and np.all((pc >= 0) & (pc <= 1))


def test_dataset_config_dan_gejala_tbscreen():
    from konfigurasi.dataset_config import ambil_config
    from model.model_klinis import ModelKlinis
    c_tbs, c_zam = ambil_config("tbscreen"), ambil_config("zambia")
    assert c_tbs.prefix_grup == "TBS_" and c_zam.prefix_grup == "ZAM_"
    assert c_tbs.file_lipatan != c_zam.file_lipatan
    G = c_tbs.muat_gejala(["TBS_PID_1A", "TBS_PID_10A", "TBS_PID_10C"])
    assert G.shape == (3, 9)
    mk = ModelKlinis().fit(G, np.array([1, 1, 0]))
    assert mk.predict_proba(G).shape == (3,)


def test_cnn_bentuk_keluaran_dan_batas_parameter():
    import torch
    from model.cnn_kecil import CNNKecil
    m = CNNKecil()
    assert m(torch.zeros(4, 1, 64, 100)).shape == (4,)
    assert sum(p.numel() for p in m.parameters()) <= 100_000


def test_logmel_klip_bentuk_tetap():
    from praproses_audio.logmel_klip import logmel_klip
    for n in (4000, 16000):
        assert logmel_klip(np.random.default_rng(0).standard_normal(n).astype(np.float32)).shape == (64, 100)


def test_campur_derau_snr_tepat():
    from praproses_audio.campur_derau import campur_derau
    rng = np.random.default_rng(0)
    x, d = rng.standard_normal(16000), rng.standard_normal(16000)
    y = campur_derau(x, d, snr_db=10)
    assert abs(10 * np.log10(np.mean(x ** 2) / np.mean((y - x) ** 2)) - 10) < 0.1


def test_campur_derau_derau_lebih_pendek_diulang_dan_diam():
    from praproses_audio.campur_derau import campur_derau
    assert campur_derau(np.ones(16000), np.ones(4000), 5).shape == (16000,)
    x = np.ones(100, np.float32)
    assert np.array_equal(campur_derau(x, np.zeros(50), 5), x)        # derau diam -> tanpa perubahan


def test_fitur_derau_bentuk_dan_deterministik():
    from praproses_audio.fitur_derau import SNR, fitur_derau
    klip = np.random.default_rng(1).standard_normal(12000).astype(np.float32) * 0.1
    a, b = fitur_derau(klip), fitur_derau(klip)
    assert a.shape == (1 + len(SNR), 256) and np.array_equal(a, b)
    assert not np.allclose(a[0], a[-1])                                # SNR 0 dB mengubah fitur
