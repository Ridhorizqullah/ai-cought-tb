import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from konfigurasi.config import PENAFIAN
from praproses_audio.deteksi_batuk import deteksi_batuk
from triase.aturan_zona import AturanZona, cari_ambang, keluaran_triase, tentukan_zona
from triase.ketidakpastian import dari_ensemble, dari_klip


def test_nol_klip_selalu_kuning_dan_penafian_ada():
    a = AturanZona(0.3, 0.6)
    assert tentukan_zona(None, 0.0, 0, a) == "kuning"
    out = keluaran_triase(float("nan"), np.inf, 0, a)
    assert out["zona"] == "kuning" and out["skor_persen"] is None and out["penafian"] == PENAFIAN
    for p in (0.1, 0.45, 0.9):
        assert keluaran_triase(p, 0.01, 20, a)["penafian"] == PENAFIAN


def test_tiga_zona_dan_ketidakpastian_tinggi_jadi_kuning():
    a = AturanZona(0.3, 0.6, u_maks=0.05)
    assert [tentukan_zona(p, 0.01, 20, a) for p in (0.1, 0.45, 0.9)] == ["hijau", "kuning", "merah"]
    assert tentukan_zona(0.9, 0.2, 20, a) == "kuning"                 # terlalu tidak pasti
    assert tentukan_zona(0.9, 0.01, 2, a) == "kuning"                 # klip terlalu sedikit


def test_cari_ambang_menjaga_sensitivitas_target():
    rng = np.random.default_rng(0)
    y = np.array([1] * 100 + [0] * 200)
    p = np.where(y == 1, rng.beta(4, 3, 300), rng.beta(2, 4, 300))
    a = cari_ambang(p, y, target_sens=0.9, target_spes=0.7)
    assert (p[y == 1] >= a.t_hijau).mean() >= 0.9
    assert a.t_merah >= a.t_hijau
    assert (p[y == 0] >= a.t_merah).mean() <= 0.31


def test_ketidakpastian():
    assert np.isinf(dari_klip(0.2, 0))
    assert np.isclose(dari_klip(0.2, 4), 0.1)
    assert np.allclose(dari_ensemble(np.array([[0.2, 0.5], [0.4, 0.5]])), [0.1, 0.0])


def test_deteksi_batuk_mengembalikan_rentang_waktu():
    x = np.zeros(16000 * 3, np.float32)
    x[16000:16000 + 4000] = 0.5 * np.random.default_rng(0).standard_normal(4000)
    klip, st = deteksi_batuk(x, rentang=True)
    assert len(st["rentang_detik"]) == len(klip) == 1
    mulai, akhir = st["rentang_detik"][0]
    assert 0.9 <= mulai <= 1.1 and 1.2 <= akhir <= 1.4
    assert "rentang_detik" not in deteksi_batuk(x)[1]                  # perilaku lama tidak berubah
