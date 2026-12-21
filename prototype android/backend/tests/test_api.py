"""Smoke test backend TriaBatuk: healthcheck, validasi ukuran/format, dan inferensi WAV sintetis."""
import io
import os
import sys

from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf

AKAR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AKAR)
sys.path.insert(0, BACKEND)

from app.main import app


def _wav_batuk_sintetis(posisi=(0.4, 1.4), senyap=False):
    sr = 16000
    t = np.zeros(sr * 3, dtype=np.float32)
    if not senyap:
        rng = np.random.default_rng(0)
        for p in posisi:
            pos = int(p * sr)
            t[pos:pos + int(0.25 * sr)] = 0.6 * rng.normal(size=int(0.25 * sr)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, t, sr, format="WAV")
    buf.seek(0)
    return buf


def test_health_dan_triage():
    with TestClient(app) as client:
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        assert r.json()["data"]["folds"] == 5

        r_bad = client.post("/api/v1/triage", files={"audio": ("bad.txt", b"abc", "text/plain")})
        assert r_bad.status_code == 400

        r_corrupt = client.post("/api/v1/triage", files={"audio": ("bad.wav", b"not-a-wav", "audio/wav")})
        assert r_corrupt.status_code == 400
        assert r_corrupt.json()["detail"]["code"] == "INVALID_AUDIO"

        r_silent = client.post("/api/v1/triage", files={"audio": ("silent.wav", _wav_batuk_sintetis(senyap=True), "audio/wav")})
        assert r_silent.status_code == 422
        assert r_silent.json()["detail"]["code"] == "NO_COUGH_DETECTED"

        r_single = client.post("/api/v1/triage", files={"audio": ("one.wav", _wav_batuk_sintetis(posisi=(0.4,)), "audio/wav")})
        assert r_single.status_code == 200, r_single.text
        d_single = r_single.json()["data"]
        assert d_single["ketidakpastian_persen"] is None
        assert d_single["zona"] == "kuning"

        r_ok = client.post(
            "/api/v1/triage",
            files={"audio": ("batuk.wav", _wav_batuk_sintetis(), "audio/wav")},
            data={"coughdur": "3", "fever": "1"},
        )
        assert r_ok.status_code == 200, r_ok.text
        d = r_ok.json()["data"]
        assert d["zona"] in {"hijau", "kuning", "merah"}
        assert "penafian" in d and d["alasan_zona"] and d["analisis_faktor"] and len(d["penanggulangan"]) == 3

        # Uji alur Opsi B: audio-check -> triage-fusi
        r_chk = client.post("/api/v1/audio-check", files={"audio": ("batuk.wav", _wav_batuk_sintetis(), "audio/wav")})
        assert r_chk.status_code == 200, r_chk.text
        chk = r_chk.json()["data"]
        r_fus = client.post("/api/v1/triage-fusi", json={**chk, "coughdur": 1, "fever": 0})
        assert r_fus.status_code == 200, r_fus.text
        assert r_fus.json()["data"]["alasan_zona"]

        # Verifikasi logika fusi logit: skor rendah + tanpa gejala tidak boleh terlempar ke merah
        from app.main import STATE, _skor_fusi_dan_kalibrasi
        sehat = {k: 0 for k in STATE["fusi"]["klinis"]["kolom"]}
        p_sehat, _ = _skor_fusi_dan_kalibrasi(0.10, sehat)
        assert p_sehat < STATE["aturan"].t_merah, p_sehat


def test_ffmpeg_timeout_dan_error(monkeypatch):
    import subprocess
    from app import main as m

    def _timeout(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=20)

    monkeypatch.setattr(m.subprocess, "run", _timeout)
    with TestClient(app) as client:
        r = client.post("/api/v1/triage", files={"audio": ("batuk.mp3", b"fake-mp3", "audio/mpeg")})
        assert r.status_code == 400
        assert r.json()["detail"]["code"] == "INVALID_AUDIO"
