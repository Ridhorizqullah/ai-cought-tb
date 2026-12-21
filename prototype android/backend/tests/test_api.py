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


def _wav_batuk_sintetis():
    sr = 16000
    t = np.zeros(sr * 3, dtype=np.float32)
    rng = np.random.default_rng(0)
    for pos in (int(0.4 * sr), int(1.4 * sr)):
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

        r_ok = client.post(
            "/api/v1/triage",
            files={"audio": ("batuk.wav", _wav_batuk_sintetis(), "audio/wav")},
            data={"coughdur": "3", "fever": "1"},
        )
        assert r_ok.status_code == 200, r_ok.text
        d = r_ok.json()["data"]
        assert d["zona"] in {"hijau", "kuning", "merah"}
        assert "penafian" in d
