"""Backend FastAPI triase batuk TB (thin-client VPS, ONNX INT8 + fusi klinis)."""
from contextlib import asynccontextmanager
import json
import os
import subprocess
import tempfile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
import numpy as np
import onnxruntime as ort
import soundfile as sf

from konfigurasi.config import KOLOM_GEJALA, N_FRAME
from praproses_audio.deteksi_batuk import deteksi_batuk
from praproses_audio.fitur_mfcc import mfcc_delta
from praproses_audio.konstanta import SR
from praproses_audio.logmel import logmel
from triase.aturan_zona import AturanZona, keluaran_triase
from triase.ketidakpastian import dari_klip

MAKS_BYTES = 5 * 1024 * 1024
EKSTENSI_OK = {".wav", ".m4a", ".mp3", ".aac", ".ogg", ".3gp", ".webm"}
STATE = {}


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _logit(p, eps=1e-4):
    p = float(np.clip(p, eps, 1.0 - eps))
    return float(np.log(p / (1.0 - p)))


def _muat_aset(model_dir):
    with open(os.path.join(model_dir, "praproses.json"), encoding="utf-8") as f:
        prap = json.load(f)
    fusi_path = os.path.join(model_dir, "fusi_mfcc_bilstm.json")
    if not os.path.exists(fusi_path):
        fusi_path = os.path.join(model_dir, "fusi.json")
    with open(fusi_path, encoding="utf-8") as f:
        fusi = json.load(f)
    triase_path = os.path.join(model_dir, "triase_mfcc_bilstm.json")
    if not os.path.exists(triase_path):
        triase_path = os.path.join(model_dir, "triase.json")
    with open(triase_path, encoding="utf-8") as f:
        triase = json.load(f)

    folds = []
    for k in range(len(prap["lipatan"])):
        sess = ort.InferenceSession(
            os.path.join(model_dir, f"model_tb_fold{k}_int8.onnx"),
            providers=["CPUExecutionProvider"],
        )
        lp = prap["lipatan"][f"lipatan{k}"]
        folds.append((sess, np.array(lp["mu"], np.float32)[:, None], np.array(lp["sd"], np.float32)[:, None]))

    atr = AturanZona(**triase["aturan"])
    return dict(folds=folds, prap=prap, fusi=fusi, triase=triase, aturan=atr)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    akar = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    model_dir = os.environ.get("MODEL_DIR", os.path.join(akar, "hasil", "android"))
    STATE.update(_muat_aset(model_dir))
    yield
    STATE.clear()


app = FastAPI(title="TriaBatuk API", version="1.0.0", lifespan=lifespan)


def _ffmpeg_16k(src, dst, msg):
    try:
        res = subprocess.run(
            ["ffmpeg", "-y", "-i", src, "-ac", "1", "-ar", str(SR), dst],
            capture_output=True,
            timeout=20,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise HTTPException(status_code=400, detail={"code": "INVALID_AUDIO", "message": msg}) from exc
    if res.returncode != 0:
        raise HTTPException(status_code=400, detail={"code": "INVALID_AUDIO", "message": msg})


def _baca_wav_16k(raw_bytes, ext):
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, f"in{ext}")
        dst = os.path.join(td, "out.wav")
        with open(src, "wb") as f:
            f.write(raw_bytes)
        if ext != ".wav":
            _ffmpeg_16k(src, dst, "Audio gagal dikonversi.")
            src = dst
        try:
            x, sr = sf.read(src, dtype="float32", always_2d=False)
        except Exception as exc:
            raise HTTPException(status_code=400, detail={"code": "INVALID_AUDIO", "message": "File audio tidak valid."}) from exc
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != SR:
            _ffmpeg_16k(src, dst, "Sample rate audio tidak valid.")
            try:
                x, _ = sf.read(dst, dtype="float32", always_2d=False)
            except Exception as exc:
                raise HTTPException(status_code=400, detail={"code": "INVALID_AUDIO", "message": "Sample rate audio tidak valid."}) from exc
        return x


def _infer_audio(klip_list):
    batch_mfcc = []
    for k in klip_list:
        lm = logmel(k)
        t = lm.shape[-1]
        lm = lm[:, :N_FRAME] if t >= N_FRAME else np.pad(lm, [(0, 0), (0, N_FRAME - t)])
        batch_mfcc.append(mfcc_delta(lm))
    X = np.stack(batch_mfcc, axis=0)  # (B, 40, 100)

    probs = []
    for sess, mu, sd in STATE["folds"]:
        z = ((X - mu[None, :, :]) / sd[None, :, :]).astype(np.float32)[:, None, :, :]
        logits = sess.run(None, {"x": z})[0].ravel()
        probs.append(_sig(logits))
    p_klip = np.mean(probs, axis=0)
    return float(p_klip.mean()), float(dari_klip(p_klip.std(), len(p_klip)))


def _skor_fusi_dan_kalibrasi(p_audio, gejala):
    kl = STATE["fusi"]["klinis"]
    fu = STATE["fusi"]["fusi"]
    kal = STATE["triase"]["kalibrasi"]

    x = np.array([gejala[k] for k in kl["kolom"]], dtype=np.float64)
    xz = (x - np.array(kl["rata"])) / np.array(kl["simpangan"])
    p_klinis = float(_sig(np.dot(xz, np.array(kl["koef"])) + kl["intersep"]))
    # Fusi di model/fusi.py memakai logit(p_audio) dan logit(p_klinis), bukan probabilitas mentah
    logit_fusi = fu["koef_audio"] * _logit(p_audio) + fu["koef_klinis"] * _logit(p_klinis) + fu["intersep"]
    p_fusi = float(_sig(logit_fusi))
    logit_cal = kal["a"] * _logit(p_fusi) + kal["b"]
    return float(_sig(logit_cal))


@app.get("/api/v1/health")
def health():
    return {
        "status": "success",
        "message": "ok",
        "data": {"model": STATE["prap"]["model"], "folds": len(STATE["folds"])},
    }


@app.post("/api/v1/triage")
async def triage(
    audio: UploadFile = File(...),
    coughdur: float = Form(2.0),
    cough_productive: int = Form(1),
    haemoptysis: int = Form(0),
    chestpain: int = Form(0),
    shortbreath: int = Form(0),
    fever: int = Form(0),
    ngtsweats: int = Form(0),
    weightloss: int = Form(0),
    prev_tb: int = Form(0),
):
    ext = os.path.splitext(audio.filename or "audio.wav")[1].lower() or ".wav"
    if ext not in EKSTENSI_OK:
        raise HTTPException(status_code=400, detail={"code": "UNSUPPORTED_FORMAT", "message": f"Format {ext} tidak didukung."})

    raw = await audio.read(MAKS_BYTES + 1)
    if len(raw) > MAKS_BYTES or len(raw) == 0:
        raise HTTPException(status_code=400, detail={"code": "INVALID_SIZE", "message": "Ukuran audio harus 1 byte s.d. 5 MB."})

    x = _baca_wav_16k(raw, ext)
    klip, st = deteksi_batuk(x, rentang=True)
    if not klip:
        raise HTTPException(status_code=422, detail={"code": "NO_COUGH_DETECTED", "message": "Tidak ada segmen batuk terdeteksi. Ulangi rekaman."})

    p_audio, u_klip = _infer_audio(klip)
    gejala = dict(
        coughdur=coughdur,
        cough_productive=cough_productive,
        haemoptysis=haemoptysis,
        chestpain=chestpain,
        shortbreath=shortbreath,
        fever=fever,
        ngtsweats=ngtsweats,
        weightloss=weightloss,
        prev_tb=prev_tb,
    )
    assert list(gejala.keys()) == KOLOM_GEJALA
    p_akhir = _skor_fusi_dan_kalibrasi(p_audio, gejala)
    hasil = keluaran_triase(p_akhir, u_klip, len(klip), STATE["aturan"], st["rentang_detik"])
    return {"status": "success", "message": "Triase selesai", "data": hasil}
