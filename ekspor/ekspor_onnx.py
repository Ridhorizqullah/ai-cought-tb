"""
Fase 5b: ekspor model neural ke ONNX float32 + kuantisasi int8, verifikasi, ukuran, latensi.

    python ekspor/ekspor_onnx.py                          # model terbaik Fase 2, kelima lipatan -> hasil/android/
    python ekspor/ekspor_onnx.py --kombinasi mel:cnn

Per lipatan: model_tb_fold{k}.onnx dan model_tb_fold{k}_int8.onnx, serta hasil/android/praproses.json (mu/sd per lipatan).
Cek: keluaran ONNX vs PyTorch < 1e-4; ukuran KB; ms per klip di CPU; AUC pasien out-of-fold float vs int8 (turun <= 0,02).
Keluaran: hasil/csv/progres10_ekspor.csv
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # akar proyek
from konfigurasi.config import N_FRAME
from konfigurasi.jalur import HASIL, HASIL_CSV
from pelatihan.latih_audio import N_FITUR, buat_model

warnings.filterwarnings("ignore")


def ekspor_float(model, n_fitur, path):
    model.eval()
    dummy = torch.zeros(1, 1, n_fitur, N_FRAME)
    kw = dict(input_names=["x"], output_names=["logit"], dynamic_axes={"x": {0: "batch"}, "logit": {0: "batch"}},
              opset_version=17)
    try:
        torch.onnx.export(model, dummy, path, dynamo=False, **kw)
    except TypeError:                                    # torch lama tanpa argumen dynamo
        torch.onnx.export(model, dummy, path, **kw)


class _Kalibrasi:
    """Pembaca data kalibrasi untuk kuantisasi statis (cadangan bila kuantisasi dinamis tidak jalan)."""

    def __init__(self, x):
        self.it = iter([{"x": x[i:i + 32]} for i in range(0, len(x), 32)])

    def get_next(self):
        return next(self.it, None)


def kuantisasi_int8(path_fp, path_int8, x_kalibrasi):
    """Kuantisasi dinamis (bobot int8); kalau model hasilnya tidak bisa dijalankan, pakai kuantisasi statis QDQ."""
    import onnxruntime as ort
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_dynamic, quantize_static

    def bisa_jalan(p):
        try:
            ort.InferenceSession(p, providers=["CPUExecutionProvider"]).run(None, {"x": x_kalibrasi[:2]})
            return True
        except Exception:
            return False

    quantize_dynamic(path_fp, path_int8, weight_type=QuantType.QInt8)
    if bisa_jalan(path_int8):
        return "dinamis"
    quantize_static(path_fp, path_int8, _Kalibrasi(x_kalibrasi), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
    return "statis"


def ekspor(path_pt, folder, awalan="model_tb_fold0", x_uji=None, n_ulang=200):
    """Satu bobot .pt -> ONNX float + int8. Mengembalikan dict ukuran, latensi, selisih keluaran, jenis kuantisasi."""
    import onnxruntime as ort
    d = torch.load(path_pt, weights_only=False)
    jenis, nama = d["jenis"], d["nama"]
    model = buat_model(nama, jenis)
    model.load_state_dict(d["state"])
    model.eval()
    os.makedirs(folder, exist_ok=True)
    p_fp, p_i8 = os.path.join(folder, awalan + ".onnx"), os.path.join(folder, awalan + "_int8.onnx")
    ekspor_float(model, N_FITUR[jenis], p_fp)
    x = x_uji if x_uji is not None else np.random.default_rng(0).normal(size=(64, 1, N_FITUR[jenis], N_FRAME)).astype(np.float32)
    jenis_kuant = kuantisasi_int8(p_fp, p_i8, x)

    sf = ort.InferenceSession(p_fp, providers=["CPUExecutionProvider"])
    si = ort.InferenceSession(p_i8, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(torch.from_numpy(x[:8])).numpy()
    selisih = float(np.abs(sf.run(None, {"x": x[:8]})[0] - ref).max())

    def ms(sess):
        s = x[:1]
        for _ in range(10):
            sess.run(None, {"x": s})
        t0 = time.perf_counter()
        for _ in range(n_ulang):
            sess.run(None, {"x": s})
        return (time.perf_counter() - t0) / n_ulang * 1000

    return dict(ukuran_kb_float=os.path.getsize(p_fp) / 1024, ukuran_kb_int8=os.path.getsize(p_i8) / 1024,
                ms_per_klip_float=ms(sf), ms_per_klip_int8=ms(si), selisih_maks_onnx_vs_torch=selisih,
                kuantisasi=jenis_kuant, path_float=p_fp, path_int8=p_i8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["tbscreen", "zambia"], default="tbscreen")
    ap.add_argument("--kombinasi", default=None)
    a = ap.parse_args()
    from evaluasi.auc import auc
    from evaluasi.skor_pasien import skor_pasien
    from konfigurasi.dataset_config import ambil_config
    from pemuat_data.dataset_torch import ubah_fitur
    import onnxruntime as ort

    cfg = ambil_config(a.dataset)
    d4 = pd.read_csv(os.path.join(HASIL_CSV, "progres4_kombinasi_model.csv"))
    if a.kombinasi:
        jenis, nama = a.kombinasi.split(":")
        r = d4[(d4.fitur == jenis) & (d4.model == nama)].iloc[0]
    else:
        r = d4.sort_values("auc", ascending=False).iloc[0]
        jenis, nama = r["fitur"], r["model"]
    tag = f"{cfg.nama}_e{int(r['epoch'])}m{int(r['maks_klip'])}"
    X, m = cfg.muat_mel()
    y, g = m["y"].values, m["grup"].values
    fold = cfg.peta_lipatan().reindex(g).values
    folder = os.path.join(HASIL, "android")
    print(f"Dataset: {cfg.nama} | Model: {jenis}:{nama} ({tag})\n")

    oof_f, oof_i = np.full(len(y), np.nan), np.full(len(y), np.nan)
    baris, prap = [], {}
    for k in range(int(fold.max()) + 1):
        pt = os.path.join(HASIL, "bobot", f"{jenis}_{nama}_{tag}_lipatan{k}.pt")
        d = torch.load(pt, weights_only=False)
        te = np.flatnonzero(fold == k)
        z = lambda idx: ((ubah_fitur(X[idx], jenis) - d["mu"]) / d["sd"]).astype(np.float32)[:, None]
        info = ekspor(pt, folder, f"model_tb_fold{k}", x_uji=z(te[:64]))
        for nm_, kunci in (("float", "path_float"), ("int8", "path_int8")):
            s = ort.InferenceSession(info[kunci], providers=["CPUExecutionProvider"])
            out = np.concatenate([s.run(None, {"x": z(te[i:i + 256])})[0] for i in range(0, len(te), 256)])
            (oof_f if nm_ == "float" else oof_i)[te] = 1 / (1 + np.exp(-out))
        prap[f"lipatan{k}"] = dict(mu=d["mu"].ravel().tolist(), sd=d["sd"].ravel().tolist())
        baris.append(dict(lipatan=k, **{x: v for x, v in info.items() if not x.startswith("path")}))
        print(f"lipatan {k}: float {info['ukuran_kb_float']:.0f} KB, int8 {info['ukuran_kb_int8']:.0f} KB ({info['kuantisasi']}), "
              f"{info['ms_per_klip_float']:.2f}/{info['ms_per_klip_int8']:.2f} ms per klip, "
              f"selisih ONNX-torch={info['selisih_maks_onnx_vs_torch']:.1e}", flush=True)

    sf, si = skor_pasien(g, y, oof_f), skor_pasien(g, y, oof_i)
    af, ai = auc(sf["y"], sf["p"]), auc(si["y"], si["p"])
    print(f"\nAUC pasien out-of-fold: float={af:.3f}  int8={ai:.3f}  turun={af - ai:+.3f} (batas 0,020)")
    out = pd.DataFrame(baris)
    out["auc_pasien_float"], out["auc_pasien_int8"], out["turun_auc"] = af, ai, af - ai
    out.insert(0, "model", f"{jenis}:{nama}")
    out.to_csv(os.path.join(HASIL_CSV, "progres10_ekspor.csv"), index=False)
    with open(os.path.join(folder, "praproses.json"), "w", encoding="utf-8") as f:
        json.dump(dict(model=f"{jenis}:{nama}", jenis_fitur=jenis, n_frame=N_FRAME, sr=16000, lipatan=prap), f, indent=2)
    print(f"Tersimpan: {folder} (model_tb_fold*.onnx, *_int8.onnx, praproses.json), hasil/csv/progres10_ekspor.csv")


if __name__ == "__main__":
    main()
