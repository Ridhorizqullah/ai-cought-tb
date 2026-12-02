"""
Validasi deteksi batuk Zambia dengan PANNs (CNN14, AudioSet): apakah klip hasil deteksi benar-benar batuk?

    python eksperimen/e5_cek_batuk_panns.py --per-grup 3              # uji cepat
    python eksperimen/e5_cek_batuk_panns.py                           # sampel 25 file per perangkat x label

Alur:
  1. Pilih sampel file Zambia (seimbang per perangkat x label TB), jalankan deteksi batuk yang SAMA dengan pipeline.
  2. Tiap klip (<=1 dtk) dinilai PANNs -> probabilitas "Cough", "Speech", dst. (kelas AudioSet).
  3. Kontrol ESC-50: klip kelas `coughing` (batuk pasti benar) dan klip derau (pasti bukan batuk) melewati
     deteksi + PANNs yang sama, sebagai acuan cara membaca skor.
  4. Simpan CSV per klip, ringkasan per kelompok, dan klip berskor terendah/tertinggi untuk didengarkan.

Batasan: PANNs dilatih pada AudioSet (YouTube), bukan rekaman klinik. Skor rendah = patut dicurigai, bukan bukti
bahwa klip itu bukan batuk; tetap dengarkan contoh `hasil/validasi_batuk/rendah/`.
Keluaran: hasil/csv/validasi_batuk_panns.csv, validasi_batuk_ringkasan.csv, hasil/validasi_batuk/{rendah,tinggi}/
"""
import argparse
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.io import wavfile
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # akar proyek
from konfigurasi.jalur import ESC50, HASIL, HASIL_CSV
from pemuat_data.zambia import daftar_zambia
from praproses_audio.baca_audio import baca_audio
from praproses_audio.deteksi_batuk import deteksi_batuk
from praproses_audio.konstanta import SR

warnings.filterwarnings("ignore")
SR_PANN = 32000
DERAU_KONTROL = ["car_horn", "engine", "siren", "footsteps", "vacuum_cleaner", "washing_machine",
                 "keyboard_typing", "door_wood_knock"]


def klip_dari_file(path, ambang_db):
    try:
        klip, _ = deteksi_batuk(baca_audio(path), ambang_db)
        return klip
    except Exception:
        return []


def nilai_panns(klip, at, kelas, batch=64):
    """klip: list array float32 16 kHz (<=1 dtk) -> DataFrame skor kelas (dipad/dipotong ke 1 dtk)."""
    baris = []
    for i in range(0, len(klip), batch):
        grup = klip[i:i + batch]
        X = np.zeros((len(grup), SR_PANN), np.float32)
        for j, k in enumerate(grup):
            k32 = resample_poly(k, 2, 1).astype(np.float32)[:SR_PANN]
            X[j, :len(k32)] = k32
        out, _ = at.inference(X)
        for j, k in enumerate(grup):
            p = out[j]
            top = int(np.argmax(p))
            baris.append(dict(p_cough=p[kelas["Cough"]], p_speech=p[kelas["Speech"]],
                              p_throat=p[kelas["Throat clearing"]], p_silence=p[kelas["Silence"]],
                              top_kelas=kelas["_nama"][top], top_p=p[top],
                              rms=float(np.sqrt(np.mean(k ** 2))), durasi=len(k) / SR))
    return pd.DataFrame(baris)


def simpan_wav(klip, path):
    wavfile.write(path, SR, (klip / (np.abs(klip).max() + 1e-9) * 30000).astype(np.int16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-grup", type=int, default=25, help="file Zambia per perangkat x label")
    ap.add_argument("--kontrol-file", type=int, default=40, help="file ESC-50 per kelompok kontrol")
    ap.add_argument("--ambang-db", type=float, default=12.0)
    ap.add_argument("--pekerja", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--simpan", type=int, default=20, help="jumlah klip rendah/tinggi yang disimpan")
    a = ap.parse_args()

    from panns_inference import AudioTagging, labels
    kelas = {l: i for i, l in enumerate(labels)}
    kelas["_nama"] = labels
    at = AudioTagging(checkpoint_path=None, device="cpu")

    # 1. klip Zambia
    fl = daftar_zambia()
    fl = fl.groupby(["perangkat", "y"], group_keys=False).apply(lambda g: g.sample(min(a.per_grup, len(g)), random_state=0))
    print(f"Zambia: {len(fl)} file dipilih (maks {a.per_grup} per perangkat x label)", flush=True)
    klip_z = Parallel(n_jobs=a.pekerja)(delayed(klip_dari_file)(p, a.ambang_db) for p in fl["path"])
    meta, klip = [], []
    for (_, r), ks in zip(fl.iterrows(), klip_z):
        for k in ks:
            meta.append(dict(sumber="zambia", kelompok=f"{r.perangkat}/{'TB' if r.y else 'nonTB'}",
                             perangkat=r.perangkat, y=int(r.y), file=os.path.basename(r.path)))
            klip.append(k)

    # 2. kontrol ESC-50
    esc_ok = os.path.isdir(ESC50)
    if esc_ok:
        em = pd.read_csv(os.path.join(ESC50, "meta", "esc50.csv"))
        for nama, kats in [("kontrol: batuk (ESC-50)", ["coughing"]), ("kontrol: derau (ESC-50)", DERAU_KONTROL)]:
            sub = em[em["category"].isin(kats)]
            sub = sub.sample(min(a.kontrol_file, len(sub)), random_state=0)
            for fn in sub["filename"]:
                for k in klip_dari_file(os.path.join(ESC50, "audio", fn), a.ambang_db):
                    meta.append(dict(sumber="esc50", kelompok=nama, perangkat="-", y=-1, file=fn))
                    klip.append(k)
    else:
        print("ESC-50 tidak ditemukan: kontrol dilewati.")
    print(f"Total klip dinilai: {len(klip):,}", flush=True)

    # 3. PANNs
    sk = nilai_panns(klip, at, kelas)
    df = pd.concat([pd.DataFrame(meta), sk], axis=1)
    df["klip_id"] = np.arange(len(df))
    os.makedirs(HASIL_CSV, exist_ok=True)
    df.to_csv(os.path.join(HASIL_CSV, "validasi_batuk_panns.csv"), index=False)

    # 4. ringkasan
    def ringkas(g):
        return pd.Series(dict(klip=len(g), median_p_cough=g.p_cough.median(),
                              persen_p_cough_ge_0_3=100 * (g.p_cough >= 0.3).mean(),
                              persen_p_cough_lt_0_05=100 * (g.p_cough < 0.05).mean(),
                              persen_top_cough=100 * (g.top_kelas == "Cough").mean(),
                              persen_top_speech=100 * (g.top_kelas == "Speech").mean()))
    rg = df.groupby("kelompok").apply(ringkas)
    rg.to_csv(os.path.join(HASIL_CSV, "validasi_batuk_ringkasan.csv"))
    print("\n=== Ringkasan skor PANNs per kelompok ===")
    print(rg.round(3).to_string())
    z = df[df.sumber == "zambia"]
    print("\nTop-3 kelas terbanyak pada klip Zambia (top-1 PANNs):")
    print(z.top_kelas.value_counts(normalize=True).head(8).round(3).to_string())

    # 5. klip untuk didengarkan
    for sub, d in [("rendah", z.nsmallest(a.simpan, "p_cough")), ("tinggi", z.nlargest(a.simpan, "p_cough"))]:
        pdir = os.path.join(HASIL, "validasi_batuk", sub)
        os.makedirs(pdir, exist_ok=True)
        for f in os.listdir(pdir):
            if f.endswith(".wav"):
                os.remove(os.path.join(pdir, f))
        for r in d.itertuples():
            nm = re.sub(r"[^\w\-]+", "_", r.file)
            simpan_wav(klip[r.klip_id], os.path.join(pdir, f"p{r.p_cough:.3f}_{r.kelompok.replace('/', '_')}_{nm}_{r.klip_id}.wav"))
    print(f"\nTersimpan: hasil/csv/validasi_batuk_panns.csv, validasi_batuk_ringkasan.csv, hasil/validasi_batuk/")


if __name__ == "__main__":
    main()
