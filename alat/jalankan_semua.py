"""
Jalankan SELURUH eksperimen berurutan dengan satu perintah (untuk hasil yang konsisten dan bisa direproduksi).

    python alat/jalankan_semua.py                  # semua langkah (bisa berjam-jam; biarkan semalaman)
    python alat/jalankan_semua.py --daftar         # tampilkan langkah saja
    python alat/jalankan_semua.py --mulai-dari 5   # lanjutkan dari langkah 5 (setelah gagal/terputus)

Aturan:
  - Di awal jalan penuh, semua hasil/csv/*.csv lama dipindah ke hasil/csv/_arsip_<waktu>/ (tidak dihapus), supaya
    skrip berikutnya tidak memakai ulang angka/skor lama (mis. oof_hgb_stat_*.csv di e4).
  - Tiap langkah dicatat ke hasil/log/jalankan_semua_<versi>/NN_<nama>.txt. Bila ada yang gagal, skrip BERHENTI.
  - Setiap CSV yang ditulis sebuah langkah diberi kolom `versi_praproses` = VERSI_PRAPROSES. e7_visualisasi hanya
    memakai CSV dengan versi yang sama, jadi angka dari pipeline lama tidak bisa tercampur.
"""
import argparse
import csv
import glob
import os
import shutil
import subprocess
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from konfigurasi.jalur import HASIL, HASIL_CSV
from praproses_audio.konstanta import VERSI_PRAPROSES

LANGKAH = [   # (nama, skrip, argumen) -- urutan penting: tiap langkah memakai keluaran langkah sebelumnya
    ("ekstraksi", "eksperimen/e0_baseline_gabungan.py", ["--ekstrak-saja"]),
    ("e0_bocor_perangkat", "eksperimen/e0_bukti_bocor_dan_perangkat.py", []),
    ("e1_lintas_negara", "eksperimen/e1_lintas_negara.py", []),
    ("e2_kombinasi_model", "eksperimen/e2_kombinasi_model.py", []),
    ("e3_pembersihan_label", "eksperimen/e3_pembersihan_label.py", []),
    ("e4_fusi_klinis", "eksperimen/e4_fusi_klinis.py", []),
    ("e5_kalibrasi_triase", "eksperimen/e5_kalibrasi_triase.py", []),
    ("e6_uji_derau", "eksperimen/e6_uji_derau.py", []),
    ("ekspor_onnx", "ekspor/ekspor_onnx.py", []),
    ("e8_transfer_kalibrasi", "eksperimen/e8_transfer_kalibrasi.py", []),
    ("e7_visualisasi", "eksperimen/e7_visualisasi.py", []),
]


def cap_versi(f, versi=VERSI_PRAPROSES):
    """Tambah/timpa kolom versi_praproses di satu CSV (format lain, termasuk kolom indeks, tidak diubah)."""
    with open(f, newline="", encoding="utf-8") as fh:
        baris = list(csv.reader(fh))
    if not baris:
        return
    kepala = baris[0]
    if "versi_praproses" in kepala:
        j = kepala.index("versi_praproses")
        for r in baris[1:]:
            r[j] = versi
    else:
        kepala.append("versi_praproses")
        for r in baris[1:]:
            r.append(versi)
    with open(f, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(baris)


def arsipkan_csv_lama(folder=HASIL_CSV):
    lama = glob.glob(os.path.join(folder, "*.csv"))
    if not lama:
        return None
    tujuan = os.path.join(folder, "_arsip_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(tujuan)
    for f in lama:
        shutil.move(f, tujuan)
    return tujuan


def jalankan(i, nama, skrip, argumen, folder_log):
    log = os.path.join(folder_log, f"{i:02d}_{nama}.txt")
    perintah = [sys.executable, skrip, *argumen]
    print(f"\n=== [{i}/{len(LANGKAH)}] {nama}: {' '.join(perintah[1:])}  (log: {log})", flush=True)
    t0 = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    with open(log, "w", encoding="utf-8") as fl:
        p = subprocess.Popen(perintah, cwd=BASE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                             text=True, encoding="utf-8", errors="replace")
        for baris in p.stdout:
            sys.stdout.write(baris)
            fl.write(baris)
        kode = p.wait()
    baru = [f for f in glob.glob(os.path.join(HASIL_CSV, "*.csv")) if os.path.getmtime(f) >= t0 - 1]
    for f in baru:
        cap_versi(f)
    print(f"=== {nama}: kode {kode}, {time.time() - t0:.0f} dtk, {len(baru)} CSV diberi versi {VERSI_PRAPROSES}")
    return kode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mulai-dari", type=int, default=1, help="nomor langkah awal (1 = jalan penuh)")
    ap.add_argument("--daftar", action="store_true")
    a = ap.parse_args()
    for i, (nama, skrip, arg) in enumerate(LANGKAH, 1):
        print(f"{i:2d}. {nama:24s} python {skrip} {' '.join(arg)}")
    if a.daftar:
        return
    print(f"\nVersi praproses: {VERSI_PRAPROSES}")
    if a.mulai_dari == 1:
        arsip = arsipkan_csv_lama()
        if arsip:
            print(f"CSV lama dipindah ke {arsip}")
    folder_log = os.path.join(HASIL, "log", f"jalankan_semua_{VERSI_PRAPROSES}")
    os.makedirs(folder_log, exist_ok=True)
    t0 = time.time()
    for i, (nama, skrip, arg) in enumerate(LANGKAH, 1):
        if i < a.mulai_dari:
            continue
        if jalankan(i, nama, skrip, arg, folder_log) != 0:
            print(f"\nGAGAL di langkah {i} ({nama}). Perbaiki, lalu lanjutkan: python alat/jalankan_semua.py --mulai-dari {i}")
            sys.exit(1)
    print(f"\nSelesai semua langkah dalam {(time.time() - t0) / 3600:.1f} jam.")


if __name__ == "__main__":
    main()
