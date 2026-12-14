"""
Rekap semua hasil/csv/progres*.csv menjadi tabel dan gambar untuk Bab 4.

    python gambar_bab4/rekap_tabel.py        -> hasil/rekap_bab4.csv, hasil/rekap_zona.csv, gambar_bab4/*.png

CSV yang belum ada dilaporkan di akhir (rekap tetap dibuat dari yang ada).
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # akar proyek
from konfigurasi.jalur import HASIL, HASIL_CSV

KOLOM = ["eksperimen", "skenario", "n_pasien", "n_tb", "auc", "ci_bawah", "ci_atas", "sens", "spes", "catatan"]


def _baca(folder, nama):
    f = os.path.join(folder, nama)
    return pd.read_csv(f) if os.path.exists(f) else None


def bangun_rekap(folder=HASIL_CSV):
    """Mengembalikan (tabel utama, daftar CSV yang belum ada)."""
    bagian, hilang = [], []

    def tambah(nama, eksperimen, fungsi):
        d = _baca(folder, nama)
        if d is None:
            hilang.append(nama)
            return
        t = d.assign(eksperimen=eksperimen, **fungsi(d))
        bagian.append(t.reindex(columns=KOLOM))

    tambah("progres1_bocor_dan_perangkat.csv", "1. Bukti bocor & perangkat",
           lambda d: dict(skenario=d["pengujian"] + " / " + d["kelompok"], catatan=""))
    tambah("progres3_lintas_negara.csv", "3. Lintas negara (HGB)",
           lambda d: dict(skenario=d["skenario"] + " (standardisasi=" + d["standardisasi"] + ")", n_pasien=d["n_pasien_uji"],
                          n_tb=d.get("n_tb_uji"), catatan=""))
    tambah("progres4_kombinasi_model.csv", "4. Fitur x model (Zambia)",
           lambda d: dict(skenario=d["fitur"] + " + " + d["model"], catatan=d["n_parameter"].astype(str) + " parameter"))
    tambah("progres5_noisy_label.csv", "5. Pembersihan noisy label",
           lambda d: dict(skenario=d["model"] + " / " + d["variasi"], n_pasien=d["n_pasien_uji"],
                          catatan="selisih AUC vs tanpa: " + d["selisih_auc_vs_tanpa"].round(3).astype(str)))
    tambah("progres7_fusi_klinis.csv", "7. Fusi klinis",
           lambda d: dict(skenario=d["skenario"] + " (audio: " + d["sumber_audio"] + ")", catatan=""))
    tambah("progres5_derau.csv", "6a. Derau (HGB)",
           lambda d: dict(skenario="SNR " + d["snr_db"].astype(str), catatan=""))
    tambah("progres9_derau_nn.csv", "6b. Derau (neural)",
           lambda d: dict(skenario=d["model"] + " / SNR " + d["snr_db"].astype(str), catatan=""))
    tambah("progres10_ekspor.csv", "9. Ekspor ONNX",
           lambda d: dict(skenario="lipatan " + d["lipatan"].astype(str) + " (" + d["kuantisasi"] + ")", auc=d["auc_pasien_int8"],
                          catatan=d["ukuran_kb_float"].round(0).astype(str) + " KB float, " + d["ukuran_kb_int8"].round(0).astype(str)
                          + " KB int8, " + d["ms_per_klip_int8"].round(2).astype(str) + " ms/klip int8; AUC float "
                          + d["auc_pasien_float"].round(3).astype(str)))
    tambah("progres12_pembanding_pembaur.csv", "12. Pembanding pembaur",
           lambda d: dict(skenario=d["pembanding"] + " (" + d["dataset"] + ")", catatan=""))
    tabel = pd.concat(bagian, ignore_index=True) if bagian else pd.DataFrame(columns=KOLOM)
    return tabel, hilang


def main():
    tabel, hilang = bangun_rekap()
    os.makedirs(HASIL, exist_ok=True)
    tabel.round(3).to_csv(os.path.join(HASIL, "rekap_bab4.csv"), index=False)
    zona = _baca(HASIL_CSV, "progres8_zona.csv")
    if zona is not None:
        zona.round(3).to_csv(os.path.join(HASIL, "rekap_zona.csv"), index=False)
    kal = _baca(HASIL_CSV, "progres8_kalibrasi.csv")
    print(tabel.round(3).to_string(index=False))
    if zona is not None:
        print("\nZona:\n" + zona.round(3).to_string(index=False))
    if kal is not None:
        print("\nKalibrasi:\n" + kal.round(3).to_string(index=False))
    print(f"\nTersimpan: hasil/rekap_bab4.csv ({len(tabel)} baris)" + (", hasil/rekap_zona.csv" if zona is not None else ""))
    if hilang or zona is None or kal is None:
        print("BELUM ADA: " + ", ".join(hilang + ([] if zona is not None else ["progres8_zona.csv"])
                                        + ([] if kal is not None else ["progres8_kalibrasi.csv"])))
    from gambar_bab4.grafik_bab4 import buat_semua
    print("Gambar: " + ", ".join(buat_semua()))


if __name__ == "__main__":
    main()
