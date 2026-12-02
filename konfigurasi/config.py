"""Konstanta proyek (selain jalur folder, lihat jalur.py)."""
K_LIPATAN = 5
SEED = 0
N_FRAME = 100                      # 1 detik pada hop 10 ms
N_MFCC = 20
MAKS_PARAM = 100_000               # batas parameter model neural

TARGET_SENS, TARGET_SPES = 0.90, 0.70      # target WHO untuk tes triase

# 9 variabel gejala/riwayat yang boleh dipakai sebagai fitur klinis (metadata Zambia)
KOLOM_GEJALA = ["coughdur", "cough_productive", "haemoptysis", "chestpain", "shortbreath",
                "fever", "ngtsweats", "weightloss", "prev_tb"]

# DILARANG sebagai fitur: keluaran model rontgen Google, serta hasil laboratorium/diagnosis yang membentuk label
KOLOM_TERLARANG = ["tb_predictions", "tb_predictions1", "abn_predictions", "abn_predictions1",
                   "tb_decision", "tb_decision_exploratory", "tb_class_index",
                   "abn_decision", "abn_decision_exploratory", "abn_class_index",
                   "ground_truth_tb", "type_tb", "xpert_results", "culture_results", "sm_results", "smear_all",
                   "lam_results"]

TEKS_ZONA = {
    "hijau": "Risiko rendah. Pantau mandiri; periksa ke fasilitas kesehatan bila gejala bertahan atau memburuk.",
    "kuning": "Hasil belum pasti. Ulangi rekaman di tempat yang lebih tenang atau konsultasikan ke petugas kesehatan.",
    "merah": "Risiko tinggi. Prioritaskan tes konfirmasi (BTA/GeneXpert) di fasilitas kesehatan.",
}
PENAFIAN = "Alat bantu triase awal, bukan diagnosis. Keputusan klinis tetap pada tenaga kesehatan."
