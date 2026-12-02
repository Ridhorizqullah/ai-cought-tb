# Arsitektur Folder — TA Alat Bantu Triase Awal TB Berbasis Suara Batuk

Struktur ini mengikuti pola repositori TBscreen (preprocessing → dataset loader → training → figures),
disesuaikan dengan tiga tujuan penelitian dan rencana di
`docs/superpowers/plans/2026-12-01-pipeline-ml-skrining-batuk-tb.md`.

Lokasi akar: `F:\dataset besar\`

```
F:\dataset besar\
├── README.md                         # cara instal, cara menjalankan, urutan eksperimen
├── requirements.txt                  # numpy, scipy, pandas, scikit-learn, torch, onnx, onnxruntime, pytest, matplotlib
├── .gitignore                        # data mentah, cache, bobot model besar tidak masuk git
├── alat\                             # skrip bantu (unduh_tbscreen.py)
│
├── konfigurasi\
│   └── config.py                     # SATU sumber angka: SR=16000, 25/10 ms, N_MEL=64, N_MFCC=20,
│                                     # path dataset, k=5 lipatan, seed=0, KOLOM_GEJALA, KOLOM_TERLARANG,
│                                     # target triase (sens ≥ 0,90; spes ≥ 0,70), teks saran 3 zona
│
├── data\                             # (TIDAK masuk git) — sudah ada, cukup dipindah/ditautkan
│   ├── tbscreen\                     # TBscreen Kenya — Passive_coughs + Passive_coughs.csv
│   ├── zambia\                       # CIDRZ Zambia — audio + GHAI_Final_Data_2023.csv
│   ├── esc50\                        # derau lingkungan untuk uji ketahanan (Tujuan 1/evaluasi)
│   └── coughvid\                     # cadangan: pendeteksi batuk untuk aplikasi
│
├── praproses_audio\                  # ≈ audio_preprocessing\ di repo TBscreen
│   ├── baca_audio.py                 # baca wav (.wav/.WAV, stereo, sample rate apa pun) → mono 16 kHz
│   ├── deteksi_batuk.py              # deteksi segmen batuk (ambang energi), dipakai juga di aplikasi
│   ├── fitur_logmel.py               # log-mel 64 pita           ┐ Tujuan 2:
│   ├── fitur_mfcc.py                 # MFCC 20 koefisien + delta ┘ MFCC vs Mel-spectrogram
│   └── campur_derau.py               # campur derau ESC-50 pada SNR tertentu
│
├── pemuat_data\                      # ≈ dataset_loaders\
│   ├── muat_tbscreen.py              # klip + label + ID pasien + kohort + perangkat
│   ├── muat_zambia.py                # klip + label (ground_truth_tb) + ID pasien + perangkat
│   ├── gejala_klinis.py              # 9 variabel gejala diselaraskan; buang KOLOM_TERLARANG
│   └── dataset_torch.py              # torch Dataset: klip dipotong/di-pad 1 detik (100 frame)
│
├── model\                            # ≈ utils\model\
│   ├── cnn_kecil.py                  # CNN 4 blok, ≤ 100 ribu parameter      ┐
│   ├── resnet_kecil.py               # ResNet-8 ringan, ≤ 100 ribu parameter ├ Tujuan 2:
│   ├── bilstm.py                     # BiLSTM atas urutan frame fitur        ┘ CNN/ResNet vs BiLSTM
│   ├── model_klinis.py               # regresi logistik 9 gejala
│   └── fusi.py                       # stacking skor audio + skor klinis
│
├── pelatihan\                        # ≈ train_scripts\
│   ├── lipatan_pasien.py             # StratifiedGroupKFold per pasien (Tujuan 1)
│   ├── latih_audio.py                # latih satu kombinasi fitur × model, simpan 5 bobot lipatan
│   ├── bersihkan_label.py            # noisy label cleaning — HANYA pada data latih (Tujuan 2)
│   ├── latih_fusi.py                 # latih model klinis + fusi
│   ├── early_stopping.py
│   └── prediksi.py                   # prediksi klip → agregasi ke level pasien
│
├── eksperimen\                       # ≈ train_k_fold_*.py — satu skrip = satu eksperimen
│   ├── e0_baseline.py                # baseline HistGradientBoosting (pindahan latih_baseline*.py)
│   ├── e1_kombinasi_model.py         # 2 fitur × 3 model = 6 kombinasi, di Zambia
│   ├── e2_pembersihan_label.py       # kombinasi terbaik: dengan vs tanpa pembersihan label
│   ├── e3_lintas_negara.py           # latih Kenya → uji Zambia, dan sebaliknya (Tujuan 1)
│   ├── e4_fusi_klinis.py             # audio saja vs klinis saja vs gabungan
│   ├── e5_kalibrasi_triase.py        # kalibrasi, uncertainty, ambang 3 zona (Tujuan 3)
│   └── e6_uji_derau.py               # AUC & % zona kuning pada SNR 20/10/5/0 dB
│
├── triase\                           # logika yang nantinya ditulis ulang di aplikasi
│   ├── kalibrasi.py                  # Platt / isotonic, hitung ECE
│   ├── ketidakpastian.py             # sebaran skor dari 5 model lipatan
│   └── aturan_zona.py                # Hijau / Kuning (ulangi rekam | tes konfirmasi) / Merah + teks saran
│
├── ekspor\
│   └── ekspor_onnx.py                # PyTorch → ONNX → kuantisasi int8; ukur ukuran & kecepatan
│
├── evaluasi\                         # ≈ Figures\R_scripts + metrik
│   ├── metrik.py                     # AUC pasien, sensitivitas, spesifisitas, ECE
│   └── bootstrap_ci.py               # 95% CI bootstrap atas pasien (1.000 ulangan)
│
├── hasil\                            # keluaran eksperimen
│   ├── csv\                          # progres*_*.csv per eksperimen (masuk git)
│   ├── lipatan\                      # daftar ID pasien per lipatan (agar bisa diulang)
│   ├── bobot\                        # *.pt (TIDAK masuk git)
│   ├── android\                      # model_tb_fold{0..4}_int8.onnx, fusi.json, triase.json
│   └── catatan_kohort.md
│
├── gambar_bab4\                      # ≈ Figures\ — grafik untuk skripsi
│   ├── g1_jumlah_batuk.py            # distribusi jumlah batuk per pasien & per dataset
│   ├── g2_roc_kombinasi.py           # ROC + CI 6 kombinasi model
│   ├── g3_lintas_negara.py           # AUC di dalam dataset vs lintas negara
│   ├── g4_reliabilitas.py            # diagram kalibrasi sebelum/sesudah
│   ├── g5_derau.py                   # AUC vs SNR
│   └── rekap_tabel.py                # tabel ringkasan Bab 4
│
├── tests\                            # pytest
│   ├── test_praproses.py             # baca .WAV stereo 44,1 kHz; deteksi batuk; bentuk fitur
│   ├── test_lipatan.py               # tidak ada pasien yang sama di latih & uji
│   ├── test_gejala_klinis.py         # kolom terlarang tidak dipakai; nilai kosong tetap jalan
│   ├── test_model.py                 # bentuk keluaran; jumlah parameter ≤ 100 ribu
│   ├── test_aturan_zona.py           # 0 klip → Kuning; penafian selalu ada
│   └── test_ekspor.py                # ONNX ≈ PyTorch; int8 lebih kecil
│
└── docs\
    ├── ARSITEKTUR_FOLDER.md          # file ini
    ├── diagram_alur_sistem.md        # Mermaid: alat saat dipakai (3 zona)
    ├── diagram_alur_penelitian.md    # Mermaid: data → lipatan → eksperimen → evaluasi
    └── superpowers\plans\            # rencana kerja
```

## Pemetaan ke tujuan penelitian

| Tujuan | Folder / file utama |
|---|---|
| 1. Pembagian per pasien + lintas negara | `pelatihan\lipatan_pasien.py`, `eksperimen\e3_lintas_negara.py` |
| 2. MFCC vs Mel; CNN/ResNet vs BiLSTM; pembersihan label | `praproses_audio\fitur_*.py`, `model\`, `pelatihan\bersihkan_label.py`, `eksperimen\e1_*`, `e2_*` |
| 3. Skor terkalibrasi + uncertainty + 3 zona | `triase\`, `eksperimen\e5_kalibrasi_triase.py` |
| Gejala klinis + fusi | `pemuat_data\gejala_klinis.py`, `model\model_klinis.py`, `model\fusi.py`, `eksperimen\e4_*` |
| Prototipe Android | `ekspor\`, `hasil\android\` (aplikasi di repositori terpisah) |

## Pemindahan file yang sudah ada

| File sekarang | Pindah ke |
|---|---|
| `latih_baseline.py`, `latih_baseline_gabungan.py` | `eksperimen\e0_baseline.py` (fungsi fitur dipecah ke `praproses_audio\`) |
| `unduh_tbscreen.py` | `alat\` (skrip unduhan) |
| `tbscreen\`, `tambahan\Dataset Zambia`, `tambahan\ESC-50`, `tambahan\public_dataset_v3` | `data\tbscreen`, `data\zambia`, `data\esc50`, `data\coughvid` |
| `.cache_fitur\` | tetap, tidak masuk git |
| `hasil\catatan_kohort.md` | tetap |

Catatan: memindahkan folder data berukuran besar di drive yang sama (F:) hanya mengganti nama, jadi cepat
dan tidak butuh ruang tambahan. Setelah dipindah, perbarui path di `konfigurasi\config.py` saja.
