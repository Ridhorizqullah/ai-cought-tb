# Deskripsi Data

Dihitung langsung dari isi folder ini (dihitung 1 Desember 2026). Folder `data/` tidak masuk git.
Jalur resmi ada di `konfigurasi/jalur.py`.

## Ringkasan

| Dataset | Folder | Peran | Isi utama | Ukuran |
|---|---|---|---|---|
| TBscreen (Kenya) | `tbscreen/tbscreen/TBscreen_Dataset/` | baseline TB; data latih/uji lintas negara | 149 pasien, 33.641 klip batuk pasif + 1.225 batuk paksa | ±5,1 GB |
| CIDRZ (Zambia) | `zambia/Dataset Zambia/` | dataset utama TB (usulan) | 1.828 pasien di metadata; 394 pasien punya audio; 1.481 wav | ±83,6 GB |
| COUGHVID v3 | `coughvid/coughvid_20211012/` | pendeteksi batuk (contoh batuk), bukan TB | 34.434 rekaman | ±2,9 GB |
| ESC-50 | `esc50/ESC-50/ESC-50-master/` | derau / contoh bukan-batuk | 2.000 klip, 50 kelas | ±0,9 GB |
| `_arsip_zip/` | | cadangan zip asli | `archive.zip`, `public_dataset_v3.zip`, `ESC-50-master.zip` | |

## 1. TBscreen (Kenya, Nairobi)

Sumber: Sharma dkk., *Science Advances* 2024 (DOI 10.1126/sciadv.adi0282); kode di Zenodo 10431329.
Diunduh sebagian dengan `alat/unduh_tbscreen.py`: semua kecuali folder scalogram.
Zip aslinya 167.847 file (660,7 GB); yang ada di sini 98.098 file (4,8 GB), 0 file rusak.

```
TBscreen_Dataset/
  Metadata.csv            149 pasien x 39 kolom (usia, jenis kelamin, HIV, hasil Xpert/kultur, gejala, rontgen)
  Dataset_key.xlsx        arti kolom dan kode
  README.md
  Passive_coughs/         batuk alami
    Passive_coughs.csv    33.641 baris (satu baris per klip 1 detik)
    Audio_files/          27.343 wav
    Melspectrogram_numpy/ fitur mel + VGGish (.npy, 67.282 file)
  Forced_coughs/          batuk sengaja
    Forced_coughs.csv     1.225 baris
    Audio_files/          1.018 wav
    Melspectrogram_numpy/ 2.450 .npy
```

| | Batuk pasif | Batuk paksa |
|---|---|---|
| Klip | 33.641 | 1.225 |
| Pasien | 149 (103 TB, 46 non-TB) | 50 |
| Klip TB / non-TB | 23.191 / 10.450 | 983 / 234 (8 klip tanpa label) |
| Perangkat (pixel / codec / yeti) | 12.507 / 11.452 / 9.682 | 496 / 446 / 283 |
| Klip yang punya wav | 27.343 | 1.018 |

- Perangkat: smartphone Pixel (`pixel`), mikrofon boundary (`codec`), mikrofon kondensor (`yeti`).
- Klip: panjang tetap 1 detik, hasil anotasi manusia; klip yang lebih pendek diberi padding nol di tengah.
- Fitur mel dan VGGish ada untuk semua klip; wav hanya untuk yang diizinkan (6.298 klip pasif tanpa wav, 26 pasien tanpa wav sama sekali).
- Scalogram tidak diunduh.
- Kohort: A = 110 pasien (103 TB, 7 non-TB); C = 39 pasien (0 TB, 39 non-TB). **Label hampir ditentukan kohort** (lihat `hasil/catatan_kohort.md`).
- Jenis kelamin (`gndr_a`, kode 0/1; arti kode cek di `Dataset_key.xlsx`): TB 75/28, non-TB 27/18 (1 kosong).

## 2. CIDRZ Zambia

Sumber: CIDRZ (Centre for Infectious Disease Research in Zambia), tiga klinik di Lusaka: Chawama, Chainda South, Kanyama.
Dipakai pada benchmark HeAR Google (arXiv 2509.09746). Sumber unduhan: belum dikonfirmasi.

```
Dataset Zambia/
  Audio-Recorder-Chainda-South/   36 wav   perekam profesional
  Audio-Recorder-Chawama/        100 wav
  Audio-Recorder-Kanyama/        145 wav
  Chainda South Phone A|B|C/      35 wav per folder
  Chawama Phone A|B|C/           100-101 wav per folder
  Kanyama Phone A|B|C/           262-267 wav per folder
  Google_AI_Anonymized_images/   1.828 rontgen DICOM (tidak dipakai untuk model batuk)
  Metadata and Codebook/         GHAI_Final_Data_2023.csv + Google_Health_AI_Final_Codebook.csv
```

- Audio: 1.481 wav = 281 perekam profesional (stereo 44,1 kHz) + 1.200 smartphone (Phone A = Pixel 3a, B = Galaxy A12, C = Galaxy A22; float32, stereo, 192 kHz, ±50-80 MB per file). Ditambah 4 file smartphone berekstensi rusak (mis. `0778wav (1)`), jadi total file smartphone 1.204.
- Rekaman ±50 detik berisi banyak batuk; **belum dipotong per batuk** (itu tugas `praproses_audio/deteksi_batuk.py`).
- Nama file memuat barcode pasien (`NN-399-NNNN`), sama dengan kolom `barcode` di metadata.
- Metadata: 1.828 pasien (Kanyama 862, Chawama 742, Chainda South 224), 40 kolom.
- Label `ground_truth_tb`: positif = 205 pasien terkonfirmasi bakteriologis (kultur/Xpert), negatif = 1.623. **Pasien diagnosis klinis TB (207) berlabel negatif**; ada juga ketidaksesuaian kultur/Xpert dengan label (bahan analisis *noisy label*).
- Hanya 394 pasien punya audio; 364 cocok dengan metadata (**60 TB, 304 non-TB**), dengan 1.330 wav berlabel.
- Kolom `tb_predictions` dan `abn_predictions` adalah keluaran model rontgen Google: **jangan dipakai sebagai fitur**.

## 3. COUGHVID v3

Sumber: EPFL, Zenodo 7024894. Rekaman batuk dari aplikasi publik, **berlabel COVID-19, bukan TB**.

```
coughvid_20211012/
  metadata_compiled.csv   34.434 baris x 49 kolom
  <uuid>.webm|wav|ogg     34.434 rekaman (29.348 webm, 3.309 wav, 1.777 ogg)
  <uuid>.json             34.434 metadata per rekaman
```

- Status laporan sendiri: healthy 15.476, symptomatic 3.873, COVID-19 1.315, tanpa status 13.770.
- `cough_detected` (skor 0-1 apakah rekaman batuk): 18.544 rekaman dengan skor >= 0,8.
- Anotasi pakar (kualitas, jenis batuk, diagnosis) hanya untuk sebagian kecil rekaman.
- Format webm/ogg butuh dikonversi ke wav sebelum dibaca `baca_audio` (belum didukung).

## 4. ESC-50

Sumber: Piczak, ESC-50 (github.com/karoldvl/ESC-50). Suara lingkungan, bukan batuk pasien.

- 2.000 klip wav, masing-masing 5 detik, 50 kelas x 40 klip; folder `audio/` dan `meta/esc50.csv`.
- Kelas `coughing`: 40 klip (terlalu sedikit untuk melatih pendeteksi sendiri).
- Dipakai sebagai derau (uji ketahanan) dan contoh bukan-batuk.

## Catatan

- `BACA_SAYA.md` di folder ini adalah catatan lama sebelum dataset dipindah; jalur di dalamnya sudah usang.
- Data TBscreen dan Zambia direkam dengan perangkat berbeda; fitur audio bisa menebak asal dataset (AUC 0,964 pada uji kecil), jadi hasil gabungan harus dibaca hati-hati.
