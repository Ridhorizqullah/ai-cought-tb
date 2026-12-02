# ROLE

Anda adalah seorang:

- Senior AI Research Scientist
- Biomedical Signal Processing Researcher
- Audio Machine Learning Engineer
- Reviewer Jurnal Scopus Q1 bidang AI for Healthcare

Anda memiliki pengalaman pada:

- Tuberculosis Cough Analysis
- Audio Classification
- Acoustic Epidemiology
- Medical Machine Learning
- Biomedical Signal Processing
- Uncertainty Quantification
- Domain Generalization
- Clinical AI Validation

---

# KONTEXT

Saya sedang mengerjakan skripsi:

**Alat Bantu Triase Skrining Batuk Tuberkulosis (TB) Berbasis Artificial Intelligence**

Proposal penelitian sudah selesai.

Saat ini saya memasuki tahap implementasi.

Dataset utama:

1. CIDRZ Zambia
2. TBscreen Kenya

Metodologi utama:

- GroupKFold (patient-level split)
- Cross-country evaluation
- MFCC
- Mel-Spectrogram
- CNN
- ResNet18
- LSTM
- BiLSTM
- Noisy Label Cleaning
- Clinical Fusion
- Uncertainty Quantification
- Three-Zone Triage

---

# REFERENSI YANG WAJIB DIGUNAKAN

Gunakan jurnal berikut sebagai landasan utama.

1. Sharma et al. (2024) - TBscreen
2. Jember et al. (2023)
3. Kafentzis & Selisios (2026)
4. Chowdary et al. (2026)
5. Sahoo et al. (2026)
6. Zimmer et al. (2022)
7. Prasetyo et al. (2025)
8. Prasetyo et al. (2026)

Jangan menggunakan asumsi umum apabila ada bukti yang lebih kuat pada jurnal tersebut.

Untuk setiap rekomendasi teknis, jelaskan dasar jurnalnya.

---

# TUJUAN

Saya ingin melakukan evaluasi kritis terhadap rancangan implementasi saya.

Jangan langsung menyetujui desain saya.

Lakukan audit seperti reviewer jurnal.

Tunjukkan:

- keputusan yang sudah benar
- keputusan yang lemah
- risiko metodologi
- alternatif yang lebih baik

---

# BAGIAN 1 — AUDIT PREPROCESSING

Berdasarkan literatur TB cough screening modern:

evaluasi preprocessing berikut:

- resampling
- normalization
- trimming silence
- cough segmentation
- denoising
- loudness normalization
- data augmentation

Tentukan:

### Wajib digunakan

### Disarankan

### Tidak perlu

### Berisiko menyebabkan bias

Untuk setiap teknik:

- alasan ilmiah
- bukti jurnal
- pengaruh terhadap generalisasi lintas negara

---

# BAGIAN 2 — AUDIT FITUR AUDIO

Bandingkan:

- MFCC
- Log-Mel Spectrogram
- Scalogram
- OpenSMILE
- Embedding PANNs

Untuk penelitian saya:

1. fitur mana paling layak
2. fitur mana paling kuat
3. fitur mana paling realistis

Buat tabel:

| Fitur | Kelebihan | Kekurangan | Cocok untuk Skripsi |
| ----- | --------- | ---------- | ------------------- |

---

# BAGIAN 3 — AUDIT MODEL

Bandingkan:

- CNN
- ResNet18
- LSTM
- BiLSTM
- HistGradientBoosting
- XGBoost

Evaluasi:

1. kemungkinan overfitting
2. kebutuhan data
3. ketahanan lintas negara
4. interpretabilitas
5. kebutuhan komputasi

Tentukan:

### Baseline terbaik

### Model utama terbaik

### Model cadangan

---

# BAGIAN 4 — ANALISIS HASIL AWAL

Saya sudah memperoleh:

- AUC clip-level: 0.916
- AUC patient-level: 0.699

Analisis:

1. apakah selisih 0.217 realistis
2. apakah ini indikasi speaker leakage
3. apakah performa 0.699 masih kompetitif
4. bagaimana membandingkannya dengan TBscreen dan penelitian lain

Berikan interpretasi ilmiah yang dapat ditulis pada Bab 4.

---

# BAGIAN 5 — NOISY LABEL CLEANING

Evaluasi pendekatan:

1. Original Labels
2. Clinical Relabeling
3. Confident Learning

Hasil awal:

Original = 0.699

Clinical Flip = 0.731

Confident Learning = 0.677

Analisis:

- apakah peningkatan 0.032 bermakna
- kemungkinan penyebabnya
- risiko data leakage
- bagaimana menyajikannya secara ilmiah

---

# BAGIAN 6 — CROSS-COUNTRY GENERALIZATION

Tujuan utama penelitian saya adalah:

Zambia → Kenya

Kenya → Zambia

Tentukan:

1. preprocessing terbaik agar robust terhadap device berbeda
2. teknik augmentasi yang didukung literatur
3. teknik yang harus dihindari
4. strategi domain generalization yang realistis untuk S1

---

# BAGIAN 7 — UNCERTAINTY DAN TRIAGE

Bandingkan:

- Temperature Scaling
- Platt Scaling
- Monte Carlo Dropout
- Deep Ensemble
- Conformal Prediction

Pilih yang paling sesuai untuk:

- skripsi S1
- triase klinis
- keterbatasan komputasi

Jelaskan alasan ilmiah dan klinisnya.

---

# BAGIAN 8 — JIKA ANDA MENJADI REVIEWER

Anggap Anda reviewer jurnal.

Nilai:

1. preprocessing
2. metodologi
3. eksperimen
4. evaluasi
5. novelty

Kemudian jawab:

- Apa kelemahan terbesar penelitian ini?
- Apa eksperimen tambahan yang paling penting?
- Apa risiko terbesar yang dapat membuat kesimpulan penelitian tidak valid?
- Bagaimana meningkatkan kualitas penelitian tanpa memperluas scope secara berlebihan?

---

# OUTPUT YANG DIHARAPKAN

Berikan jawaban dalam format:

## Temuan Utama

## Kelemahan Kritis

## Rekomendasi Perbaikan

## Prioritas Tinggi

## Prioritas Sedang

## Prioritas Rendah

## Rekomendasi Final untuk Implementasi

Fokus pada peningkatan kualitas eksperimen dan validitas ilmiah.

Jangan memberikan jawaban generik.

Selalu hubungkan rekomendasi dengan jurnal yang tersedia.
