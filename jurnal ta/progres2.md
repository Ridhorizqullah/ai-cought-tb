# Laporan Progres 2 Tugas Akhir (Skripsi)
**Topik:** Alat Bantu Triase Skrining Batuk Tuberkulosis (TB) Berbasis Artificial Intelligence  
**Fokus Progres 2:** Akuisisi & Audit Dataset **TBscreen Kenya**, Preprocessing & Deteksi Batuk, Ekstraksi Fitur (`MFCC` vs `Mel-Spectrogram`), dan Baseline Model Berbasis ID Pasien (`GroupKFold`)

---

## 1. Keterkaitan Linear dengan Progres 1 dan Pembaruan Dataset
Progres 2 merupakan implementasi langsung dari rancangan yang telah disepakati pada Progres 1 (`progres1.md`):
- **Mengapa tidak memakai validasi acak biasa?** Sahoo dkk. (2026) menemukan bahwa tingginya akurasi pada banyak studi terdahulu disertai *high risk of bias* pada seleksi pasien (QUADAS-AI), dan Kafentzis & Selisios (2026) menegaskan wajibnya evaluasi *cougher-independent* agar bebas dari kebocoran suara pasien (*speaker leakage*).
- **Mengapa menyiapkan dua jenis fitur (`MFCC` dan `Mel-Spectrogram`)?** Jember dkk. (2023) membuktikan `MFCC` efektif (akurasi 92,3%, F1 87,7%), sedangkan Prasetyo dkk. (2025) memakai `Mel-Spectrogram` dan menyarankan eksplorasi fitur akustik lain pada penelitian lanjutan.
- **Mengapa memulai dari `TBscreen Kenya` sambil menunggu `CODA TB`?** Sesuai arahan dosen pembimbing pada saat ACC Progres 1, **CIDRZ Zambia** tidak digunakan. **TBscreen Kenya** *(Sharma dkk., 2024)* diambil secara selektif (**~4,9 GB** tanpa `Scalogram_numpy/` 655,9 GB) sebagai dataset utama pertama, sementara **CODA TB DREAM** sedang diajukan di Synapse untuk uji lintas-negara di Progres 3.

| No | Dataset | Status Penggunaan | Dasar Rujukan & Strategi Akses |
|---|---|---|---|
| 1 | **TBscreen Kenya** *(Zenodo `10431329`)* | **Dataset Utama 1** *(Aktif — sedang diunduh)* | Sharma dkk. (2024). Diambil selektif (**~4,9 GB**): `Metadata.csv`, `Dataset_key.xlsx`, `Passive_coughs/` (27.343 `.wav` + 67.282 `.npy`), dan `Forced_coughs/` (1.018 `.wav` + 2.450 `.npy`). |
| 2 | **CODA TB DREAM** *(Synapse `syn31472953`)* | **Dataset Utama 2 / Uji Lintas-Negara** *(Dalam pengajuan)* | Kafentzis & Selisios (2026); Prasetyo dkk. (2025; 2026). Menunggu persetujuan *Intended Data Use* (IDU) di Synapse. |
| 3 | **CIDRZ Zambia** *(Kaggle)* | **Tidak Digunakan** | Dikeluarkan dari ruang lingkup eksperimen sesuai arahan dosen pembimbing. |

---

## 2. Rancangan Implementasi Tahap 2 Berlandaskan Sitasi

Setiap modul yang dibangun pada Progres 2 memiliki landasan sitasi yang linear dengan Progres 1:

| Tahap Implementasi | Apa yang Dibangun | Dasar Sitasi & Alasan Ilmiah |
|---|---|---|
| **1. Audit & EDA Dataset (`audit_tbscreen.py`)** | Memeriksa jumlah pasien unik (149 TB vs 46 kontrol), distribusi klip batuk pasif vs paksa per pasien, durasi, *sample rate*, dan kelengkapan `Metadata.csv`. | **Sharma dkk. (2024)** merilis dataset terkontrol Nairobi (pasif & paksa); **Prasetyo dkk. (2025)** membedakan karakteristik data terarah (*solicited/forced*) dan alami (*passive/longitudinal*). |
| **2. Preprocessing & Deteksi Batuk (`preprocess.py`)** | Resampling 16 kHz mono, normalisasi amplitudo, serta pemfilteran/isolasi segmen batuk dari jeda hening dan *noise*. | **Jember dkk. (2023)** membuktikan alur 2-tahap (deteksi batuk 98,2% sebelum klasifikasi TB); **Barata dkk. (2023)** menunjukkan pemrosesan audio ringan layak untuk perangkat *smartphone*. |
| **3. Pembagian Data ID Pasien (`splitter.py`)** | Implementasi 5-fold **`GroupKFold` per ID pasien** (seluruh rekaman 1 pasien dikunci di *train* atau *test* saja) + pembanding *random split* untuk menjawab **RQ1** awal. | **Kafentzis & Selisios (2026)** mewajibkan evaluasi *cougher-independent* untuk mencegah *speaker leakage*; **Sahoo dkk. (2026)** mengingatkan risiko bias validasi internal. |
| **4. Ekstraksi Fitur (`extractors.py`)** | Ekstraksi fitur **MFCC** (vektor statistik & sekuensial) dan **Mel-Spectrogram** (termasuk verifikasi `.npy` bawaan TBscreen). | **Jember dkk. (2023)** menggunakan MFCC; **Prasetyo dkk. (2025)** menggunakan Mel-Spectrogram dan merekomendasikan perbandingan fitur akustik lain. |
| **5. Baseline & Metrik (`baseline.py`, `metrics.py`)** | Model *baseline* awal (Logistic Regression / MLP pada MFCC & CNN ringan pada Mel-Spec) dengan metrik **ROC-AUC, PR-AUC, Sensitivity, Specificity, F1-Score**. | **Kafentzis & Selisios (2026)** menetapkan *baseline* terstandar dan `PR-AUC` untuk kelas tidak seimbang; **Chowdary dkk. (2026)** menekankan pelaporan sensitivitas dan spesifisitas pada titik operasi triase. |

---

## 3. Alur Kerja Pipeline Progres 2

```mermaid
flowchart TD
    A["Dataset TBscreen Kenya (~4,9 GB): Metadata.csv, Passive_coughs, Forced_coughs"] --> B["Tahap 1: Audit & EDA (Sharma dkk., 2024; Prasetyo dkk., 2025)"]
    B --> C["Tahap 2: Preprocessing 16 kHz & Isolasi Batuk (Jember dkk., 2023; Barata dkk., 2023)"]
    C --> D["Tahap 3: Pembagian Data Wajib Berbasis ID Pasien / GroupKFold (Kafentzis & Selisios, 2026)"]
    D --> E["Tahap 4A: Ekstraksi MFCC (Jember dkk., 2023)"]
    D --> F["Tahap 4B: Ekstraksi Mel-Spectrogram (Prasetyo dkk., 2025)"]
    E --> G["Tahap 5: Baseline Model & Evaluasi RQ1 Awal (Kafentzis & Selisios, 2026; Chowdary dkk., 2026)"]
    F --> G
    G --> H["Output Progres 2: Laporan EDA & Skor Baseline (ROC-AUC, PR-AUC, Sens, Spec, F1)"]
```

---

## 4. Rencana Struktur Proyek Kode (Modular)
Struktur proyek dirancang mengikuti prinsip *separation of concerns* agar siap menerima **CODA TB** di Progres 3 dan mudah diintegrasikan ke prototipe web triase (**Pilihan 1: Pipeline Riset + Web Triase Ringan**):

```text
tb_triage/
├── configs/
│   └── config.yaml          # Path dataset, parameter audio (16 kHz, n_mfcc, n_mels), & seed
├── src/
│   ├── data/
│   │   ├── audit_tbscreen.py # EDA Metadata.csv, Passive_coughs.csv, Forced_coughs.csv
│   │   └── splitter.py       # Implementasi GroupKFold per ID pasien (0% speaker leakage)
│   ├── features/
│   │   ├── preprocess.py     # Resampling 16 kHz, normalisasi, & isolasi segmen batuk
│   │   └── extractors.py     # Ekstraksi MFCC dan Mel-Spectrogram
│   ├── models/
│   │   └── baseline.py       # Model baseline awal (LR / MLP / CNN ringan)
│   └── evaluation/
│       └── metrics.py        # Perhitungan ROC-AUC, PR-AUC, Sensitivity, Specificity, F1
└── notebooks/
    └── 01_eda_tbscreen.ipynb # Visualisasi distribusi data & contoh spektrogram batuk
```

---

## 5. Checklist Pekerjaan Progres 2
- [ ] **2.1 Akuisisi Data**: Menyelesaikan unduhan paket selektif **TBscreen Kenya (~4,9 GB)** dan memantau status persetujuan **CODA TB DREAM** di Synapse.
- [ ] **2.2 Audit & EDA**: Menghasilkan ringkasan statistik pasien, jumlah klip batuk pasif vs paksa per pasien, serta pengecekan nilai kosong pada `Metadata.csv`.
- [ ] **2.3 Verifikasi Split**: Memastikan **0% tumpang tindih ID pasien** antara data latih dan data uji pada 5-fold `GroupKFold`.
- [ ] **2.4 Baseline Eksperimen (RQ1 Awal)**: Menjalankan model *baseline* dan mencatat perbandingan performa *random split* vs *patient-grouped split* (`GroupKFold`).
- [ ] **2.5 Dokumentasi Progres 2**: Merangkum grafik EDA dan tabel skor *baseline* untuk bahan bimbingan menuju Progres 3.

---

## 6. Rujukan Pustaka yang Digunakan pada Progres 2
1. Barata, F., Cleres, D., Tinschert, P., dkk. (2023). *Nighttime Continuous Contactless Smartphone-Based Cough Monitoring for the Ward: Validation Study*. JMIR Formative Research.
2. Sharma, M., Nduba, V., Njagi, L. N., dkk. (2024). *TBscreen: A passive cough classifier for tuberculosis screening with a controlled dataset*. Science Advances.
3. Jember, A. F., Ayano, Y. M., & Debelee, T. G. (2023). *Robust Cough Analysis System for Diagnosis of Tuberculosis Using Artificial Neural Network*. Communications in Computer and Information Science (CCIS).
4. Sahoo, R. K., Sahoo, K. C., Sinha, A., dkk. (2026). *Diagnostic accuracy of artificial intelligence for tuberculosis detection from cough sounds: a systematic review and meta-analysis*. Frontiers in Artificial Intelligence.
5. Chowdary, G. J., Ali, S. N., Sakpuntoon, V., dkk. (2026). *AI Based Cough Analysis for Pulmonary Tuberculosis Triage and Diagnosis: A Technical Review*. npj Biomedical Innovations.
6. Kafentzis, G. P., & Selisios, E. (2026). *Tuberculosis Screening from Cough Audio: Baseline Models, Clinical Variables, and Uncertainty Quantification*. Sensors.
7. Prasetyo, A. D., Atmaja, B. T., Arifianto, D., & Sakti, S. (2025; 2026). *A Comparison of Solicited and Longitudinal Cough Sounds for Tuberculosis Detection* & *Weakly Supervised Noisy Label Cleaning for Cough-Based TB Screening*. APSIPA ASC.
