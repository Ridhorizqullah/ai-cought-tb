# Laporan Progres 1 Tugas Akhir (Skripsi)
**Topik:** Alat Bantu Triase Skrining Batuk Tuberkulosis (TB) Berbasis Artificial Intelligence

---

## 1. Tujuan Utama dan Posisi Alat
Zimmer dkk. (2022) menyatakan bahwa analisis suara batuk berbasis *artificial intelligence* (*acoustic epidemiology*) dapat mendukung proses skrining awal pada alur penanganan tuberkulosis (*TB care cascade*). Berangkat dari gagasan tersebut, tugas akhir ini bertujuan merancang **Alat Bantu Triase Awal TB Berbasis Suara Batuk**.

Pada skenario penggunaannya, seseorang cukup batuk beberapa kali ke mikrofon (melalui *smartphone* atau perangkat kecil) dan melengkapi beberapa pertanyaan gejala klinis singkat. Sistem kemudian menghasilkan **skor risiko TB**, **tingkat keyakinan (*uncertainty*)**, serta **saran tindak lanjut**. Alat ini diposisikan murni sebagai **sarana triase (penyaring awal)** untuk memprioritaskan siapa yang perlu segera menjalani tes konfirmasi TB resmi (seperti tes dahak/BTA atau GeneXpert), **bukan** sebagai alat diagnosis akhir pengganti dokter maupun uji laboratorium (*Zimmer dkk., 2022; Chowdary dkk., 2026*).

Secara spesifik, tujuan penelitian ini dirumuskan menjadi tiga poin terukur:
1. Merancang model triase batuk TB dengan pembagian data latih dan data uji berdasarkan **kelompok ID pasien, bukan potongan klip batuk secara acak (`GroupKFold`)**, serta menguji ketahanannya **lintas-negara (`CIDRZ Zambia` $\leftrightarrow$ `TBscreen Kenya`)**.
2. Menguji kombinasi cara membaca suara batuk (**MFCC** vs **Mel-Spectrogram**) dan model AI (**CNN/ResNet** vs **LSTM/BiLSTM**), serta melihat apakah membuang klip batuk yang meragukan hanya pada saat melatih AI (*noisy label cleaning*) mampu meningkatkan akurasi ketika menguji pasien baru apa adanya.
3. Menghasilkan mekanisme **skor risiko terkalibrasi dan *uncertainty* (tiga zona tindak lanjut)** untuk menyaring prioritas tes konfirmasi TB secara aman.

---

## 2. Pemetaan Masalah Berbasis Data (Merujuk 8 Jurnal `Literature_Review.xlsx`)
Berdasarkan penelusuran terhadap delapan jurnal inti pada `Literature_Review.xlsx`, terdapat enam masalah utama yang menjadi dasar perancangan penelitian ini:

1. **Deteksi Batuk di Smartphone Belum Menyentuh Klasifikasi TB**  
   Barata dkk. (2023) memvalidasi sistem pemantauan batuk *real-time* berbasis *smartphone* pada 9 pasien pneumonia selama 72 jam rekaman malam hari, dengan sensitivitas **72–82%** dan spesifisitas **99%**. Namun, sistem tersebut baru menghitung kejadian batuk (*cough counting*) dan belum membedakan batuk akibat TB dari penyakit pernapasan lainnya.

2. **Sensitivitas Klasifikasi Batuk Pasif Masih Belum Memadai untuk Triase**  
   Sharma dkk. (2024) melalui *TBscreen* melatih model ResNet18 pada *scalogram* dari **33.000** batuk pasif dan **1.600** batuk paksa (149 pasien TB dan 46 kontrol di Nairobi). Hasil validasi silang 5-fold menunjukkan sensitivitas baru mencapai **70% ($\pm$0,11)**, meskipun ROC-AUC meningkat menjadi **0,87–0,89** pada pasien dengan beban bakteri tinggi atau kavitas paru.

3. **Tingginya Risiko Bias dan Ketergantungan pada Validasi Internal**  
   Sahoo dkk. (2026) dalam meta-analisis terhadap 7 studi melaporkan *pooled sensitivity* **91%** (95% CI: 88–94%) dan *specificity* **89%** (95% CI: 85–92%) dengan AUC **0,9539**. Meskipun angkanya tinggi, penilaian menggunakan **QUADAS-AI** menemukan *high risk of bias* (terutama pada seleksi pasien), heterogenitas tinggi, serta minimnya validasi klinis eksternal multisenter.

4. **Bias Dataset dan Variabilitas Perangkat Perekaman**  
   Chowdary dkk. (2026) menegaskan bahwa hambatan utama translasi klinis meliputi bias dataset, variabilitas perangkat mikrofon dan lingkungan perekaman, minimnya validasi prospektif, serta kurangnya bukti pada populasi TB stadium awal.

5. **Evaluasi Tidak Seragam dan Risiko Kebocoran Pasien (*Cougher Leakage*)**  
   Kafentzis dan Selisios (2026) menyatakan bahwa perbandingan antarstudi sulit dilakukan karena perbedaan dataset, fitur, dan protokol validasi. Mereka menekankan pentingnya protokol evaluasi bebas kebocoran pasien (*cougher-independent*), penggabungan metadata klinis, serta *uncertainty quantification* untuk mendukung keputusan klinis yang aman.

6. **Potensi Data Longitudinal dan Masalah *Noisy Label***  
   Prasetyo dkk. (2025) membandingkan batuk *solicited* (**9.232** sampel) dan *longitudinal* (**647.060** sampel) pada CODA TB menggunakan LSTM dan Mel-spectrogram (split 90/10), di mana performa melonjak dari **79%** menjadi **91%** saat memakai seluruh data *longitudinal*. Namun, penelitian tersebut baru menguji satu arsitektur dengan split acak yang berisiko *speaker leakage*. Pada lanjutan karyanya di tahun 2026, Prasetyo dkk. (2026) juga menunjukkan bahwa label TB berasal dari tes dahak sehingga tidak semua klip batuk pasien TB terdengar khas TB (*noisy label*).

---

## 2B. Kebaruan (*Novelty*) dan Pembeda dari Penelitian Sebelumnya
Jika dibandingkan dengan delapan studi pada `Literature_Review.xlsx`, masing-masing penelitian sebelumnya baru menangani sebagian aspek: Barata dkk. (2023) baru melakukan *cough counting*; Sharma dkk. (2024) dan Jember dkk. (2023) baru menguji pada satu lokasi/negara; Sahoo dkk. (2026) dan Chowdary dkk. (2026) menyoroti tingginya risiko bias validasi internal; Kafentzis dan Selisios (2026) memfokuskan protokol *cougher-independent* dan *uncertainty* pada satu benchmark; sedangkan Prasetyo dkk. (2025–2026) berfokus pada data *longitudinal* dan pembersihan *noisy label* tanpa skema zona triase klinis.

Oleh karena itu, **kebaruan dan pembeda utama** penelitian ini terletak pada penggabungan tiga elemen berikut dalam satu alur eksperimen yang utuh:
1. **Uji Generalisasi Lintas-Negara Bebas Bocor Pasien**: Menggabungkan pembagian data berbasis kelompok ID pasien (*cougher-independent* / `GroupKFold`) dengan pengujian lintas-dataset (**CIDRZ Zambia $\leftrightarrow$ TBscreen Kenya**) untuk menjawab kritik bias dan variabilitas perangkat dari Sahoo dkk. (2026) serta Chowdary dkk. (2026).
2. **Uji Kejujuran Pembersihan Data Latih**: Menguji apakah membuang klip batuk yang meragukan hanya pada data latih (*Prasetyo dkk., 2026*)—sementara data uji dibiarkan utuh apa adanya seperti kondisi pasien di lapangan—benar-benar membuat AI lebih akurat pada pasien dan negara baru.
3. **Mekanisme Triase Tiga Zona Berbasis *Uncertainty Quantification***: Mengubah keluaran model dari label biner menjadi **skor risiko terkalibrasi dan tingkat keyakinan** (Zona Hijau, Zona Kuning/Ragu, dan Zona Merah) sesuai fungsi alat triase klinis (*Zimmer dkk., 2022; Kafentzis & Selisios, 2026*).

---

## 3. Penetapan Arsitektur dan Dasar Pemilihannya
Rancangan sistem dibagi menjadi empat tahap berurutan. Setiap komponen dipilih berdasarkan bukti empiris dari literatur yang telah dikaji:

```mermaid
flowchart TD
    A["Input Pengguna: Rekaman Batuk Mikrofon + Gejala Klinis Singkat"] --> B["Tahap 1: Deteksi Segmen Batuk Otomatis"]
    B --> C["Tahap 2: Ekstraksi Fitur Akustik (MFCC vs Mel-Spectrogram) & Data Klinis"]
    C --> D["Tahap 3: Model Klasifikasi & Fusi Klinis (CNN/ResNet vs LSTM/BiLSTM)"]
    D --> E["Tahap 4: Kalibrasi Skor Risiko & Uncertainty Quantification"]
    E --> F["Zona Hijau: Risiko Rendah (Pantau Mandiri)"]
    E --> G["Zona Kuning: Ragu / Bising (Ulangi Rekam atau Konsultasi)"]
    E --> H["Zona Merah: Risiko Tinggi (Prioritas Tes BTA / GeneXpert)"]
```

- **Tahap 1 — Deteksi Segmen Batuk Otomatis**: Jember dkk. (2023) membuktikan bahwa pendekatan dua tahap (mendeteksi segmen batuk terlebih dahulu sebelum mengklasifikasikan TB) sangat efektif, dengan akurasi deteksi batuk **98,2%** (F1 **98,1%**). Pendekatan ini dipilih agar pengguna di lapangan cukup batuk beberapa kali ke mikrofon tanpa harus memotong audio secara manual.
- **Tahap 2 — Perbandingan Ekstraksi Fitur Akustik (MFCC vs Mel-Spectrogram)**: Jember dkk. (2023) menunjukkan bahwa fitur **MFCC** mampu mencapai akurasi klasifikasi TB sebesar **92,3%** (F1 **87,7%**), sedangkan Prasetyo dkk. (2025) menggunakan **Mel-Spectrogram** dan menyarankan evaluasi fitur akustik lain pada penelitian lanjutan. Oleh karena itu, kedua representasi fitur ini dibandingkan secara langsung pada protokol yang seragam.
- **Tahap 3 — Model Klasifikasi dan Fusi Klinis**: Arsitektur akustik (**CNN/ResNet** mengacu pada Sharma dkk., 2024 dan **LSTM/BiLSTM** mengacu pada Prasetyo dkk., 2025) dibandingkan dan dipadukan dengan variabel klinis yang tersedia mengikuti kerangka *multimodal fusion* dari Kafentzis dan Selisios (2026), guna mengurangi ketergantungan pada karakteristik mikrofon tertentu (*Chowdary dkk., 2026*).
- **Tahap 4 — Kalibrasi Skor dan *Uncertainty Quantification***: Mengikuti rancangan Kafentzis dan Selisios (2026), skor risiko dikalibrasi bersama ukuran ketidakpastian untuk membagi hasil triase ke dalam tiga zona tindak lanjut:
  1. **Zona Hijau (Risiko Rendah)**: Skor rendah dengan keyakinan tinggi $\rightarrow$ pantau gejala secara mandiri.
  2. **Zona Kuning (Ragu / *Uncertain*)**: Ketidakpastian tinggi atau rekaman bising $\rightarrow$ ulangi perekaman atau konsultasi tenaga kesehatan.
  3. **Zona Merah (Risiko Tinggi)**: Skor risiko tinggi $\rightarrow$ diprioritaskan menjalani tes konfirmasi BTA/GeneXpert.

### Output yang Diinginkan (Keluaran Sistem dan Penelitian)
1. **Output pada Alat Bantu Triase (untuk Pengguna / Tenaga Kesehatan)**:
   - **Skor Risiko TB (0–100%)** disertai **Tingkat Keyakinan (*Uncertainty*)**.
   - **Status Zona Triase & Saran Tindak Lanjut** (Hijau: pantau mandiri; Kuning: ulangi rekaman / konsultasi; Merah: prioritaskan tes BTA atau GeneXpert).
   - **Ringkasan Segmen Batuk Terdeteksi** agar pengguna mengetahui bagian suara batuk yang berhasil dianalisis.
2. **Output pada Eksperimen Penelitian (untuk Skripsi)**:
   - **Tabel Perbandingan Performa** antara fitur (**MFCC** vs **Mel-Spectrogram**), model (**CNN/ResNet** vs **LSTM/BiLSTM**), serta pengaruh pembersihan *noisy label* pada data latih.
   - **Bukti Pengujian Bebas Bocor Pasien & Lintas-Negara** (selisih skor pembagian acak vs berbasis ID pasien `GroupKFold`, serta hasil transfer **CIDRZ Zambia $\leftrightarrow$ TBscreen Kenya**).
   - **Analisis Kalibrasi & *Uncertainty*** yang menunjukkan penurunan kesalahan rujukan pada zona ragu.

---

## 4. Dataset Acuan dan Protokol Evaluasi

### A. Dataset Acuan dan Strategi Akses
Penelitian ini mengacu pada tiga dataset publik utama (*Sharma dkk., 2024; Kafentzis & Selisios, 2026; Prasetyo dkk., 2025–2026*):

| No | Dataset | Asal Negara | Isi dan Jumlah Data | Ukuran | Status dan Strategi Akses |
|---|---|---|---|---|---|
| 1 | **CIDRZ Zambia** *(Utama)* | Zambia | Suara batuk TB; tersedia daftar **7.343** potongan batuk siap pakai | $\pm$ 80 GB | **Siap pakai** melalui Kaggle (`googlehealthai/google-health-ai`) tanpa notaris; dapat langsung diproses di Kaggle Notebook. |
| 2 | **TBscreen Kenya** *(Utama)* | Nairobi, Kenya | **149** pasien TB dan **46** pasien penyakit pernapasan lain; **33.000** batuk pasif serta **1.600** batuk paksa | 395,4 GB | **Siap pakai** melalui Zenodo (`10431329`) bebas tanpa login; cukup mengekstrak bagian `Passive_coughs/`. |
| 3 | **CODA TB DREAM** *(Acuan Opsional)* | 7 Negara (India, Filipina, Afsel, Uganda, Vietnam, Tanzania, Madagaskar) | **733.756** suara batuk (**2.143** pasien) lengkap dengan data klinis dan tes mikrobiologi (data latih 1.105 partisipan) | $\pm$ 0,43 GB (train) | **Opsional / Diskusi Dosen** melalui Synapse (`syn31472953`) karena membutuhkan verifikasi identitas/notaris. |

> **Strategi Praktis**: **CIDRZ Zambia** dan **TBscreen Kenya** ditetapkan sebagai **dataset utama** karena dapat langsung diakses tanpa hambatan administratif, sekaligus memungkinkan skenario **uji lintas-negara (*cross-country*: Zambia $\leftrightarrow$ Kenya)**. **CODA TB DREAM** tetap dicantumkan sebagai dataset acuan pembanding apabila akses institusional disetujui bersama dosen pembimbing.

### B. Aturan Pembagian Data Wajib
Mengacu pada Kafentzis dan Selisios (2026), seluruh eksperimen wajib membagi data latih dan data uji berdasarkan **kelompok ID pasien, bukan potongan klip batuk secara acak (*cougher-independent* / `GroupKFold`)**. Artinya, seluruh rekaman milik satu individu hanya boleh berada pada data latih atau data uji saja, sehingga model benar-benar diuji pada pasien baru dan bebas dari kebocoran suara individu (*speaker leakage*).

```mermaid
flowchart LR
    D1["Dataset Utama: CIDRZ Zambia & TBscreen Kenya"] --> S["Pembagian Berbasis ID Pasien (GroupKFold)"]
    S --> TR["Data Latih (Train)"]
    S --> TS["Data Uji Utuh (Test - Tanpa Disaring)"]
    TR --> TR1["Skenario A: Semua Klip Latih"]
    TR --> TR2["Skenario B: Latih Bersih (Noisy Label Cleaning)"]
    TR1 --> M["Pelatihan Model (MFCC/Mel-Spec + CNN/LSTM)"]
    TR2 --> M
    M --> EV["Evaluasi Within-Dataset & Lintas-Negara (Zambia <-> Kenya)"]
    TS --> EV
```

### C. Pertanyaan yang Ingin Dibuktikan pada Evaluasi
1. **RQ1 (Dampak Pembagian Data Berbasis Pasien)**: Seberapa besar selisih performa model pada dataset utama ketika data latih dan data uji dibagi berdasarkan kelompok ID pasien (`GroupKFold`) dibandingkan pembagian acak per klip?
2. **RQ2 (Perbandingan Fitur dan Arsitektur)**: Kombinasi fitur (**MFCC** vs **Mel-Spectrogram**) dan arsitektur (**CNN/ResNet** vs **LSTM/BiLSTM**) manakah yang menghasilkan performa paling optimal?
3. **RQ3 (Generalisasi Lintas-Negara dan Fusi Klinis)**: Bagaimana ketahanan model saat diuji lintas-dataset (**CIDRZ Zambia $\leftrightarrow$ TBscreen Kenya**), dan seberapa besar peningkatannya jika variabel klinis yang tersedia ikut digabungkan?
4. **RQ4 (Kesiapan Triase, Kalibrasi, dan *Noisy Label*)**: Apakah model mampu mencapai sensitivitas tinggi untuk meminimalkan *False Negative*, menghasilkan *uncertainty* yang terkalibrasi di zona ragu, serta terbantu oleh pembersihan *noisy label* pada data latih?

### D. Metrik Evaluasi
Evaluasi menggunakan **ROC-AUC**, **PR-AUC** (untuk menjaga keandalan pada data tidak seimbang), **Sensitivity**, **Specificity**, **F1-Score**, serta metrik kalibrasi / *uncertainty*.

---

## 5. Batasan Masalah
1. **Bukan Alat Diagnosis Medis**: Sistem hanya memberikan skor risiko dan rekomendasi prioritas tes konfirmasi TB, bukan pengganti uji mikrobiologi (BTA/GeneXpert) maupun keputusan klinis dokter.
2. **Cakupan Dataset dan Variabel**: Eksperimen bertumpu pada dua dataset publik yang dapat diakses langsung (**CIDRZ Zambia** dan **TBscreen Kenya**), dengan penggabungan variabel klinis sejauh kolom yang tersedia pada dataset tersebut; **CODA TB** diposisikan sebagai acuan opsional apabila akses disetujui dosen pembimbing.
3. **Belum Mencakup Validasi Prospektif Lokal**: Penelitian ini belum melakukan pengambilan data rekaman batuk pasien secara langsung di fasilitas kesehatan Indonesia.
4. **Kondisi Kebisingan Lingkungan**: Rekaman dengan tingkat kebisingan ekstrem dapat menurunkan kejelasan segmen batuk dan akan diarahkan ke zona ragu (*uncertain*) untuk perekaman ulang.

---

## 6. Rencana Kerja dan Saran Penelitian Lanjutan
- **Progres 1 (Saat Ini)**: Menyelesaikan pemetaan masalah dari 8 jurnal, penetapan kebaruan, arsitektur, batasan masalah, dan protokol pembagian data berbasis ID pasien (`GroupKFold`).
- **Progres 2**: Mengunduh dan mengeksplorasi dataset **CIDRZ Zambia** serta **TBscreen Kenya** (sambil mendiskusikan akses **CODA TB** bersama dosen pembimbing), lalu membangun *pipeline* deteksi batuk dan baseline berbasis kelompok ID pasien (`GroupKFold`).
- **Progres 3**: Menjalankan eksperimen perbandingan fitur, uji lintas-negara (`Zambia` $\leftrightarrow$ `Kenya`), analisis *noisy label*, dan kalibrasi ketidakpastian (RQ1–RQ4).
- **Progres 4**: Mengintegrasikan model terbaik ke prototipe antarmuka triase (Web/Mobile), melakukan pengujian akhir, dan menyusun naskah skripsi.

### Saran Penelitian Lanjutan
1. **Validasi Prospektif di Fasilitas Kesehatan Indonesia**: Menguji model pada rekaman suara batuk pasien di puskesmas atau rumah sakit lokal dengan variasi *smartphone* masyarakat.
2. **Fusi Multimodal Penuh (Audio dan Gejala Klinis)**: Menggabungkan suara batuk dengan gejala klinis terstruktur (usia, lama batuk, demam, hemoptisis) apabila dataset klinis lengkap seperti **CODA TB** atau data RS lokal tersedia.
3. **Optimasi *On-Device* (Mobile/Edge)**: Mengompresi model (misalnya ke format ONNX/TFLite) agar proses triase dapat berjalan *offline* di wilayah dengan keterbatasan koneksi internet.

---

## 7. Daftar Sumber Pustaka (Sesuai `Literature_Review.xlsx`)

| No | Penulis dan Tahun | Judul Artikel | Venue / Publikasi | Tautan |
|---|---|---|---|---|
| **#1** | Barata, F., Cleres, D., Tinschert, P., dkk. (2023) | *Nighttime Continuous Contactless Smartphone-Based Cough Monitoring for the Ward: Validation Study* | JMIR Formative Research | https://www.scopus.com/pages/publications/85149144075?origin=scopusAI |
| **#2** | Sharma, M., Nduba, V., Njagi, L. N., dkk. (2024) | *TBscreen: A passive cough classifier for tuberculosis screening with a controlled dataset* | Science Advances | https://www.scopus.com/pages/publications/85181765328?origin=scopusAI |
| **#3** | Jember, A. F., Ayano, Y. M., & Debelee, T. G. (2023) | *Robust Cough Analysis System for Diagnosis of Tuberculosis Using Artificial Neural Network* | Communications in Computer and Information Science (CCIS) | https://www.scopus.com/pages/publications/85173565751?origin=scopusAI |
| **#4** | Sahoo, R. K., Sahoo, K. C., Sinha, A., dkk. (2026) | *Diagnostic accuracy of artificial intelligence for tuberculosis detection from cough sounds: a systematic review and meta-analysis* | Frontiers in Artificial Intelligence | https://www.scopus.com/pages/publications/105044298137?origin=scopusAI |
| **#5** | Chowdary, G. J., Ali, S. N., Sakpuntoon, V., dkk. (2026) | *AI Based Cough Analysis for Pulmonary Tuberculosis Triage and Diagnosis: A Technical Review* | npj Biomedical Innovations (2026 3:1) | https://www.nature.com/articles/s44385-026-00110-9 |
| **#6** | Zimmer, A. J., Ugarte-Gil, C., Pathri, R., dkk. (2022) | *Making cough count in tuberculosis care* | Communications Medicine (2022 2:1) | https://www.nature.com/articles/s43856-022-00149-w |
| **#7** | Kafentzis, G. P., & Selisios, E. (2026) | *Tuberculosis Screening from Cough Audio: Baseline Models, Clinical Variables, and Uncertainty Quantification* | Sensors (2026, Vol. 26, Page 1223) | https://www.mdpi.com/1424-8220/26/4/1223 |
| **#8** | Prasetyo, A. D., Atmaja, B. T., Arifianto, D., & Sakti, S. (2025) *(+ lanjutan 2026)* | *A Comparison of Solicited and Longitudinal Cough Sounds for Tuberculosis Detection* *(+ Weakly Supervised Noisy Label Cleaning, 2026)* | APSIPA ASC 2025 *(+ APSIPA ASC 2026)* | CODA TB / `pub-wsnlc2026` |
