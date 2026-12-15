# Rekap Hasil Eksperimen Final — Alat Bantu Triase Skrining Batuk TB Berbasis AI

**Dataset Pengembangan Utama:** TBscreen Kenya (`123` pasien ber-`.wav`: `87` TB, `36` non-TB; `27.309` klip batuk pasif)  
**Dataset Validasi Eksternal:** CIDRZ Zambia (`364` pasien: `60` TB, `304` non-TB; `30.680` klip)  
**Protokol Evaluasi:** *Cougher-independent* 5-fold `StratifiedGroupKFold` berbasis ID pasien, CI 95% bootstrap atas pasien (1.000 ulangan), validasi eksternal *zero-refit*.  
**Sumber Data:** `hasil/csv/progres*.csv` | **Grafik:** `hasil/grafik/{png,svg,pdf}/` (14 gambar 300 dpi)

---

## 1. RQ1 — Bukti *Speaker Leakage* & Analisis Per Perangkat

Sumber: `hasil/csv/progres1_bocor_dan_perangkat.csv` | Grafik: `grafik_leakage.png`, `grafik_perangkat.png`

| Dataset | Skenario Split | Pasien (TB) | AUC Pasien [CI 95%] | $\Delta\text{AUC}$ Leakage |
|---|---|---:|---|---:|
| **TBscreen Kenya** | Acak per klip (bocor) | 123 (87) | `0,974` `[0,942–0,995]` | — |
| **TBscreen Kenya** | **`GroupKFold` per pasien** | 123 (87) | **`0,750`** `[0,655–0,841]` | **`-0,224`** |
| **CIDRZ Zambia** | Acak per klip (bocor) | 364 (60) | `0,915` `[0,876–0,950]` | — |
| **CIDRZ Zambia** | **`GroupKFold` per pasien** | 364 (60) | **`0,746`** `[0,683–0,813]` | **`-0,169`** |

**Evaluasi per perangkat di TBscreen (`dalam_perangkat`, GroupKFold):**
- `pixel` (smartphone): `0,750` `[0,653–0,840]` (`119` pasien)
- `yeti` (kondensor): `0,739` `[0,630–0,844]` (`106` pasien)
- `codec` (boundary): `0,704` `[0,598–0,804]` (`114` pasien)

**Evaluasi per perangkat di Zambia (`dalam_perangkat`, GroupKFold):**
- `recorder`: `0,650` `[0,558–0,744]` (`245` pasien)
- `phoneA`: `0,671` `[0,592–0,747]` (`336` pasien)
- `phoneB`: `0,750` `[0,680–0,815]` (`347` pasien)
- `phoneC`: `0,689` `[0,625–0,758]` (`355` pasien)

**Kesimpulan RQ1:** Split acak per klip menimbulkan inflasi palsu sebesar `+0,169` (Zambia) s.d. `+0,224` (TBscreen) akibat *speaker/channel leakage*, sehingga evaluasi wajib dikunci berdasarkan ID pasien.

### Pembanding Pembaur (tanpa audio)

Sumber: `hasil/csv/progres12_pembanding_pembaur.csv`, `progres1_bocor_dan_perangkat.csv`

| Pembanding | Dataset | Pasien | AUC Pasien |
|---|---|---:|---|
| Tebak TB dari kohort pengambilan data | TBscreen Kenya | 123 | `0,917` |
| Tebak TB dari klinik asal | CIDRZ Zambia | 364 | `0,612` |
| Tebak asal dataset (Kenya vs Zambia) dari fitur audio | Gabungan | 487 | `1,000` |

Di TBscreen, kohort saja (`0,917`) sudah lebih baik daripada model audio (`0,750`), sehingga hasil di dalam TBscreen **tidak cukup** sebagai bukti bahwa model "mendengar TB". Bukti itu diambil dari Zambia, yang pembaurnya lemah (klinik saja `0,612`) sementara model audio mencapai `0,746`. Karena fitur audio memisahkan kedua dataset dengan sempurna (`1,000`), setiap hasil gabungan atau lintas negara wajib dibaca bersama angka ini.

---

## 2. RQ2 — Perbandingan Fitur (MFCC vs Mel) & Arsitektur (CNN, ResNet, BiLSTM vs HGB)

Sumber: `hasil/csv/progres4_kombinasi_model.csv`, `progres3_lintas_negara.csv` | Grafik: `heatmap_model_vs_fitur.png`, `perbandingan_semua_model.png`

| Peringkat | Fitur + Model | Parameter | AUC Pasien [CI 95%] | Sens | Spes | Catatan |
|---:|---|---:|---|---:|---:|---|
| Pembanding | **Log-Mel Stat + HGB** | Tabular | **`0,750`** `[0,655–0,841]` | `0,805` | `0,472` | **Paling stabil secara keseluruhan** |
| 1 | **`MFCC + CNN`** | `46.769` | **`0,676`** `[0,555–0,789]` | `0,609` | `0,639` | **Model neural terbaik** |
| 2 | `Mel + ResNet` | `55.809` | `0,674` `[0,565–0,784]` | `0,621` | `0,611` | |
| 3 | `Mel + BiLSTM` | `43.969` | `0,656` `[0,559–0,757]` | `0,724` | `0,417` | |
| 4 | `Mel + CNN` | `46.769` | `0,642` `[0,537–0,748]` | `0,552` | `0,750` | |
| 5 | `MFCC + ResNet` | `55.809` | `0,640` `[0,530–0,734]` | `0,517` | `0,583` | |
| 6 | `MFCC + BiLSTM` | **`34.753`** | `0,637` `[0,533–0,739]` | `0,632` | `0,472` | **Paling efisien (parameter terkecil)** |

**Kesimpulan RQ2:** Tidak ada representasi yang unggul konsisten: **MFCC** lebih baik pada CNN, sedangkan *Mel-Spectrogram* lebih baik pada ResNet dan BiLSTM, dan selisih antarkombinasi neural (`0,637`–`0,676`) berada di dalam rentang CI satu sama lain. Pada sampel $N=123$ pasien dan batas model ringan ($\le 100$ ribu parameter), *HistGradientBoosting* (`HGB`, `0,750`) lebih stabil dibandingkan *deep learning* yang dilatih dari nol.

---

## 3. RQ3 — Generalisasi Lintas Negara & Fusi Gejala Klinis

Sumber: `hasil/csv/progres3_lintas_negara.csv`, `progres7_fusi_klinis.csv`, `progres11_transfer_kalibrasi.csv`, `progres12_pembanding_pembaur.csv` | Grafik: `cross_country.png`, `audio_vs_clinical_vs_fusion.png`

| Skenario | Latih → Uji | Pasien (TB) | AUC Pasien [CI 95%] | Keterangan |
|---|---|---:|---|---|
| Audio saja (HGB) | TBscreen → Zambia | 364 (60) | `0,570` `[0,489–0,647]` | `0,581` dengan standardisasi per sumber |
| Audio saja (HGB) | Zambia → TBscreen | 123 (87) | `0,613` `[0,504–0,717]` | `0,594` dengan standardisasi per sumber |
| Fusi Klinis (TBscreen) | Audio saja (HGB) | 123 (87) | `0,750` `[0,655–0,841]` | Sens `0,805`, Spes `0,472` |
| Fusi Klinis (TBscreen) | Klinis saja (6 gejala) | 123 (87) | `0,618` `[0,490–0,747]` | Sens `0,690`, Spes `0,528` |
| Fusi Klinis (TBscreen) | **Fusi (Audio + Klinis)** | 123 (87) | **`0,741`** `[0,642–0,837]` | Sens `0,690`, Spes `0,694` |
| **Fusi Transfer (zero-refit)** | **TBscreen → Zambia** | 364 (60) | **`0,662`** | `PR-AUC = 0,257` |

**Kesimpulan RQ3 (temuan, bukan kegagalan):** hasil lintas negara dibaca sebagai alur tiga langkah.
1. **Audio saja tidak pindah negara.** Model yang baik di dalam dataset (TBscreen `0,750`, Zambia `0,746`) turun ke `0,570` (TBscreen → Zambia) dan `0,613` (Zambia → TBscreen); standardisasi per sumber tidak menolong (`0,581` / `0,594`). Ini konsisten dengan pembeda asal dataset `1,000`: fitur audio lebih banyak menangkap perbedaan perangkat dan lingkungan rekam daripada TB.
2. **Fusi gejala klinis memulihkan sebagian.** Model fusi TBscreen yang ditransfer tanpa pelatihan ulang ke Zambia mencapai `0,662`.
3. **Kalibrasi *prior-odds* membuat probabilitasnya bisa dipakai.** ECE transfer turun dari `0,417` ke `0,055` (lihat RQ4C).

Pola ini sejalan dengan meta-analisis Sahoo dkk. (2026, *Front. Artif. Intell.*), yang mencatat bahwa akurasi AI batuk-TB yang dilaporkan umumnya berasal dari validasi eksternal yang terkurasi atau terbatas, sehingga generalisasi ke perangkat dan lingkungan rekam yang berbeda masih menjadi pertanyaan terbuka. Uji lintas negara di sini menjawab pertanyaan itu secara langsung.

---

## 4. RQ4 — *Noisy Label Cleaning*, Ketahanan Derau, Kalibrasi, & Triase 3 Zona

### A. Pembersihan *Noisy Label* (*Confident Learning*, hanya data latih)
Sumber: `hasil/csv/progres5_noisy_label.csv` | Grafik: `noise_label_cleaning.png`

| Model | Tanpa Pembersihan | Dengan `cl_buang` | Selisih $\Delta\text{AUC}$ |
|---|---:|---:|---:|
| `HGB` | `0,750` `[0,655–0,841]` | `0,756` `[0,664–0,848]` | `+0,006` |
| `MFCC + CNN` | `0,676` `[0,555–0,789]` | `0,635` `[0,520–0,747]` | `-0,041` |

### B. Ketahanan Terhadap Derau ESC-50 (`MFCC + CNN` di TBscreen)
Sumber: `hasil/csv/progres9_derau_nn.csv`

| Kondisi | Bersih | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---:|---:|---:|---:|---:|
| **AUC Pasien** | `0,676` | `0,631` (`-0,045`) | `0,616` (`-0,060`) | `0,608` (`-0,067`) | `0,601` (`-0,075`) |
| **Sensitivitas** | `0,609` | `0,655` | `0,678` | `0,667` | `0,655` |

### C. Kalibrasi *Nested Platt Scaling* & *Prior-Odds Adjustment*
Sumber: `hasil/csv/progres8_kalibrasi.csv`, `progres11_transfer_kalibrasi.csv` | Grafik: `reliability_before_after.png`, `ece_comparison.png`

- **Internal TBscreen (Fusi):** ECE turun dari **`0,172` → `0,064`** (Brier `0,205` → `0,181`).
- **Transfer *zero-refit* `TBscreen → Zambia`:**
  - Tanpa *Prior-Odds*: `ECE = 0,417`, `Brier = 0,309`
  - **Dengan *Prior-Odds* (`70,7% → 16,5%`):** **`ECE = 0,055` (`-86,8%`)**, **`Brier = 0,136`**

### D. Evaluasi Triase 3 Zona (*Out-of-Fold*): Aturan TPP vs *Split Conformal* ($\alpha = 0{,}10$)
Sumber: `hasil/csv/progres8_zona.csv`, `progres11_transfer_kalibrasi.csv` | Grafik: `triage_zone_distribution.png`, `triage_zone_stacked.png`

| Skenario (Fusi + Platt) | Sens Rujukan | Sens Merah | NPV Hijau | Hijau / Kuning / Merah |
|---|---:|---:|---:|---|
| **TBscreen — Aturan TPP** | **`0,897`** | `0,678` | `0,591` | `17,9% / 23,6% / 58,5%` |
| **TBscreen — *Split Conformal* ($\alpha=0{,}10$)** | **`0,989`** | `0,678` | `0,667` | `2,4% / 39,0% / 58,5%` |
| **Transfer Zambia (dengan *Prior-Odds*)** | `0,783` | — | **`0,898`** | `34,9% / 50,0% / 15,1%` |

*(Catatan aturan aman: skor $\ge t_{\text{merah}}$ selalu dipertahankan di Zona Merah dan tidak pernah diturunkan ke Kuning oleh ketidakpastian.)*

---

## 5. Ringkasan Keterbatasan untuk Bab 4 & Bab 5
1. **Pembaur kohort TBscreen:** Kohort A didominasi TB dan Kohort C seluruhnya non-TB; pada 123 pasien ber-`.wav` (prevalensi `70,7%`), menebak dari kohort saja sudah memberi AUC `0,917`, lebih tinggi dari model audio (`0,750`). Karena itu klaim "model mendengar TB" bersandar pada Zambia (model `0,746` vs klinik saja `0,612`).
2. **Spesifisitas biner (~42%):** Belum memenuhi target WHO TPP 70%, sehingga sebagian kasus ditampung di Zona Kuning untuk perekaman ulang/konsultasi.
3. ***Confident Learning* tidak konsisten:** naik marjinal pada `HGB` (`+0,006`) tetapi menurunkan `MFCC + CNN` (`-0,041`); keduanya belum signifikan secara statistik pada $N=123$.
4. **Penurunan sensitivitas rujukan saat transfer *Prior-Odds* ke Zambia (`0,931 → 0,783`):** Terjadi akibat *domain shift* lintas negara, sehingga kalibrasi ambang lokal tetap dibutuhkan sebelum penerapan lapangan.
