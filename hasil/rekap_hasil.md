# Rekap Hasil Eksperimen Final — Alat Bantu Triase Skrining Batuk TB Berbasis AI

**Dataset Pengembangan Utama:** TBscreen Kenya (`123` pasien ber-`.wav`: `87` TB, `36` non-TB; `27.309` klip batuk pasif)  
**Dataset Validasi Eksternal:** CIDRZ Zambia (`364` pasien: `60` TB, `304` non-TB; `31.793` klip)  
**Protokol Evaluasi:** *Cougher-independent* 5-fold `StratifiedGroupKFold` berbasis ID pasien, CI 95% bootstrap atas pasien (1.000 ulangan), validasi eksternal *zero-refit*.  
**Sumber Data:** `hasil/csv/progres*.csv` | **Grafik:** `hasil/grafik/{png,svg,pdf}/` (14 gambar 300 dpi)

---

## 1. RQ1 — Bukti *Speaker Leakage* & Analisis Per Perangkat

Sumber: `hasil/csv/progres1_bocor_dan_perangkat.csv` | Grafik: `grafik_leakage.png`, `grafik_perangkat.png`

| Dataset | Skenario Split | Pasien (TB) | AUC Pasien [CI 95%] | $\Delta\text{AUC}$ Leakage |
|---|---|---:|---|---:|
| **TBscreen Kenya** | Acak per klip (bocor) | 123 (87) | `0,974` `[0,942–0,995]` | — |
| **TBscreen Kenya** | **`GroupKFold` per pasien** | 123 (87) | **`0,750`** `[0,655–0,841]` | **`-0,224`** |
| **CIDRZ Zambia** | Acak per klip (bocor) | 364 (60) | `0,916` `[0,879–0,951]` | — |
| **CIDRZ Zambia** | **`GroupKFold` per pasien** | 364 (60) | **`0,699`** `[0,629–0,772]` | **`-0,217`** |

**Evaluasi per perangkat di TBscreen (`dalam_perangkat`, GroupKFold):**
- `pixel` (smartphone): `0,750` `[0,653–0,840]` (`119` pasien)
- `yeti` (kondensor): `0,739` `[0,630–0,844]` (`106` pasien)
- `codec` (boundary): `0,704` `[0,598–0,804]` (`114` pasien)

**Kesimpulan RQ1:** Split acak per klip menimbulkan inflasi palsu sebesar `+0,217` s.d. `+0,224` akibat *speaker/channel leakage*, sehingga evaluasi wajib dikunci berdasarkan ID pasien.

---

## 2. RQ2 — Perbandingan Fitur (MFCC vs Mel) & Arsitektur (CNN, ResNet, BiLSTM vs HGB)

Sumber: `hasil/csv/progres4_kombinasi_model.csv` | Grafik: `heatmap_model_vs_fitur.png`, `perbandingan_semua_model.png`

| Peringkat | Fitur + Model | Parameter | AUC Pasien [CI 95%] | Sens | Spes | Catatan |
|---:|---|---:|---|---:|---:|---|
| Pembanding | **Log-Mel Stat + HGB** | Tabular | **`0,750`** `[0,655–0,841]` | `0,805` | `0,472` | **Paling stabil secara keseluruhan** |
| 1 | **`MFCC + CNN`** | `46.769` | **`0,683`** `[0,573–0,781]` | `0,736` | `0,528` | **Model neural terbaik** |
| 2 | **`MFCC + BiLSTM`** | **`34.753`** | `0,677` `[0,572–0,774]` | `0,782` | `0,500` | **Paling efisien (parameter terkecil)** |
| 3 | `Mel + CNN` | `46.769` | `0,673` `[0,566–0,784]` | `0,701` | `0,611` | |
| 4 | `Mel + ResNet` | `55.809` | `0,637` `[0,534–0,741]` | `0,494` | `0,639` | |
| 5 | `Mel + BiLSTM` | `43.969` | `0,608` `[0,496–0,719]` | `0,667` | `0,500` | |
| 6 | `MFCC + ResNet` | `55.809` | `0,605` `[0,493–0,712]` | `0,575` | `0,556` | |

**Kesimpulan RQ2:** Representasi **MFCC** mengungguli *Mel-Spectrogram* pada CNN dan BiLSTM. Pada sampel $N=123$ pasien dan batas model ringan ($\le 100$ ribu parameter), *HistGradientBoosting* (`HGB`) lebih stabil dibandingkan *deep learning* yang dilatih dari nol.

---

## 3. RQ3 — Generalisasi Lintas Negara & Fusi Gejala Klinis

Sumber: `hasil/csv/progres3_lintas_negara.csv`, `progres7_fusi_klinis.csv`, `progres11_transfer_kalibrasi.csv` | Grafik: `cross_country.png`, `audio_vs_clinical_vs_fusion.png`

| Skenario | Latih → Uji | Pasien (TB) | AUC Pasien [CI 95%] | Keterangan |
|---|---|---:|---|---|
| Audio saja (HGB) | TBscreen → Zambia | 364 (60) | `0,570` `[0,489–0,647]` | `0,581` dengan standardisasi per sumber |
| Audio saja (HGB) | Zambia → TBscreen | 123 (87) | `0,613` `[0,504–0,717]` | `0,594` dengan standardisasi per sumber |
| Fusi Klinis (TBscreen) | Audio saja (HGB) | 123 (87) | `0,750` `[0,655–0,841]` | Sens `0,805`, Spes `0,472` |
| Fusi Klinis (TBscreen) | Klinis saja (6 gejala) | 123 (87) | `0,618` `[0,490–0,747]` | Sens `0,690`, Spes `0,528` |
| Fusi Klinis (TBscreen) | **Fusi (Audio + Klinis)** | 123 (87) | **`0,741`** `[0,642–0,837]` | Sens `0,690`, Spes `0,694` |
| **Fusi Transfer (zero-refit)** | **TBscreen → Zambia** | 364 (60) | **`0,662`** | `PR-AUC = 0,257` |

**Kesimpulan RQ3:** Terdapat *domain shift* antar-negara dan perangkat yang kuat pada sinyal audio murni (`0,570`). Penggabungan gejala klinis membantu menjaga stabilitas saat transfer lintas negara (`0,662`).

---

## 4. RQ4 — *Noisy Label Cleaning*, Ketahanan Derau, Kalibrasi, & Triase 3 Zona

### A. Pembersihan *Noisy Label* (*Confident Learning*, hanya data latih)
Sumber: `hasil/csv/progres5_noisy_label.csv` | Grafik: `noise_label_cleaning.png`

| Model | Tanpa Pembersihan | Dengan `cl_buang` | Selisih $\Delta\text{AUC}$ |
|---|---:|---:|---:|
| `HGB` | `0,750` `[0,655–0,841]` | `0,756` `[0,664–0,848]` | `+0,006` |
| `MFCC + BiLSTM` | `0,677` `[0,572–0,774]` | `0,683` `[0,584–0,785]` | `+0,006` |

### B. Ketahanan Terhadap Derau ESC-50 (`MFCC + CNN` di TBscreen)
Sumber: `hasil/csv/progres9_derau_nn.csv`

| Kondisi | Bersih | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---:|---:|---:|---:|---:|
| **AUC Pasien** | `0,683` | `0,640` (`-0,043`) | `0,618` (`-0,065`) | `0,606` (`-0,077`) | `0,586` (`-0,097`) |
| **Sensitivitas** | `0,736` | `0,770` | `0,805` | `0,793` | `0,770` |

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
| **TBscreen — Aturan TPP** | **`0,920`** | `0,678` | `0,650` | `16,3% / 25,2% / 58,5%` |
| **TBscreen — *Split Conformal* ($\alpha=0{,}10$)** | **`0,989`** | `0,678` | `0,667` | `2,4% / 39,0% / 58,5%` |
| **Transfer Zambia (dengan *Prior-Odds*)** | `0,783` | — | **`0,898`** | `34,9% / 50,0% / 15,1%` |

*(Catatan aturan aman: skor $\ge t_{\text{merah}}$ selalu dipertahankan di Zona Merah dan tidak pernah diturunkan ke Kuning oleh ketidakpastian.)*

---

## 5. Ringkasan Keterbatasan untuk Bab 4 & Bab 5
1. **Pembaur kohort TBscreen:** Kohort A didominasi TB (103/110) dan Kohort C seluruhnya non-TB (0/39), dengan prevalensi sampel ber-`.wav` `70,7%`.
2. **Spesifisitas biner (~42%):** Belum memenuhi target WHO TPP 70%, sehingga sebagian kasus ditampung di Zona Kuning untuk perekaman ulang/konsultasi.
3. **Kenaikan *Confident Learning* (`+0,006`):** Bersifat marjinal dan belum signifikan secara statistik pada $N=123$.
4. **Penurunan sensitivitas rujukan saat transfer *Prior-Odds* ke Zambia (`0,883 → 0,783`):** Terjadi akibat *domain shift* lintas negara, sehingga kalibrasi ambang lokal tetap dibutuhkan sebelum penerapan lapangan.
