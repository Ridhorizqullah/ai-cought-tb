# Rekap Hasil Eksperimen — Triase TB dari Suara Batuk

Status: DRAF untuk diskusi dengan dosen pembimbing (per 2 Des 2026).
Semua angka: AUC tingkat **pasien**, CV 5 lipatan per pasien (`GroupKFold`), CI 95% bootstrap.
Sumber: `hasil/csv/*.csv`, `hasil/log/*.txt`, `hasil/catatan_kohort.md`.

## 1. Tabel utama

| # | Eksperimen | Latih → Uji | Pasien (TB) | AUC [CI 95%] | Sens | Spes |
|---|---|---|---|---|---|---|
| 1 | Baseline log-mel + HGB, dalam dataset | Zambia → Zambia | 364 (60) | **0,699** [0,629–0,772] | 0,250 | 0,882 |
| 2 | Baseline log-mel + HGB, dalam dataset | Kenya → Kenya | 123 (87) | 0,750 [0,655–0,841] | 0,805 | 0,472 |
| 3 | Lintas negara | Kenya → Zambia | 364 (60) | 0,560 [0,477–0,637] | 0,700 | 0,372 |
| 4 | Lintas negara | Zambia → Kenya | 123 (87) | 0,581 [0,470–0,689] | 0,149 | 0,917 |
| 5 | CNN kecil (46.769 param), maks 50 klip/pasien | Zambia → Zambia | 364 (60) | 0,573 [0,490–0,660] | 0,567 | 0,451 |

Catatan: standardisasi per sumber tidak mengubah gambaran (Kenya→Zambia 0,578; Zambia→Kenya 0,578).
Sens/spes pada ambang 0,5, belum dikalibrasi.

## 2. Ketahanan derau (baseline, Zambia, derau ESC-50 hanya pada data uji)

| SNR | bersih | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|
| AUC | 0,699 | 0,679 | 0,658 | 0,632 | 0,607 |
| Sens | 0,250 | 0,250 | 0,217 | 0,183 | 0,133 |

## 3. Pembanding dan pembaur

| Pembanding | AUC |
|---|---|
| Zambia, tebak dari klinik saja (tanpa audio) | 0,612 |
| TBscreen, tebak dari kohort saja (tanpa audio) | **0,924** |
| TBscreen, model audio | 0,760 [0,676–0,843] (angka log awal; CSV lintas negara 0,750) |
| Fitur audio membedakan Kenya vs Zambia | 1,000 (penuh) / 0,964 (uji kecil) |
| Gabungan Kenya+Zambia | 0,811; porsi Zambia turun ke 0,642 (sens 0,000) |

## 4. Kesimpulan sementara

1. Sinyal TB dari audio saja lemah: Zambia 0,57–0,70, lintas negara 0,56–0,58.
2. CNN kecil **tidak** mengalahkan baseline (0,573 vs 0,699); CI CNN mencakup 0,5.
3. TBscreen tidak bisa dipakai sebagai bukti model "mendengar TB": kohort saja sudah AUC 0,924.
4. Sensitivitas jauh dari target triase (≥ 0,90) di semua skenario dalam-dataset Zambia.
5. Derau menurunkan AUC bertahap (0,699 → 0,607), sesuai harapan.

## 5. Keterbatasan / hal yang belum diverifikasi

- Deteksi batuk Zambia belum divalidasi dengan mendengarkan `hasil/contoh_batuk/`.
- CNN dilatih dengan maks 50 klip/pasien; *early stopping* memakai ±1/6 pasien latih (≈8 pasien TB), validasi sangat tidak stabil (AUC validasi 0,95 vs uji 0,56 pada lipatan 1).
- Hanya satu seed; tanpa pengulangan.
- Belum ada: MFCC vs Mel-Spec, ResNet/BiLSTM, noisy label cleaning, fusi klinis, kalibrasi + 3 zona, ekspor Android.
- Selisih TBscreen 0,760 (log awal) vs 0,750 (CSV) belum dijelaskan.

## 6. Pertanyaan untuk dosen

1. Zambia sebagai dataset utama, TBscreen sebagai uji lintas negara dengan catatan pembaur: dapat diterima?
2. Dengan sinyal audio selemah ini, apakah fokus bergeser ke fusi klinis dan kalibrasi/*uncertainty*, atau tetap membandingkan fitur dan arsitektur?
3. Perlukah analisis per perangkat perekam untuk memisahkan efek perangkat dari efek penyakit?
4. Akses CODA TB: diteruskan atau cukup dua dataset?
