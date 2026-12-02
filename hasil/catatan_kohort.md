# Catatan Pembaur Kohort TBscreen & Keputusan Pelaporan

Status: DRAF, untuk didiskusikan dengan dosen pembimbing.

## 1. Temuan

Pada data batuk pasif TBscreen (149 pasien: 103 TB, 46 non-TB), label TB hampir sepenuhnya
ditentukan oleh kohort pengambilan data:

| Kohort | TB | Non-TB |
|---|---:|---:|
| A | 103 | 7 |
| C | 0 | 39 |

- Menebak label hanya dari kohort, tanpa mendengar audio: **AUC pasien 0,924**.
- Model audio baseline (log-mel + HistGradientBoosting): **AUC pasien 0,760** (95% CI 0,676–0,843).
- Artinya, hasil di dalam TBscreen tidak bisa dibaca sebagai bukti bahwa model "mendengar TB";
  model mungkin menangkap perbedaan kondisi perekaman antar kohort.
- Fitur audio juga bisa membedakan asal dataset Kenya vs Zambia: **AUC 1,000** pada jalan penuh
  (0,964 pada uji kecil). Hasil gabungan (AUC pasien 0,811) tidak boleh dibaca sebagai peningkatan:
  di dalam model gabungan, Zambia justru turun ke 0,642 (sensitivitas 0,000) dari 0,699 bila sendirian.

## 2. Usulan keputusan pelaporan

1. **CIDRZ Zambia menjadi dataset utama** untuk evaluasi di dalam dataset (CV per pasien).
   Hasil Zambia penuh (`hasil/log/progres2_gabungan_penuh_utf8.txt`): 364 pasien, 60 TB (16,5%),
   31.793 klip hasil deteksi batuk; **AUC pasien 0,699 (95% CI 0,629–0,772)**, sensitivitas 0,250 dan
   spesifisitas 0,882 pada ambang 0,5. Pembanding "klinik saja" (tanpa audio): AUC pasien 0,612
   (TB per klinik: Kanyama 52, Chawama 7, Chainda-South 1), jauh lebih lemah daripada pembaur kohort
   TBscreen. CI model masih menyentuh pembanding itu, jadi selisihnya belum pasti.
   **Syarat:** deteksi batuk Zambia belum divalidasi dengan mendengarkan contoh (`hasil/contoh_batuk/`).
2. **TBscreen dipakai untuk uji lintas negara** (latih Kenya → uji Zambia, dan sebaliknya) di Task 3.
3. **Hasil TBscreen di dalam dataset tetap dilaporkan**, disertai pembanding "kohort saja"
   (AUC 0,924) dan penjelasan pembaur ini di Bab 4 sebagai keterbatasan.
4. Setiap hasil yang menggabungkan dua dataset disertai angka "tebak asal dataset" (AUC 0,964).

## 3. Pertanyaan untuk dosen

- Apakah Zambia sebagai dataset utama dapat diterima?
- Apakah pembaur kohort cukup dibahas sebagai keterbatasan, atau perlu analisis tambahan
  (misalnya evaluasi terpisah per perangkat perekam)?
