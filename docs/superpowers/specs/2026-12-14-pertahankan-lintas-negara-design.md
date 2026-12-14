# Desain: Uji Lintas Negara Dipertahankan sebagai Temuan

Tanggal: 14 Des 2026 · Status: menunggu persetujuan

## Maksud dan alasan

Dosen pembimbing memberi dua kemungkinan: uji lintas negara (TBscreen Kenya ↔ CIDRZ Zambia) dibuang
atau dipertahankan. Pilihan: **dipertahankan**, tetapi dibingkai ulang. Angka rendah audio-saja
(AUC 0,57–0,61) bukan kegagalan, melainkan bukti *domain shift*; fusi klinis + kalibrasi
*prior-odds* adalah jawabannya. Tujuannya: naskah yang jujur dan kuat dipertahankan saat sidang,
memakai hasil yang sudah ada.

## Sasaran

- TBscreen Kenya tetap dataset pengembangan; CIDRZ Zambia tetap validasi eksternal *zero-refit*
  (struktur `rekap_hasil.md` saat ini dipertahankan).
- RQ3 ditulis sebagai alur tiga langkah:
  1. audio saja gagal pindah negara (0,570 / 0,613);
  2. fusi audio + klinis memulihkan sebagian (0,662);
  3. kalibrasi *prior-odds* membuat probabilitas bisa dipakai (ECE 0,417 → 0,055).
- Pembaur kohort TBscreen (tebak-kohort AUC 0,924) dan pembeda asal dataset (AUC ~1,0)
  dilaporkan terbuka; Zambia dipakai sebagai jawaban "apakah model mendengar TB".
- Semua angka di rekap bisa ditelusuri ke CSV yang ada.

## Bukan sasaran

- Tidak menambah dataset baru (CODA TB).
- Tidak menjalankan ulang seluruh eksperimen di Zambia.
- Tidak memilih/menyaring hasil supaya angka terlihat lebih tinggi.

## Anti-sasaran

- Angka di naskah berbeda dari CSV, atau CSV sumbernya hilang.
- Bab IV mengklaim model "mendengar TB" hanya dari hasil TBscreen.

## Kendala / temuan yang harus dibereskan dulu

1. Di folder utama (`F:\dataset besar`) banyak CSV yang dikutip rekap berstatus terhapus
   (belum di-commit): `progres5_noisy_label`, `progres7_fusi_klinis`, `progres8_*`,
   `progres9_derau_nn`, `progres11_transfer_kalibrasi`, semua `oof_*`. Perlu dipulihkan dari commit
   `6f85e41` atau dijalankan ulang (`alat/jalankan_semua.py`).
2. Angka Zambia dalam-dataset tidak konsisten: rekap/progres1 = 0,699, sedangkan
   `progres3_lintas_negara.csv` di HEAD = 0,746. Harus dipilih satu sumber dan dijelaskan.
3. Isi `hasil/csv/_arsip_zambia/progres7_*` dan `progres8_*` sebenarnya angka TBscreen
   (123 pasien); beri catatan atau pindahkan agar tidak salah kutip.

## Pendekatan yang dipertimbangkan

| Opsi | Untung | Rugi | Keputusan |
|---|---|---|---|
| 1. Pertahankan lintas negara sebagai temuan | Memakai semua hasil; menjawab pembaur kohort | Bab IV lebih panjang, harus menjelaskan angka rendah | **Dipilih** |
| 2. Buang, TBscreen saja | Cepat, angka terlihat tertinggi | Pembaur kohort (0,924) tak terjawab | Ditolak |
| 3. Buang, Zambia saja | Data paling bersih | AUC ~0,70, sens 0,25; banyak eksperimen diulang | Ditolak |

## Yang dikerjakan

1. Pulihkan/selaraskan CSV sumber (kendala 1) dan putuskan angka Zambia dalam-dataset (kendala 2).
2. Perbarui `hasil/rekap_hasil.md`: tambah baris pembanding "tebak kohort" dan "tebak asal dataset"
   di RQ1/RQ3; tulis ulang kesimpulan RQ3 sebagai alur tiga langkah; tambah satu kalimat
   pembanding literatur (penurunan AUC pada validasi eksternal).
3. Tandai arsip Zambia (kendala 3).
4. Cek grafik `cross_country` dan `audio_vs_clinical_vs_fusion` memakai angka yang sama dengan rekap.

## Diserahkan ke pelaksana

Susunan kalimat di rekap, urutan baris tabel, dan cara memulihkan CSV (checkout dari commit vs
jalankan ulang), selama angka akhirnya tertelusur ke CSV.
