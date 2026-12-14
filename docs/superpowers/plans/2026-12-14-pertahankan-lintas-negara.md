# Pertahankan Uji Lintas Negara — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rekap hasil yang setiap angkanya tertelusur ke CSV, dengan RQ3 dibingkai sebagai temuan *domain shift* dan pembaur kohort dilaporkan terbuka.

**Architecture:** Dikerjakan di worktree ini (kode = HEAD `6f85e41`), memakai data dan cache fitur dari folder utama lewat *junction*. Pemeriksa ketertelusuran (`alat/cek_rekap.py`) menjadi gerbang akhir. Dua eksperimen kecil diulang/ditambah: bukti bocor untuk Zambia (agar angka Zambia satu sumber) dan pembanding pembaur (agar angka 0,924 dan ~1,0 punya CSV).

**Tech Stack:** Python, pandas, scikit-learn (HGB, `StratifiedGroupKFold`), pytest.

**Spec:** `docs/superpowers/specs/2026-12-14-pertahankan-lintas-negara-design.md`

## Global Constraints

- TBscreen Kenya = dataset pengembangan; CIDRZ Zambia = validasi eksternal *zero-refit*.
- Tidak menambah dataset baru; tidak menjalankan ulang seluruh eksperimen di Zambia.
- Tidak memilih/menyaring hasil supaya angka terlihat lebih tinggi.
- Semua angka di `hasil/rekap_hasil.md` tertelusur ke CSV di `hasil/csv/`.
- **Jangan mengubah apa pun di folder utama `F:\dataset besar`** (ada perubahan pengguna yang belum di-commit); hanya membaca `data/` dan `.cache_fitur/` dari sana.

## Review Focus

- Cache fitur tidak cocok dengan kode HEAD (nama versi berbeda) → skrip diam-diam mengekstrak ulang fitur berjam-jam. Harapan: jalankan sekali, pastikan log menyebut cache dipakai; jika tidak, hentikan dan laporkan. (Task 2 Step 5)
- `e0_bukti_bocor_dan_perangkat.py --dataset zambia` menimpa baris TBscreen di `progres1`. Harapan: baris dataset lain tetap ada. (Task 2 test)
- Angka di rekap berupa turunan (Δ, persen, selisih) dianggap "tak tertelusur" oleh pemeriksa. Harapan: hanya turunan yang terdaftar di `ABAIKAN` yang lolos; daftar itu pendek dan terlihat. (Task 1 test)
- Pembanding "tebak kohort" dihitung di 149 pasien (log lama), padahal rekap memakai 123 pasien ber-`.wav`. Harapan: dihitung ulang di 123 pasien yang sama dengan model audio. (Task 3 test `n_pasien`)
- Grafik `cross_country.png` dibuat dari CSV lama sehingga tidak sama dengan tabel. Harapan: grafik dibuat ulang setelah CSV final. (Task 4 Step 4)

---

### Task 1: Persiapan worktree + pemeriksa ketertelusuran

**Files:**
- Create: `alat/cek_rekap.py`
- Create: `tests/test_cek_rekap.py`
- Create: `hasil/csv/_arsip_zambia/BACA_SAYA.md`
- Modify: `hasil/rekap_hasil.md` (salin versi terbaru dari folder utama)

**Interfaces:**
- Produces: `angka_tak_tertelusur(teks_md: str, folder_csv: str, abaikan: set[str]) -> list[str]` — mengambil setiap angka berbentuk `0,ddd` di dalam backtick dari teks, mengembalikan yang tidak sama (dibulatkan 3 desimal) dengan nilai numerik mana pun di CSV `folder_csv/*.csv` (tidak rekursif, `_arsip_zambia` tidak ikut). `python alat/cek_rekap.py` mencetak daftar dan keluar dengan kode 1 bila tidak kosong. Konstanta modul `ABAIKAN: set[str]` untuk angka turunan.

- [ ] **Step 1: Siapkan data dan rekap terbaru**

```powershell
cmd /c mklink /J data "F:\dataset besar\data"
cmd /c mklink /J .cache_fitur "F:\dataset besar\.cache_fitur"
Copy-Item "F:\dataset besar\hasil\rekap_hasil.md" hasil\rekap_hasil.md
```
Expected: `git status` hanya menunjukkan `hasil/rekap_hasil.md` berubah (junction terabaikan `.gitignore`).

- [ ] **Step 2: Tulis tes yang gagal** di `tests/test_cek_rekap.py`

```python
def test_angka_yang_ada_di_csv_lolos(tmp_path):
    pd.DataFrame({"auc": [0.7500000001]}).to_csv(tmp_path / "a.csv", index=False)
    assert angka_tak_tertelusur("AUC `0,750` dan `0,999`", str(tmp_path), set()) == ["0,999"]

def test_angka_turunan_di_abaikan_lolos(tmp_path):
    pd.DataFrame({"auc": [0.5]}).to_csv(tmp_path / "a.csv", index=False)
    assert angka_tak_tertelusur("selisih `-0,224`", str(tmp_path), {"-0,224"}) == []

def test_csv_arsip_tidak_dihitung(tmp_path):
    (tmp_path / "_arsip_zambia").mkdir()
    pd.DataFrame({"auc": [0.699]}).to_csv(tmp_path / "_arsip_zambia" / "x.csv", index=False)
    assert angka_tak_tertelusur("`0,699`", str(tmp_path), set()) == ["0,699"]
```

- [ ] **Step 3: Jalankan** `python -m pytest tests/test_cek_rekap.py -v` → FAIL (modul belum ada).
- [ ] **Step 4: Implementasikan `alat/cek_rekap.py`** sesuai Interfaces; regex menangkap tanda minus opsional.
- [ ] **Step 5: Jalankan** `python -m pytest tests/test_cek_rekap.py -v` → PASS.
- [ ] **Step 6: Jalankan** `python alat/cek_rekap.py` dan simpan keluarannya ke catatan task. Expected: daftar berisi setidaknya angka Zambia `0,916`/`0,699` (berasal dari arsip). Daftar ini menjadi masukan Task 2–4.
- [ ] **Step 7: Tulis `hasil/csv/_arsip_zambia/BACA_SAYA.md`**: hasil lama (cache Zambia sebelumnya, Des 2026); `progres7_fusi_klinis.csv` dan `progres8_*.csv` di folder ini berisi angka **TBscreen 123 pasien**, bukan Zambia; jangan dikutip di naskah.
- [ ] **Step 8: Commit**

```bash
git add alat/cek_rekap.py tests/test_cek_rekap.py hasil/rekap_hasil.md hasil/csv/_arsip_zambia/BACA_SAYA.md
git commit -m "feat: pemeriksa ketertelusuran angka rekap + catatan arsip zambia"
```

### Task 2: Angka Zambia satu sumber (bukti bocor per dataset)

**Files:**
- Create: `evaluasi/simpan_hasil.py`
- Create: `tests/test_simpan_hasil.py`
- Modify: `eksperimen/e0_bukti_bocor_dan_perangkat.py` (bagian simpan, `main()`)
- Modify (hasil jalan): `hasil/csv/progres1_bocor_dan_perangkat.csv`

**Interfaces:**
- Produces: `simpan_per_dataset(baru: pd.DataFrame, jalur: str, dataset: str) -> pd.DataFrame` — menambahkan kolom `dataset`, membuang baris lama dengan `dataset` yang sama, mempertahankan baris dataset lain, menulis ke `jalur`, mengembalikan tabel gabungan. Baris lama tanpa kolom `dataset` dianggap `"tbscreen"`.

- [ ] **Step 1: Tulis tes yang gagal** di `tests/test_simpan_hasil.py`

```python
def test_baris_dataset_lain_dipertahankan(tmp_path):
    f = tmp_path / "p1.csv"
    pd.DataFrame({"pengujian": ["A"], "auc_pasien": [0.75]}).to_csv(f, index=False)   # lama, tanpa kolom dataset
    out = simpan_per_dataset(pd.DataFrame({"pengujian": ["A"], "auc_pasien": [0.70]}), str(f), "zambia")
    assert sorted(out["dataset"]) == ["tbscreen", "zambia"]

def test_jalan_ulang_mengganti_baris_dataset_sama(tmp_path):
    f = tmp_path / "p1.csv"
    simpan_per_dataset(pd.DataFrame({"pengujian": ["A"], "auc_pasien": [0.70]}), str(f), "zambia")
    out = simpan_per_dataset(pd.DataFrame({"pengujian": ["A"], "auc_pasien": [0.71]}), str(f), "zambia")
    assert len(out) == 1 and out.loc[0, "auc_pasien"] == 0.71
```

- [ ] **Step 2: Jalankan** `python -m pytest tests/test_simpan_hasil.py -v` → FAIL.
- [ ] **Step 3: Implementasikan `simpan_per_dataset`** dan ganti `pd.DataFrame(hasil).to_csv(f, ...)` di `e0_bukti_bocor_dan_perangkat.py` dengan `simpan_per_dataset(pd.DataFrame(hasil), f, a.dataset)`.
- [ ] **Step 4: Jalankan** `python -m pytest tests -q` → PASS semua.
- [ ] **Step 5: Jalankan eksperimen**

```powershell
python eksperimen/e0_bukti_bocor_dan_perangkat.py --dataset zambia
```
Expected: memakai cache `zam_a12.0_0_v448432_*` (tidak ada ekstraksi ulang; jika mulai mengekstrak, hentikan dan laporkan). Baris `A. split per PASIEN (benar)` Zambia = **0,746** (sama dengan `zambia -> zambia (CV)` di `progres3_lintas_negara.csv`, karena fitur dan `cv_oof` sama). Jika berbeda, hentikan dan laporkan kedua angka.
- [ ] **Step 6: Periksa** `progres1_bocor_dan_perangkat.csv` berisi baris `tbscreen` (0,974 / 0,750) dan `zambia`.
- [ ] **Step 7: Commit**

```bash
git add evaluasi/simpan_hasil.py tests/test_simpan_hasil.py eksperimen/e0_bukti_bocor_dan_perangkat.py hasil/csv/progres1_bocor_dan_perangkat.csv
git commit -m "feat: progres1 menyimpan per dataset; jalankan ulang bukti bocor zambia"
```

### Task 3: Pembanding pembaur ke CSV

**Files:**
- Create: `evaluasi/pembanding.py`
- Create: `eksperimen/e9_pembanding_pembaur.py`
- Create: `tests/test_pembanding.py`
- Modify: `gambar_bab4/rekap_tabel.py` (daftarkan CSV baru), `tests/test_rekap.py`
- Create (hasil jalan): `hasil/csv/progres12_pembanding_pembaur.csv`

**Interfaces:**
- Produces: `auc_tebak_kelompok(grup: np.ndarray, kelompok: np.ndarray, y: np.ndarray) -> tuple[float, int]` — per pasien (`grup`), skor = proporsi TB di kelompok pasien itu (cara yang sama dengan `e0_baseline_tbscreen.py` baris 86–94); mengembalikan (AUC pasien, jumlah pasien).
- Produces: CSV `progres12_pembanding_pembaur.csv` dengan kolom `pembanding,dataset,n_pasien,auc` dan tiga baris: `tebak kohort` (tbscreen), `tebak klinik` (zambia), `tebak asal dataset` (gabungan, `cv_oof` pada label asal seperti `e0_baseline_gabungan.py` baris 93–99).

- [ ] **Step 1: Tulis tes yang gagal**

```python
def test_kelompok_memisahkan_sempurna():
    g = np.array(["a", "a", "b", "c"]); k = np.array(["A", "A", "A", "C"]); y = np.array([1, 1, 1, 0])
    assert auc_tebak_kelompok(g, k, y) == (1.0, 3)

def test_kelompok_tanpa_informasi():
    g = np.array(["a", "b", "c", "d"]); k = np.array(["A"] * 4); y = np.array([1, 0, 1, 0])
    assert auc_tebak_kelompok(g, k, y) == (0.5, 4)
```
Tambahkan di `tests/test_rekap.py`: tulis `progres12_pembanding_pembaur.csv` satu baris ke `tmp_path`, `bangun_rekap` → `"progres12_pembanding_pembaur.csv" not in hilang`.

- [ ] **Step 2: Jalankan** `python -m pytest tests/test_pembanding.py tests/test_rekap.py -v` → FAIL.
- [ ] **Step 3: Implementasikan** `auc_tebak_kelompok`, daftarkan CSV di `bangun_rekap` sebagai eksperimen `"12. Pembanding pembaur"`, dan tulis `e9_pembanding_pembaur.py` (memuat data dengan argumen yang sama seperti `e1_lintas_negara.py` `main()`; kohort TBscreen dan klinik Zambia diambil dari metadata pemuat yang ada).
- [ ] **Step 4: Jalankan** `python -m pytest tests -q` → PASS.
- [ ] **Step 5: Jalankan** `python eksperimen/e9_pembanding_pembaur.py`. Expected: `tebak kohort` `n_pasien` = **123**; `tebak asal dataset` mendekati 1,0. Catat ketiga angka (angka 123 pasien boleh berbeda dari 0,924 lama — yang dipakai di rekap adalah angka baru).
- [ ] **Step 6: Commit**

```bash
git add evaluasi/pembanding.py eksperimen/e9_pembanding_pembaur.py tests/test_pembanding.py tests/test_rekap.py gambar_bab4/rekap_tabel.py hasil/csv/progres12_pembanding_pembaur.csv
git commit -m "feat: pembanding pembaur kohort, klinik, dan asal dataset ke CSV"
```

### Task 4: Perbarui rekap dan grafik

**Files:**
- Modify: `hasil/rekap_hasil.md`, `alat/cek_rekap.py` (`ABAIKAN`)
- Modify (hasil jalan): `hasil/grafik/{png,svg,pdf}/*`

**Interfaces:**
- Consumes: `progres1` (Task 2), `progres12` (Task 3), `angka_tak_tertelusur` (Task 1).

- [ ] **Step 1: Sunting `hasil/rekap_hasil.md`**
  - RQ1: baris Zambia memakai angka `progres1` baru (bukan 0,916/0,699).
  - RQ1 atau bagian baru "Pembanding pembaur": baris tebak kohort, tebak klinik, tebak asal dataset dari `progres12`, dengan satu kalimat: hasil dalam-TBscreen tidak cukup sebagai bukti model mendengar TB; Zambia dipakai untuk itu.
  - RQ3: kesimpulan ditulis ulang sebagai alur tiga langkah — audio saja gagal pindah negara (0,570 / 0,613) → fusi klinis memulihkan sebagian (0,662) → *prior-odds* membuat probabilitas terpakai (ECE 0,417 → 0,055) — plus satu kalimat bahwa penurunan AUC pada validasi eksternal sejalan dengan literatur (rujuk meta-analisis di `jurnal ta/Diagnostic accuracy of artificial intelligence for tuberculosis detection from cough sounds...pdf`; periksa isinya sebelum mengutip angka apa pun dari situ).
  - Keterbatasan butir 1: pakai angka tebak-kohort baru.
- [ ] **Step 2: Jalankan** `python alat/cek_rekap.py`. Untuk setiap angka yang tersisa: perbaiki rekap bila salah kutip, atau tambahkan ke `ABAIKAN` hanya bila angka turunan (Δ, persen, ambang) dengan komentar asalnya. Expected akhir: daftar kosong, kode keluar 0.
- [ ] **Step 3: Jalankan** `python -m pytest tests -q` → PASS.
- [ ] **Step 4: Buat ulang grafik** `python eksperimen/e7_visualisasi.py`; buka `hasil/grafik/png/cross_country.png` dan `audio_vs_clinical_vs_fusion.png`, pastikan angkanya sama dengan tabel RQ3.
- [ ] **Step 5: Commit**

```bash
git add hasil/rekap_hasil.md alat/cek_rekap.py hasil/grafik
git commit -m "docs: rekap RQ3 sebagai temuan domain shift, angka tertelusur ke CSV"
```
