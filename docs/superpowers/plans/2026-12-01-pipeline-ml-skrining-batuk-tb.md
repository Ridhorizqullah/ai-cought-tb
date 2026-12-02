# Pipeline ML Skrining Batuk TB — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Menyelesaikan pipeline machine learning skripsi — dari baseline yang sudah ada sampai model ringan terkuantisasi yang siap dipasang di Android — dengan evaluasi per pasien, uji lintas negara, dan uji ketahanan derau.

**Architecture:** Kode fitur yang sekarang tersalin di dua skrip dipindah ke satu modul `fitur.py` yang diuji. Di atasnya dibangun empat skrip eksperimen (lintas negara, CNN, derau, ekspor), masing-masing menulis hasil ke `hasil/`. Aplikasi Android **tidak** termasuk plan ini; ia mendapat plan terpisah setelah Task 7 menghasilkan model `.onnx`.

**Tech Stack:** Python 3, NumPy, SciPy, pandas, scikit-learn (HistGradientBoosting, StratifiedGroupKFold), PyTorch (CNN kecil), ONNX + onnxruntime (ekspor & kuantisasi int8), pytest.

**Spec:** IDU yang diajukan ke Synapse (Lightweight on-device TB cough triage) + riwayat percakapan; baseline yang ada: `latih_baseline.py` (Progres 1) dan `latih_baseline_gabungan.py` (Progres 2).

## Kondisi awal (sudah dikerjakan)

| Item | Hasil |
|---|---|
| TBscreen batuk pasif | 33.641 batuk, 149 pasien (103 TB, 46 non-TB). AUC pasien 0,760 (CI 0,676–0,843) |
| Masalah kohort TBscreen | Kohort A = 103 TB + 7 non-TB; kohort C = 0 TB + 39 non-TB. Tebak dari kohort saja → AUC 0,924 |
| Zambia (CIDRZ) | 1.330 wav berlabel, 364 pasien. Baru diuji 40 file (39 pasien, 3 TB) |
| Asal dataset | Fitur bisa menebak Kenya vs Zambia dengan AUC 0,964 |
| Data pendukung | ESC-50 dan COUGHVID (`public_dataset_v3`) sudah ada di `tambahan\` |

## Global Constraints

- Semua audio di-resample ke **16 kHz mono**; jendela 25 ms / hop 10 ms; **64 pita mel**; N_FFT 1024.
- Semua pembagian data **per pasien** (`StratifiedGroupKFold`, grup = ID pasien). Tidak ada pasien yang muncul di latih dan uji sekaligus.
- Metrik utama: **AUC level pasien** (rata-rata probabilitas klip per pasien) dengan **95% CI bootstrap atas pasien** (1.000 ulangan, seed 0); ditambah sensitivitas & spesifisitas.
- Semua cache, hasil, dan model disimpan di `F:\dataset besar\` — **tidak ada yang ditulis ke drive C**.
- Harus bisa dijalankan di CPU laptop; model CNN maksimal **100.000 parameter**.
- Dataset mentah (`tbscreen\`, `tambahan\`, `.cache_*`) **tidak** masuk git.

## Review Focus

1. **Kebocoran pasien:** pasien yang sama di latih dan uji membuat AUC palsu tinggi. Diuji di Task 1 (`test_lipatan_tanpa_tumpang_tindih`).
2. **Jalan pintas asal dataset:** model gabungan bisa "menebak negara". Diuji di Task 3 (`test_standardisasi_per_sumber`) dan dilaporkan di setiap hasil gabungan.
3. **Pembaur kohort TBscreen:** label hampir ditentukan kohort. Task 2 menetapkan cara pelaporannya.
4. **Pasien tanpa klip batuk:** rekaman sunyi/pendek menghasilkan 0 klip; agregasi tidak boleh error atau memberi NaN diam-diam. Diuji di Task 1 (`test_agregasi_pasien_tanpa_klip`).
5. **Variasi file audio:** ekstensi `.WAV` besar, stereo, sample rate berbeda. Diuji di Task 1 (`test_baca_audio_stereo_dan_44k`).

---

### Task 1: Modul fitur bersama + harness uji

**Files:**
- Create: `F:\dataset besar\fitur.py`
- Create: `F:\dataset besar\evaluasi.py`
- Create: `F:\dataset besar\tests\test_fitur.py`, `tests\test_evaluasi.py`
- Create: `F:\dataset besar\.gitignore`
- Modify: `latih_baseline.py`, `latih_baseline_gabungan.py` (hapus salinan fungsi, ganti dengan import)

**Interfaces:**
- Produces (`fitur.py`): `baca_audio(path: str) -> np.ndarray` (float32, mono, 16 kHz), `deteksi_batuk(x: np.ndarray, ambang_db: float = 12.0) -> list[tuple[int, int]]` (indeks awal/akhir sampel), `logmel(x: np.ndarray) -> np.ndarray` (bentuk `(64, T)`), `fitur_klip(x: np.ndarray) -> np.ndarray` (bentuk `(256,)` = mean/std/max/min per pita)
- Produces (`evaluasi.py`): `skor_pasien(grup, y, p) -> pd.DataFrame` (kolom `y`, `p`, satu baris per pasien), `auc_ci(y, p, n=1000, seed=0) -> tuple[float, float, float]`, `lipatan_pasien(y, grup, k, seed=0) -> list[tuple[np.ndarray, np.ndarray]]`

- [ ] **Step 1: Siapkan git dan pytest**

```
cd "F:\dataset besar"
git init
python -m pip install pytest
```
`.gitignore` berisi: `tbscreen/`, `tambahan/`, `.cache_*/`, `contoh_batuk/`, `__pycache__/`, `*.zip`, `hasil/*.npz`.

- [ ] **Step 2: Tulis tes yang gagal**

```python
# tests/test_fitur.py
def test_deteksi_batuk_menemukan_ledakan():
    x = np.zeros(16000 * 3, np.float32)
    x[16000:16000 + 4000] = 0.5 * np.random.default_rng(0).standard_normal(4000)
    seg = deteksi_batuk(x)
    assert len(seg) == 1
    awal, akhir = seg[0]
    assert 15000 <= awal <= 16200 and 19800 <= akhir <= 21000

def test_fitur_klip_bentuk_256():
    assert fitur_klip(np.random.default_rng(0).standard_normal(8000).astype(np.float32)).shape == (256,)

def test_baca_audio_stereo_dan_44k(tmp_path):
    # tulis wav stereo 44,1 kHz 1 detik dengan scipy.io.wavfile, nama berakhiran .WAV
    x = baca_audio(str(path))
    assert x.ndim == 1 and abs(len(x) - 16000) <= 1

# tests/test_evaluasi.py
def test_lipatan_tanpa_tumpang_tindih():
    for latih, uji in lipatan_pasien(y, grup, k=5):
        assert set(grup[latih]).isdisjoint(set(grup[uji]))

def test_agregasi_pasien_tanpa_klip():
    df = skor_pasien(grup=np.array(["a", "a", "b"]), y=np.array([1, 1, 0]), p=np.array([0.9, 0.7, np.nan]))
    assert list(df.index) == ["a"]          # pasien tanpa skor valid dibuang, bukan NaN
    assert df.loc["a", "p"] == pytest.approx(0.8)

def test_auc_ci_mengapit_nilai():
    auc, lo, hi = auc_ci(y, p)
    assert lo <= auc <= hi
```

- [ ] **Step 3: Jalankan, pastikan gagal**

Run: `python -m pytest tests -v` → Expected: FAIL (`ModuleNotFoundError: fitur`)

- [ ] **Step 4: Pindahkan fungsi dari `latih_baseline_gabungan.py` ke `fitur.py` dan `evaluasi.py`**

Isi fungsinya dipindah apa adanya (`_filterbank`, `baca_audio`, `deteksi_batuk`, `fitur_klip`, `pasien`, `ci`); `skor_pasien` membuang pasien yang semua klipnya NaN dan mencetak jumlahnya. Kedua skrip lama mengganti definisi lokal dengan `from fitur import ...` / `from evaluasi import ...`.

- [ ] **Step 5: Jalankan tes, pastikan lulus**

Run: `python -m pytest tests -v` → Expected: semua PASS

- [ ] **Step 6: Pastikan hasil lama tidak berubah**

Run: `python latih_baseline.py --jenis passive`
Expected: `GABUNGAN (out-of-fold) AUC klip=0.688 AUC pasien=0.760` (sama dengan `uji_skrip1.txt`)

- [ ] **Step 7: Commit**

```
git add .gitignore fitur.py evaluasi.py tests latih_baseline.py latih_baseline_gabungan.py
git commit -m "refactor: modul fitur & evaluasi bersama + tes"
```

---

### Task 2: Jalankan Zambia penuh + tetapkan cara melapor pembaur kohort

**Files:**
- Create: `F:\dataset besar\hasil\progres2_gabungan_penuh.txt` (output)
- Create: `F:\dataset besar\hasil\catatan_kohort.md`

**Interfaces:**
- Consumes: `latih_baseline_gabungan.py` (setelah Task 1)
- Produces: cache fitur Zambia penuh di `.cache_fitur\` dipakai Task 3–6

- [ ] **Step 1: Ekstrak dan dengarkan contoh dulu**

Run: `python latih_baseline_gabungan.py --ekstrak-saja --contoh`
Expected: ringkasan deteksi untuk ±1.330 file; `tanpa klip sama sekali` < 5% file. Dengarkan 10 file di `contoh_batuk\`; kalau banyak yang bukan batuk, ubah `--ambang-db` dan ulangi.

- [ ] **Step 2: Jalankan penuh**

Run: `python latih_baseline_gabungan.py > hasil\progres2_gabungan_penuh.txt`
Expected: `Zambia: ... 364 pasien` (± pasien tanpa klip), prevalensi TB ±16%, CI Zambia jauh lebih sempit daripada uji 40 file.

- [ ] **Step 3: Tulis `catatan_kohort.md` (keputusan, bawa ke dosen)**

Isi 3 poin: (a) angka pembaur kohort TBscreen (AUC kohort-saja 0,924); (b) keputusan pelaporan: **Zambia menjadi dataset utama** untuk evaluasi di dalam dataset, TBscreen dipakai sebagai **data latih/uji lintas negara**; (c) hasil TBscreen di dalam dataset tetap dilaporkan, dengan peringatan pembaur.

- [ ] **Step 4: Commit**

```
git add hasil/progres2_gabungan_penuh.txt hasil/catatan_kohort.md
git commit -m "exp: baseline gabungan Zambia penuh + catatan kohort"
```

---

### Task 3: Uji lintas negara (Progres 3)

**Files:**
- Create: `F:\dataset besar\uji_lintas_negara.py`
- Modify: `fitur.py` (tambah fungsi standardisasi)
- Test: `tests\test_fitur.py`

**Interfaces:**
- Consumes: cache fitur dari Task 2; `skor_pasien`, `auc_ci` (Task 1)
- Produces: `standardisasi_per_sumber(X: np.ndarray, sumber: np.ndarray) -> np.ndarray`; file `hasil\progres3_lintas_negara.csv` dengan kolom `skenario, latih, uji, standardisasi, n_pasien_uji, auc, ci_bawah, ci_atas, sens, spes`

- [ ] **Step 1: Tes gagal**

```python
def test_standardisasi_per_sumber():
    X = np.vstack([np.full((5, 3), 10.0), np.full((5, 3), -4.0)]) + np.random.default_rng(0).normal(size=(10, 3))
    s = np.array(["kenya"] * 5 + ["zambia"] * 5)
    Z = standardisasi_per_sumber(X, s)
    for nama in ["kenya", "zambia"]:
        assert np.allclose(Z[s == nama].mean(0), 0, atol=1e-6)
```

- [ ] **Step 2: Run** `python -m pytest tests/test_fitur.py::test_standardisasi_per_sumber -v` → FAIL

- [ ] **Step 3: Implementasi** `standardisasi_per_sumber` (z-score per kolom, dihitung terpisah untuk tiap sumber).

- [ ] **Step 4: Run** tes yang sama → PASS

- [ ] **Step 5: Tulis `uji_lintas_negara.py`**

Empat skenario × dua pilihan standardisasi (tanpa / per sumber): latih Kenya → uji Zambia, latih Zambia → uji Kenya, serta dua baseline di dalam dataset (CV 5 lipatan) sebagai pembanding. Model: `HistGradientBoostingClassifier` sama seperti baseline. Tulis CSV ke `hasil\`.

- [ ] **Step 6: Jalankan**

Run: `python uji_lintas_negara.py`
Expected: CSV berisi 8 baris; AUC lintas negara lebih rendah daripada di dalam dataset (temuan yang diharapkan, sesuai literatur generalisasi lintas dataset).

- [ ] **Step 7: Commit** `git commit -m "exp: uji lintas negara + standardisasi per sumber"`

---

### Task 4: CNN kecil pada log-mel

**Files:**
- Create: `F:\dataset besar\model_cnn.py`, `latih_cnn.py`
- Test: `tests\test_model_cnn.py`

**Interfaces:**
- Consumes: `logmel`, `lipatan_pasien`, `skor_pasien`, `auc_ci`
- Produces: `class CNNKecil(torch.nn.Module)` dengan `forward(x: Tensor[B, 1, 64, 100]) -> Tensor[B]` (logit); klip dipotong/di-pad ke **100 frame (1 detik)**; bobot terbaik di `hasil\cnn_terbaik.pt`; `hasil\progres4_cnn.csv` (kolom sama dengan Task 3)

- [ ] **Step 1: Tes gagal**

```python
def test_cnn_bentuk_keluaran():
    assert CNNKecil()(torch.zeros(4, 1, 64, 100)).shape == (4,)

def test_cnn_parameter_maksimal_100rb():
    assert sum(p.numel() for p in CNNKecil().parameters()) <= 100_000
```

- [ ] **Step 2: Run** → FAIL

- [ ] **Step 3: Implementasi `CNNKecil`**: 4 blok `Conv2d(3×3) → BatchNorm → ReLU → MaxPool(2)` dengan kanal 16-32-48-64, lalu global average pooling dan `Linear(64, 1)`.

- [ ] **Step 4: Run** → PASS

- [ ] **Step 5: `latih_cnn.py`**: CV 5 lipatan per pasien di Zambia; `BCEWithLogitsLoss` dengan `pos_weight` = rasio non-TB/TB; Adam lr 1e-3, 30 epoch, early stopping pada AUC pasien lipatan validasi; argumen `--dataset {zambia,tbscreen}`.

- [ ] **Step 6: Jalankan** `python latih_cnn.py --dataset zambia`
Expected: CSV terisi; bandingkan dengan baseline HistGradientBoosting di Task 2. CNN **tidak wajib** menang; hasil apa pun dilaporkan.

- [ ] **Step 7: Commit** `git commit -m "feat: CNN kecil log-mel + eksperimen CV"`

---

### Task 5: Ketahanan terhadap derau

**Files:**
- Create: `F:\dataset besar\uji_derau.py`
- Modify: `fitur.py`
- Test: `tests\test_fitur.py`

**Interfaces:**
- Consumes: model terbaik Task 4 (atau baseline Task 2 bila lebih baik); klip ESC-50 dari `tambahan\ESC-50`
- Produces: `campur_derau(x: np.ndarray, derau: np.ndarray, snr_db: float) -> np.ndarray`; `hasil\progres5_derau.csv` dengan kolom `snr_db, auc, ci_bawah, ci_atas`

- [ ] **Step 1: Tes gagal**

```python
def test_campur_derau_snr_tepat():
    rng = np.random.default_rng(0)
    x, d = rng.standard_normal(16000), rng.standard_normal(16000)
    y = campur_derau(x, d, snr_db=10)
    snr = 10 * np.log10(np.mean(x**2) / np.mean((y - x) ** 2))
    assert abs(snr - 10) < 0.1

def test_campur_derau_derau_lebih_pendek_diulang():
    assert campur_derau(np.ones(16000), np.ones(4000), 5).shape == (16000,)
```

- [ ] **Step 2: Run** → FAIL; **Step 3:** implementasi (derau diulang/dipotong sepanjang `x`, diskala ke SNR target); **Step 4: Run** → PASS

- [ ] **Step 5: `uji_derau.py`**: tambahkan derau ESC-50 kategori lingkungan ramai (percakapan, lalu lintas, langkah kaki) ke klip **uji saja** pada SNR 20, 10, 5, 0 dB; hitung AUC pasien di tiap SNR.

- [ ] **Step 6: Jalankan** `python uji_derau.py` → Expected: CSV 5 baris (bersih + 4 SNR), AUC menurun seiring SNR turun.

- [ ] **Step 7: Commit** `git commit -m "exp: uji ketahanan derau ESC-50"`

---

### Task 6: Ekspor & kuantisasi untuk Android

**Files:**
- Create: `F:\dataset besar\ekspor_model.py`
- Test: `tests\test_ekspor.py`

**Interfaces:**
- Consumes: `hasil\cnn_terbaik.pt`, `CNNKecil`
- Produces: `hasil\model_tb.onnx` (float32), `hasil\model_tb_int8.onnx`; `ekspor(path_pt: str, folder: str) -> dict` berisi `ukuran_kb_float`, `ukuran_kb_int8`, `ms_per_klip_cpu`; `hasil\progres6_ekspor.csv`

- [ ] **Step 1: Tes gagal**

```python
# fixture path_pt_dummy: simpan state_dict CNNKecil() acak (seed 0) ke tmp_path/"dummy.pt"
def test_onnx_sama_dengan_pytorch(tmp_path):
    info = ekspor(path_pt_dummy, str(tmp_path))
    # bandingkan keluaran onnxruntime vs PyTorch untuk 8 input acak
    assert np.max(np.abs(out_onnx - out_torch)) < 1e-4

def test_int8_lebih_kecil(tmp_path):
    info = ekspor(path_pt_dummy, str(tmp_path))
    assert info["ukuran_kb_int8"] < info["ukuran_kb_float"]
```

- [ ] **Step 2: Run** → FAIL

- [ ] **Step 3: Implementasi** dengan `torch.onnx.export` (input `(1, 1, 64, 100)`, opset 17) dan `onnxruntime.quantization.quantize_dynamic` (`QuantType.QInt8`); ukur waktu rata-rata 200 inferensi di CPU.

- [ ] **Step 4: Run** → PASS

- [ ] **Step 5: Jalankan pada model sungguhan** `python ekspor_model.py`
Expected: penurunan AUC pasien int8 vs float **≤ 0,02** pada data uji Zambia; jika lebih, catat dan pakai model float untuk Android.

- [ ] **Step 6: Commit** `git commit -m "feat: ekspor ONNX + kuantisasi int8"`

---

### Task 7: Rekap hasil untuk Bab 4

**Files:**
- Create: `F:\dataset besar\rekap_hasil.py`
- Output: `hasil\rekap_bab4.csv`, `hasil\grafik_derau.png`, `hasil\grafik_lintas_negara.png`

**Interfaces:**
- Consumes: semua `hasil\progres*.csv`
- Produces: satu tabel ringkas (model × skenario × AUC [CI] × sens × spes × ukuran model) dan dua grafik

- [ ] **Step 1:** `rekap_hasil.py` membaca CSV Task 2–6 dan menggabungkannya; gagal dengan pesan jelas kalau ada CSV yang belum ada.
- [ ] **Step 2: Jalankan** `python rekap_hasil.py` → Expected: CSV + 2 PNG di `hasil\`.
- [ ] **Step 3: Commit** `git commit -m "docs: rekap hasil Bab 4"`

---

## Di luar plan ini

- **Aplikasi Android** (rekam batuk, deteksi batuk, inferensi `model_tb_int8.onnx` dengan ONNX Runtime Mobile, tampilan risiko): plan terpisah setelah Task 6.
- **Data CODA**: kalau IDU disetujui, ditambahkan sebagai dataset ketiga di Task 3 dengan antarmuka yang sama.
- **Pendeteksi batuk untuk aplikasi** (COUGHVID + ESC-50): bagian dari plan Android.
