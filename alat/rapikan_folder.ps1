# Merapikan F:\dataset besar ke struktur baru (lihat docs\ARSITEKTUR_FOLDER.md)
# Pakai (dari folder F:\dataset besar):
#   powershell -ExecutionPolicy Bypass -File alat\rapikan_folder.ps1          -> PRATINJAU saja (tidak memindah apa pun)
#   powershell -ExecutionPolicy Bypass -File alat\rapikan_folder.ps1 -Jalankan -> benar-benar memindah
# Semua pemindahan di drive F: yang sama = instan (hanya ganti nama), data 100+ GB tidak disalin ulang.
# Tidak ada file yang dihapus. Skrip lama dipindah ke _lama\ sebagai cadangan.

param([switch]$Jalankan)
$ErrorActionPreference = "Stop"
$AKAR = Split-Path -Parent $PSScriptRoot
Set-Location $AKAR

# sumber (relatif akar) -> tujuan (relatif akar)
$PINDAH = [ordered]@{
    "tbscreen\TBscreen_Dataset"          = "data\tbscreen\TBscreen_Dataset"
    "tambahan\Dataset Zambia"            = "data\zambia\Dataset Zambia"
    "tambahan\ESC-50"                    = "data\esc50\ESC-50"
    "tambahan\public_dataset_v3"         = "data\coughvid\public_dataset_v3"
    "tambahan\archive.zip"               = "data\_arsip_zip\archive.zip"
    "tambahan\public_dataset_v3.zip"     = "data\_arsip_zip\public_dataset_v3.zip"
    "tambahan\unduhan\ESC-50-master.zip" = "data\_arsip_zip\ESC-50-master.zip"
    "contoh_batuk"                       = "hasil\contoh_batuk"
    "statistik_deteksi_zambia.csv"       = "hasil\csv\statistik_deteksi_zambia.csv"
    "baseline_passive_log.txt"           = "hasil\log\baseline_passive_log.txt"
    "baseline_passive_ulang.txt"         = "hasil\log\baseline_passive_ulang.txt"
    "uji_skrip1.txt"                     = "hasil\log\uji_skrip1.txt"
    "uji_skrip2.txt"                     = "hasil\log\uji_skrip2.txt"
    "unduh_log.txt"                      = "alat\log\unduh_log.txt"
    "unduh_log2.txt"                     = "alat\log\unduh_log2.txt"
    "unduh_log3.txt"                     = "alat\log\unduh_log3.txt"
    "verifikasi_log.txt"                 = "alat\log\verifikasi_log.txt"
    # skrip versi lama (path lama) -> cadangan; versi baru sudah ada di eksperimen\ dan alat\
    "latih_baseline.py"                  = "_lama\latih_baseline.py"
    "latih_baseline_gabungan.py"         = "_lama\latih_baseline_gabungan.py"
    "unduh_tbscreen.py"                  = "_lama\unduh_tbscreen.py"
}

if (-not $Jalankan) { Write-Host "=== MODE PRATINJAU (tambahkan -Jalankan untuk memindah) ===" -ForegroundColor Yellow }
$ok = 0; $lewat = 0
foreach ($s in $PINDAH.Keys) {
    $t = $PINDAH[$s]
    if (-not (Test-Path -LiteralPath $s)) { Write-Host "  lewati (tidak ada): $s" -ForegroundColor DarkGray; $lewat++; continue }
    if (Test-Path -LiteralPath $t)        { Write-Host "  lewati (tujuan sudah ada): $t" -ForegroundColor Red; $lewat++; continue }
    Write-Host "  $s  ->  $t"
    if ($Jalankan) {
        $folderTujuan = Split-Path -Parent $t
        if ($folderTujuan) { New-Item -ItemType Directory -Force -Path $folderTujuan | Out-Null }
        Move-Item -LiteralPath $s -Destination $t
    }
    $ok++
}

if ($Jalankan) {
    # hapus folder lama HANYA jika sudah kosong
    foreach ($d in @("tambahan\unduhan", "tambahan", "tbscreen", "__pycache__")) {
        if ((Test-Path -LiteralPath $d) -and -not (Get-ChildItem -LiteralPath $d -Force)) {
            Remove-Item -LiteralPath $d; Write-Host "  folder kosong dihapus: $d" -ForegroundColor DarkGray
        }
    }
}
Write-Host ""
Write-Host "Selesai: $ok dipindah$(if (-not $Jalankan) {' (pratinjau)'}), $lewat dilewati."
Write-Host "Tidak disentuh: .cache_fitur, .cache_tbscreen (tetap di akar), TBscreen_code.zip.crdownload (unduhan Chrome yang belum selesai)."
