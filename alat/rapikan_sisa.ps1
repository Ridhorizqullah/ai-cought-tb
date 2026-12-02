# Pindahkan zip, contoh_batuk, log, dan skrip lama ke tempatnya.
# Jalankan dari F:\dataset besar:
#   powershell -ExecutionPolicy Bypass -File alat\rapikan_sisa.ps1
# Tidak ada file yang dihapus; semua di drive F: yang sama jadi instan.

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$PINDAH = [ordered]@{
    "tambahan\archive.zip"               = "data\_arsip_zip\archive.zip"
    "tambahan\public_dataset_v3.zip"     = "data\_arsip_zip\public_dataset_v3.zip"
    "tambahan\unduhan\ESC-50-master.zip" = "data\_arsip_zip\ESC-50-master.zip"
    "contoh_batuk"                       = "hasil\contoh_batuk"
    "baseline_passive_log.txt"           = "hasil\log\baseline_passive_log.txt"
    "baseline_passive_ulang.txt"         = "hasil\log\baseline_passive_ulang.txt"
    "uji_skrip1.txt"                     = "hasil\log\uji_skrip1.txt"
    "uji_skrip2.txt"                     = "hasil\log\uji_skrip2.txt"
    "unduh_log.txt"                      = "alat\log\unduh_log.txt"
    "unduh_log2.txt"                     = "alat\log\unduh_log2.txt"
    "unduh_log3.txt"                     = "alat\log\unduh_log3.txt"
    "verifikasi_log.txt"                 = "alat\log\verifikasi_log.txt"
    "latih_baseline.py"                  = "_lama\latih_baseline.py"
    "latih_baseline_gabungan.py"         = "_lama\latih_baseline_gabungan.py"
    "unduh_tbscreen.py"                  = "_lama\unduh_tbscreen.py"
}

foreach ($s in $PINDAH.Keys) {
    $t = $PINDAH[$s]
    if (-not (Test-Path -LiteralPath $s)) { Write-Host "  lewati (tidak ada): $s" -ForegroundColor DarkGray; continue }
    if (Test-Path -LiteralPath $t)        { Write-Host "  lewati (tujuan sudah ada): $t" -ForegroundColor Red; continue }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $t) | Out-Null
    Move-Item -LiteralPath $s -Destination $t
    Write-Host "  $s  ->  $t" -ForegroundColor Green
}

# folder unduhan dihapus hanya jika sudah kosong
if ((Test-Path "tambahan\unduhan") -and -not (Get-ChildItem "tambahan\unduhan" -Force)) { Remove-Item "tambahan\unduhan" }
Write-Host "Selesai."
