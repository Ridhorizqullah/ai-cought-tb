"""
Unduh sebagian dataset TBscreen (folder Passive_coughs) langsung ke drive E,
tanpa mengunduh file zip utuh (~395 GB).

Cara pakai (di terminal VS Code):
    pip install remotezip
    python alat/unduh_tbscreen.py --cek      -> lihat jumlah file & total ukuran dulu
    python alat/unduh_tbscreen.py --unduh    -> mulai mengunduh

Kalau unduhan terputus, jalankan lagi --unduh: file yang sudah lengkap dilewati.
"""

import argparse
import os
import sys
import time

try:
    import requests
    from remotezip import PartialBuffer, RemoteIOError, RemoteZip, RemoteZipError
    from remotezip import RemoteFetcher
except ImportError:
    sys.exit("Library belum terpasang. Jalankan dulu:  pip install remotezip")

# ===================== PENGATURAN =====================
URL = "https://dataset.cs.washington.edu/shwetak/TBscreen_Dataset.zip"
FOLDER_TUJUAN = r"F:\dataset besar\data\tbscreen"   # ganti kalau ingin lokasi lain
MAKS_UKURAN_GB = 200               # batas maksimal total data yang diunduh (GB), 0 = tanpa batas
LEWATI_SCALOGRAM = True             # scalogram ~650 GB; mel/VGGish + audio cukup untuk melatih model
MAKS_PERCOBAAN = 3                 # percobaan ulang per file kalau koneksi putus
TIMEOUT_DETIK = 30                  # batas waktu tunggu respons server
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache_tbscreen")
# ======================================================


class CachedRemoteFetcher(RemoteFetcher):
    """Cache daftar isi zip (EOCD & Central Directory) di disk agar tidak diunduh berulang."""

    def fetch(self, data_range, stream=False):
        if stream:
            return super().fetch(data_range, stream=True)

        os.makedirs(CACHE_DIR, exist_ok=True)
        cache_name = f"range_{data_range[0]}_{data_range[1]}"
        data_path = os.path.join(CACHE_DIR, f"{cache_name}.bin")
        meta_path = os.path.join(CACHE_DIR, f"{cache_name}.meta")

        if os.path.exists(data_path) and os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                range_min, range_max = (int(x) for x in f.read().strip().split(","))
            size = range_max - range_min + 1
            if os.path.getsize(data_path) == size:
                with open(data_path, "rb") as f:
                    return PartialBuffer(f, range_min, size, stream=False)

        if data_range[0] < 0 and data_range[1] is None and not self._support_suffix_range:
            size = self.get_file_size()
            data_range = (max(0, size + data_range[0]), size - 1)

        kwargs = self.prepare_request(data_range)
        try:
            res, range_header = self._request(kwargs)
            try:
                range_min, range_max = self.parse_range_header(range_header)
                if range_max is None or range_max < range_min:
                    raise RemoteZipError(f"Invalid Content-Range: {range_header}")
            except RemoteZipError:
                PartialBuffer._close_buffer(res)
                raise

            size = range_max - range_min + 1
            tampilkan_progres = size > 1024 * 1024
            tmp_path = f"{data_path}.tmp"
            diterima = 0
            try:
                with open(tmp_path, "wb") as f:
                    while diterima < size:
                        chunk = res.read(min(262144, size - diterima))
                        if not chunk:
                            break
                        f.write(chunk)
                        diterima += len(chunk)
                        if tampilkan_progres:
                            persen = diterima * 100 / size
                            print(
                                f"\rMengunduh daftar isi zip: {format_ukuran(diterima)} / "
                                f"{format_ukuran(size)} ({persen:.1f}%)",
                                end="",
                                flush=True,
                            )
            finally:
                PartialBuffer._close_buffer(res)

            if tampilkan_progres:
                print()

            if diterima != size:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                raise RemoteIOError(f"Data tidak lengkap: {diterima} dari {size} byte")

            os.replace(tmp_path, data_path)
            with open(meta_path, "w", encoding="utf-8") as f:
                f.write(f"{range_min},{range_max}")

            with open(data_path, "rb") as f:
                return PartialBuffer(f, range_min, size, stream=False)
        except IOError as e:
            raise RemoteIOError(str(e))


def buka_remote_zip(session):
    return RemoteZip(URL, session=session, fetcher=CachedRemoteFetcher, timeout=TIMEOUT_DETIK)


def format_ukuran(byte):
    for satuan in ["B", "KB", "MB", "GB", "TB"]:
        if byte < 1024:
            return f"{byte:.1f} {satuan}"
        byte /= 1024
    return f"{byte:.1f} PB"


def prioritas_file(info):
    """Urutkan prioritas unduhan: metadata/CSV -> Forced_coughs -> Passive_coughs non-scalogram -> Passive_coughs Scalogram."""
    nama = info.filename
    if nama.endswith((".md", ".csv", ".xlsx")):
        return (0, nama)
    if "Forced_coughs/" in nama:
        return (1, nama)
    if "Passive_coughs/Melspectrogram_numpy/" in nama:
        return (2, nama)
    if "Passive_coughs/Scalogram_numpy/" not in nama:
        return (3, nama)
    return (4, nama)


def ambil_daftar_file(zip_remote):
    files = [f for f in zip_remote.infolist() if not f.is_dir()
             and not (LEWATI_SCALOGRAM and "Scalogram_numpy/" in f.filename)]
    files.sort(key=prioritas_file)
    return files


def sudah_lengkap(info):
    path_lokal = os.path.join(FOLDER_TUJUAN, info.filename)
    return os.path.exists(path_lokal) and os.path.getsize(path_lokal) == info.file_size


def crc_file(path):
    import zlib
    crc = 0
    with open(path, "rb") as f:
        while True:
            blok = f.read(4 * 1024 * 1024)
            if not blok:
                break
            crc = zlib.crc32(blok, crc)
    return crc & 0xFFFFFFFF


def unduh_terverifikasi(z, info):
    """Unduh satu file ke .part, cek ukuran + CRC32 dengan checksum di zip, baru rename."""
    import zlib
    tujuan = os.path.join(FOLDER_TUJUAN, info.filename)
    os.makedirs(os.path.dirname(tujuan), exist_ok=True)
    part = tujuan + ".part"
    crc = 0
    ukuran = 0
    try:
        with z.open(info) as src, open(part, "wb") as dst:
            while True:
                blok = src.read(1024 * 1024)
                if not blok:
                    break
                dst.write(blok)
                crc = zlib.crc32(blok, crc)
                ukuran += len(blok)
        if ukuran != info.file_size or (crc & 0xFFFFFFFF) != info.CRC:
            raise IOError(f"Verifikasi gagal (ukuran {ukuran}/{info.file_size}, "
                          f"CRC {crc & 0xFFFFFFFF:08x}/{info.CRC:08x})")
        os.replace(part, tujuan)
    except Exception:
        if os.path.exists(part):
            os.remove(part)
        raise


def verifikasi(maks_gb=MAKS_UKURAN_GB):
    """Cek CRC32 semua file lokal terhadap zip; file rusak dihapus agar diunduh ulang."""
    with requests.Session() as session:
        with buka_remote_zip(session) as z:
            daftar = ambil_daftar_file(z)
    rusak = 0
    diperiksa = 0
    for info in daftar:
        path = os.path.join(FOLDER_TUJUAN, info.filename)
        if not os.path.exists(path):
            continue
        diperiksa += 1
        if os.path.getsize(path) != info.file_size or crc_file(path) != info.CRC:
            print("RUSAK, dihapus:", info.filename)
            os.remove(path)
            rusak += 1
        if diperiksa % 500 == 0:
            print(f"  diperiksa {diperiksa:,} file, rusak {rusak}")
    for root, _, names in os.walk(FOLDER_TUJUAN):
        for n in names:
            if n.endswith(".part"):
                os.remove(os.path.join(root, n))
    print(f"\nSelesai verifikasi: {diperiksa:,} file diperiksa, {rusak} rusak (dihapus).")
    if rusak:
        print("Jalankan --unduh untuk mengunduh ulang file yang rusak.")


def pilih_sesuai_batas(daftar, maks_gb):
    if not maks_gb or maks_gb <= 0:
        sudah = [f for f in daftar if sudah_lengkap(f)]
        belum = [f for f in daftar if not sudah_lengkap(f)]
        return sudah, belum

    maks_byte = int(maks_gb * (1024 ** 3))
    sudah = [f for f in daftar if sudah_lengkap(f)]
    terpakai = sum(f.file_size for f in sudah)

    belum = []
    for f in daftar:
        if sudah_lengkap(f):
            continue
        if terpakai + f.file_size > maks_byte:
            break
        belum.append(f)
        terpakai += f.file_size

    return sudah, belum


def unduh_paralel(maks_gb=MAKS_UKURAN_GB, pekerja=8):
    """Unduh banyak file kecil sekaligus; tiap thread punya koneksi sendiri. CRC tetap diverifikasi."""
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    os.makedirs(FOLDER_TUJUAN, exist_ok=True)
    with requests.Session() as s0, buka_remote_zip(s0) as z0:
        dipilih = ambil_daftar_file(z0)
    sudah, belum = pilih_sesuai_batas(dipilih, maks_gb)
    total = sum(f.file_size for f in belum)
    print(f"{len(sudah):,} file sudah ada, {len(belum):,} file akan diunduh "
          f"({format_ukuran(total)}), {pekerja} koneksi paralel.", flush=True)

    lokal = threading.local()

    def kerja(info):
        for percobaan in range(1, MAKS_PERCOBAAN + 1):
            try:
                if not hasattr(lokal, "z"):
                    lokal.session = requests.Session()
                    lokal.z = buka_remote_zip(lokal.session)
                unduh_terverifikasi(lokal.z, info)
                return info, None
            except Exception as e:
                err = str(e)
                try:
                    lokal.z.close()
                    lokal.session.close()
                except Exception:
                    pass
                if hasattr(lokal, "z"):
                    del lokal.z
                time.sleep(3 * percobaan)
        return info, err

    gagal, selesai_byte, mulai = [], 0, time.time()
    with ThreadPoolExecutor(max_workers=pekerja) as ex:
        futures = [ex.submit(kerja, info) for info in belum]
        for i, fut in enumerate(as_completed(futures), 1):
            info, err = fut.result()
            if err:
                gagal.append(info.filename)
                print(f"  GAGAL {info.filename}: {err}", flush=True)
            else:
                selesai_byte += info.file_size
            if i % 200 == 0 or i == len(belum):
                kec = selesai_byte / max(time.time() - mulai, 1)
                print(f"[{i:,}/{len(belum):,}] {format_ukuran(selesai_byte)} / {format_ukuran(total)} | "
                      f"{format_ukuran(kec)}/s | gagal {len(gagal)}", flush=True)

    print("\nSelesai.")
    if gagal:
        print(f"{len(gagal)} file gagal. Jalankan lagi --unduh untuk mencoba ulang.")
        with open(os.path.join(FOLDER_TUJUAN, "gagal.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(gagal))


def cek(maks_gb=MAKS_UKURAN_GB):
    print("Membaca daftar isi zip dari server (tidak mengunduh datanya)...")
    with requests.Session() as session:
        with buka_remote_zip(session) as z:
            semua = z.infolist()
            dipilih = ambil_daftar_file(z)

    total_semua = sum(f.file_size for f in semua)
    total_dipilih = sum(f.file_size for f in dipilih)
    sudah, belum = pilih_sesuai_batas(dipilih, maks_gb)
    total_target = sum(f.file_size for f in sudah) + sum(f.file_size for f in belum)

    print(f"\nIsi zip keseluruhan : {len(semua):,} file, {format_ukuran(total_semua)}")
    if maks_gb and maks_gb > 0:
        print(f"Batas unduhan       : {maks_gb} GB -> {len(sudah) + len(belum):,} file "
              f"({format_ukuran(total_target)})")
        print(f"Sudah ada / sisa    : {len(sudah):,} file ada, {len(belum):,} file akan diunduh "
              f"({format_ukuran(sum(f.file_size for f in belum))})")
    else:
        print(f"Yang akan diunduh   : {len(dipilih):,} file, {format_ukuran(total_dipilih)}")
    print(f"Lokasi tujuan       : {FOLDER_TUJUAN}")

    print("\nContoh 10 file pertama:")
    for f in dipilih[:10]:
        print("  ", f.filename, "-", format_ukuran(f.file_size))

    drive = os.path.splitdrive(FOLDER_TUJUAN)[0] + "\\"
    if os.path.exists(drive):
        import shutil
        kosong = shutil.disk_usage(drive).free
        print(f"\nRuang kosong di {drive} : {format_ukuran(kosong)}")
        if kosong < sum(f.file_size for f in belum) * 1.1:
            print("PERINGATAN: ruang kosong kemungkinan tidak cukup!")


def unduh(maks_gb=MAKS_UKURAN_GB):
    os.makedirs(FOLDER_TUJUAN, exist_ok=True)

    session = requests.Session()
    z = buka_remote_zip(session)
    try:
        dipilih = ambil_daftar_file(z)
        sudah, belum = pilih_sesuai_batas(dipilih, maks_gb)
        total = sum(f.file_size for f in belum)
        info_batas = f" (batas total {maks_gb} GB)" if maks_gb and maks_gb > 0 else ""
        print(f"{len(sudah):,} file sudah ada, {len(belum):,} file akan diunduh "
              f"({format_ukuran(total)}){info_batas}.")

        selesai_byte = 0
        gagal = []
        mulai = time.time()

        for i, info in enumerate(belum, 1):
            for percobaan in range(1, MAKS_PERCOBAAN + 1):
                try:
                    unduh_terverifikasi(z, info)
                    break
                except Exception as e:
                    print(f"  Gagal ({percobaan}/{MAKS_PERCOBAAN}) {info.filename}: {e}")
                    time.sleep(5 * percobaan)
                    z.close()
                    session.close()
                    session = requests.Session()
                    z = buka_remote_zip(session)
            else:
                gagal.append(info.filename)
                continue

            selesai_byte += info.file_size
            durasi = max(time.time() - mulai, 1)
            kecepatan = selesai_byte / durasi
            print(f"[{i}/{len(belum)}] {os.path.basename(info.filename)} | "
                  f"{format_ukuran(selesai_byte)} / {format_ukuran(total)} | "
                  f"{format_ukuran(kecepatan)}/s")
    finally:
        z.close()
        session.close()

    print("\nSelesai.")
    if gagal:
        print(f"{len(gagal)} file gagal. Jalankan lagi --unduh untuk mencoba ulang.")
        with open(os.path.join(FOLDER_TUJUAN, "gagal.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(gagal))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unduh sebagian dataset TBscreen")
    grup = parser.add_mutually_exclusive_group(required=True)
    grup.add_argument("--cek", action="store_true", help="lihat isi dan ukuran saja")
    grup.add_argument("--unduh", action="store_true", help="mulai mengunduh")
    grup.add_argument("--verifikasi", action="store_true",
                      help="cek CRC32 file yang sudah ada, hapus yang rusak")
    parser.add_argument(
        "--maks-gb",
        type=float,
        default=MAKS_UKURAN_GB,
        help=f"batas maksimal total unduhan dalam GB (default: {MAKS_UKURAN_GB}, 0 = tanpa batas)",
    )
    args = parser.parse_args()

    try:
        if args.cek:
            cek(args.maks_gb)
        elif args.verifikasi:
            verifikasi(args.maks_gb)
        else:
            unduh_paralel(args.maks_gb)
    except Exception as e:
        print("\nTerjadi error:", e)
        print("Kemungkinan server tidak mendukung unduhan sebagian (range request).")
        print("Kalau begitu, pakai cara curl untuk mengunduh zip utuh ke drive E.")
