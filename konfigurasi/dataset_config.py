"""Abstraksi dataset (DatasetConfig) agar seluruh pipeline bisa berpindah antara TBscreen dan Zambia."""
import os
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd

from konfigurasi.jalur import CACHE


@dataclass(frozen=True)
class DatasetConfig:
    nama: str
    prefix_grup: str
    file_lipatan: str
    perangkat: tuple
    cache_stat: str
    cache_mel: str

    def muat_stat(self, ambang_db=12.0, pekerja=4):
        """Muat fitur statistik (256,) + metadata dari cache (ekstrak otomatis jika belum ada)."""
        tag = f"tbs_wav_0" if self.nama == "tbscreen" else f"zam_a{ambang_db}_0"
        fx, fm = os.path.join(CACHE, tag + "_X.npy"), os.path.join(CACHE, tag + "_meta.csv")
        if os.path.exists(fx) and os.path.exists(fm):
            return np.load(fx), pd.read_csv(fm)
        a = SimpleNamespace(batas_file=0, segarkan=False, contoh=False, contoh_per_grup=5,
                            ambang_db=ambang_db, pekerja=pekerja)
        if self.nama == "tbscreen":
            from pemuat_data.tbscreen import muat_tbscreen
            return muat_tbscreen(a)
        from pemuat_data.zambia import muat_zambia
        return muat_zambia(a)

    def muat_mel(self, ambang_db=12.0, pekerja=4):
        """Muat log-mel klip (64, 100) + metadata dari cache (ekstrak otomatis jika belum ada)."""
        tag = self.cache_mel if self.nama == "tbscreen" else f"zam_mel_a{ambang_db}_0"
        fx, fm = os.path.join(CACHE, tag + "_X.npy"), os.path.join(CACHE, tag + "_meta.csv")
        if os.path.exists(fx) and os.path.exists(fm):
            return np.load(fx), pd.read_csv(fm)
        from praproses_audio.logmel_klip import logmel_klip
        a = SimpleNamespace(batas_file=0, segarkan=False, contoh=False, contoh_per_grup=5,
                            ambang_db=ambang_db, pekerja=pekerja)
        if self.nama == "tbscreen":
            from pemuat_data.tbscreen import muat_tbscreen
            return muat_tbscreen(a, fn=logmel_klip, nama="_mel")
        from pemuat_data.zambia import muat_zambia
        return muat_zambia(a, logmel_klip, (64, 100), "_mel")

    def muat_gejala(self, grup):
        from pemuat_data.gejala_klinis import muat_gejala
        return muat_gejala(grup, dataset=self.nama)

    def peta_lipatan(self, k=5, ambang_db=12.0):
        from pelatihan.latih_audio import simpan_lipatan
        _, m = self.muat_stat(ambang_db=ambang_db)
        return simpan_lipatan(m["y"].values, m["grup"].values, k, self.file_lipatan).set_index("grup")["lipatan"]


CONFIGS = {
    "tbscreen": DatasetConfig(
        nama="tbscreen",
        prefix_grup="TBS_",
        file_lipatan="lipatan_tbscreen.csv",
        perangkat=("pixel", "codec", "yeti"),
        cache_stat="tbs_wav_0",
        cache_mel="tbs_wav_mel_0",
    ),
    "zambia": DatasetConfig(
        nama="zambia",
        prefix_grup="ZAM_",
        file_lipatan="lipatan_zambia.csv",
        perangkat=("recorder", "phoneA", "phoneB", "phoneC"),
        cache_stat="zam_a12.0_0",
        cache_mel="zam_mel_a12.0_0",
    ),
}


def ambil_config(dataset="tbscreen"):
    if dataset not in CONFIGS:
        raise ValueError(f"Dataset tidak dikenal: {dataset!r} (pilih: {list(CONFIGS)})")
    return CONFIGS[dataset]
