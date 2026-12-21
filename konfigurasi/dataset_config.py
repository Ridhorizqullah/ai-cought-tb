"""Abstraksi dataset (DatasetConfig) agar seluruh pipeline bisa berpindah antara TBscreen dan Zambia."""
from dataclasses import dataclass
from types import SimpleNamespace


@dataclass(frozen=True)
class DatasetConfig:
    nama: str
    prefix_grup: str
    file_lipatan: str
    perangkat: tuple

    def _args(self, ambang_db, pekerja):
        return SimpleNamespace(batas_file=0, segarkan=False, contoh=False, contoh_per_grup=5,
                               ambang_db=ambang_db, pekerja=pekerja)

    def muat_stat(self, ambang_db=12.0, pekerja=4):
        """Fitur statistik (256,) + metadata. Pemuat memakai cache bertanda VERSI_PRAPROSES (ekstrak otomatis jika belum ada)."""
        a = self._args(ambang_db, pekerja)
        if self.nama == "tbscreen":
            from pemuat_data.tbscreen import muat_tbscreen
            return muat_tbscreen(a)
        from pemuat_data.zambia import muat_zambia
        return muat_zambia(a)

    def muat_mel(self, ambang_db=12.0, pekerja=4):
        """Log-mel klip (64, 100) + metadata, cache bertanda VERSI_PRAPROSES."""
        from praproses_audio.logmel_klip import logmel_klip
        a = self._args(ambang_db, pekerja)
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
    ),
    "zambia": DatasetConfig(
        nama="zambia",
        prefix_grup="ZAM_",
        file_lipatan="lipatan_zambia.csv",
        perangkat=("recorder", "phoneA", "phoneB", "phoneC"),
    ),
}


def ambil_config(dataset="tbscreen"):
    if dataset not in CONFIGS:
        raise ValueError(f"Dataset tidak dikenal: {dataset!r} (pilih: {list(CONFIGS)})")
    return CONFIGS[dataset]
