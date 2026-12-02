"""Grafik volume TBscreen (gaya Gambar 1B paper): klip per kelas, batuk pasif dan batuk paksa.
Warna pekat = klip yang punya file wav; warna pudar = klip yang hanya punya fitur (wav tidak tersedia).

    python alat/grafik_volume_tbscreen.py        -> data/volume_tbscreen.png
"""
import os
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from konfigurasi.jalur import BASE, TBSCREEN

BIRU, ORANYE = "#2f78b0", "#d98a2b"
fig, axs = plt.subplots(2, 1, figsize=(4.2, 7), sharex=True)

for ax, (jenis, folder, judul) in zip(axs, [("Passive", "Passive_coughs", "Passive cough dataset"),
                                            ("Forced", "Forced_coughs", "Voluntary cough dataset")]):
    d = pd.read_csv(os.path.join(TBSCREEN, folder, f"{jenis}_coughs.csv"), low_memory=False)
    d = d[d["Label"].isin(["TB", "NTB"])]
    ada = {f[:-4] for f in os.listdir(os.path.join(TBSCREEN, folder, "Audio_files")) if f.endswith(".wav")}
    d["wav"] = d["path"].isin(ada)
    for x, (label, warna, nama) in enumerate([("TB", BIRU, "TB"), ("NTB", ORANYE, "Non-TB")]):
        s = d[d["Label"] == label]
        a, b = int(s["wav"].sum()), int((~s["wav"]).sum())
        ax.bar(x, a, color=warna, alpha=0.9, width=0.8)
        ax.bar(x, b, bottom=a, color=warna, alpha=0.4, width=0.8)
        ax.text(x, a + b, f"{a + b:,}", ha="center", va="bottom", fontsize=9)
        ax.text(x, a / 2, f"{a:,}", ha="center", va="center", fontsize=8, color="white")
    ax.set_ylabel(judul)
    ax.set_xticks([0, 1], ["TB", "Non-TB"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)

axs[0].set_title("TBscreen (Kenya)", fontsize=11, loc="left")
fig.text(0.99, 0.01, "pekat = ada file wav, pudar = hanya fitur", ha="right", fontsize=7, color="gray")
fig.tight_layout()
out = os.path.join(BASE, "data", "volume_tbscreen.png")
fig.savefig(out, dpi=200)
print("tersimpan:", out)
