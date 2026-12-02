"""Sensitivitas dan spesifisitas level pasien."""
from sklearn.metrics import recall_score


def sens_spes(s, ambang=0.5):
    """s: keluaran skor_pasien."""
    pred = (s["p"] >= ambang).astype(int)
    sens = recall_score(s["y"], pred) if s["y"].sum() else float("nan")
    spes = recall_score(1 - s["y"], 1 - pred) if (1 - s["y"]).sum() else float("nan")
    return sens, spes
