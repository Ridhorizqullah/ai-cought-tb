"""AUC yang aman: NaN kalau hanya satu kelas."""
from sklearn.metrics import roc_auc_score


def auc(y, p):
    return roc_auc_score(y, p) if len(set(y)) > 1 else float("nan")
