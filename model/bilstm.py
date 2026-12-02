"""BiLSTM atas urutan frame fitur, < 100.000 parameter."""
import torch
from torch import nn


class BiLSTM(nn.Module):
    """forward(x: [B, 1, F, T]) -> logit [B]. Urutan = frame waktu; ringkasan = rata-rata dan maksimum atas waktu."""

    def __init__(self, n_fitur=64, hidden=48):
        super().__init__()
        self.lstm = nn.LSTM(n_fitur, hidden, batch_first=True, bidirectional=True)
        self.kepala = nn.Linear(4 * hidden, 1)

    def forward(self, x):
        h, _ = self.lstm(x.squeeze(1).transpose(1, 2))        # [B, T, 2*hidden]
        return self.kepala(torch.cat([h.mean(1), h.max(1).values], 1)).squeeze(1)
