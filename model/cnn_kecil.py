"""CNN kecil untuk log-mel 1 detik (batas plan: <= 100.000 parameter)."""
import torch
from torch import nn


def _blok(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))


class CNNKecil(nn.Module):
    """forward(x: [B, 1, 64, 100]) -> logit [B]. 4 blok conv (16-32-48-64) + global average pooling."""

    def __init__(self, drop=0.3):
        super().__init__()
        self.fitur = nn.Sequential(_blok(1, 16), _blok(16, 32), _blok(32, 48), _blok(48, 64))
        self.drop = nn.Dropout(drop)
        self.kepala = nn.Linear(64, 1)

    def forward(self, x):
        return self.kepala(self.drop(self.fitur(x).mean((2, 3)))).squeeze(1)
