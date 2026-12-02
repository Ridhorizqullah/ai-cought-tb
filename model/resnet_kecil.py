"""ResNet-8 ringan (stem + 3 blok residual x 2 konv + kepala linear), < 100.000 parameter."""
from torch import nn


class _Blok(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.a = nn.Sequential(nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
        self.b = nn.Sequential(nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        self.lompat = nn.Identity() if (i == o and stride == 1) else nn.Sequential(
            nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.b(self.a(x)) + self.lompat(x))


class ResNetKecil(nn.Module):
    """forward(x: [B, 1, F, 100]) -> logit [B]. Lebar kanal 16-16-32-48."""

    def __init__(self, drop=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
        self.blok = nn.Sequential(_Blok(16, 16, 1), _Blok(16, 32, 2), _Blok(32, 48, 2))
        self.drop = nn.Dropout(drop)
        self.kepala = nn.Linear(48, 1)

    def forward(self, x):
        return self.kepala(self.drop(self.blok(self.stem(x)).mean((2, 3)))).squeeze(1)
