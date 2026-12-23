"""TAEF1 (madebyollin/taef1, licença MIT): codificador de imagens pré-treinado, 3x64x64 <-> 16x8x8."""
import torch
import torch.nn as nn
from safetensors.torch import load_file

c3 = lambda i, o, **k: nn.Conv2d(i, o, 3, padding=1, **k)


class B(nn.Module):
    def __init__(s):
        super().__init__()
        s.conv = nn.Sequential(c3(64, 64), nn.ReLU(), c3(64, 64), nn.ReLU(), c3(64, 64))

    def forward(s, x):
        return torch.relu(s.conv(x) + x)


class AE(nn.Module):
    def __init__(s):
        super().__init__()
        d = lambda: c3(64, 64, stride=2, bias=False)
        s.encoder, s.decoder = nn.Module(), nn.Module()
        s.encoder.layers = nn.Sequential(c3(3, 64), B(), d(), B(), B(), B(), d(), B(), B(), B(), d(), B(), B(), B(), c3(64, 16))
        u = lambda: [B(), B(), B(), nn.Upsample(scale_factor=2), c3(64, 64, bias=False)]
        s.decoder.layers = nn.Sequential(c3(16, 64), nn.ReLU(), *u(), *u(), *u(), B(), c3(64, 3))

    def codifica(s, x):  # x em [-1, 1]
        return s.encoder.layers((x + 1) / 2)

    def decodifica(s, z):
        return s.decoder.layers(torch.tanh(z / 3) * 3) * 2 - 1
