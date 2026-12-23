"""Redes do Viddai: autoencoder de quadros, mel <-> onda, e o Transformer de difusão áudio+vídeo."""
import difflib
import math
import re
import unicodedata

import torch
import torch.nn as nn
import torch.nn.functional as F

from taef1 import AE  # noqa: F401  (codificador de imagem pré-treinado)

SR, NFFT, HOP, MELS, TMEL = 16000, 1024, 250, 64, 128
FRAMES, LAT, LC = 24, 8, 16
TP = 2  # quadros por token de vídeo
DV = LC * 4 * TP
DESL = 3.  # desloca treino e amostragem para mais ruído, onde a trajetória é decidida
MAXTXT = 14


# ---------------------------------------------------------------- áudio
def banco_mel():
    hz2m = lambda f: 2595 * math.log10(1 + f / 700)
    m = torch.linspace(hz2m(30), hz2m(SR / 2), MELS + 2)
    f = 700 * (10 ** (m / 2595) - 1)
    b = torch.linspace(0, SR / 2, NFFT // 2 + 1)[:, None]
    sobe, desce = (b - f[:-2]) / (f[1:-1] - f[:-2]), (f[2:] - b) / (f[2:] - f[1:-1])
    fb = torch.minimum(sobe, desce).clamp(min=0)
    # filtros graves são mais estreitos que um bin: garante ao menos o bin mais próximo
    for i in range(MELS):
        if fb[:, i].sum() < .5:
            fb[(b[:, 0] - f[i + 1]).abs().argmin(), i] = 1
    return fb.T


FB = banco_mel()


def onda_para_mel(x):
    m = torch.stft(x, NFFT, HOP, window=torch.hann_window(NFFT), return_complex=True).abs()[..., :TMEL]
    return (torch.log(FB @ m + 1e-2) + 1) / 2.5  # [B, MELS, TMEL], ~[-1.5, 2.5]


def mel_para_onda(mel, it=100):
    alvo = (torch.exp(mel.float().clamp(-1.45, 3) * 2.5 - 1) - 1e-2).clamp(min=0)
    # inversão não negativa do banco mel, por atualizações multiplicativas
    mag = FB.T @ alvo + 1e-6
    for _ in range(100):
        mag = mag * (FB.T @ alvo) / (FB.T @ (FB @ mag) + 1e-6)
    mag = F.pad(mag, (0, 1))
    w = torch.hann_window(NFFT)
    g = torch.Generator().manual_seed(0)
    fase = torch.polar(torch.ones_like(mag), torch.rand(mag.shape, generator=g) * 6.2832)
    ant = torch.zeros_like(fase)
    for _ in range(it):  # Griffin-Lim rápido
        x = torch.istft(mag * fase, NFFT, HOP, window=w, length=TMEL * HOP)
        r = torch.stft(x, NFFT, HOP, window=w, return_complex=True)
        a = r + .99 * (r - ant)
        ant, fase = r, a / (a.abs() + 1e-8)
    return torch.istft(mag * fase, NFFT, HOP, window=w, length=TMEL * HOP)


# ---------------------------------------------------------------- texto
def palavras(s):
    s = unicodedata.normalize("NFD", s.lower())
    return re.findall(r"[a-z]+", "".join(c for c in s if unicodedata.category(c) != "Mn"))


class Vocab:
    """0 = vazio, 1 = desconhecida."""

    def __init__(self, lista):
        self.lista = list(lista)
        self.id = {p: i + 2 for i, p in enumerate(self.lista)}

    def __len__(self):
        return len(self.lista) + 2

    def codifica(self, s, corrige=False):
        ids, fora = [], []
        for p in palavras(s):
            if p not in self.id and corrige:
                perto = difflib.get_close_matches(p, self.lista, 1, .8)
                if perto:
                    p = perto[0]
                else:
                    fora.append(p)
                    continue
            ids.append(self.id.get(p, 1))
        ids = ids[:MAXTXT]
        return ids + [0] * (MAXTXT - len(ids)), fora


# ---------------------------------------------------------------- transformer de difusão
def seno(t, d, esc):
    f = torch.exp(-math.log(10000) * torch.arange(d // 2) / (d // 2))
    a = t[..., None].float() * esc * f
    return torch.cat([a.sin(), a.cos()], -1)


def gira(x, cs):
    """RoPE: a atenção passa a enxergar distâncias no tempo e no espaço."""
    a, b = x.float().chunk(2, -1)
    c, s = cs
    return torch.cat([a * c - b * s, a * s + b * c], -1)


class Bloco(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.h = h
        s.n1, s.n2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        s.qkv, s.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.qn, s.kn = nn.LayerNorm(d // h), nn.LayerNorm(d // h)
        s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))
        s.mod = nn.Linear(d, 6 * d)
        nn.init.zeros_(s.mod.weight)
        nn.init.zeros_(s.mod.bias)

    def forward(s, x, c, cs):
        B, N, D = x.shape
        a1, b1, g1, a2, b2, g2 = s.mod(c)[:, None].chunk(6, -1)
        q, k, v = s.qkv(s.n1(x) * (1 + a1) + b1).view(B, N, 3, s.h, -1).permute(2, 0, 3, 1, 4)
        q, k = gira(s.qn(q), cs).to(v.dtype), gira(s.kn(k), cs).to(v.dtype)
        y = F.scaled_dot_product_attention(q, k, v)
        x = x + g1 * s.out(y.transpose(1, 2).reshape(B, N, D))
        return x + g2 * s.ff(s.n2(x) * (1 + a2) + b2)


class Viddai(nn.Module):
    """Tokens de vídeo, áudio e texto passam juntos pela mesma atenção,
    então o som e a imagem são gerados um olhando para o outro."""

    def __init__(s, vocab, d=320, prof=10, h=5):
        super().__init__()
        s.cfg = dict(vocab=vocab, d=d, prof=prof, h=h)
        s.d = d
        s.txt = nn.Embedding(vocab, d)
        s.ptxt = nn.Parameter(torch.randn(MAXTXT, d) * .02)
        s.ev, s.ea = nn.Linear(DV, d), nn.Linear(MELS * 2, d)
        s.pesp = nn.Parameter(torch.randn(LAT * LAT // 4, d) * .02)
        s.maud = nn.Parameter(torch.randn(d) * .02)
        s.ptempo = nn.Linear(d, d)
        s.tt = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        s.ctxt = nn.Linear(d, d)
        s.bl = nn.ModuleList(Bloco(d, h) for _ in range(prof))
        s.nf = nn.LayerNorm(d, elementwise_affine=False)
        s.modf = nn.Linear(d, 2 * d)
        s.sv, s.sa = nn.Linear(d, DV), nn.Linear(d, MELS * 2)
        for m in (s.modf, s.sv, s.sa):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        # posição no tempo em segundos, compartilhada por vídeo e áudio: ajuda na sincronia
        s.register_buffer("tv", seno((torch.arange(FRAMES // TP) + .5) / (FRAMES // TP), d, 1000), persistent=False)
        s.register_buffer("ta", seno((torch.arange(TMEL // 2) + .5) / (TMEL // 2), d, 1000), persistent=False)
        # RoPE: (tempo, y, x) de cada token; vídeo e áudio usam a mesma régua de tempo
        g, nt, na = LAT // 2, FRAMES // TP, TMEL // 2
        pv = torch.cartesian_prod(torch.arange(nt) + .5, torch.arange(g) + 1., torch.arange(g) + 1.)
        pa = torch.stack([(torch.arange(na) + .5) / na * nt, torch.zeros(na), torch.zeros(na)], 1)
        pos = torch.cat([pv, pa, torch.zeros(MAXTXT, 3)])
        q = d // h // 2  # metade do espaço para o tempo, um quarto para cada eixo da imagem
        fr = lambda n, e, b: e * b ** (-torch.arange(n) / n)
        ang = torch.cat([pos[:, :1] * fr(q // 2, 2., 50.), pos[:, 1:2] * fr(q // 4, 1.5, 10.),
                         pos[:, 2:] * fr(q // 4, 1.5, 10.)], 1)
        s.register_buffer("rc", ang.cos(), persistent=False)
        s.register_buffer("rs", ang.sin(), persistent=False)

    def forward(s, zv, za, t, txt):
        """zv [B,F,C,8,8]  za [B,MELS,TMEL]  t [B]  txt [B,MAXTXT]
        Para fotos: F = TP (o mesmo quadro repetido) e za = None."""
        B, nq = len(zv), zv.shape[1] // TP
        g = LAT // 2
        v = zv.reshape(B, nq, TP, LC, g, 2, g, 2).permute(0, 1, 4, 6, 2, 3, 5, 7).reshape(B, nq, g * g, DV)
        v = s.ev(v) + s.pesp + s.ptempo(s.tv[:nq])[:, None]
        ok = txt > 0
        e = s.txt(txt) + s.ptxt
        med = (e * ok[..., None]).sum(1) / ok.sum(1, keepdim=True).clamp(min=1)
        c = F.silu(s.tt(seno(t, s.d, 1000)) + s.ctxt(med))
        nv, tot = nq * g * g, FRAMES // TP * g * g
        x, rc, rs = v.flatten(1, 2), s.rc, s.rs
        if za is None:
            rc, rs = (torch.cat([r[:nv], r[tot + TMEL // 2:]]) for r in (rc, rs))
        else:
            a = za.transpose(1, 2).reshape(B, TMEL // 2, MELS * 2)
            x = torch.cat([x, s.ea(a) + s.maud + s.ptempo(s.ta)], 1)
        x = torch.cat([x, e], 1)
        for b in s.bl:
            x = b(x, c, (rc, rs))
        m, k = s.modf(c)[:, None].chunk(2, -1)
        x = s.nf(x) * (1 + m) + k
        v = s.sv(x[:, :nv]).view(B, nq, g, g, TP, LC, 2, 2).permute(0, 1, 4, 5, 2, 6, 3, 7).reshape(B, nq * TP, LC, LAT, LAT)
        if za is None:
            return v.float(), None
        a = s.sa(x[:, nv:nv + TMEL // 2]).view(B, TMEL, MELS).transpose(1, 2)
        return v.float(), a.float()


@torch.no_grad()
def amostra(rede, txt, passos=40, cfg=3.0, gen=None):
    """Integra o fluxo do ruído (t=1) até o clipe (t=0), com guiagem pelo texto."""
    B = len(txt)
    v = torch.randn(B, FRAMES, LC, LAT, LAT, generator=gen)
    a = torch.randn(B, MELS, TMEL, generator=gen)
    ts = torch.linspace(1, 0, passos + 1)
    ts = DESL * ts / (1 + (DESL - 1) * ts)
    dup = torch.cat([txt, torch.zeros_like(txt)])

    def f(v, a, t):
        with torch.autocast("cpu", torch.bfloat16):
            pv, pa = rede(torch.cat([v, v]), torch.cat([a, a]), t.expand(2 * B), dup)
        return tuple(u + cfg * (c - u) for c, u in (p.chunk(2) for p in (pv, pa)))

    for t0, t1 in zip(ts[:-1], ts[1:]):  # Heun: 2 avaliações por passo
        dv, da = f(v, a, t0)
        v1, a1 = v + (t1 - t0) * dv, a + (t1 - t0) * da
        if t1 > 0:
            ev, ea = f(v1, a1, t1)
            v1, a1 = v + (t1 - t0) * (dv + ev) / 2, a + (t1 - t0) * (da + ea) / 2
        v, a = v1, a1
    return v, a
