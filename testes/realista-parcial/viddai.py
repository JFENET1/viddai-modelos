"""Gera um vídeo com áudio:  python viddai.py "uma bola vermelha quicando na praia" -o bola.mp4"""
import argparse
import os
import subprocess
import tempfile
import wave

import torch

from modelo import AE, FRAMES, LAT, LC, SR, Viddai, Vocab, amostra, mel_para_onda

AQUI = os.path.dirname(os.path.abspath(__file__))


class Gerador:
    def __init__(s, pesos=f"{AQUI}/pesos/viddai.pt"):
        c = s.c = torch.load(pesos, map_location="cpu")
        s.voc = Vocab(c["vocab"])
        s.ae, s.rede = AE().eval(), Viddai(**c["cfg"]).eval()
        s.ae.load_state_dict(c["ae"])
        s.rede.load_state_dict({k: v.float() for k, v in c["rede"].items()})

    @torch.no_grad()
    def __call__(s, prompts, semente=0, passos=40, cfg=3.0):
        """Devolve (videos uint8 [B,F,H,W,3], ondas [B,NS], mels)."""
        ids = []
        for p in prompts:
            i, fora = s.voc.codifica(p, corrige=True)
            if fora:
                print(f"aviso: não conheço {', '.join(fora)}; ignorando")
            if not any(i):
                raise SystemExit("nenhuma palavra do prompt é conhecida; veja o README")
            ids.append(i)
        v, a = amostra(s.rede, torch.tensor(ids), passos, cfg, torch.Generator().manual_seed(semente))
        c = s.c
        z = v * c["dp"].view(-1, 1, 1) + c["med"].view(-1, 1, 1)
        x = s.ae.decodifica(z.view(-1, LC, LAT, LAT)).clamp(-1, 1)
        x = ((x + 1) * 127.5).round().byte().permute(0, 2, 3, 1).view(len(prompts), FRAMES, 64, 64, 3)
        mel = a * c["mel_dp"] + c["mel_med"]
        return x, mel_para_onda(mel), mel


def salva_mp4(video, onda, saida, tam=512):
    onda = onda / onda.abs().max().clamp(min=.05) * .85
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        with wave.open(f, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes((onda * 32767).short().numpy().tobytes())
        f.flush()
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x64",
                        "-r", "12", "-i", "-", "-i", f.name, "-vf", f"scale={tam}:{tam}:flags=lanczos",
                        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                        "-movflags", "+faststart", saida], input=video.numpy().tobytes(), check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Viddai: texto -> vídeo com áudio")
    ap.add_argument("prompt")
    ap.add_argument("-o", "--saida", default="saida.mp4")
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--passos", type=int, default=40)
    ap.add_argument("--cfg", type=float, default=3.0, help="força do prompt")
    a = ap.parse_args()
    v, o, _ = Gerador()([a.prompt], a.semente, a.passos, a.cfg)
    salva_mp4(v[0], o[0], a.saida)
    print("pronto:", a.saida)
