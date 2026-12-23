"""Publica uma versão do modelo: python publicar.py PASTA
PASTA tem rede.onnx, decodificador.onnx, mel.bin e config.json (com "versao" e "nome").
Copia para vN/ e aponta o modelo.json para ela; depois é só fazer commit e push."""
import hashlib
import json
import os
import shutil
import sys

ARQ = ["rede.onnx", "decodificador.onnx", "mel.bin", "config.json"]
aqui, origem = os.path.dirname(os.path.abspath(__file__)), sys.argv[1]
c = json.load(open(f"{origem}/config.json"))
atual = json.load(open(f"{aqui}/modelo.json"))["versao"] if os.path.exists(f"{aqui}/modelo.json") else 0
assert c["versao"] > atual, f"a versão precisa ser maior que {atual}"
d = f"{aqui}/v{c['versao']}"
os.makedirs(d)
arquivos = {}
for n in ARQ:
    shutil.copy(f"{origem}/{n}", f"{d}/{n}")
    b = open(f"{d}/{n}", "rb").read()
    assert len(b) < 100_000_000, f"{n} passa do limite de 100 MB do GitHub"
    arquivos[n] = {"tamanho": len(b), "sha256": hashlib.sha256(b).hexdigest()}
json.dump({"versao": c["versao"], "nome": c["nome"], "arquivos": arquivos}, open(f"{aqui}/modelo.json", "w"), ensure_ascii=False, indent=1)
print("pronto: versão", c["versao"], "-", c["nome"])
