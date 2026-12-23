# Viddai realista: checkpoint parcial (passo 2557)

Versão de teste, com o treino ainda no começo. **As cenas realistas ainda são manchas** e os desenhos saem piores que na versão 1.
O app não usa este arquivo.

    pip install torch numpy safetensors      # e o ffmpeg instalado
    python viddai.py "um passaro real cantando do lado de uma pessoa" -o teste.mp4

Dados do treino: Open Images (fotos CC-BY), VGGSound (CC-BY 4.0), birds-525, Intel Image Classification (licença não clara)
e desenhos próprios. O codificador de imagem é o TAEF1 (madebyollin/taef1, licença MIT).
