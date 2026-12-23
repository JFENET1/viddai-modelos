# viddai-modelos

Modelos do Viddai, uma IA pequena que gera vídeos de 2 segundos com som a partir de um texto em português.

O app para Android lê `modelo.json` ao abrir. Se a versão ali for maior que a dele, baixa os arquivos de `vN/`,
confere o SHA-256 de cada um e troca o modelo, sem reinstalar.

| Versão | Nome | O que faz |
|---|---|---|
| 1 | Desenhos 1 | Gato comendo e pulando, carro, sino, coração, estrela, foguete, peixe, pássaro e bola |
| 3 | Realista 1 | Pessoas, pássaros e carros reais, ainda bem borrados, e os desenhos, com menos nitidez que na versão 1 e sem o gato pulando |
| 4 | Realista 2 | Mesmos assuntos da versão 3, com mais meia hora de treino |
| 5 | Realista 3 | Pássaros já reconhecíveis, treinados com fotos de 20 espécies animadas no ritmo de um canto real |
| 6 | Realista 4 | Pessoas de busto já reconhecíveis e pássaros mais definidos, ainda com borrão |

Para publicar outra versão: `python publicar.py PASTA`, depois commit e push.

Parte do treino usou fotos do Intel Image Classification, que não tem licença clara. Verifique antes de uso comercial.

Em `testes/` ficam checkpoints de treino para quem quiser experimentar; o app não os usa.
