# Detecção de Música Gerada por IA com Aprendizado de Uma Classe

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/julicarvalhos/deteccao-musica-ia/blob/main/notebooks/parcial5_viabilidade.ipynb)

Proposta de pesquisa desenvolvida na disciplina **Metodologia de Pesquisa em Computação**
(UTFPR Campo Mourão, 2026).

**Autora:** Juliana Carvalho de Souza

## Ideia

Detectores de música gerada por IA costumam ser classificadores binários: aprendem os
artefatos dos geradores vistos no treino e falham com geradores novos. Esta pesquisa investiga
**detectores de uma classe**, treinados **apenas com músicas reais**, que identificam música
sintética como desvio da distribuição de música real.

**Pergunta de pesquisa:** um detector de uma classe, treinado apenas com músicas reais,
identifica músicas de geradores não vistos com desempenho superior ao de um classificador
binário supervisionado?

## Conteúdo

| Caminho | Descrição |
|---|---|
| `notebooks/parcial5_viabilidade.ipynb` | Análise de viabilidade: download seletivo dos dados, análise exploratória, MFCC e *embeddings* PANNs, OC-SVM *vs.* classificador binário, AUC/EER/TPR@5%FPR e teste de DeLong |
| `notebooks/parcial5_viabilidade.py` | Mesmo notebook em formato de script (par [jupytext](https://jupytext.readthedocs.io)) |
| `results/exp1_original/` | Tabelas e figuras do Experimento 1 (sem filtro) |
| `results/exp2_passa_baixa_6khz/` | Tabelas e figuras do Experimento 2 (controle de viés com filtro passa-baixa de 6 kHz) |
| `results/exp3_generos_passa_baixa_6khz/` | Tabelas e figuras do Experimento 3 (filtro de 6 kHz + músicas reais de gêneros semelhantes aos do SONICS) |
| `CHANGELOG.md` | Histórico das versões do código |

## Como reproduzir

1. Abra o notebook pelo botão **Open in Colab**.
2. Em *Ambiente de execução → Alterar o tipo de ambiente*, escolha **GPU (T4)**.
3. *Executar tudo*. Leva cerca de 50 minutos, a maior parte em download.
4. No final, um arquivo `resultados_parcial5.zip` é baixado com as tabelas e figuras.

Os parâmetros (número de músicas, duração dos trechos, semente etc.) ficam na primeira célula.

O experimento é escolhido pela variável `EXPERIMENTO` na célula de configuração:

| `EXPERIMENTO` | Músicas reais | Filtro | Arquivo baixado |
|---|---|---|---|
| 1 | 8 gêneros do FMA | nenhum | `resultados_exp1_original.zip` |
| 2 | 8 gêneros do FMA | passa-baixa 6 kHz | `resultados_exp2_passa_baixa_6khz.zip` |
| 3 (padrão) | Pop, Rock, Hip-Hop, Folk, International (300 de cada) | passa-baixa 6 kHz | `resultados_exp3_generos_passa_baixa_6khz.zip` |

Todas as execuções usam a mesma semente (`SEED = 42`). Os Experimentos 1 e 2 usam as mesmas
músicas; o Experimento 3 sorteia as músicas reais apenas entre os cinco gêneros.
Os Experimentos 1 e 2 foram executados com as versões v1 e v2 do notebook (ver `CHANGELOG.md`).

## Experimento 1 — resultados preliminares

Execução com 1.500 músicas reais (FMA, divididas por artista) e 200 músicas de cada uma das
cinco versões de gerador do SONICS, em trechos de 10 s a 16 kHz (GPU T4, ~47 min).

| Gerador de teste | OC-SVM MFCC | Binário MFCC* | OC-SVM PANNs | Binário PANNs* |
|---|---|---|---|---|
| Suno v2 | 0,898 | 1,000 | 0,431 | 0,959 |
| Suno v3 | 0,879 | 0,998 | 0,603 | 0,978 |
| Suno v3.5 | 0,886 | 0,997 | 0,649 | 0,972 |
| Udio 120s | 0,841 | 0,997 | 0,582 | 0,919 |
| Udio 30s | 0,694 | 0,978 | 0,575 | 0,823 |

\* AUC média dos classificadores binários treinados com as **outras** versões de gerador.

**Principal observação:** os binários generalizam quase perfeitamente para versões não
vistas, mas todas as músicas sintéticas têm banda limitada a ~7,1 kHz, enquanto as reais
chegam a 7,6 kHz (`results/exp1_original/figures/rolloff.png`). Isso indica um possível viés
de formato entre as bases, testado no Experimento 2.

## Experimento 2 — controle de viés (filtro passa-baixa de 6 kHz)

Mesma configuração do Experimento 1, mas com um filtro passa-baixa de 6 kHz aplicado a
**todas** as músicas, abaixo do limite de ~7,1 kHz das sintéticas, para remover a pista de banda.

AUC média:

| Modelo | Exp. 1 (original) | Exp. 2 (filtro 6 kHz) |
|---|---|---|
| OC-SVM, MFCC | 0,840 | **0,488** |
| Binário MFCC, gerador visto | 0,999 | 0,949 |
| Binário MFCC, gerador não visto | 0,994 | **0,668** |
| OC-SVM, PANNs | 0,568 | 0,579 |
| Binário PANNs, gerador não visto | 0,930 | 0,934 |

**Observações:**

- **Com MFCC, o viés de banda foi confirmado.** Sem a pista dos agudos, o binário continua bom
  no gerador visto, mas cai para 0,59 entre famílias diferentes (Suno ↔ Udio), como prevê a
  literatura. A OC-SVM com MFCC cai para o acaso, ou seja, o 0,84 do Experimento 1 também
  dependia da banda.
- **Com PANNs, o binário continua alto (0,93).** Os *embeddings* separam as bases usando algo
  abaixo de 6 kHz, possivelmente diferenças de estilo musical entre FMA e SONICS (viés de
  conteúdo). Testar isso exige músicas reais de estilo semelhante às sintéticas.
- **H1 continua sem apoio:** depois de remover o viés, nenhum dos métodos generaliza bem com
  essas representações simples.

## Experimento 3 — controle de viés de conteúdo (gêneros semelhantes + filtro de 6 kHz)

Igual ao Experimento 2, mas as músicas reais são sorteadas apenas entre Pop, Rock, Hip-Hop,
Folk e International (300 de cada), estilos mais próximos das músicas do SONICS.

AUC média:

| Modelo | Exp. 1 | Exp. 2 | Exp. 3 |
|---|---|---|---|
| OC-SVM, MFCC | 0,840 | 0,488 | 0,516 |
| OC-SVM, PANNs | 0,568 | 0,579 | 0,611 |
| Binário MFCC, gerador não visto | 0,994 | 0,668 | 0,673 |
| Binário PANNs, gerador não visto | 0,930 | 0,934 | 0,933 |
| Binário PANNs, outra família (Suno ↔ Udio) | 0,901 | 0,912 | 0,910 |

**Observações:**

- **O viés de gênero não explica o resultado das PANNs:** com músicas reais de estilos
  semelhantes, o binário continua em 0,93 e quase nunca acusa músicas reais de nenhum gênero
  (`analise_por_genero.csv`).
- Resta um sinal que separa as bases mesmo após o filtro e o controle de gênero. Ele pode vir de
  artefatos da geração ou de outra diferença de processamento, como a compressão MP3 a 16 kHz
  do SONICS. O próximo controle é recodificar as músicas reais com as mesmas configurações.
- A OC-SVM continua próxima do acaso; H1 segue sem apoio.

## Dados

Nenhum áudio é distribuído neste repositório. O notebook baixa apenas os arquivos
necessários diretamente das fontes oficiais:

| Base | Uso | Licença | Link |
|---|---|---|---|
| FMA (`fma_small`) | Músicas reais (treino, validação e teste) | Licenças Creative Commons por faixa | <https://github.com/mdeff/fma> |
| SONICS | Músicas geradas por Suno (v2, v3, v3.5) e Udio (30s, 120s) | CC BY-NC 4.0 (apenas pesquisa) | <https://huggingface.co/datasets/awsaf49/sonics> |
| PANNs CNN14 | Extrator de *embeddings* pré-treinado | MIT | <https://github.com/qiuqiangkong/panns_inference> |

## Referências principais

- Rahman et al. *SONICS: Synthetic Or Not – Identifying Counterfeit Songs*. ICLR, 2025.
- Afchar et al. *Detecting Music Deepfakes is Easy but Actually Hard*. ICASSP, 2025.
- Defferrard et al. *FMA: A Dataset for Music Analysis*. ISMIR, 2017.
- Kong et al. *PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition*. IEEE/ACM TASLP, 2020.
- Schölkopf et al. *Estimating the Support of a High-Dimensional Distribution*. Neural Computation, 2001.

## Licença

Código sob licença MIT (ver `LICENSE`).
