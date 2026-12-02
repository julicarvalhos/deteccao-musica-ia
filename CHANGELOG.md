# Histórico de versões

## v3-controle-generos — 26/11/2026

- Novo seletor `EXPERIMENTO` (1, 2 ou 3) na célula de configuração, que define o filtro
  passa-baixa (`LOWPASS_HZ`) e os gêneros das músicas reais (`GENEROS_REAIS`).
- Experimento 3: músicas reais sorteadas apenas entre Pop, Rock, Hip-Hop, Folk e International,
  em igual número por gênero, com filtro de 6 kHz.
- Nova análise por gênero das músicas reais de teste (`analise_por_genero.csv`).
- Lista das músicas reais sorteadas salva em `musicas_reais.csv`.
- Resultados salvos em `results/<experimento>/` e ZIP `resultados_<experimento>.zip`.
- Resultados do Experimento 3 em `results/exp3_generos_passa_baixa_6khz/`.

## v2-controle-vies — 26/11/2026

- Novo parâmetro `LOWPASS_HZ` no notebook: aplica um filtro passa-baixa (Butterworth de
  8ª ordem, fase zero) a todas as músicas logo após o carregamento.
- Com `LOWPASS_HZ` definido, os resultados são salvos em `results_lp<freq>/` e o ZIP baixado
  se chama `resultados_parcial5_lp<freq>.zip`.
- Com `LOWPASS_HZ = None` (padrão), o comportamento é idêntico ao da v1.
- Resultados do Experimento 2 em `results/exp2_passa_baixa_6khz/`.

## v1-parcial5 — 24/11/2026

- Notebook de viabilidade: download seletivo do FMA e do SONICS, análise exploratória, MFCC e
  *embeddings* PANNs, OC-SVM *vs.* regressão logística (*leave-one-generator-out*), AUC, EER,
  TPR@5%FPR e teste de DeLong.
- Resultados do Experimento 1 em `results/exp1_original/`.
