# Histórico de versões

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
