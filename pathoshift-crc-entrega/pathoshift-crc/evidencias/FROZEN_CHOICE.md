# FROZEN_CHOICE

- Data/hora: 2026-12-06T15:31:10-03:00
- Configuração escolhida: **e3_reinhard_augment**
- Critério: `f1_macro_validation_clean`. C escolhido pelo F1-macro da validação limpa em cada config;
  configuração final = proposta declarada a priori (spec D5). Nenhum resultado de `robustness.csv` foi visto antes deste arquivo.

| config | C | acc (val) | F1-macro (val) | sha256 config | sha256 modelo |
|---|---|---|---|---|---|
| e0_baseline | 1 | 0.9476 | 0.9477 | 786a9036e16f | 6915447fdc32 |
| e1_reinhard | 10 | 0.9284 | 0.9287 | bf30a93965ef | c8302a1d55e7 |
| e2_augment | 10 | 0.9293 | 0.9294 | 0358771072fe | f600c35e2fca |
| e3_reinhard_augment | 10 | 0.9191 | 0.9192 | 84672a901c0e | 70543563b32f |
