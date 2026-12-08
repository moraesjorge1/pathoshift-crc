# PLAN — PathoShift-CRC

| Campo | Valor |
|---|---|
| Spec de referência | `spec.md` v1.0 |
| Prazo | Entrega em **07/12/2026, 23h59**. Meta interna: **22h** (2 h de folga) |
| Tempo disponível | ~47 h a partir de 06/12, 01h |
| Princípio | **Primeiro garantir uma entrega mínima válida, depois melhorar.** |

---

## 0. Resumo da abordagem

1. **Baseline clássico:** features de cor (RGB/HSV/LAB) e de textura (LBP + GLCM) → `StandardScaler` → Regressão Logística multinomial. É rápido em CPU, explicável na defesa e sensível a cor e desfoque, então dá espaço para a proposta mostrar efeito.
2. **Proposta:** (a) normalização Reinhard em LAB com máscara de tecido e (b) aumentação de cor e qualidade no treino. A ablação 2×2 sai de graça: nenhuma, só (a), só (b), (a)+(b).
3. **Seleção na validação** com critério declarado → **congelamento** → uma única rodada em `robustness.csv`.
4. **Trilha opcional** (só se sobrar tempo): trocar o extrator por embeddings congelados de ResNet18 ImageNet, rodando localmente em CPU, mantendo o mesmo protocolo.

## 1. Stack técnica

| Item | Escolha |
|---|---|
| Linguagem | Python 3.11 |
| Imagem | `tifffile` ou `Pillow` (leitura), `scikit-image` (LAB/HSV/HED, LBP, GLCM), `opencv-python-headless` (blur, JPEG, Laplaciano) |
| ML | `scikit-learn` (scaler, LogisticRegression, métricas, calibração) |
| Dados e config | `numpy`, `pandas`, `pyyaml`, `joblib` (paralelismo e cache) |
| Figuras | `matplotlib` |
| Testes | `pytest` |
| Avaliador | Node ≥ 18 para `evaluate_pathoshift_crc.mjs` |
| Opcional | `torch` + `torchvision` CPU (trilha ResNet18) |

`requirements.txt` com versões fixadas (`pip freeze` filtrado no fim).

## 2. Estrutura do repositório

```
pathoshift-crc/
├── README.md
├── requirements.txt
├── run_all.sh                 # pipeline completo, de ponta a ponta
├── configs/
│   ├── e0_baseline.yaml
│   ├── e1_reinhard.yaml
│   ├── e2_augment.yaml
│   ├── e3_reinhard_augment.yaml
│   └── common.yaml            # seed, data_root, classes, threads
├── src/pathoshift/
│   ├── data.py                # manifestos, leitura TIFF, checagens de integridade
│   ├── perturb.py             # aplica robustness.csv deterministicamente
│   ├── preprocess.py          # máscara de tecido, Reinhard LAB
│   ├── augment.py             # aumentações de cor e qualidade (treino)
│   ├── features.py            # cor + LBP + GLCM
│   ├── model.py               # pipeline sklearn, fit/predict_proba, save/load
│   ├── predict.py             # gera CSVs no contrato
│   ├── metrics.py             # F1 macro/por classe, ΔF1, por perturbação, ECE
│   └── viz.py                 # grades de exemplos, matrizes, pares limpo/perturbado
├── scripts/
│   ├── check_data.py          # FR-02, FR-03
│   ├── eda.py                 # FR-05–07
│   ├── preview_perturbations.py  # FR-09
│   ├── train.py               # treina uma config, salva modelo + métricas de validação
│   ├── select_and_freeze.py   # aplica o critério, escreve FROZEN_CHOICE.md
│   ├── predict.py             # --split validation|robustness
│   ├── evaluate.sh            # chama o avaliador oficial e salva a saída
│   └── error_analysis.py      # FR-21–23
├── tests/
│   ├── test_contract.py       # formato dos CSVs
│   ├── test_no_id_leak.py     # INV-03
│   ├── test_perturb_determinism.py
│   └── test_no_overlap.py
├── outputs/                   # (gitignored) runs/, cache/, figures/, FROZEN_CHOICE.md
├── predictions_validation.csv
├── predictions_robustness.csv
└── report/
    ├── relatorio.pdf
    └── figures/
```

## 3. Fluxo do pipeline

```
manifestos ──► data.load(path) ──► [pixels apenas]
                                       │
              treino: ─► preprocess? ─► augment? (K cópias) ─► features ─► scaler+LogReg ─► modelo.joblib
                                       │
         validação: ─► preprocess? ─────────────────────────► features ─► predict_proba ─► predictions_validation.csv
                                       │
  validação + perturb(robustness.csv) ─► preprocess? ─────────► features ─► predict_proba ─► predictions_robustness.csv
```

`preprocess?` e `augment?` são ligados e desligados por config. Todo o resto é idêntico entre os experimentos (INV-05).

## 4. Decisões técnicas

### 4.1 Carregamento e integridade
- `data.py` devolve `(array_uint8_HxWx3, label)` para treino e validação e **só o array** para inferência. O `image_id` fica num DataFrame à parte, usado só para escrever o CSV (INV-03).
- `check_data.py`: contagens, balanceamento, arquivos que abrem, shape 224×224×3, interseção treino∩validação vazia, IDs de robustez ⊂ validação.

### 4.2 Perturbações (`perturb.py`)
- **Primeiro passo:** abrir `robustness.csv` e mapear as colunas. Escrever um adaptador por tipo:
  - cor/brilho: fator(es) de brilho, contraste ou saturação, ou deslocamento de matiz, conforme as colunas;
  - JPEG: `cv2.imencode('.jpg', quality=q)` → `imdecode`;
  - desfoque: `cv2.GaussianBlur(ksize=0, sigma=σ)`;
  - ruído: `rng = np.random.default_rng(seed)`, `x + rng.normal(0, σ)`, clip em [0, 255].
- Cada linha usa **sua** seed. Teste: duas chamadas dão o mesmo resultado (`test_perturb_determinism.py`).
- Se a semântica de um parâmetro for ambígua, escolher a leitura mais literal, registrar no README e no relatório e mostrar na grade visual.

### 4.3 Features do baseline (`features.py`)
| Grupo | Detalhe | Dimensão aprox. |
|---|---|---|
| Cor | média, desvio, p10/p50/p90 por canal em RGB, HSV e LAB | 45 |
| Histogramas | 16 bins por canal HSV | 48 |
| Textura LBP | uniforme, (P=8, R=1) e (P=16, R=2), em cinza | 10 + 18 |
| Textura GLCM | contraste, homogeneidade, energia, correlação; d ∈ {1, 3}; 4 ângulos (média) | 8 |

- Paralelizar com `joblib` (4 jobs). Cache em `outputs/cache/<hash_da_config>_<split>.npy`.
- Estimativa: ~20–40 ms por imagem → 9.000 imagens em ~2–4 min com 4 núcleos.

### 4.4 Classificador (`model.py`)
- `Pipeline([StandardScaler(), LogisticRegression(max_iter=3000, multinomial)])`.
- Busca de `C ∈ {0.01, 0.1, 1, 10}` na **validação** (sem CV no treino, pela simplicidade e pelo prazo).
- `confidence = max(predict_proba)`.
- Seed global: `42` (numpy, random, sklearn `random_state`).

### 4.5 Proposta
**(a) Reinhard em LAB com máscara de tecido (`preprocess.py`)**
- Máscara de tecido: pixel é fundo se `L > 220/255·100` **e** saturação baixa (limiar fixo, justificado pela EDA).
- Estatísticas-alvo (média e desvio por canal LAB) = média das estatísticas **dos pixels de tecido do treino** (INV-04).
- Para cada imagem: padronizar os canais LAB pelos pixels de tecido dela e reescalar para o alvo. Se a fração de tecido for menor que 5% (ex.: BACK, ADI), aplicar só no que existe ou pular, a decidir pela EDA e documentar.
- Aplicada igualmente em treino, validação e robustez.

**(b) Aumentação de cor e qualidade (`augment.py`)**, só no treino, K = 2 cópias por imagem (≈ 27 mil amostras no total):
| Operação | Faixa (definida a priori) | Probabilidade |
|---|---|---|
| Jitter HED | escala ∈ [0.95, 1.05], deslocamento ∈ [−0.01, 0.01], só canais H e E (ajustado em 06/12 de ±0.03 por inspeção visual do treino, antes de qualquer robustez) | 0.8 |
| Brilho/contraste | fatores ∈ [0.8, 1.2] | 0.5 |
| Desfoque gaussiano | σ ∈ [0.5, 1.5] | 0.3 |
| Ruído gaussiano | σ ∈ [2, 10] (escala 0–255) | 0.3 |
| JPEG | qualidade ∈ [40, 90] | 0.3 |

- As faixas vêm de valores usuais da literatura de histopatologia, **não** de `robustness.csv`. Isso é declarado no relatório.
- RNG com seed derivada de `(seed_global, índice_da_imagem, k)`, para ser reprodutível.

### 4.6 Matriz de experimentos

| ID | Normalização Reinhard | Aumentação | Papel |
|---|---|---|---|
| E0 | – | – | **Baseline** |
| E1 | ✓ | – | Ablação: só normalização |
| E2 | – | ✓ | Ablação: só aumentação |
| E3 | ✓ | ✓ | **Proposta completa** |
| E4 (opcional) | – / ✓ | – / ✓ | Mesmo 2×2 com embeddings ResNet18 no lugar das features clássicas |

Ablação extra barata (se sobrar tempo): só features de cor × só textura × ambas, no E0.

### 4.7 Seleção e congelamento (INV-02)
- **Critério declarado antes de rodar** e escrito em `configs/common.yaml`:
  `score = média(F1-macro validação limpa, F1-macro validação-sintética)`.
  - "Validação-sintética" = as 2.250 imagens de validação passadas por `augment.py` com uma **seed diferente** (ex.: 2026), sem usar `robustness.csv`.
  - Limitação a declarar: esse critério favorece a aumentação, porque é da mesma família.
  - **DECIDIDO (spec D5):** usar a alternativa simples: F1-macro da validação limpa para escolher C, com E3 declarada proposta a priori. A validação sintética vira só uma métrica secundária, se houver tempo.
- `select_and_freeze.py` grava `outputs/FROZEN_CHOICE.md` com config escolhida, scores de todas as configs, critério, data/hora e hash da config.
- **Só depois** disso: rodar `predict.py --split robustness` para **todas** as configs, para a tabela comparativa (relatar ≠ selecionar). O CSV entregue é o da escolhida.

### 4.8 Métricas (`metrics.py`)
- Acurácia, F1-macro, F1 por classe, precisão e revocação por classe, matriz de confusão (absoluta e normalizada).
- ΔF1 = F1(val) − F1(rob) por config.
- F1-macro por tipo de perturbação (usar a coluna de tipo de `robustness.csv` **depois** do congelamento).
- Opcional: ECE com 10 bins + diagrama de confiabilidade.
- Conferência: o F1-macro e a acurácia locais devem bater com o avaliador oficial até a 3ª casa.

### 4.9 Análise de erros (`error_analysis.py`)
- Grade 9 classes × (3 acertos de alta confiança + 3 erros de alta confiança), validação.
- Pares limpo→perturbado onde a predição muda, 2 por tipo de perturbação, para baseline e proposta lado a lado.
- Top-3 pares de confusão, com hipótese visual (ex.: STR↔MUS: ambos fibrosos e rosados; DEB↔TUM: núcleos densos).

### 4.10 Reprodutibilidade
- Cada `train.py` salva em `outputs/runs/<id>/` o `config.yaml`, `model.joblib`, `metrics_val.json`, `timings.json` (treino, extração de features, inferência) e `env.txt` (versões, CPU, threads).
- `run_all.sh` define `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4` e `PYTHONHASHSEED=0`.
- Medir a inferência com `/usr/bin/time -v` (tempo e pico de RAM) e registrar no relatório.

## 5. Exemplo de config

```yaml
# configs/e3_reinhard_augment.yaml
extends: common.yaml
name: e3_reinhard_augment
preprocess:
  reinhard: {enabled: true, tissue_L_thresh: 85, tissue_sat_thresh: 0.08, min_tissue_frac: 0.05}
augment:
  enabled: true
  copies: 2
  hed_jitter: {p: 0.8, scale: [0.95, 1.05], shift: [-0.03, 0.03]}
  brightness_contrast: {p: 0.5, range: [0.8, 1.2]}
  blur: {p: 0.3, sigma: [0.5, 1.5]}
  noise: {p: 0.3, sigma: [2, 10]}
  jpeg: {p: 0.3, quality: [40, 90]}
features: {color_stats: true, hsv_hist_bins: 16, lbp: [[8,1],[16,2]], glcm: {distances: [1,3]}}
model: {type: logreg, C_grid: [0.01, 0.1, 1, 10]}
```

## 6. Tarefas

Legenda: **P0** = entrega mínima (sem isso a nota despenca), **P1** = esperado pela rubrica, **P2** = desejável/opcional.

| ID | Tarefa | Prio | Depende | Estim. | Pronto quando |
|---|---|---|---|---|---|
| T01 | Repo, venv, `requirements.txt`, Node, estrutura de pastas | P0 | – | 0,5 h | `pytest` roda vazio; `node evaluate… --help` funciona |
| T02 | Inspecionar manifestos e avaliador; preencher os [VERIFICAR] da spec | P0 | T01 | 0,5 h | Colunas documentadas no README |
| T03 | `data.py` + `check_data.py` + `test_no_overlap.py` | P0 | T02 | 1 h | Todas as checagens de FR-02/03 passam |
| T04 | `features.py` (cor + LBP + GLCM) com cache | P0 | T03 | 1,5 h | Matriz de features do treino gerada em < 5 min |
| T05 | `model.py` + `train.py` E0 + busca de C na validação | P0 | T04 | 1 h | `metrics_val.json` do E0 existe |
| T06 | `predict.py` validação + `test_contract.py` + `evaluate.sh` | P0 | T05 | 1 h | **M1:** avaliador aceita `predictions_validation.csv` |
| T07 | `perturb.py` + `test_perturb_determinism.py` + `preview_perturbations.py` | P0 | T02 | 2 h | Grade visual conferida pelo grupo; teste passa |
| T08 | `predict.py --split robustness` (E0) | P0 | T06, T07 | 0,5 h | **M2:** avaliador aceita os 2 CSVs → entrega mínima garantida |
| T09 | `test_no_id_leak.py` (IDs embaralhados → mesmas predições) | P0 | T06 | 0,5 h | Teste passa |
| T10 | `eda.py`: distribuição, exemplos, cor, foco, fundo | P1 | T03 | 1,5 h | 3–4 figuras em `report/figures/` |
| T11 | `preprocess.py` Reinhard + máscara (E1) | P1 | T05, T10 | 1,5 h | Grade antes/depois; `metrics_val` do E1 |
| T12 | `augment.py` (E2) e combinação (E3) | P1 | T05 | 2 h | `metrics_val` do E2 e do E3 |
| T13 | Validação-sintética + `select_and_freeze.py` | P1 | T11, T12 | 1 h | **M3:** `FROZEN_CHOICE.md` gravado |
| T14 | Robustez para E0–E3 + métricas por tipo de perturbação + ΔF1 | P1 | T13 | 1 h | Tabela final de resultados |
| T15 | `error_analysis.py` + matrizes de confusão | P1 | T14 | 2 h | Figuras de acertos/erros e pares limpo/perturbado |
| T16 | Medir tempos e RAM com 4 threads; preencher `timings` | P1 | T14 | 0,5 h | Inferência ≤ 10 min por manifesto, registrada |
| T17 | README final + `run_all.sh` + teste em clone limpo | P0 | T14 | 1,5 h | Outro integrante reproduz do zero e os CSVs batem (hash) |
| T18 | Relatório (≤ 6 páginas) | P0 | T14, T15 | 4 h | PDF revisado por todos |
| T19 | Montar o `.zip` e conferir o checklist da §11 | P0 | T17, T18 | 0,5 h | **M4:** enviado no Moodle |
| T20 | Slides + ensaio (cada um explica sua parte) | P1 | T19 | 2 h | Ensaio cronometrado feito |
| T21 | Trilha E4 (ResNet18 congelada) | P2 | T13 | 2–3 h | Só se M3 sair antes das 06h de segunda |
| T22 | ECE / diagrama de confiabilidade | P2 | T14 | 0,5 h | Figura no apêndice |

## 7. Cronograma sugerido (ajuste ao horário do grupo)

| Quando | Bloco | Tarefas | Marco |
|---|---|---|---|
| **Dom 06**, 09h–12h | Setup, dados, perturbações (em paralelo) | T01–T03, T07 | – |
| Dom 06, 12h–17h | Baseline de ponta a ponta | T04–T06, T08, T09 | **M1, M2: entrega mínima garantida** |
| Dom 06, 17h–23h | EDA + proposta + ablação | T10–T12 | – |
| **Seg 07**, 08h–10h | Seleção, congelamento, robustez | T13, T14, T16 | **M3** |
| Seg 07, 10h–13h | Análise de erros + reprodução limpa (em paralelo) | T15, T17 | – |
| Seg 07, 13h–19h | Relatório | T18 | – |
| Seg 07, 19h–21h | Revisão, PDF, zip | T19 | – |
| Seg 07, **até 22h** | **Enviar no Moodle** (folga de 2 h) | – | **M4** |
| Seg 07 noite / Ter 08 manhã | Slides e ensaio | T20 | – |

## 8. Divisão sugerida (grupo de 3; adapte). **Não se aplica: trabalho individual (spec D8)**

| Pessoa | Responsabilidade principal | Explica na defesa |
|---|---|---|
| A | Dados, integridade, perturbações, testes (T02, T03, T07, T09, T17) | Protocolo, vazamento, como a robustez foi aplicada |
| B | Features, modelo, proposta, seleção (T04–T06, T11–T14) | Escolhas de processamento, ablação, por que a proposta funcionou ou não |
| C | EDA, análise de erros, métricas, relatório (T10, T15, T16, T18) | Métricas, ΔF1, exemplos de erro, limitações |

Todos revisam o relatório e ensaiam respostas fora da própria área: a pergunta individual pode ser sobre qualquer parte.

## 9. Esqueleto do relatório (≤ 6 páginas)

| Seção | Páginas | Conteúdo-chave |
|---|---|---|
| 1. Objetivo, pergunta e hipótese | 0,3 | Q, H1/H0, métrica primária |
| 2. Dados e partições | 0,5 | Manifestos, balanceamento, EDA (1 figura), **sem split por paciente** |
| 3. Pré-processamento e proposta | 1,0 | Reinhard + máscara, aumentação, justificativa ligada à EDA, figura antes/depois |
| 4. Baseline e protocolo | 0,6 | Features, LogReg, seleção na validação, congelamento, seeds, hardware |
| 5. Resultados | 1,2 | Tabela E0–E3 (val, rob, ΔF1), F1 por classe, F1 por perturbação, matriz de confusão |
| 6. Análise de erros | 1,0 | Grade de erros, pares limpo/perturbado, confusões principais |
| 7. Limitações e ética | 0,5 | Paciente, domínio, perturbações sintéticas, não clínico |
| 7.1 Componentes reaproveitados da etapa 1 | 0,2 | O que veio, o que mudou |
| 8. AI-Assisted Engineering | 0,4 | Ferramentas usadas, para quê, como verificamos (testes, avaliador oficial, revisão manual) |
| Referências + apêndice técnico | – | CITATION.md, bibliotecas, comandos, tempos, configs |

## 10. Contingências (o que cortar se atrasar)

| Se… | Então… |
|---|---|
| M2 não sair até dom 20h | Parar tudo e fechar o baseline; a proposta vira só o E1 (Reinhard) |
| A extração com aumentação ficar lenta | K = 1 cópia, ou subamostrar 50% do treino para as cópias aumentadas |
| A semântica de `robustness.csv` ficar ambígua | Implementar a leitura literal, documentar e seguir (não travar o cronograma) |
| A proposta piorar o resultado | Manter: é resultado negativo válido. Explicar com F1 por classe e por perturbação |
| Faltar tempo para o relatório | Cortar E4, ECE e a ablação extra; nunca cortar ΔF1, matriz de confusão nem análise de erros |

## 11. Checklist final de submissão

- [ ] `.zip` com: código, `README.md`, `requirements.txt`, `report/relatorio.pdf`, `predictions_validation.csv`, `predictions_robustness.csv`
- [ ] Sem imagens do dataset; sem arquivo acima de 500 MiB (`du -sh`)
- [ ] Os dois CSVs passam no avaliador oficial (saída salva)
- [ ] `FROZEN_CHOICE.md` com data anterior à primeira execução de robustez
- [ ] Testes passando: contrato, vazamento de ID, determinismo, sobreposição
- [ ] README: dependências, comando único, seed, config principal, tempos e hardware
- [ ] PDF ≤ 6 páginas, com seções "Componentes reaproveitados da etapa 1" e "AI-Assisted Engineering"
- [ ] Nenhuma alegação clínica no texto
- [ ] Enviado até 22h de 07/12
