# PathoShift-CRC

Classificação de tiles H&E colorretais em 9 classes (ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM), comparando um
baseline sem pré-processamento com normalização de cor Reinhard e aumentação de cor e qualidade.
Trabalho experimental, **sem finalidade clínica**.

- Relatório: `report/relatorio.pdf`
- **Pacote completo (fontes LaTeX e figuras em alta resolução):** [GitHub](https://github.com/moraesjorge1/pathoshift-crc) (código) e [release v1.0](https://github.com/moraesjorge1/pathoshift-crc/releases/tag/v1.0) (zip completo)
- Especificação e plano: `spec.md` e `plan.md`
- Predições entregues (configuração E3, congelada a priori): `predictions_validation.csv`, `predictions_robustness.csv`

## Resultado principal

| Config | F1 val | F1 robustez | ΔF1 (p.p.) |
|---|---|---|---|
| E0 baseline | 0,948 | 0,598 | 34,9 |
| E1 Reinhard | 0,929 | 0,589 | 34,0 |
| E2 aumentação | 0,929 | 0,864 | 6,5 |
| **E3 Reinhard + aumentação (entregue)** | 0,919 | 0,861 | **5,9** |

## Requisitos

- Python ≥ 3.11 (desenvolvido em 3.14), Node.js ≥ 18 (avaliador oficial).
- CPU, 4 threads, 8 GiB de RAM, sem GPU. Inferência da E3 sem cache: cerca de 92 s (validação) e 98 s (robustez) num i7-4790.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
export PATHOSHIFT_DATA_ROOT=/caminho/para/PathoShift-CRC-images   # pasta com manifests/ e NCT-CRC-HE-100K-NONORM/
```

## Um comando

```bash
./run_all.sh            # reaproveita outputs/ se existir
./run_all.sh --fresh    # apaga outputs/ e refaz tudo (cerca de 45 min com 4 núcleos)
```

O script verifica os dados, gera a EDA, treina E0–E3, congela a escolha (`outputs/FROZEN_CHOICE.md`), prediz
validação e robustez, copia os CSVs da E3 para a raiz, calcula as métricas, roda a análise de erros, valida os CSVs
com o avaliador oficial e imprime os hashes. Uma reexecução a partir de uma cópia limpa reproduziu os mesmos hashes:

```
b194daa561a8302900fc6a072a24f54bff38005d072add6157bb864833f5fb0d  predictions_validation.csv
7ad9c77c3316d7d69567b1333eae117da4a2d47d5bfc902c1f95c52de6904bf9  predictions_robustness.csv
```

## Passo a passo

```bash
.venv/bin/python scripts/check_data.py                              # integridade dos dados
.venv/bin/python scripts/train.py configs/e3_reinhard_augment.yaml  # treino + escolha de C na validação
.venv/bin/python scripts/select_and_freeze.py                       # congela antes da robustez (uma única vez)
.venv/bin/python scripts/predict.py configs/e3_reinhard_augment.yaml --split validation --out predictions_validation.csv
.venv/bin/python scripts/predict.py configs/e3_reinhard_augment.yaml --split robustness --out predictions_robustness.csv
scripts/evaluate.sh validation predictions_validation.csv
scripts/evaluate.sh robustness predictions_robustness.csv
.venv/bin/pytest -q                                                 # 16 testes
```

## Configuração

- Seed global `20261206`, 4 threads (`configs/common.yaml`).
- Configuração principal: `configs/e3_reinhard_augment.yaml`.
- Critério de seleção, declarado antes de treinar: C pelo F1-macro da validação limpa; E3 declarada proposta a priori.
- Features: estatísticas de cor RGB/HSV/LAB, histograma HSV, LBP e GLCM (133). Classificador: padronização + regressão logística.

## Dados

Os caminhos dos manifestos são relativos a `PATHOSHIFT_DATA_ROOT`.

| Manifesto | Colunas |
|---|---|
| `train.csv`, `validation.csv` | `image_id,image_path,label,split` |
| `labels.csv` | `image_id,label,split` |
| `robustness.csv` | `image_id,source_image_id,source_image_path,label,perturbation,parameters,seed` |

Interpretação das perturbações (a disciplina não define a fórmula de brilho): com x ∈ [0,1],
`y = clip((x − 0.5)·contrast + 0.5 + brightness)`; JPEG via Pillow; desfoque `cv2.GaussianBlur` com borda reflect;
ruído `numpy.random.default_rng(seed)` por canal, em escala 0–255.

## Estrutura

```
configs/      common + E0–E3
src/pathoshift/  data, perturb, preprocess (Reinhard), augment, features, pipeline, model, metrics, viz
scripts/      check_data, eda, train, select_and_freeze, predict, results, error_analysis, time_inference, evaluate.sh
tests/        contrato, sobreposição, determinismo das perturbações, vazamento por ID
report/       relatorio.tex (template SIBGRAPI/IEEEtran), refs.bib, figures/
evidencias/   (só no .zip) FROZEN_CHOICE.md, tabelas de resultado, saídas do avaliador oficial, tempos
etapa1/       código da etapa 1 (interface Tkinter); o Laplaciano foi reaproveitado como medida de foco
```

## Componentes reaproveitados da etapa 1

`etapa1/main.py`: interface Tkinter com desfoque gaussiano e Laplaciano. A variância do Laplaciano é usada como
medida de foco na EDA.

## Entrega

`./make_zip.sh` gera `pathoshift-crc-entrega.zip` com código, README, requirements, PDF, os dois CSVs e as evidências
do protocolo, sem imagens do dataset e sem cache.

O arquivo enviado ao Moodle foi gerado com `./make_zip.sh --slim pathoshift-crc-moodle.zip`: tem o mesmo conteúdo, menos
as fontes LaTeX e as figuras do relatório (`report/*.tex`, `refs.bib`, `IEEEtran.*`, `report/figures/`), que estão no
repositório e no zip da release v1.0 e também são regeneradas por `./run_all.sh`.
