#!/usr/bin/env bash
# Pipeline completo, de ponta a ponta. Uso: PATHOSHIFT_DATA_ROOT=/caminho ./run_all.sh [--fresh]
#   --fresh: apaga outputs/ (cache, modelos, FROZEN_CHOICE) e refaz tudo do zero.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONHASHSEED=0
PY=${PY:-.venv/bin/python}
[[ "${1:-}" == "--fresh" ]] && rm -rf outputs
mkdir -p outputs report/figures
CONFIGS="e0_baseline e1_reinhard e2_augment e3_reinhard_augment"
CHOICE=e3_reinhard_augment

$PY scripts/check_data.py --skip-images
$PY scripts/eda.py
$PY scripts/preview_perturbations.py
for c in $CONFIGS; do $PY scripts/train.py configs/$c.yaml; done          # só treino + validação
$PY scripts/preview_preprocess.py
[[ -f outputs/FROZEN_CHOICE.md ]] || $PY scripts/select_and_freeze.py      # INV-02: congela antes da robustez
for c in $CONFIGS; do
  for s in validation robustness; do $PY scripts/predict.py configs/$c.yaml --split $s; done
done
cp outputs/runs/$CHOICE/predictions_validation.csv outputs/runs/$CHOICE/predictions_robustness.csv .
$PY scripts/results.py
$PY scripts/error_analysis.py
scripts/evaluate.sh validation predictions_validation.csv > /dev/null
scripts/evaluate.sh robustness predictions_robustness.csv > /dev/null
sha256sum predictions_validation.csv predictions_robustness.csv
