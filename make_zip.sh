#!/usr/bin/env bash
# T19: monta o .zip de entrega. Uso: ./make_zip.sh [--slim] [nome.zip]
# Inclui código, README, requirements, PDF, os dois CSVs e evidências do protocolo. Sem imagens do dataset, sem cache.
set -euo pipefail
cd "$(dirname "$0")"
SLIM=0; [[ "${1:-}" == "--slim" ]] && { SLIM=1; shift; }
OUT=$(realpath -m "${1:-pathoshift-crc-entrega.zip}")
[[ -f report/relatorio.pdf ]] || { echo "ERRO: falta report/relatorio.pdf (compile o relatório antes)"; exit 1; }
for f in predictions_validation.csv predictions_robustness.csv outputs/FROZEN_CHOICE.md; do
  [[ -f $f ]] || { echo "ERRO: falta $f"; exit 1; }
done
STAGE=$(mktemp -d)/pathoshift-crc
mkdir -p "$STAGE/evidencias"
cp -r README.md requirements.txt run_all.sh make_zip.sh spec.md plan.md configs src scripts tests etapa1 \
      predictions_validation.csv predictions_robustness.csv "$STAGE/"
mkdir -p "$STAGE/report" && cp report/relatorio.pdf "$STAGE/report/"
# --slim (Moodle): só o PDF; fontes LaTeX e figuras ficam no pacote completo (link no README)
(( SLIM )) || cp -r report/relatorio.tex report/refs.bib report/IEEEtran.* report/figures "$STAGE/report/"
cp outputs/FROZEN_CHOICE.md outputs/results_table.csv outputs/results_per_class.csv outputs/error_summary.json \
   outputs/timings_inference.json outputs/eda_summary.json outputs/reinhard_target.json "$STAGE/evidencias/"
cp -r outputs/eval "$STAGE/evidencias/avaliador_oficial"
for r in outputs/runs/*/; do n=$(basename "$r"); mkdir -p "$STAGE/evidencias/runs/$n"
  cp "$r"/{config.json,metrics_val.json,timings.json,env.txt} "$STAGE/evidencias/runs/$n/"; done
find "$STAGE" \( -name __pycache__ -o -name '*.pyc' -o -name .pytest_cache \) -prune -exec rm -rf {} +
rm -f "$OUT"
python3 -c "import shutil,sys; shutil.make_archive(sys.argv[1][:-4], 'zip', sys.argv[2], 'pathoshift-crc')" "$OUT" "$(dirname "$STAGE")"
echo "gerado: $OUT ($(du -h "$OUT" | cut -f1))"
[[ -s "$OUT" ]] || { echo "ERRO: zip não gerado"; exit 1; }
N=$(unzip -l "$OUT" | grep -ciE "\.(tif|tiff)$" || true); echo "TIFFs no zip: $N"; [[ $N == 0 ]]
