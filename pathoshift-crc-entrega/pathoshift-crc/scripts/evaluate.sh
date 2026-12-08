#!/usr/bin/env bash
# Uso: scripts/evaluate.sh <validation|robustness> <predictions.csv>
set -euo pipefail
ROOT="${PATHOSHIFT_DATA_ROOT:-/home/moraesjorge/Downloads/PathoShift-CRC-images}"
mkdir -p outputs/eval
node "$ROOT/evaluate_pathoshift_crc.mjs" --manifest "$ROOT/manifests/$1.csv" \
  --predictions "$2" --output "outputs/eval/metrics_$1.json"
