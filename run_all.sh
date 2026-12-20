#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
DATA_ROOT="${1:?Usage: run_all.sh /path/to/AI组最终考核 [--with-test-labels]}"
WITH_LABELS="${2:-}"
PYTHON="${PYTHON:-python}"

$PYTHON -m src.audit_data --data-root "$DATA_ROOT" --output-dir results
$PYTHON -m src.prepare_data --data-root "$DATA_ROOT" --splits-dir splits --seed 42
for SEED in 42 1 2; do
  $PYTHON -m src.train_baseline --config configs/baseline_resnet18.yaml \
    --data-root "$DATA_ROOT" --splits-dir splits --seed "$SEED"
done
$PYTHON -m src.analyze_baseline --logs-dir logs --output-dir results
FINAL_ARGS=()
if [[ "$WITH_LABELS" == "--with-test-labels" ]]; then
  FINAL_ARGS+=(--with-labels)
fi
$PYTHON -m src.final_eval --checkpoint ckpt/resnet18_seed42_best.pt \
  --data-root "$DATA_ROOT" --splits-dir splits --config configs/baseline_resnet18.yaml \
  --output-dir results "${FINAL_ARGS[@]}"
