#!/usr/bin/env bash
# Usage: bash scripts/run_all.sh [seed]
# Trains all five baselines sequentially (single GPU slot). Edit SEED / add
# --epochs via PYTHON args as needed.
set -euo pipefail
SEED="${1:-0}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for M in dag farnet nfdp anatomic lu_patch_gcn; do
  echo ">>> training ${M} (seed ${SEED})"
  bash "${ROOT}/scripts/train.sh" "${M}" "seed${SEED}" "${SEED}"
done
echo ">>> all done. results under results/<method>/seed${SEED}/final_metrics.json"
