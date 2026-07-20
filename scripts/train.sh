#!/usr/bin/env bash
# Usage: bash scripts/train.sh <method> <run_name> <seed> [extra args...]
#   method   = dag | farnet | nfdp | anatomic | lu_patch_gcn
set -euo pipefail
METHOD="${1:?method}"; RUN="${2:-seed0}"; SEED="${3:-0}"; shift $(( $# < 3 ? $# : 3 )) || true
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
"$PY" -m "methods.${METHOD}.train" \
  --config "configs/${METHOD}.json" \
  --run-dir "results/${METHOD}/${RUN}" \
  --seed "${SEED}" "$@"
