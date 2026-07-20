#!/usr/bin/env bash
# Usage: bash scripts/eval.sh <method> <run_name> [extra args...]
set -euo pipefail
METHOD="${1:?method}"; RUN="${2:-seed0}"; shift $(( $# < 2 ? $# : 2 )) || true
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
"$PY" -m "methods.${METHOD}.eval" --run-dir "results/${METHOD}/${RUN}" "$@"
