#!/usr/bin/env bash
# Main run: 100 queries, 1250 samples x 30 iterations, CE temperature 5.
# Safe to run again after an interruption: finished queries are skipped.
# Usage: scripts/run_main.sh [seed]
set -euo pipefail
cd "$(dirname "$0")/.."
SEED="${1:-45}"
export HF_HUB_OFFLINE=1
exec 9>results/.run_main.lock
flock -n 9 || { echo "another main run is active"; exit 1; }
RUN=(--dataset fiqa --seed "$SEED" --run-name "main_q100_1250x30_t5_seed$SEED")
PY=(.venv/bin/python -u)
for name in baseline_vanilla baseline_queryplus A_be_only B_cem_rerank C_cem_queryplus D_adaptive E_adaptive_queryplus; do
  echo "=== $name start $(date '+%F %T')"
  experiment=(--experiment "experiments/$name.yaml")
  extra=(--num-samples 1250 --iterations 30)
  case "$name" in D_*|E_*) extra+=(--ce-temperature 5);; esac
  "${PY[@]}" scripts/run_cem.py "${experiment[@]}" "${RUN[@]}" "${extra[@]}"
  "${PY[@]}" scripts/run_retrieval.py "${experiment[@]}" "${RUN[@]}"
  "${PY[@]}" scripts/run_reranking.py "${experiment[@]}" "${RUN[@]}"
  "${PY[@]}" scripts/analyze.py "${RUN[@]}"
done
echo "=== ALL DONE $(date '+%F %T')"
