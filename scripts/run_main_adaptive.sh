#!/usr/bin/env bash
# Rerun only the adaptive groups (D, E) on the 100 test queries with another BE weight.
# Vanilla, Query+, A, B and C use no CE score and are not affected by the weight.
# Usage: scripts/run_main_adaptive.sh <be_weight> [ce_temperature] [seed]
set -euo pipefail
cd "$(dirname "$0")/.."
W="$1"; T="${2:-5}"; SEED="${3:-45}"
export HF_HUB_OFFLINE=1
exec 9>results/.run_main.lock
flock -n 9 || { echo "another main run is active"; exit 1; }
TAG="w$(printf '%02.0f' "$(echo "$W*100" | bc)")_t$(printf '%g' "$T")"
RUN=(--dataset fiqa --seed "$SEED" --run-name "main_q100_1250x30_${TAG}_seed$SEED")
PY=(.venv/bin/python -u)
for name in D_adaptive E_adaptive_queryplus; do
  echo "=== $name start $(date '+%F %T')"
  experiment=(--experiment "experiments/$name.yaml")
  "${PY[@]}" scripts/run_cem.py "${experiment[@]}" "${RUN[@]}" --num-samples 1250 --iterations 30 --be-weight "$W" --ce-temperature "$T"
  "${PY[@]}" scripts/run_retrieval.py "${experiment[@]}" "${RUN[@]}"
  "${PY[@]}" scripts/run_reranking.py "${experiment[@]}" "${RUN[@]}"
done
"${PY[@]}" scripts/export_ranks.py --dataset fiqa --run-name "main_q100_1250x30_${TAG}_seed$SEED"
"${PY[@]}" scripts/analyze.py "${RUN[@]}"
echo "=== ALL DONE $(date '+%F %T')"
