#!/usr/bin/env bash
# BE weight x CE temperature grid for D on the 20 dev queries (pilot budget 512 x 15, seed 45).
# w=0.5 with T=1 and T=5 already exist as pilot_seed45_t1 / pilot_seed45_t5 and are not rerun.
# Safe to run again after an interruption: finished queries are skipped.
# Usage: scripts/run_dev_grid.sh            (default grid)
#        WEIGHTS='0.15 0.25 0.3' TEMPS=5 scripts/run_dev_grid.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
exec 9>results/.run_dev_grid.lock
flock -n 9 || { echo "another grid run is active"; exit 1; }
PY=(.venv/bin/python -u)
E=(--experiment experiments/D_adaptive.yaml --dataset fiqa_dev)
for w in ${WEIGHTS:-0.2 0.5 0.8}; do
  for t in ${TEMPS:-1 5 10}; do
    tag="w$(printf '%02.0f' "$(echo "$w*100" | bc)")_t$t"
    if [ "$w" = 0.5 ] && { [ "$t" = 1 ] || [ "$t" = 5 ]; }; then continue; fi
    run="pilot_seed45_$tag"
    echo "=== $run start $(date '+%F %T')"
    "${PY[@]}" scripts/run_cem.py "${E[@]}" --pilot --seed 45 --be-weight "$w" --ce-temperature "$t" --run-name "$run"
    "${PY[@]}" scripts/run_retrieval.py "${E[@]}" --run-name "$run"
    "${PY[@]}" scripts/run_reranking.py "${E[@]}" --run-name "$run"
    "${PY[@]}" scripts/export_ranks.py --dataset fiqa_dev --run-name "$run"
    "${PY[@]}" scripts/analyze.py --dataset fiqa_dev --run-name "$run"
  done
done
echo "=== GRID DONE $(date '+%F %T')"
