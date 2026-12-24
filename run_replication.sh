#!/bin/bash
# Replication of the exploration comparison at the headline budget (150k steps):
# brings every scheme to 10 seeds. Seeds already on disk are not re-run
# (main 0-4, the three alternatives 0-2). 26 runs, 6 in parallel.
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

JOBS=""
for S in 5 6 7 8 9; do
JOBS+="--seed $S --tag main
"
done
for S in 3 4 5 6 7 8 9; do
JOBS+="--seed $S --eps-start 0 --eps-min 0 --tag explore_greedy
--seed $S --eps-start 0.1 --eps-min 0.1 --tag explore_eps01
--seed $S --exploration boltzmann --tag explore_boltzmann
"
done

run_one() {
  local TAG SEED
  TAG=$(echo "$1" | sed -E 's/.*--tag ([a-z0-9_]+).*/\1/')
  SEED=$(echo "$1" | sed -E 's/.*--seed ([0-9]+).*/\1/')
  # shellcheck disable=SC2086
  python src/dqn_scratch.py $1 --out-dir results/scratch \
    > "runs_logs/dqn_${TAG}_s${SEED}.log" 2>&1
}

while IFS= read -r line; do
  [ -z "$line" ] && continue
  run_one "$line" &
  while [ "$(jobs -rp | wc -l)" -ge 6 ]; do sleep 5; done
done <<< "$JOBS"
wait
echo "ALL RUNS DONE"
