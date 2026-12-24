#!/bin/bash
# Stability study at the 500k budget: does the late collapse of the last network go away
# when we add one stabiliser at a time? 4 variants x 5 seeds, 4 runs in parallel.
# Logs in runs_logs/, results in results/scratch/.
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

JOBS=""
for S in 0 1 2 3 4; do
JOBS+="--seed $S --double --tag s500k_double
--seed $S --grad-clip 10 --tag s500k_clip
--seed $S --lr-final 1e-5 --tag s500k_lrdecay
--seed $S --double --grad-clip 10 --lr-final 1e-5 --tag s500k_all
"
done

run_one() {
  local TAG SEED
  TAG=$(echo "$1" | sed -E 's/.*--tag ([a-z0-9_]+).*/\1/')
  SEED=$(echo "$1" | sed -E 's/.*--seed ([0-9]+).*/\1/')
  # shellcheck disable=SC2086
  python src/dqn_scratch.py $1 --total-steps 500000 --save-model --out-dir results/scratch \
    > "runs_logs/dqn_${TAG}_s${SEED}.log" 2>&1
}

while IFS= read -r line; do
  [ -z "$line" ] && continue
  run_one "$line" &
  # bash 3.2 (macOS) has no `wait -n`; poll the job count instead
  while [ "$(jobs -rp | wc -l)" -ge 4 ]; do sleep 5; done
done <<< "$JOBS"
wait
echo "ALL RUNS DONE"
