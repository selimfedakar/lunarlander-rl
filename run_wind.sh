#!/bin/bash
# Three attempts at training in wind (--train-wind draws each training episode's wind
# power from 0, 5, 10, 15, 20; turbulence = wind / 10). 15 runs, 5 in parallel.
#   wind500k   : from scratch, baseline settings
#   wind_s500k : from scratch, with the three stabilisers
#   wind_ft    : the stabilised still-air agent (s500k_all, same seed) fine-tuned for 150k steps
# wind_ft needs results/scratch/dqn_s500k_all_s<seed>_model.pt (run_stability.sh).
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

JOBS=""
for S in 0 1 2 3 4; do
JOBS+="--seed $S --total-steps 500000 --train-wind --tag wind500k
--seed $S --total-steps 500000 --train-wind --double --grad-clip 10 --lr-final 1e-5 --tag wind_s500k
--seed $S --total-steps 150000 --init-from results/scratch/dqn_s500k_all_s${S}_model.pt --train-wind --double --grad-clip 10 --lr 1e-4 --lr-final 1e-5 --eps-start 0.1 --eps-min 0.05 --tag wind_ft
"
done

run_one() {
  local TAG SEED
  TAG=$(echo "$1" | sed -E 's/.*--tag ([a-z0-9_]+).*/\1/')
  SEED=$(echo "$1" | sed -E 's/.*--seed ([0-9]+).*/\1/')
  # shellcheck disable=SC2086
  python src/dqn_scratch.py $1 --save-model --out-dir results/scratch \
    > "runs_logs/dqn_${TAG}_s${SEED}.log" 2>&1
}

while IFS= read -r line; do
  [ -z "$line" ] && continue
  run_one "$line" &
  while [ "$(jobs -rp | wc -l)" -ge 5 ]; do sleep 5; done
done <<< "$JOBS"
wait
echo "ALL RUNS DONE"
