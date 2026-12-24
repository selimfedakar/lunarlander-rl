#!/bin/bash
# The exploration comparison repeated on the stabilised learner (500k steps, Double DQN
# target + gradient clipping + learning-rate decay). The decaying-epsilon arm is the
# s500k_all group from run_stability.sh. 15 runs, 5 in parallel.
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
STAB="--double --grad-clip 10 --lr-final 1e-5 --total-steps 500000"

JOBS=""
for S in 0 1 2 3 4; do
JOBS+="--seed $S --eps-start 0 --eps-min 0 --tag sx_greedy
--seed $S --eps-start 0.1 --eps-min 0.1 --tag sx_eps01
--seed $S --exploration boltzmann --tag sx_boltzmann
"
done

run_one() {
  local TAG SEED
  TAG=$(echo "$1" | sed -E 's/.*--tag ([a-z0-9_]+).*/\1/')
  SEED=$(echo "$1" | sed -E 's/.*--seed ([0-9]+).*/\1/')
  # shellcheck disable=SC2086
  python src/dqn_scratch.py $1 $STAB --out-dir results/scratch \
    > "runs_logs/dqn_${TAG}_s${SEED}.log" 2>&1
}

while IFS= read -r line; do
  [ -z "$line" ] && continue
  run_one "$line" &
  while [ "$(jobs -rp | wc -l)" -ge 5 ]; do sleep 5; done
done <<< "$JOBS"
wait
echo "ALL RUNS DONE"
