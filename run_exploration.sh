#!/bin/bash
# Exploration + reward-design ablation matrix (Baris'in 02-12 istegi + README "Reward design" bolumu)
# 13 kosu, 4 paralel; her kosu ~9 dk tek cekirdek. Loglar runs_logs/ altinda.
set -e
cd /Users/selimfedakar/bau_2026_2027_guz/CMP4501/lunarlander-rl
source .venv/bin/activate

JOBS=$(cat <<'EOF'
--seed 0 --eps-start 0 --eps-min 0 --tag explore_greedy
--seed 1 --eps-start 0 --eps-min 0 --tag explore_greedy
--seed 2 --eps-start 0 --eps-min 0 --tag explore_greedy
--seed 0 --eps-start 0.1 --eps-min 0.1 --tag explore_eps01
--seed 1 --eps-start 0.1 --eps-min 0.1 --tag explore_eps01
--seed 2 --eps-start 0.1 --eps-min 0.1 --tag explore_eps01
--seed 0 --exploration boltzmann --tag explore_boltzmann
--seed 1 --exploration boltzmann --tag explore_boltzmann
--seed 2 --exploration boltzmann --tag explore_boltzmann
--seed 0 --no-fuel-cost --save-model --tag reward_nofuel
--seed 1 --no-fuel-cost --tag reward_nofuel
--seed 2 --no-fuel-cost --tag reward_nofuel
--seed 0 --checkpoint-steps 15000,60000 --save-model --tag stages
EOF
)

run_one() {
  local TAG SEED
  TAG=$(echo "$1" | sed -E 's/.*--tag ([a-z0-9_]+).*/\1/')
  SEED=$(echo "$1" | sed -E 's/.*--seed ([0-9]+).*/\1/')
  # shellcheck disable=SC2086
  python src/dqn_scratch.py $1 --out-dir results/scratch > "runs_logs/dqn_${TAG}_s${SEED}.log" 2>&1
}

while IFS= read -r line; do
  [ -z "$line" ] && continue
  run_one "$line" &
  # bash 3.2 (macOS) has no `wait -n`; poll the job count instead
  while [ "$(jobs -rp | wc -l)" -ge 4 ]; do sleep 5; done
done <<< "$JOBS"
wait
echo "ALL RUNS DONE"
ls -la results/scratch/dqn_explore_* results/scratch/dqn_reward_* results/scratch/dqn_stages_* 2>/dev/null
