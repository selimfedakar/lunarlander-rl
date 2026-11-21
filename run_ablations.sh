#!/usr/bin/env bash
# Run the from-scratch DQN main runs + replay-buffer / target-network ablations.
#
# 14 runs total, 4 in parallel, outputs in results/scratch/, logs in runs_logs/.
# Idempotent: a run whose output JSON already exists is skipped. Uses the repo
# .venv and caffeinate so the machine does not sleep mid-training.
#
#   bash run_ablations.sh
#
# Estimated wall time: ~8-10 min per 150k-step run; 14 runs / 4 lanes ~= 4 waves,
# so roughly 35-50 min total on an M-series laptop.
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

# Re-exec the whole script under caffeinate -i so the machine stays awake for
# the entire training pool. CAFF_WRAPPED guards against infinite re-exec.
if [ -z "${CAFF_WRAPPED:-}" ] && command -v caffeinate >/dev/null 2>&1; then
  export CAFF_WRAPPED=1
  exec caffeinate -i bash "$0" "$@"
fi

PY="$HERE/.venv/bin/python"
OUT="results/scratch"
LOGS="runs_logs"
MAX_PARALLEL=4
mkdir -p "$OUT" "$LOGS"

if [ ! -x "$PY" ]; then
  echo "ERROR: $PY not found. Create the venv first (python3 -m venv .venv)." >&2
  exit 1
fi

# Each job is: "tag seed extra-args..."
JOBS=(
  # MAIN: 5 seeds, default config
  "main 0"
  "main 1"
  "main 2"
  "main 3"
  "main 4"
  # ABLATION-TARGET: no target net + tiny buffer (aggressive combo)
  "notarget_smallbuf 0 --no-target --buffer-size 2000"
  "notarget_smallbuf 1 --no-target --buffer-size 2000"
  "notarget_smallbuf 2 --no-target --buffer-size 2000"
  # ABLATION-BUFFER: small buffers, target net intact
  "buf2k 0 --buffer-size 2000"
  "buf2k 1 --buffer-size 2000"
  "buf2k 2 --buffer-size 2000"
  "buf500 0 --buffer-size 500"
  "buf500 1 --buffer-size 500"
  "buf500 2 --buffer-size 500"
)

run_one() {
  local line="$1"
  # shellcheck disable=SC2206
  local parts=($line)
  local tag="${parts[0]}"
  local seed="${parts[1]}"
  local extra="${parts[@]:2}"
  local out="$OUT/dqn_${tag}_s${seed}.json"
  if [ -f "$out" ]; then
    echo "SKIP (exists) $out"
    return 0
  fi
  echo "START $out"
  # shellcheck disable=SC2086
  "$PY" src/dqn_scratch.py --seed "$seed" --total-steps 150000 \
      --tag "$tag" --out-dir "$OUT" --save-model $extra \
      > "$LOGS/dqn_${tag}_s${seed}.log" 2>&1
  echo "DONE  $out"
}

# ---- simple job pool: keep at most MAX_PARALLEL background jobs alive ----
run_all() {
  for job in "${JOBS[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_PARALLEL" ]; do
      wait -n 2>/dev/null || sleep 2
    done
    run_one "$job" &
  done
  wait
}

run_all

# ---- summary ----
echo "===================="
done_n=0
for job in "${JOBS[@]}"; do
  parts=($job); out="$OUT/dqn_${parts[0]}_s${parts[1]}.json"
  if [ -f "$out" ]; then
    done_n=$((done_n + 1))
    mean=$("$PY" -c "import json;print(f\"{json.load(open('$out'))['final_mean']:.1f}\")" 2>/dev/null)
    echo "  $(basename "$out"): final_mean=${mean}"
  else
    echo "  MISSING $out"
  fi
done
echo "${done_n}/${#JOBS[@]} runs present in $OUT"
echo "DONE"
