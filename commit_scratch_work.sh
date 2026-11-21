#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------------------------
# commit_scratch_work.sh
# Stage the from-scratch DQN contribution (code, ablation runs, figures,
# presentation base + results summary), commit, and push.
#
# Run this YOURSELF. It only touches git add / commit / push — no history
# rewriting, no force, no destructive operations.
#
# Scope added (explicit paths only — runs_logs/ is intentionally EXCLUDED):
#   src/dqn_scratch.py          from-scratch (library-free) DQN agent
#   src/analyze_scratch.py      figures + summary tables for the scratch runs
#   run_ablations.sh            driver for the 14 scratch runs
#   results/scratch/*.json      14 run logs (metrics/curves)
#   results/scratch/*_model.pt  14 trained nets (total ~3.8 MB, well under 50 MB)
#   results/summary_scratch.json aggregated summary (written by analyze_scratch.py)
#   figures/scratch/            scratch_curves / ablation_* (PNG + PDF)
#   docs/SUNUM_TABAN.md         presentation base (placeholders now filled)
#   docs/SONUC_OZETI.md         results summary (matrix, tables, honesty notes)
#
# NOTE on the .pt models: all 14 are tiny (~280 KB each, ~3.8 MB total), so they
# are committed. If that ever grows past ~50 MB, keep only the 5 main-seed
# models and add results/scratch/dqn_{buf2k,buf500,notarget_smallbuf}_*_model.pt
# to .gitignore instead.
# ---------------------------------------------------------------------------

PROJECT_DIR="/Users/selimfedakar/bau_2026_2027_guz/CMP4501/lunarlander-rl"
COMMIT_MSG="Add from-scratch DQN, target/buffer ablations, figures and presentation base"

cd "${PROJECT_DIR}"

if [ ! -d .git ]; then
  echo "ERROR: this directory is not a git repository yet." >&2
  echo "       Run ./setup_github.sh first (it does the initial import, which" >&2
  echo "       already includes these files), then you do not need this script." >&2
  exit 1
fi

echo "==> Cleaning .DS_Store / __pycache__ artifacts (not tracked anyway)"
find . -name '.DS_Store' -not -path './.git/*' -delete 2>/dev/null || true
find . -type d -name '__pycache__' -not -path './.git/*' -exec rm -rf {} + 2>/dev/null || true
find . -name '*.pyc' -not -path './.git/*' -delete 2>/dev/null || true

echo "==> Staging the from-scratch contribution (explicit paths; runs_logs/ excluded)"
git add \
  src/dqn_scratch.py \
  src/analyze_scratch.py \
  run_ablations.sh \
  results/scratch/dqn_main_s0.json results/scratch/dqn_main_s1.json \
  results/scratch/dqn_main_s2.json results/scratch/dqn_main_s3.json \
  results/scratch/dqn_main_s4.json \
  results/scratch/dqn_notarget_smallbuf_s0.json \
  results/scratch/dqn_notarget_smallbuf_s1.json \
  results/scratch/dqn_notarget_smallbuf_s2.json \
  results/scratch/dqn_buf2k_s0.json results/scratch/dqn_buf2k_s1.json \
  results/scratch/dqn_buf2k_s2.json \
  results/scratch/dqn_buf500_s0.json results/scratch/dqn_buf500_s1.json \
  results/scratch/dqn_buf500_s2.json \
  results/scratch/dqn_main_s0_model.pt results/scratch/dqn_main_s1_model.pt \
  results/scratch/dqn_main_s2_model.pt results/scratch/dqn_main_s3_model.pt \
  results/scratch/dqn_main_s4_model.pt \
  results/scratch/dqn_notarget_smallbuf_s0_model.pt \
  results/scratch/dqn_notarget_smallbuf_s1_model.pt \
  results/scratch/dqn_notarget_smallbuf_s2_model.pt \
  results/scratch/dqn_buf2k_s0_model.pt results/scratch/dqn_buf2k_s1_model.pt \
  results/scratch/dqn_buf2k_s2_model.pt \
  results/scratch/dqn_buf500_s0_model.pt results/scratch/dqn_buf500_s1_model.pt \
  results/scratch/dqn_buf500_s2_model.pt \
  results/summary_scratch.json \
  figures/scratch/scratch_curves.png figures/scratch/scratch_curves.pdf \
  figures/scratch/ablation_target.png figures/scratch/ablation_target.pdf \
  figures/scratch/ablation_buffer.png figures/scratch/ablation_buffer.pdf \
  figures/scratch/ablation_final_bars.png figures/scratch/ablation_final_bars.pdf \
  docs/SUNUM_TABAN.md \
  docs/SONUC_OZETI.md

echo "==> Files staged:"
git diff --cached --name-only

echo "==> Committing"
if git diff --cached --quiet; then
  echo "    Nothing staged to commit (already committed?), continuing to push."
else
  git commit -m "${COMMIT_MSG}"
fi

echo "==> Pushing to origin"
if git remote get-url origin >/dev/null 2>&1; then
  git push origin HEAD
else
  echo "ERROR: no 'origin' remote configured. Set it up (or run ./setup_github.sh)," >&2
  echo "       then re-run this script." >&2
  exit 1
fi

echo ""
echo "==> Verification"
git log --oneline -1
git remote -v | head -1
echo "Done."
