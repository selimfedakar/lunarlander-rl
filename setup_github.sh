#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------------------------
# setup_github.sh
# First-time GitHub import for the LunarLander RL course project (CMP4501).
# Run this yourself. It initializes the repo, commits, and creates the
# private GitHub repo via gh. Team invites are PRINTED at the end, not run.
# ---------------------------------------------------------------------------

REPO_NAME="lunarlander-rl"
PROJECT_DIR="/Users/selimfedakar/bau_2026_2027_guz/CMP4501/lunarlander-rl"
COMMIT_MSG="Initial import: LunarLander RL baselines, DQN (SB3), analysis and report"

echo "==> Entering project directory: ${PROJECT_DIR}"
cd "${PROJECT_DIR}"

echo "==> Cleaning .DS_Store and __pycache__ artifacts"
find . -name '.DS_Store' -not -path './.git/*' -print -delete 2>/dev/null || true
find . -type d -name '__pycache__' -not -path './.git/*' -print -exec rm -rf {} + 2>/dev/null || true
find . -name '*.pyc' -not -path './.git/*' -print -delete 2>/dev/null || true

if [ -d .git ]; then
  echo "==> .git already exists, skipping git init"
else
  echo "==> Initializing git repository"
  git init
fi

echo "==> Staging all files"
git add -A

echo "==> Creating initial commit (if there is anything to commit)"
if git diff --cached --quiet; then
  echo "    Nothing staged to commit (already committed?), continuing."
else
  git commit -m "${COMMIT_MSG}"
fi

echo "==> Creating private GitHub repo and pushing"
if gh repo create "${REPO_NAME}" --private --source=. --remote=origin --push; then
  echo "    Repo created and pushed."
else
  echo "    !! gh repo create failed."
  echo "    This usually means the repo already exists, or 'origin' is already set."
  echo "    Falling back: ensure 'origin' remote exists, then push."

  OWNER="$(gh api user -q .login)"
  REMOTE_URL="https://github.com/${OWNER}/${REPO_NAME}.git"

  if git remote get-url origin >/dev/null 2>&1; then
    echo "    'origin' already configured: $(git remote get-url origin)"
  else
    echo "    Adding origin -> ${REMOTE_URL}"
    git remote add origin "${REMOTE_URL}"
  fi

  echo "    Pushing current branch to origin (-u)"
  git push -u origin HEAD
fi

echo ""
echo "==> Verification"
echo "--- git log (last commit) ---"
git log --oneline -1
echo "--- git remote -v ---"
git remote -v
echo "--- gh repo url ---"
gh repo view --json url -q .url

echo ""
echo "============================================================"
echo "TEAM INVITES — review and run these YOURSELF (not run here)."
echo "Replace HATICE_GITHUB and PEDRAM_GITHUB with their GitHub usernames."
echo "============================================================"
OWNER_PRINT="$(gh api user -q .login 2>/dev/null || echo '<OWNER>')"
echo "gh api -X PUT repos/${OWNER_PRINT}/${REPO_NAME}/collaborators/HATICE_GITHUB -f permission=push"
echo "gh api -X PUT repos/${OWNER_PRINT}/${REPO_NAME}/collaborators/PEDRAM_GITHUB -f permission=push"
echo "============================================================"
echo "Done."
