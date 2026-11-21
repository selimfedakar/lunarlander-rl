# Landing on the Moon with Reinforcement Learning: Tabular TD vs. Deep Q-Networks on LunarLander-v3

CMP4501 Introduction to Artificial Intelligence and Expert Systems, Fall 2026, Group 9.

Report: `report/main.pdf` · Project website: `docs/index.html` (GitHub Pages)

## Install

Python 3.10+ is needed.

```bash
git clone https://github.com/<your-username>/lunarlander-rl.git
cd lunarlander-rl
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If `box2d` fails to build, install `swig` first (`pip install swig` or `brew install swig`).

## Run

```bash
# tabular Q-learning / SARSA on the discretized state (one seed)
python src/tabular.py --algo qlearning --seed 0 --episodes 20000 --decay 0.9997 --out results/main/qlearning_s0.json
python src/tabular.py --algo sarsa     --seed 0 --episodes 20000 --decay 0.9997 --out results/main/sarsa_s0.json

# DQN on the raw state (one seed)
python src/dqn.py --seed 0 --steps 150000 --out results/main/dqn_s0.json

# baselines: random agent and Gymnasium's heuristic controller
python src/baselines.py
```

## Reproduce all results

`jobs.txt` lists every training run in the report (5 seeds per main method, 3 seeds per ablation).
Run them two at a time (about 2 hours on a 2-core laptop CPU):

```bash
mkdir -p logs
cat jobs.txt | xargs -P 2 -I{} sh -c "{}"
python src/baselines.py
python src/analyze.py          # prints tables, writes figures/*.pdf|png
python src/record_videos.py    # writes videos/*.mp4 (needs ffmpeg)
```

Saving the models used for the videos needs `--save_q` (tabular) or `--save_model` (DQN) on seed 0; these
flags are already in `jobs.txt`.

## Layout

```
src/tabular.py        Q-learning and SARSA with state discretization
src/dqn.py            DQN (Stable-Baselines3)
src/baselines.py      random agent + heuristic controller
src/analyze.py        tables and figures
src/record_videos.py  rollout videos
src/failure_analysis.py  outcome classes of test episodes
report/fill.py        fills the numbers into the report template (report/main_template.tex)
results/              JSON logs of every run
figures/              plots used in the report
videos/               rollout videos used on the website
report/               LaTeX source of the report
docs/                 project website
```
