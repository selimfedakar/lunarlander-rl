# Landing on the Moon with Reinforcement Learning

A from-scratch study of how an agent learns to land a spacecraft in Gymnasium's
**LunarLander-v3**, built around one idea: **everything the agent gets is a signal,
and learning is the discipline of following it.** We start from a hand-written
heuristic, fall back to a tabular agent that *cannot* generalize, and end with a
Deep Q-Network we wrote ourselves — then take that network apart, piece by piece, to
show what each part is actually for.

<p>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue.svg">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg?logo=pytorch&logoColor=white">
  <img alt="Gymnasium" src="https://img.shields.io/badge/Gymnasium-LunarLander--v3-0a7e07.svg">
  <img alt="runs 14 scratch + 36 baseline" src="https://img.shields.io/badge/runs-14%20scratch%20%2B%2036%20baseline-brightgreen.svg">
  <img alt="course CMP4501" src="https://img.shields.io/badge/BAU-CMP4501%20Fall%202026-black.svg">
</p>

**Group 9 — CMP4501 Introduction to Artificial Intelligence and Expert Systems, Fall 2026**

| Member | ID | Main contribution |
|--------|-----|-------------------|
| Ahmet Selim Fedakar   | 2201081 | From-scratch DQN, target/buffer ablations, signal-themed synthesis |
| Hatice Nur Tanrıverdi | 2201513 | Tabular Q-learning / SARSA, state discretization, MDP grounding |
| Pedram Sotoudeh       | 2353431 | Environment setup, baselines, Stable-Baselines3 reference runs |

Report: `report/main.pdf` · Presentation base: `docs/SUNUM_TABAN.md` · Results digest: `docs/SONUC_OZETI.md`

```mermaid
flowchart LR
  A[LunarLander-v3<br/>8-dim state, 4 actions] --> B[Random agent<br/>no signal followed]
  A --> C[Heuristic controller<br/>hand-written rules]
  A --> D[Tabular Q-learning / SARSA<br/>186k discretized states]
  A --> E[DQN from scratch<br/>replay + target net + epsilon-greedy]
  E --> F[Ablations<br/>drop target net / shrink buffer]
  B --> G[5-seed evaluation<br/>mean +/- std, 100-episode final test]
  C --> G
  D --> G
  E --> G
  F --> G
```

## The project in three sentences

The only thing LunarLander ever hands the agent is a **signal** — eight numbers of
state and one scalar reward — and every method here is a different answer to the
question *how do you follow that signal well enough to land?* A hand-written heuristic
follows rules a human wrote (it lands, but it learns nothing); a tabular agent tries to
memorize the signal in 186,624 discrete boxes and fails, because splitting a continuous
signal into boxes leaves almost no data in each one; a neural network follows the same
signal but **shares** what it learns across all similar states, which is why our
from-scratch DQN is the only *learning* method that actually solves the task. The twist
is that a bare network chasing its own moving estimate is unstable — so the real lesson
of the project is the two fixes that make it work, which we demonstrate by removing them
and watching the agent fall apart.

## The method

A Deep Q-Network learns an action-value function `Q(s, a)` — the total future reward
expected from taking action `a` in state `s` — by pushing its estimate toward the
**temporal-difference target** derived from the Bellman equation:

$$
y \;=\; r \;+\; \gamma \,\max_{a'} \, Q_{\theta^{-}}(s', a'),
\qquad
\mathcal{L}(\theta) \;=\; \mathrm{Huber}\!\left(\, Q_{\theta}(s, a) \;-\; y \,\right).
$$

Here `r + γ max Q(s', a')` is the signal we follow: the gap between what the network
*predicted* and what actually happened is the **TD error**, exactly the error signal of
a control loop. Two engineering choices make following it stable, and they are the heart
of this project:

- **Target network** `Q_{θ⁻}` — a frozen copy of the weights, refreshed every `C`
  steps. Without it, the target `y` is computed from the *same* network being updated,
  so the agent chases a reference that moves every step. Fixing the reference is what
  makes the chase converge. *(We wrote this as a hard copy every 250 steps.)*

- **Replay buffer** — consecutive frames are almost identical, but SGD assumes
  independent samples. Storing transitions and sampling a random batch **decorrelates**
  the signal so gradients stop reinforcing the last few seconds of play.

Everything — network, replay buffer, target network, epsilon-greedy exploration, the
training loop — is written in plain PyTorch in [`src/dqn_scratch.py`](src/dqn_scratch.py)
(~230 lines, no RL library). We deliberately use the **same hyperparameters** as the
Stable-Baselines3 reference so that matching its performance is itself a correctness
check on our implementation. The tabular agents in
[`src/tabular.py`](src/tabular.py) are hand-written too.

## Results

Final greedy return over a 100-episode test, reported as **mean ± std across seeds**.
LunarLander is considered **solved at +200**. A random agent scores about −180.

| Method | Return (mean ± std) | Success | Solved |
|--------|---------------------|---------|--------|
| **DQN from scratch** (ours, 50k buffer, 5 seeds) | **216.8 ± 40.2** | 73% | **3 / 5** |
| DQN — Stable-Baselines3 reference, best checkpoint | 248.5 | 87% | 5 / 5 |
| DQN — Stable-Baselines3 reference, *last* network | 55.7 | — | — |
| Heuristic controller (hand-written, no learning) | 241.0 | 90% | — |
| Tabular Q-learning (186k states) | −4.6 | 8% | 0 / 5 |
| Tabular SARSA | −17.0 | 6% | 0 / 5 |
| Random agent | −180.8 | 0% | — |

**An honest note on the comparison.** The library's headline 248.5 is its *best
checkpoint*; its *last* network averages only 55.7, dragged down by one seed that
collapses late in training. Our from-scratch network is compared at its *last* state and
still lands in the same league — with no collapsed seed. We did not tune to beat the
library; we tuned to match it, and reading both numbers honestly is the point.

### Ablations — removing a part to show what it was for

Each configuration strips something from the working DQN and re-runs it (3 seeds).

| Configuration | Return (mean ± std) | What it shows |
|---------------|---------------------|---------------|
| Full DQN (50k buffer, target net on) | 216.8 ± 40.2 | the working agent |
| Shrink buffer to 2k | −52.1 ± 4.5 | correlated samples — learning degrades |
| **No target net + 2k buffer** | **−587.0 ± 0.0** | chasing a moving target — total collapse |

The collapse row is worth reading twice: all three seeds score the *exact same*
−587.0. That is not a bug — it is the signature of a **degenerate policy**. With the
target network gone, the Q-values diverge toward 10¹⁰, the agent locks onto a single
action regardless of state, and since the final test uses a fixed seed, three different
broken networks replay the identical 100 episodes to the identical score. Breaking it
this cleanly taught us more than the version that worked.

### Figures

| | |
|---|---|
| ![scratch vs library](figures/scratch/scratch_curves.png) | ![target-network ablation](figures/scratch/ablation_target.png) |
| **Our DQN vs. the library**, same settings — the two learning curves overlap, our correctness check. | **Target-network ablation** — the working agent climbs to *solved*; removing the fix sends it to −580. |

More in [`figures/scratch/`](figures/scratch/): the buffer-size sweep
(`ablation_buffer`) and the final-score comparison (`ablation_final_bars`).

## Quickstart

Requires Python 3.10+. CPU is enough — the network is tiny (8→256→256→4) and the
bottleneck is the Box2D physics, not the model. A full 150k-step DQN run is about
**9 minutes** on a laptop CPU.

```bash
git clone https://github.com/selimfedakar/lunarlander-rl.git
cd lunarlander-rl
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                     # if box2d fails: pip install swig first
```

```bash
# our from-scratch DQN, one seed (~9 min on CPU)
python src/dqn_scratch.py --seed 0 --out-dir results/scratch --tag main

# watch an ablation break: no target network + tiny buffer
python src/dqn_scratch.py --seed 0 --no-target --buffer-size 2000 --out-dir results/scratch --tag notarget_smallbuf

# baselines: random agent + Gymnasium heuristic controller
python src/baselines.py
```

### Reproduce everything

```bash
bash run_ablations.sh      # 14 from-scratch DQN runs (5 main + 9 ablation), ~40 min
python src/analyze.py          # tables + figures for the library/tabular runs
python src/analyze_scratch.py  # tables + figures for the from-scratch runs
python src/record_videos.py    # rollout videos (needs ffmpeg)
```

## Layout

```
src/dqn_scratch.py        DQN from scratch — replay buffer, target net, epsilon-greedy (no RL library)
src/dqn.py                DQN reference (Stable-Baselines3)
src/tabular.py            Q-learning and SARSA with state discretization
src/baselines.py          random agent + heuristic controller
src/analyze.py            tables and figures (library + tabular)
src/analyze_scratch.py    tables and figures (from-scratch runs)
src/record_videos.py      rollout videos
run_ablations.sh          runs the full 14-run from-scratch matrix
results/scratch/          JSON logs + .pt weights of the from-scratch runs
results/                  JSON logs of the library/tabular runs
figures/scratch/          plots for the from-scratch study
docs/SUNUM_TABAN.md       presentation base ("everything is a signal")
docs/SONUC_OZETI.md       results digest
report/                   LaTeX source of the report
```
