# Landing on the Moon with Reinforcement Learning

A from-scratch study of how an agent learns to land a spacecraft in Gymnasium's
**LunarLander-v3**, built around one idea: **everything the agent gets is a signal,
and learning is the discipline of following it.** We start from a hand-written
heuristic, fall back to a tabular agent that *cannot* generalize, and end with a
Deep Q-Network we wrote ourselves — then take that network apart, piece by piece, to
show what each part is actually for.

<p>
  <a href="https://github.com/selimfedakar/lunarlander-rl/actions/workflows/smoke.yml"><img alt="CI" src="https://github.com/selimfedakar/lunarlander-rl/actions/workflows/smoke.yml/badge.svg"></a>
  <a href="https://colab.research.google.com/github/selimfedakar/lunarlander-rl/blob/main/notebooks/train_dqn_colab.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue.svg">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg?logo=pytorch&logoColor=white">
  <img alt="Gymnasium" src="https://img.shields.io/badge/Gymnasium-LunarLander--v3-0a7e07.svg">
  <img alt="runs 26 scratch + 36 baseline" src="https://img.shields.io/badge/runs-26%20scratch%20%2B%2036%20baseline-brightgreen.svg">
  <img alt="course CMP4501" src="https://img.shields.io/badge/BAU-CMP4501%20Fall%202026-black.svg">
</p>

<p align="center">
  <img src="videos/hero_landing.gif" width="560" alt="The from-scratch DQN landing in 3.5 seconds after 150k training steps">
  <br>
  <em>The finished agent: a 3.5-second landing, 150k training steps after it could not land at all.</em>
</p>

<p align="center">
  <b>▶ <a href="https://youtu.be/iMFHrZW_LYk">Watch the 5-minute training showreel on YouTube</a></b>
  <br>
  <sub>every algorithm on the same terrain, then our DQN from its first crash to a clean landing</sub>
</p>

> **Headline comparison — one DQN, four ways of exploring.** We trained the *same*
> network under four exploration schemes and nothing else changed:
> **decaying ε 216.8** · constant ε = 0.1 → 196.3 · pure greedy (ε = 0) → 95.8 ·
> Boltzmann softmax → **−8.7**. Explore hard while you know nothing, then fade it out —
> every other choice pays for itself in the table.
> **[Full comparison, plot and why → Exploration](#exploration)**

**Group 9 — CMP4501 Introduction to Artificial Intelligence and Expert Systems, Fall 2026**

| Member | ID | Main contribution |
|--------|-----|-------------------|
| Ahmet Selim Fedakar   | 2201081 | From-scratch DQN; target/buffer, exploration and reward ablations; synthesis |
| Hatice Nur Tanrıverdi | 2201513 | Tabular Q-learning / SARSA, state discretization, MDP grounding |
| Pedram Sotoudeh       | 2353431 | Environment setup, baselines, Stable-Baselines3 reference runs |

```mermaid
flowchart LR
  A[LunarLander-v3<br/>8-dim state, 4 actions] --> B[Random agent<br/>no signal followed]
  A --> C[Heuristic controller<br/>hand-written rules]
  A --> D[Tabular Q-learning / SARSA<br/>186k discretized states]
  A --> E[DQN from scratch<br/>replay + target net + epsilon-greedy]
  E --> F[Ablations<br/>target net / buffer / exploration / reward]
  B --> G[5-seed evaluation<br/>mean +/- std, 100-episode final test]
  C --> G
  D --> G
  E --> G
  F --> G
```

## Environment and problem

**What the agent observes.** Eight numbers per frame — the complete state signal:

| # | Observation | # | Observation |
|---|-------------|---|-------------|
| 1 | x position (pad at 0) | 5 | lander angle |
| 2 | y position (altitude) | 6 | angular velocity |
| 3 | x velocity | 7 | left leg in contact (0/1) |
| 4 | y velocity | 8 | right leg in contact (0/1) |

**What it can do.** Four discrete actions, one per frame: do nothing, fire left
engine, fire main engine, fire right engine. There is no "land" action — landing
is just the consequence of firing the right engines at the right times.

**The goal.** Touch down gently on the landing pad, legs first, and come to rest.
An episode ends on landing, crashing, flying out of bounds, or a 1000-step time
limit. The task counts as **solved at an average return of +200** over 100
episodes; a random agent scores about −180.

## Method

A Deep Q-Network learns an action-value function $Q(s, a)$ — the total future reward
expected from taking action $a$ in state $s$ — by pushing its estimate toward the
**temporal-difference target** derived from the Bellman equation:

$$
y \;=\; r \;+\; \gamma \,\max_{a'} \, Q_{\theta^{-}}(s', a'),
\qquad
\mathcal{L}(\theta) \;=\; \mathrm{Huber}\!\left(\, Q_{\theta}(s, a) \;-\; y \,\right).
$$

The gap between what the network *predicted* and what actually happened is the
**TD error**, exactly the error signal of a control loop. Two engineering choices
make following it stable, and they are the heart of this project:

- **Target network** $Q_{\theta^-}$ — a frozen copy of the weights, refreshed every $C$
  steps. Without it, the target $y$ is computed from the *same* network being updated,
  so the agent chases a reference that moves every step. Fixing the reference is what
  makes the chase converge. *(We wrote this as a hard copy every 250 steps.)*

- **Replay buffer** — consecutive frames are almost identical, but SGD assumes
  independent samples. Storing transitions and sampling a random batch **decorrelates**
  the signal so gradients stop reinforcing the last few seconds of play.

Everything — network, replay buffer, target network, exploration, the training
loop — is written in plain PyTorch in [`src/dqn_scratch.py`](src/dqn_scratch.py)
(~260 lines, no RL library). We deliberately use the **same hyperparameters** as the
Stable-Baselines3 reference so that matching its performance is itself a correctness
check on our implementation. The tabular agents in
[`src/tabular.py`](src/tabular.py) are hand-written too.

## Reward and penalty design

LunarLander's native reward is **dense and shaped** (not sparse): every frame the
agent is scored for moving toward the pad, slowing down, and staying upright; each
leg touching ground pays **+10**; the episode ends with **+100 for landing** or
**−100 for crashing**; and every firing frame costs fuel — **−0.3 for the main
engine, −0.03 for a side engine**. So the signal already contains two different
kinds of teaching: the big terminal rewards say *what* to achieve, the small
per-frame penalties say *how not to waste*.

**What we changed, and why.** We kept the shaping (it is what makes the task
learnable in 150k steps) and instead asked what the *fuel penalty* is actually for,
by cancelling it in the training signal only (`--no-fuel-cost` adds the cost back
to each firing frame's reward before it enters the replay buffer). Evaluation
stays in the native scale, so the two agents are scored by the same judge:

| Training signal | Return (mean ± std) | Success | Solved |
|---|---|---|---|
| native reward (fuel penalty on) | 216.8 ± 40.2 | 73% | 3 / 5 |
| fuel penalty cancelled in training | 180.1 ± 11.0 | 71% | 0 / 3 |

![reward-design ablation](figures/scratch/ablation_reward.png)

The agent trained without fuel cost still *lands* almost as often (71% vs 73%) —
but it burns fuel freely on the way down, and the waste costs it ~37 points of
native return, dropping it below the solved line. **The fuel penalty is not what
teaches landing; it is what makes landing efficient.** That is the cleanest
demonstration we found of why reward design matters even when the task is already
solvable.

## Exploration

**How the agent explores.** ε-greedy: with probability ε take a uniformly random
action, otherwise the greedy $\arg\max_a Q(s,a)$. **How it changes during
training:** ε decays linearly from **1.0 to 0.1 over the first 18k steps** (12% of
training) and stays at 0.1 — the agent starts as a pure explorer and ends as a
mostly-greedy pilot that still experiments once every ten frames.

Our instructor asked to see exploration strategies *compared*, so we ran the same
DQN under four schemes (everything else identical):

| Exploration | Return (mean ± std) | Success | Solved |
|---|---|---|---|
| **decaying ε (1.0 → 0.1 over 18k)** | **216.8 ± 40.2** | 73% | **3 / 5** |
| constant ε = 0.1 | 196.3 ± 29.3 | 67% | 1 / 3 |
| pure greedy (ε = 0) | 95.8 ± 39.7 | 39% | 0 / 3 |
| Boltzmann, $a \sim \mathrm{softmax}(Q/\tau)$, τ 1.0 → 0.05 | −8.7 ± 115.3 | 9% | 0 / 3 |

![exploration ablation](figures/scratch/ablation_exploration.png)

Reading the table top to bottom: **(1)** decay wins — explore hard while you know
nothing, then exploit what you learned. **(2)** constant ε = 0.1 comes close but
keeps paying an exploration tax forever (a 10% random thruster firing during a
landing approach is expensive). The gap to decay is within the seed noise here, so
we claim the ordering, not the margin. **(3)** pure greedy never recovers from its
first wrong beliefs — the policy cannot be improved by data it never generates.
**(4)** Boltzmann *looks* smarter (it weights actions by their value instead of
exploring blindly) but is the worst run in the table, with one seed at −170. The
reason is instructive: softmax is **scale-sensitive**. LunarLander Q-values grow
into the hundreds, so $Q/\tau$ saturates and the policy turns near-deterministic
long before the estimates deserve that confidence; making it work would need a
temperature schedule tuned to the Q-scale. A method with more knobs is not better
until its knobs are set — ε-greedy's one knob is dumb, honest, and enough here.

## Experiments and comparisons

### Our DQN vs. the library reference

We compare against Stable-Baselines3 DQN **with the same hyperparameters** — if the
two learning curves overlap, our from-scratch implementation is probably right:

| | |
|---|---|
| ![scratch vs library](figures/scratch/scratch_curves.png) | ![target-network ablation](figures/scratch/ablation_target.png) |
| **Our DQN vs. the library**, same settings — the curves overlap: our correctness check. | **Target-network ablation** — the working agent climbs to *solved*; removing the fix collapses it. |

### Ablations — removing a part to show what it was for

Each configuration strips something from the working DQN and re-runs it (3 seeds):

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

More figures in [`figures/scratch/`](figures/scratch/): the buffer-size sweep
(`ablation_buffer`) and the final-score comparison (`ablation_final_bars`).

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

## Videos

**The same agent, the same terrain, three moments of training** (seed-0 run,
checkpoints at 15k / 60k / 150k steps):

| Early — 15k steps | Middle — 60k steps | Final — 150k steps |
|:---:|:---:|:---:|
| ![early](videos/stage_early_15k.gif) | ![middle](videos/stage_mid_60k.gif) | ![final](videos/stage_final_150k.gif) |
| hovers, afraid to commit, times out without landing · **−34.9** | lands — slowly, wobbling, burning fuel for 19 s · **+175.3** | a clean, confident 3.5-second descent · **+258.7** |

Also in [`videos/`](videos/): the original mp4 clips, the heuristic landing, the
tabular agents failing, the random agent, and the no-target-net agent collapsing
in real time. Regenerate any of them with `python src/record_stages.py` and
`python src/record_videos.py`.

**Training showreel.** [`videos/showreel/showreel_full.mp4`](videos/showreel/showreel_full.mp4)
(5:02, 1080p, built by `python src/make_showreel.py`; every on-screen event is
timestamped in [`videos/showreel/timeline.md`](videos/showreel/timeline.md)). Every algorithm in this repo
flies the same terrain one by one (random, heuristic, tabular Q-learning, SARSA, the
broken DQN). Then we follow our DQN across the whole run: crashes at 2k steps, the
hovering plateau, the first landing at 40k (attempt #143), the relapse at 50k, and a
real-time final landing. A split screen puts the never-explored (ε = 0) agent against
the explore-then-fade agent on three terrains, and the reel ends with the training
curve and the scoreboards. Frames are drawn by
[`src/pretty_render.py`](src/pretty_render.py) from the environment's actual Box2D
state, so nothing on screen is generated or staged. Outcome labels come from the
terminal reward, and every return shown matches a headless re-run exactly.

**Watch it on YouTube (5 min):** https://youtu.be/iMFHrZW_LYk

<!-- After the group presentation video is uploaded (YouTube, unlisted), add here:
     **Narrated walkthrough (~13 min):** <link> -->

For a hands-on version of this README, the Colab badge at the top trains the
same agent in your browser and plots its learning curve.

## How to run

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

# exploration variants
python src/dqn_scratch.py --seed 0 --eps-start 0 --eps-min 0 --tag explore_greedy      # pure greedy
python src/dqn_scratch.py --seed 0 --eps-start 0.1 --eps-min 0.1 --tag explore_eps01   # constant eps
python src/dqn_scratch.py --seed 0 --exploration boltzmann --tag explore_boltzmann     # softmax(Q/tau)

# reward-design ablation: cancel the fuel penalty in the training signal
python src/dqn_scratch.py --seed 0 --no-fuel-cost --tag reward_nofuel

# baselines: random agent + Gymnasium heuristic controller
python src/baselines.py
```

### Reproduce everything

```bash
bash run_ablations.sh          # 14 runs: 5-seed main + target/buffer ablations (~40 min)
bash run_exploration.sh        # 13 runs: exploration + reward ablations + stage checkpoints (~45 min)
python src/analyze.py          # tables + figures for the library/tabular runs
python src/analyze_scratch.py  # tables + figures for the from-scratch runs
python src/analyze_exploration.py  # exploration + reward figures and tables
python src/record_videos.py    # rollout videos (needs ffmpeg)
python src/record_stages.py    # early/middle/final videos of the same agent
```

## Layout

```
src/dqn_scratch.py        DQN from scratch — replay, target net, eps-greedy/Boltzmann, reward ablation
src/dqn.py                DQN reference (Stable-Baselines3)
src/tabular.py            Q-learning and SARSA with state discretization
src/baselines.py          random agent + heuristic controller
src/analyze.py            tables and figures (library + tabular)
src/analyze_scratch.py    tables and figures (from-scratch runs)
src/analyze_exploration.py  exploration + reward-design figures
src/record_videos.py      rollout videos
src/record_stages.py      the same agent at 15k / 60k / 150k steps
src/make_showreel.py      the 1080p training showreel (all algorithms, training montage, split screen)
src/pretty_render.py      cinematic renderer drawing the real Box2D state
src/add_facecam.py        overlays the narrator camera (circle, top-right) and voice onto the reel
run_ablations.sh          the 14-run target/buffer matrix
run_exploration.sh        the 13-run exploration/reward matrix
results/scratch/          JSON logs + .pt weights of the from-scratch runs
figures/scratch/          plots for the from-scratch study
videos/                   short rollout clips (also embedded above)
docs/SUNUM_TABAN.md       presentation base ("everything is a signal")
docs/SONUC_OZETI.md       results digest
report/                   LaTeX source of the earlier report draft
```
