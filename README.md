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
  <img alt="runs 112 scratch + 36 baseline" src="https://img.shields.io/badge/runs-112%20scratch%20%2B%2036%20baseline-brightgreen.svg">
  <img alt="42 unit tests" src="https://img.shields.io/badge/unit%20tests-42-blue.svg">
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
> every other choice pays for itself in this 3-to-5-seed table.
> **[Full comparison, plot and why → Exploration](#exploration)**
>
> *Added after the video:* we re-tested this with ten seeds per scheme and the ordering
> did **not** hold at this budget. On a stabilised learner it comes back in a clearer
> form. Both results are in
> **[Does that ranking hold up?](#does-that-ranking-hold-up-we-checked-and-mostly-it-does-not)**

> **Going further: 86 more runs after the video.** **(1)** Training the same agent to
> 500k steps can leave a much worse *last* network (−2.9 ± 309.3; two of five seeds
> collapse) while the best checkpoint of the same runs scores 258.7 ± 20.3, 5 / 5
> solved. **(2)** Three stabilisers together remove the late collapse:
> **270.0 ± 9.9, 5 / 5 solved**, learning-rate decay helping most and Double DQN alone
> not clearly helping. **(3)** That stable agent, never shown wind, scores above the
> hand-written controller up to wind power 10; three attempts to *train* in wind all
> made it worse.
> **[Budget, stability, wind → Going further](#going-further-budget-stability-wind)**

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
  E --> H[Going further<br/>500k budget / stabilisers / 10-seed replication / wind]
  B --> G[5- to 10-seed evaluation<br/>mean +/- std, 100-episode final test]
  C --> G
  D --> G
  E --> G
  F --> G
  H --> G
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
(~310 lines, no RL library). We deliberately use the **same hyperparameters** as the Stable-Baselines3 reference (with one exception we found later: the library also clips gradients by default, see [Round 2](#round-2--what-makes-the-last-network-trustworthy)) so that matching its performance is itself a correctness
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

*These four readings rest on 3 to 5 seeds. The next subsection tests them on 10, and
most of them do not survive in this form.*

### Does that ranking hold up? We checked, and mostly it does not

The table above rests on 5 and 3 seeds. After the video was finished we ran **26 more runs** (bringing every scheme to 10 seeds) without looking at them first, as an
out-of-sample test of our own claims.

![replication with 10 seeds](figures/scratch/replication_10seeds.png)

| Exploration, 150k steps | Original seeds | New seeds only | All 10 seeds | Solved (of 10) |
|---|---|---|---|---|
| decaying ε | 216.8 ± 40.2 | 139.0 ± 124.7 | 177.9 ± 100.5 | 6 |
| constant ε = 0.1 | 196.3 ± 29.3 | 14.9 ± 326.9 | 69.3 ± 286.3 | 4 |
| pure greedy (ε = 0) | 95.8 ± 39.7 | 137.8 ± 77.3 | 125.2 ± 70.9 | 1 |
| Boltzmann | −8.7 ± 115.3 | 149.8 ± 66.0 | 102.2 ± 110.9 | 3 |

- **Our headline number was an optimistic draw.** The five new seeds of the same agent
  average 139.0, and one of them ends at −101. Over ten seeds the from-scratch DQN
  scores 177.9 ± 100.5 and solves the task in 6 of 10. The 216.8 is real and
  reproducible bit for bit; it is also the optimistic half of the distribution.
- **The ordering dissolves.** On the new seeds pure greedy ties decaying ε (137.8 vs 139.0, permutation p = 0.99) and Boltzmann is slightly ahead of both (149.8). Over all ten
  seeds no scheme is distinguishable from decaying ε (p = 0.34, 0.22, 0.15).
- **One thing survives, weakly:** how often a scheme *solves* the task. Decaying ε
  solves it in 6 of 10 seeds and pure greedy in 1 of 10 (Fisher exact p = 0.057).
  Greedy is not bad on average; it is stuck. Seven of its ten seeds end between 100
  and 170, and only one breaks through 200.
- **Our Boltzmann story was built on one bad seed.** The original −8.7 came from
  three seeds, one of them at −170. Seven new seeds average 149.8. The scale-sensitivity
  argument above is still a true property of softmax, but these runs no longer show
  it hurting.

So at 150k steps this experiment cannot separate the schemes: the seed-to-seed spread
of a single final network (±71 to ±286) is larger than any difference between them.
Round 1 below suggests where that spread comes from: the learner itself is unstable, and an unstable learner makes every comparison built on top of it noisy.

### The same comparison on a stable learner

That suggested the fair test. Once we had a learner whose last network can be trusted
(Round 2 below: 500k steps with three stabilisers), we ran the four exploration
schemes on it again, 5 seeds each:

![exploration on the stabilised learner](figures/scratch/exploration_stable_500k.png)

| Exploration, stabilised learner, 500k steps | Return (mean ± std) | Success | Solved | Per seed |
|---|---|---|---|---|
| **decaying ε (1.0 → 0.1 over 18k steps)** | **270.0 ± 9.9** | 94% | **5 / 5** | 251 · 281 · 273 · 274 · 271 |
| constant ε = 0.1 | 263.3 ± 18.6 | 91% | **5 / 5** | 285 · 270 · 229 · 265 · 268 |
| Boltzmann, softmax(Q/τ) | 206.4 ± 40.3 | 61% | 3 / 5 | 186 · 143 · 257 · 206 · 240 |
| pure greedy (ε = 0) | 146.7 ± 95.3 | 46% | 2 / 5 | 257 · 269 · **60 · 65 · 82** |

Now the picture is readable, and it is more interesting than the one we started with:

- **A little randomness is enough, and how you schedule it barely matters.** Decaying
  and constant ε are indistinguishable (difference 6.7, p = 0.59) and both solve every
  seed. The two catastrophic constant-ε seeds at 150k (−606 and −370) have no counterpart here. That is consistent with training instability, not exploration, having caused them, but the stable runs also train 3.3 times longer, so it remains a hypothesis.
- **Pure greedy is a coin flip.** Two seeds reach 257 and 269, as good as anything
  here. Three end between 60 and 82. An agent that never explores can only improve on what
  its first random weights happen to try; sometimes that is enough and sometimes it
  ends in a rut. This is a weaker version of claim (3) above: greedy does not always stay stuck, but it often does. The difference in means is borderline (permutation p = 0.048, Welch p = 0.060).
- **Boltzmann is behind decaying ε on every seed** (mean −63.5; unpaired permutation p = 0.016, paired sign-flip p = 0.0625, the smallest possible with five seeds). It works, but with this untuned temperature it does worse than plain ε-greedy.

With five seeds and no correction for multiple comparisons these p-values are
suggestive, not conclusive, and since our first ranking failed to replicate, this
one deserves the same suspicion until someone repeats it.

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

## Going further: budget, stability, wind

Everything above, apart from the two replication subsections under Exploration, is the project as we first finished it, and it is what the video shows. Then we asked the obvious next question, *what happens if we just train
longer?*, and the answer sent us through three more rounds of experiments
(**86 additional runs**, all with the same from-scratch code; five of them repeat
the 500k runs exactly and only test a different network, so 81 are distinct). None of the original runs above was re-run or changed: training is deterministic, and the first 150k steps of the unmodified 500k runs reproduce the original 150k runs with a difference of exactly 0 at all 15 evaluation points.

Every number below comes from [`results/stats_scratch.md`](results/stats_scratch.md), [`results/failure_analysis_scratch.json`](results/failure_analysis_scratch.json) or [`videos/extension/extension_gifs.json`](videos/extension/extension_gifs.json), each regenerated by one command ([Reproduce everything](#reproduce-everything)).

### Round 1 — more training is not better

We took the headline agent and let it run to 500k steps instead of 150k.

![training budget](figures/scratch/budget_500k.png)

| Same five training runs, tested as... | Return (mean ± std) | Success | Solved | Per seed |
|---|---|---|---|---|
| network at 150k steps (the headline) | 216.8 ± 40.2 | 73% | 3 / 5 | 216.6 · 162.6 · 248.7 · 272.2 · 184.1 |
| **last network** at 500k steps | **−2.9 ± 309.3** | 38% | 1 / 5 | −74.2 · 198.0 · 278.9 · **−575.2** · 158.1 |
| **best-evaluation network** of the same runs | **258.7 ± 20.3** | 90% | **5 / 5** | 273.2 · 221.2 · 278.9 · 264.0 · 256.3 |

Two things are true at once. **Every seed learns to land well**: each one reaches
+279 or more on the periodic evaluation at some point. And **the network you are left with
at the end may be a bad one**: seed 3 was at +285 after 160k steps and ends at −575,
crashing in 100 of 100 test episodes. The agent did not fail to learn. It learned,
and then unlearned.

This also explains a row that has been in our results table from the start: the
Stable-Baselines3 reference scores 248.5 with its best checkpoint and 55.7 with its
last network. We had read that as a library detail. It looks like the same instability, and our own code shows it too, only later in training.

The middle and bottom rows are *the same training runs*. The best-evaluation network
is chosen on 10 evaluation episodes with one fixed seed and then tested on 100
different episodes, so the selection never sees the test set. That is the honest version of "report the best checkpoint", a common way to report results on this task. Our headline of 216.8 is a last-network number, which is the stricter
of the two.

### Round 2 — what makes the last network trustworthy?

Keeping the best checkpoint hides the instability; it does not remove it. So we
tried to remove it, with three standard stabilisers, **one at a time and then
together** (5 seeds each, 500k steps, last network tested):

| Change to the 500k agent | Return (mean ± std) | Solved | Late evals ≥ 200 | Drop from best to final eval |
|---|---|---|---|---|
| none (baseline) | −2.9 ± 309.3 | 1 / 5 | 54% | 236.2 |
| + Double DQN target | 54.0 ± 298.4 | 2 / 5 | 34% | 201.5 |
| + gradient clipping (norm 10) | 163.6 ± 51.7 | 2 / 5 | 71% | 110.1 |
| + learning-rate decay (6.3e-4 → 1e-5) | 239.1 ± 32.5 | 4 / 5 | 81% | 74.2 |
| **all three** | **270.0 ± 9.9** | **5 / 5** | **84%** | **6.2** |

![stabilisers](figures/scratch/stability_500k.png)

*"Late evals ≥ 200" is the share of periodic evaluations after step 150k that are
above the solved line; "drop" is how far the final evaluation sits below the best one.
Both measure stability over the whole run, not only at the last step.*

- **Learning-rate decay helps most.** Alone it takes the agent from 1/5 to 4/5 seeds solved. Our explanation: a constant step size keeps kicking a policy that is already good, and shrinking the step lets it settle. With five seeds, no single stabiliser is significantly different from the baseline on its own (p = 0.11 for this one).
- **Double DQN alone does not help here.** It has one seed at −530 and fewer good
  late evaluations than the baseline. So overestimation does not look like the main problem here.
  We expected this one to matter most, and it mattered least.
- **Gradient clipping removes the catastrophes but not the wobble.** Its worst seed
  is +97, not −575, yet only 2/5 seeds finish above 200.
- **Together they score higher than any one alone** (against learning-rate decay alone: +30.9, p = 0.08), and the spread across seeds falls
  from ±309 to ±10. The last network becomes as good as the best checkpoint
  (270.0 vs 258.7, not distinguishable), which is what "stable" should mean.

While doing this we found a gap in our own setup. We said above that we match the
library's hyperparameters, and for everything we set, we do. But Stable-Baselines3
also clips gradients at norm 10 by default, and our from-scratch loop did not. A
default you never typed is still a choice somebody made for you.

<p align="center">
  <img src="videos/extension/collapse_vs_stabilised.gif" width="720" alt="Split screen: the collapsed 500k agent crashes, the stabilised 500k agent lands">
  <br>
  <em>Same seed, same terrain, same 500k steps. Left: no stabilisers, return −335.5. Right: all three, return +286.9.
  Over the first ten test terrains the left agent crashes or flies off on all 10 and the right one lands on 9.</em>
</p>

### How the test episodes end

A mean return hides *how* an agent fails, so we replayed the exact 100 test episodes
of twenty networks and classified every ending
([`src/analyze_failures_scratch.py`](src/analyze_failures_scratch.py); each replay is
asserted to reproduce the stored test score to 1e-6).

<p align="center">
  <img src="figures/scratch/failure_outcomes.png" width="640" alt="Outcome shares per seed for four groups of agents">
</p>

| Agent (mean over 5 seeds) | Success | Landed, < 200 | Timeout | Crash |
|---|---|---|---|---|
| 150k steps | 73% | 1% | 10% | 16% |
| 500k steps, last network | 38% | 0% | 25% | 37% |
| 500k steps, best-evaluation network | 90% | 0% | 3% | 7% |
| 500k steps, all three stabilisers | 94% | 0% | 2% | 4% |

What this showed us that the averages did not:

- **The two unsolved headline seeds fail in different ways.** Seed 4 never times out:
  it either succeeds (75%) or crashes (25%), and five violent crashes between −419 and −647 pull its mean to 184 even though it succeeds slightly more often than seed 0 (75 vs 73). Seed 1
  touches down with both legs in 31 of its 34 "crashes" and tips over at the pad.
- **A timeout here is rarely hovering.** In 15 of seed 1's 20 timeouts the lander is
  standing on the ground with both legs down and keeps firing its side engines until
  step 1000. The episode only ends when the body is fully at rest, and the agent has
  not learned to switch off.
- **The 500k collapse has three faces.** Seed 3 crashes every time, seed 0 crashes in
  76% of episodes, and seed 4 lands and then *never stops*: 95% timeouts, which still
  scores +158 and looks almost healthy in a table of means.

### Round 3 — wind the agent has never seen

Every agent in this repository was trained in still air. Gymnasium can add wind
(`enable_wind=True`; a sideways force of up to `wind_power` plus a random torque of up to `turbulence_power`, which we set to a tenth of the wind power, both applied while the lander is airborne). We tested the finished agents in wind
**without retraining them**, on the same 100 test terrains
([`src/eval_wind.py`](src/eval_wind.py); wind power 20 is the strongest setting the
environment recommends).

![wind robustness](figures/scratch/wind_robustness.png)

| Mean return (success rate) | no wind | wind 5 | wind 10 | wind 15 | wind 20 |
|---|---|---|---|---|---|
| DQN, 150k steps (headline) | 216.8 (73%) | 188.2 (64%) | 128.9 (50%) | 52.3 (31%) | −22.9 (16%) |
| **DQN, 500k steps, stabilised** | **270.0 (94%)** | **249.9 (86%)** | **189.1 (63%)** | 111.6 (39%) | 22.5 (18%) |
| Hand-written rules | 242.5 (89%) | 221.8 (84%) | 164.3 (66%) | **120.3 (50%)** | **27.5 (26%)** |
| Stabilised agent, fine-tuned in wind | 161.8 (66%) | 158.7 (65%) | 129.3 (61%) | 48.6 (41%) | −15.4 (26%) |

- **The stable agent is also the robust one.** It never saw wind, and it beats the
  150k agent at every wind level and the hand-written controller up to wind 10 (270.0 vs 242.5 in still air, on the same 100 terrains; a five-seed mean against a single deterministic controller, not tested for significance).
- **A storm beats everyone.** At wind 20 every controller crashes in most episodes
  (DQN 81%, rules 71%). The rules degrade a little more gracefully in strong wind.

<p align="center">
  <img src="videos/extension/wind10_150k_vs_stabilised.gif" width="720" alt="Split screen at wind power 10: the 150k agent and the stabilised 500k agent both land, the stabilised one faster">
  <br>
  <em>Wind power 10, neither agent ever trained in wind. Both land on this terrain; the stabilised agent does it in 169 steps (return +278.8), the 150k agent needs 465 (return +209.1).
  The episode was picked as the one closest to both agents' median return, not as the most flattering one.</em>
</p>

**Then we tried to teach wind, and failed three times.** If the training signal
contains wind, the agent should learn to handle it. That is the idea this whole
project is built on, so we tested it (`--train-wind` draws each training episode's
wind power from 0, 5, 10, 15, 20):

| Attempt | Still air | Wind 10 | Wind 20 | What happened |
|---|---|---|---|---|
| 1. Train from scratch in wind, 500k steps | −332.1 | −327.3 | −365.4 | every seed reaches +212 or more on the periodic still-air evaluation, none ends solved: Round 1 again, but worse |
| 2. The same, with all three stabilisers | −333.9 | −317.1 | −281.2 | 1 of 5 seeds ends solved; the fix from Round 2 does not transfer |
| 3. Fine-tune the stabilised agent in wind (150k steps, small learning rate) | 161.8 | 129.3 | −15.4 | no collapse, but worse than not fine-tuning at all |
| *for reference: stabilised agent, never saw wind* | *270.0* | *189.1* | *22.5* | |

![wind training attempts](figures/scratch/wind_training_attempts.png)

The third attempt is the interesting one. Fine-tuning did change the behaviour: at wind 20 the fine-tuned agent crashes in 55% of episodes, against 81% for the original, and even succeeds a little more often there (26% vs 18%). But it pays for that with caution: it times out more (13% vs 1%), its mean return is lower at every wind level, and it loses more than 100 points in calm air.

Our best explanation, which these runs suggest but do not prove: **the wind is not
in the observation.** The agent sees eight numbers, and none of them is the current
gust. Two frames with identical observations can need opposite thrust, so from the
network's point of view the same action in the same state now has unpredictable
consequences. That is noise in the temporal-difference target, and a noisy target is a plausible cause of the kind of instability we saw in Round 1. The hand-written controller is affected less, because it reacts to the *velocity* the wind produces
without having to predict anything. The natural next experiment is to give the
network a short history of observations so it can infer the wind; we did not run it.

<p align="center">
  <img src="videos/extension/wind_still_air_vs_wind_trained.gif" width="720" alt="Split screen at wind power 15: the still-air agent tips over at the pad, the agent trained in wind from scratch flies out of the frame">
  <br>
  <em>What attempt 2 looks like at wind power 15 (slow motion). Left: the stabilised still-air agent reaches the pad and tips over (+7.1).
  Right: the agent trained in wind from scratch flies out of the frame (−641.1). Seed 3 is one of the four wind-trained seeds (of five) that land on none of the first 20 test terrains at wind 15.</em>
</p>

### What we would not claim

- **Five to ten seeds is still few.** No p-value here is corrected for multiple
  comparisons, several sit near 0.04, and an exact paired sign-flip test on five seeds cannot go below 0.0625 at all. We report them to show which differences are *not* supported at
  least as much as which are.
- **The stabilised agent's advantage over the 150k agent is confounded with budget.**
  It has both three stabilisers and 3.3 times the training. We did not run the
  stabilisers at 150k.
- **The exploration result on the stable learner is one experiment.** Our first
  exploration ranking looked just as convincing and did not replicate.
- **The wind explanation is a hypothesis.** We did not test an agent that can see
  the wind or a history of observations.
- **Best-checkpoint numbers are selected on 10 evaluation episodes.** They are tested
  on 100 different ones, but a 10-episode selection is itself noisy.

## Results

Final greedy return over a 100-episode test, reported as **mean ± std across seeds**.
LunarLander is considered **solved at +200**. A random agent scores about −180.

| Method | Return (mean ± std) | Success | Solved |
|--------|---------------------|---------|--------|
| **DQN from scratch** (ours, 50k buffer, 5 seeds) | **216.8 ± 40.2** | 73% | **3 / 5** |
| DQN from scratch, same agent over 10 seeds | 177.9 ± 100.5 | 67% | 6 / 10 |
| DQN from scratch, 500k steps, *last* network | −2.9 ± 309.3 | 38% | 1 / 5 |
| DQN from scratch, 500k steps, best checkpoint | 258.7 ± 20.3 | 90% | 5 / 5 |
| **DQN from scratch, 500k steps, stabilised** (last network) | **270.0 ± 9.9** | 94% | **5 / 5** |
| DQN — Stable-Baselines3 reference, best checkpoint | 248.5 | 87% | 5 / 5 |
| DQN — Stable-Baselines3 reference, *last* network | 55.7 | — | — |
| Heuristic controller (hand-written, no learning) | 241.0 | 90% | — |
| Tabular Q-learning (186k states) | −4.6 | 8% | 0 / 5 |
| Tabular SARSA | −17.0 | 6% | 0 / 5 |
| Random agent | −180.8 | 0% | — |

**An honest note on the comparison.** The library's headline 248.5 is its *best
checkpoint*; its *last* network averages only 55.7, dragged down by one seed that
collapses late in training. Our from-scratch network is compared at its *last* state and
still lands in the same league. We did not tune to beat the library; we tuned to match
it, and reading both numbers honestly is the point.

**What the later runs changed in this table.** None of our original five seeds collapsed, which made our last-network number look more robust than the library's. That was luck: over ten seeds one of ours ends at −101, and at 500k steps our last network
collapses just as the library's does ([Round 1](#round-1--more-training-is-not-better)).
The rows are therefore best read in pairs: *last network* against *last network*
(ours 216.8 at 150k, the library 55.7), *best checkpoint* against *best checkpoint* (ours 258.7 after 500k steps, the library 248.5 after 150k), and the stabilised agent as the only one whose last
network needs no selecting. The heuristic's 241.0 is the mean over five 100-episode blocks in `src/baselines.py`; on the 100 test terrains used for the wind tables it scores 242.5 with the current Gymnasium.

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

**After the video.** Three more split-screen clips belong to
[Going further](#going-further-budget-stability-wind) and are embedded there: the
collapsed and the stabilised 500k agent on one terrain, the 150k and the stabilised
agent in wind, and what training in wind from scratch produces. They are rendered by
[`src/make_extension_gifs.py`](src/make_extension_gifs.py) with the same renderer as
the showreel, and each episode is chosen by a fixed rule (collapse: the first test terrain where one agent crashes and the other lands; wind: the episode closest to both agents' median return) that is recorded in
[`videos/extension/extension_gifs.json`](videos/extension/extension_gifs.json).

<!-- After the group presentation video is uploaded (YouTube, unlisted), add here:
     **Narrated walkthrough (~13 min):** <link> -->

For a hands-on version of this README, the Colab badge at the top trains the
same agent in your browser and plots its learning curve.

## How to run

Requires Python 3.10+. CPU is enough — the network is tiny (8→256→256→4) and the
bottleneck is the Box2D physics, not the model. A full 150k-step DQN run takes **2 to 9 minutes** on a laptop CPU, depending on the machine and on how many runs share it.

```bash
git clone https://github.com/selimfedakar/lunarlander-rl.git
cd lunarlander-rl
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                     # if box2d fails: pip install swig first
```

```bash
# our from-scratch DQN, one seed (2 to 9 min on CPU)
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

The experiments of [Going further](#going-further-budget-stability-wind) use the same
script with optional flags. All of them are off by default, and with them off the
script reproduces the original runs exactly:

```bash
# 500k steps; add --keep-best to test the best-evaluation network instead of the last one
python src/dqn_scratch.py --seed 0 --total-steps 500000 --tag long500k

# the stabilised agent: Double DQN target + gradient clipping + learning-rate decay
python src/dqn_scratch.py --seed 0 --total-steps 500000 --double --grad-clip 10 --lr-final 1e-5 --save-model --tag s500k_all

# train with randomised wind, or fine-tune a saved agent in wind
python src/dqn_scratch.py --seed 0 --total-steps 500000 --train-wind --tag wind500k
python src/dqn_scratch.py --seed 0 --total-steps 150000 --init-from results/scratch/dqn_s500k_all_s0_model.pt \
    --train-wind --double --grad-clip 10 --lr 1e-4 --lr-final 1e-5 --eps-start 0.1 --eps-min 0.05 --tag wind_ft

# unit tests (42 tests, under a minute): replay buffer, epsilon schedule, TD and Double DQN
# targets, determinism, the new optional flags (except --init-from), tabular updates
pip install pytest && python -m pytest -q tests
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

And the later experiments (each run is one CPU core; 500k steps take roughly 7 to 25 minutes depending on how many run in parallel):

```bash
for s in 0 1 2 3 4; do python src/dqn_scratch.py --seed $s --total-steps 500000 --save-model --tag long500k; done
for s in 0 1 2 3 4; do python src/dqn_scratch.py --seed $s --total-steps 500000 --keep-best --save-model --tag long500k_best; done
bash run_stability.sh            # 20 runs: each stabiliser alone and all three, 5 seeds
bash run_replication.sh          # 26 runs: every exploration scheme brought to 10 seeds (150k steps)
bash run_exploration_stable.sh   # 15 runs: the exploration comparison on the stabilised learner
bash run_wind.sh                 # 15 runs: the three attempts at training in wind
python src/analyze_failures_scratch.py # how the test episodes end -> figure and JSON
python src/eval_wind.py                # wind test without retraining -> figure and JSON
python src/eval_wind.py --tags s500k_all,wind500k,wind_s500k,wind_ft \
    --out-json results/wind_training_attempts.json --out-fig figures/scratch/wind_training_attempts.png
python src/stats_scratch.py            # every table of the later sections -> results/stats_scratch.md, plus 4 figures
python src/make_extension_gifs.py collapse   # also: wind10, wind (needs ffmpeg)
```

## Layout

```
src/dqn_scratch.py        DQN from scratch — replay, target net, eps-greedy/Boltzmann, reward ablation,
                          plus optional Double DQN, gradient clipping, lr decay, wind training, fine-tuning
src/dqn.py                DQN reference (Stable-Baselines3)
src/tabular.py            Q-learning and SARSA with state discretization
src/baselines.py          random agent + heuristic controller
src/analyze.py            tables and figures (library + tabular)
src/analyze_scratch.py    tables and figures (from-scratch runs)
src/analyze_exploration.py  exploration + reward-design figures
src/stats_scratch.py      seed-level statistics for every from-scratch run: intervals, permutation,
                          Welch, paired and Fisher tests, replication and stability tables
src/analyze_failures_scratch.py  replays the 100 test episodes and classifies how each one ends
src/eval_wind.py          tests saved agents in wind without retraining
src/record_videos.py      rollout videos
src/record_stages.py      the same agent at 15k / 60k / 150k steps
src/make_showreel.py      the 1080p training showreel (all algorithms, training montage, split screen)
src/pretty_render.py      cinematic renderer drawing the real Box2D state
src/add_facecam.py        overlays the narrator camera (circle, top-right) and voice onto the reel
src/make_extension_gifs.py  split-screen clips for the later experiments
tests/                    42 unit tests, run in CI before the smoke training run
run_ablations.sh          the 14-run target/buffer matrix
run_exploration.sh        the 13-run exploration/reward matrix
run_stability.sh          20 runs: the stabiliser study at 500k steps
run_replication.sh        26 runs: the exploration comparison brought to 10 seeds
run_exploration_stable.sh 15 runs: the exploration comparison on the stabilised learner
run_wind.sh               15 runs: training in wind, three ways
results/stats_scratch.md  every number of the later sections, regenerated by one command
results/scratch/          JSON logs + .pt weights of the from-scratch runs
figures/scratch/          plots for the from-scratch study
videos/                   short rollout clips (also embedded above)
docs/SUNUM_TABAN.md       presentation base ("everything is a signal")
docs/SONUC_OZETI.md       results digest
report/                   LaTeX source of the earlier report draft
```
## AI Use Declaration

| | |
|---|---|
| **AI tool(s) used** | Claude (Anthropic) |
| **Purpose of use** | Very limited use: help with debugging, and asking questions for learning purposes. |
| **Review and responsibility** | We declare that we have reviewed the content generated by artificial intelligence, made the necessary revisions, and are responsible for the accuracy and academic integrity of the submitted work. |
| **Students' full names** | Ahmet Selim Fedakar, Hatice Nur Tanrıverdi, Pedram Sotoudeh |
| **Date** | 25 December 2026 |
