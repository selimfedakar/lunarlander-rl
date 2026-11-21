"""Fill the @@TOKENS@@ in report/main.tex and docs/index.html. Run from the repo root
after src/analyze.py. (Helper used while writing; numbers come from results/*.json.)"""
import glob
import json

import numpy as np


def runs(pat):
    return [json.load(open(f)) for f in sorted(glob.glob(pat))]


def ms(rs, key="final_mean", scale=1.0):
    v = np.array([r[key] for r in rs]) * scale
    return v.mean(), v.std()


def reach(rs, thr=0.0):
    eps = []
    for r in rs:
        for e in r["eval_log"]:
            if e["mean_return"] >= thr:
                eps.append(e["episode"])
                break
    return len(eps), np.mean(eps), np.std(eps)


M = {k: runs(f"results/main/{k}_s*.json") for k in ["random", "heuristic", "qlearning", "sarsa", "dqn"]}
M["best"] = runs("results/best/dqn_s*.json")
for k, v in M.items():
    assert len(v) == 5, k

qsteps = np.mean([sum(r["train_lengths"]) for r in M["qlearning"]])
ssteps = np.mean([sum(r["train_lengths"]) for r in M["sarsa"]])
dqneps = np.mean([len(r["train_returns"]) for r in M["dqn"]])
ratio = round(qsteps / 150000)


def pm(m, s, d=1):
    return f"${m:.{d}f} \\pm {s:.{d}f}$".replace("$-", "$-")


def row(name, k, steps, show_reach=True):
    m, s = ms(M[k])
    sm, ss = ms(M[k], "final_success", 100)
    if show_reach:
        n, em, es = reach(M[k])
        rc = f"${em:,.0f} \\pm {es:,.0f}$ ({n}/5)".replace(",", "{,}")
    else:
        rc = "--"
    return f"    {name} & {pm(m, s)} & {pm(sm, ss)} & {rc} & {steps} \\\\"


rows = "\n".join([
    row("Random agent", "random", "--", False),
    row("Tabular Q-learning", "qlearning", f"{qsteps/1e6:.1f}M"),
    row("Tabular SARSA", "sarsa", f"{ssteps/1e6:.1f}M"),
    row("DQN (last network)", "dqn", "150k"),
    row("DQN (best checkpoint)", "best", "150k"),
    "    \\midrule",
    row("Heuristic controller (not learned)", "heuristic", "--", False),
])

A = {k: runs(f"results/abl/{k}_s*.json") for k in
     ["q_bins4", "q_bins8", "q_fastdecay", "q_slowdecay", "dqn_notarget"]}
for k, v in A.items():
    assert len(v) == 3, k
q3 = M["qlearning"][:3]
d3 = M["dqn"][:3]


def arow(factor, setting, rs):
    m, s = ms(rs)
    sm, ss = ms(rs, "final_success", 100)
    return f"    {factor} & {setting} & {pm(m, s)} & {pm(sm, ss)} \\\\"


ablrows = "\n".join([
    arow("Grid resolution", "$B=4$ ($K=16{,}384$)", A["q_bins4"]),
    arow("(Q-learning)", "$B=6$ ($K=186{,}624$), main", q3),
    arow("", "$B=8$ ($K=1{,}048{,}576$)", A["q_bins8"]),
    "    \\midrule",
    arow("$\\varepsilon$ decay", "fast, $d=0.999$", A["q_fastdecay"]),
    arow("(Q-learning)", "medium, $d=0.9997$, main", q3),
    arow("", "slow, $d=0.99985$", A["q_slowdecay"]),
    "    \\midrule",
    arow("Target network", "$C=250$, main", d3),
    arow("(DQN, last network)", "$C=1$ (no target network)", A["dqn_notarget"]),
])

f1 = lambda k, key="final_mean", sc=1.0: f"{ms(M[k], key, sc)[0]:.1f}"
fa = lambda k: f"{ms(A[k])[0]:.1f}"
vis = lambda rs: f"{np.mean([r['visited_states'] for r in rs]):,.0f}".replace(",", "{,}")
dq = [r["final_mean"] for r in M["dqn"]]
bq = [r["final_mean"] for r in M["best"]]
FA = json.load(open("results/failure_analysis.json"))
qn, qe, qs_ = reach(M["qlearning"])
sn, se, ss_ = reach(M["sarsa"])
dn, de, ds_ = reach(M["dqn"])

T = {
    "DQNRET": f1("best"), "DQNSUCC": f"{ms(M['best'], 'final_success', 100)[0]:.0f}",
    "DQNLAST": f1("dqn"),
    "QRET": f1("qlearning"), "QSUCC": f"{ms(M['qlearning'], 'final_success', 100)[0]:.0f}",
    "SRET": f1("sarsa"), "SSUCC": f"{ms(M['sarsa'], 'final_success', 100)[0]:.0f}",
    "RANDRET": f1("random"), "HEURRET": f1("heuristic"),
    "QSTEPSX": str(ratio), "QSTEPS": f"$\\approx${qsteps/1e6:.1f}M",
    "DQNEPS": f"$\\approx${dqneps:.0f}",
    "QTIME": "8--9", "DQNTIME": "9", "TOTALH": "6 CPU-hours (about 3.5 hours of wall-clock time)",
    "RESULTROWS": rows, "ABLROWS": ablrows,
}

T["RESULTSTEXT"] = rf"""
\textbf{{All learners beat the random agent, but only DQN lands reliably.}} The random agent scores {f1('random')}. Tabular Q-learning and SARSA improve this by about 170 points, to {f1('qlearning')} and {f1('sarsa')}, but they land successfully in only {T['QSUCC']}\% and {T['SSUCC']}\% of test episodes. DQN with the best checkpoint reaches {f1('best')} with {T['DQNSUCC']}\% successful landings, which is slightly above the hand-written heuristic controller ({f1('heuristic')}). The gap between DQN and the tabular agents (about 250 points) is far larger than the variation across seeds (std of 20--30 points), so this difference is clearly not noise.

\textbf{{DQN is much more sample-efficient.}} Figure~\ref{{fig:curves}} plots everything against environment steps. DQN's greedy evaluation first reaches a return of 0 after about {de:.0f} episodes (roughly 30k steps). Q-learning needs about {qe:,.0f} episodes (roughly 1M steps) and SARSA about {se:,.0f} episodes (roughly 2.8M steps). In total the tabular agents were trained on about {ratio} times more environment steps than DQN ({qsteps/1e6:.1f}M vs.\ 150k) and still ended about 250 points lower.

\textbf{{Q-learning vs.\ SARSA.}} Q-learning improves faster during training (blue above green in Figure~\ref{{fig:curves}} for most of the run), and its final average is {abs(ms(M['qlearning'])[0]-ms(M['sarsa'])[0]):.0f} points higher. But this final gap is smaller than the seed-to-seed standard deviation of either method ({ms(M['qlearning'])[1]:.1f} and {ms(M['sarsa'])[1]:.1f}), so with 5 seeds we can't claim that one of them is better at the end.

\textbf{{DQN is unstable when we just take the last network.}} The row ``DQN (last network)'' shows what happens if we stop at 150k steps and test whatever network we have: the per-seed test returns are {dq[0]:.1f}, {dq[1]:.1f}, {dq[2]:.1f}, {dq[3]:.1f} and {dq[4]:.1f}. Three seeds solve the task, one is halfway, and seed 3 collapsed completely. The thin red lines in Figure~\ref{{fig:curves}}(b) show this: the greedy evaluation of seed 3 reached about $+230$ at 60k steps and then fell below $-400$. That's why the mean is only {f1('dqn')} with a huge standard deviation of {ms(M['dqn'])[1]:.0f}. To deal with this we added a simple model-selection step: every 10k steps we evaluate the greedy policy on 20 validation episodes (these use different environment seeds from the test episodes), keep a copy of the best network so far, and test that copy at the end. The selected checkpoints were at 150k, 150k, 90k, 60k and 140k steps, and their test returns are {bq[0]:.1f}, {bq[1]:.1f}, {bq[2]:.1f}, {bq[3]:.1f} and {bq[4]:.1f}. All five seeds now solve the task. Figure~\ref{{fig:dist}} shows the same thing for single episodes: the long tail of very bad episodes disappears.

\begin{{figure}}[h]
  \centering
  \includegraphics[width=0.72\linewidth]{{figures/final_dist.pdf}}
  \caption{{Distribution of the test returns of single episodes (5 seeds $\times$ 100 episodes per method). Orange line: median. Dotted line: return of 200. The low outliers of ``DQN (last)'' all come from the collapsed seed 3.}}
  \label{{fig:dist}}
\end{{figure}}

Videos of typical test episodes of every agent are on the project website (section ``Videos'').
"""

T["ABLTEXT"] = rf"""
\textbf{{Grid resolution.}} We expected a clear trade-off: a coarse grid is quick to fill but mixes very different states into one cell, and a fine grid is precise but has too many cells to visit. The result is not that clean. $B=4$ and $B=8$ both end around $+30$ to $+40$ ({fa('q_bins4')} and {fa('q_bins8')}), and our main setting $B=6$ is the worst ({ms(q3)[0]:.1f}). Early in training $B=6$ is actually ahead (Figure~\ref{{fig:abl}}, left) and the other two overtake it after about 12{{,}}000 episodes. Two things are clear from the numbers. First, none of the grids comes close to 200, so the resolution alone isn't what limits the tabular agents. Second, the agents only ever visit a small part of the table: on average {vis(A['q_bins4'])} of 16{{,}}384 cells for $B=4$, {vis(q3)} of 186{{,}}624 for $B=6$ and {vis(A['q_bins8'])} of 1{{,}}048{{,}}576 for $B=8$. We think the position of the bin edges matters as much as their number (for example where the edges for height and vertical speed fall close to touchdown), but we didn't test this separately, so it stays a guess. With only 3 seeds and stds of up to 23 points, part of the gap may also be noise.

\textbf{{Exploration decay.}} The decay rate has a clear effect on the final greedy policy. With the slow schedule ($d=0.99985$), $\varepsilon$ is still about 0.05 at the end of training and the final test return is the worst ({fa('q_slowdecay')}): the agent spent too long acting randomly and its greedy policy isn't ready after 20{{,}}000 episodes. The fast schedule ($d=0.999$, $\varepsilon$ at its minimum after about 4{{,}}600 episodes) learns fastest at the start (Figure~\ref{{fig:abl}}, middle) but ends lower than the medium one ({fa('q_fastdecay')} vs.\ {ms(q3)[0]:.1f}), which fits the idea that it stops exploring before it has seen enough of the state space. The medium schedule is the best of the three, although its lead over the fast one is about the size of its own std.

\textbf{{DQN target network.}} We expected DQN to become unstable without a target network. In our runs it didn't make a measurable difference: with $C=1$ (the target network is copied at every step, so effectively there is none) the final test return is {fa('dqn_notarget')} against {ms(d3)[0]:.1f} for $C=250$, and both have a std of more than 60. Both versions show the same kind of sudden drops in the evaluation return during training (one $C=1$ seed fell to $-682$ at 120k steps and recovered). So in this setting the target network isn't what causes or prevents the collapses we saw. Our guess is that the replay buffer, the Huber loss and gradient clipping already stabilise this small problem, but with 3 seeds this is not a strong conclusion.
"""

T["DISCTEXT"] = rf"""
\textbf{{Why DQN is better.}} We think the main reason is generalisation. In the table every cell is learned on its own, so a lesson learned at one height and speed says nothing about a state that's slightly different, and inside one cell very different situations get the same value. That hurts most exactly where precision matters: in the last metres before touchdown, a small difference in vertical speed decides between a landing ($+100$) and a crash ($-100$), and both can fall in the same cell. The network sees the real numbers and shares what it learns across similar states. The second reason is data reuse. The tabular agents use every transition once. DQN stores transitions in the replay buffer and trains on each of them many times (4 gradient steps of 128 samples for every 4 environment steps). This is how it gets further with {ratio} times fewer environment steps.

\textbf{{On-policy vs.\ off-policy.}} In the textbook cliff-walking example, SARSA learns a safer path than Q-learning because it accounts for its own exploration. We didn't see a clear benefit of that here. SARSA learned more slowly and the final results are within noise of each other. One likely reason is that we evaluate greedily: SARSA's caution only pays off while the agent is still exploring, and by the end $\varepsilon$ is 0.01, so the two targets are almost the same.

\textbf{{Failure cases.}} We classified the 100 test episodes of the seed-0 agents. For Q-learning: {FA['qlearning']['success (return >= 200)']} successes, {FA['qlearning']['landed, return < 200']} landings with a return below 200, {FA['qlearning']['timeout (1000 steps, hovering)']} timeouts and {FA['qlearning']['crash / out of screen']} episodes that end with the $-100$ penalty. SARSA looks the same ({FA['sarsa']['success (return >= 200)']} / {FA['sarsa']['landed, return < 200']} / {FA['sarsa']['timeout (1000 steps, hovering)']} / {FA['sarsa']['crash / out of screen']}). DQN (last network of seed 0) has {FA['dqn']['success (return >= 200)']} successes, {FA['dqn']['timeout (1000 steps, hovering)']} timeout and {FA['dqn']['crash / out of screen']} crashes. Looking at the videos on the website, we see three typical failures:
\begin{{itemize}}
  \item \emph{{Almost landing, then crashing.}} The tabular agents usually fly towards the pad correctly, which is why their average return is around 0 and not around $-180$. But they touch down too hard, tilted, or just next to the pad on sloped ground, and the body hits the surface. In the Q-learning video the lander has both legs down at the edge of the pad and then tips over.
  \item \emph{{Never finishing.}} In about 20\% of tabular test episodes the lander hovers, or stands on the ground while still firing its engines, until the 1000-step limit. The episode only ends with $+100$ when the lander is fully at rest, and the agent hasn't learned to switch everything off. The SARSA video shows this: it stands on both legs next to the pad for hundreds of steps. The shaped reward makes this attractive, since standing still costs nothing while a wrong move near the ground risks $-100$.
  \item \emph{{DQN collapse.}} The worst failure is the late collapse of DQN seed 3 described above. The website shows a video of that network. DQN's remaining failures with a good network are rare hard landings with too much sideways speed.
\end{{itemize}}

\textbf{{Limitations.}} (1) We used 5 seeds for the main results and 3 for the ablations. That's enough to see the big differences (DQN vs.\ tabular), but not the small ones (Q-learning vs.\ SARSA, $C=250$ vs.\ $C=1$, the three grids). (2) When checking the state values after the experiments, we noticed that our clipping range for the angular velocity, $[-2,2]$, is much wider than needed: 98\% of the values in random and heuristic episodes lie within $\pm0.58$. So the grid wastes most of its angular-velocity bins, and a tighter range would probably help the tabular agents. (3) All bins have equal width; finer bins near the ground would make more sense. (4) The DQN hyperparameters come from RL Baselines3 Zoo and we didn't tune them ourselves. (5) Best-checkpoint selection uses only 20 validation episodes per checkpoint, so the choice is itself noisy. (6) Wind and the continuous-action version of the environment were not used.

\textbf{{What we would try next.}} A tighter, non-uniform grid or tile coding for the tabular agents; Double DQN and a decaying learning rate to reduce the instability of DQN; more seeds for the close comparisons; and a policy-gradient method such as PPO as a third family of methods.
"""

T["CONCTEXT"] = rf"""
We formulated \texttt{{LunarLander-v3}} as an MDP and compared tabular Q-learning, tabular SARSA and DQN against a random agent and a hand-written controller. Over 5 seeds and 100 greedy test episodes per seed, DQN with best-checkpoint selection reached an average return of {ms(M['best'])[0]:.1f} $\pm$ {ms(M['best'])[1]:.1f} with {T['DQNSUCC']}\% successful landings after 150k steps, slightly better than the heuristic controller ({f1('heuristic')}). Tabular Q-learning and SARSA reached {f1('qlearning')} and {f1('sarsa')} after about {ratio} times more environment steps: clearly better than random ({f1('random')}), but far from solving the task, and not clearly different from each other. The most useful lesson for us was about stability. Taking the last DQN network gave only {f1('dqn')} on average because one of five seeds collapsed late in training, and a simple checkpoint-selection step fixed this. Our ablations showed that the exploration schedule matters for the tabular agent, that the grid resolution has a surprisingly irregular effect, and that removing the target network made no measurable difference in this setting.
"""

T["QVSS"] = ("Q-learning learns faster, but the final difference is smaller than the "
             "variation across seeds.")

tex = open("report/main.tex").read()
for k, v in T.items():
    tex = tex.replace(f"@@{k}@@", v.strip("\n") if k.endswith("TEXT") else v)
import re
left = re.findall(r"@@\w+@@", tex)
assert not left, left
open("report/main.tex", "w").write(tex)
json.dump({k: v for k, v in T.items() if not k.endswith("TEXT") and not k.endswith("ROWS")},
          open("results/report_numbers.json", "w"), indent=1)
print("filled main.tex;", {k: T[k] for k in ["DQNRET", "DQNSUCC", "DQNLAST", "QRET", "SRET", "QSTEPSX"]})
