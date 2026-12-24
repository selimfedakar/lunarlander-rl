"""Aggregate the exploration and reward-design ablations (results/scratch/) and
draw the two figures for the README sections Baris asked for.

Groups analysed
  main              : 5 seeds, linear eps 1.0 -> 0.1 over 18k steps (the reference)
  explore_eps01     : 3 seeds, constant eps = 0.1 (never more, never less)
  explore_greedy    : 3 seeds, eps = 0 (pure greedy from step one)
  explore_boltzmann : 3 seeds, a ~ softmax(Q/tau), tau 1.0 -> 0.05 over 18k steps
  reward_nofuel     : 3 seeds, engine fuel penalties cancelled in the TRAINING
                      reward only; evaluation stays in the native reward scale

Figures written to figures/scratch/ (PNG + PDF):
  ablation_exploration : eval curves of the four exploration schemes
  ablation_reward      : eval curves, native reward vs no-fuel-cost training

Usage: .venv/bin/python src/analyze_exploration.py
"""
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

SOLVED = 200.0

COL = {"main": "#2ca02c", "explore_eps01": "#1f77b4", "explore_greedy": "#d62728",
       "explore_boltzmann": "#9467bd", "reward_nofuel": "#ff7f0e"}
LAB = {"main": "decaying eps (1.0 -> 0.1 over 18k)", "explore_eps01": "constant eps = 0.1",
       "explore_greedy": "pure greedy (eps = 0)", "explore_boltzmann": "Boltzmann softmax(Q/tau)",
       "reward_nofuel": "fuel penalty cancelled (training only)"}


# Seeds behind the published tables and figures. Later replication seeds (main 5-9,
# the alternatives 3-9) are analysed separately by src/stats_scratch.py, so that this
# script keeps reproducing the original figures exactly.
ORIGINAL_SEEDS = {"main": 5}


def load(tag):
    n = ORIGINAL_SEEDS.get(tag, 3)
    return [json.load(open(f)) for f in sorted(glob.glob(f"results/scratch/dqn_{tag}_s*.json"))
            if "step" not in f and int(f.rsplit("_s", 1)[1].split(".")[0]) < n]


def eval_curve(runs):
    L = min(len(r["eval_log"]) for r in runs)
    X = np.mean([[e["step"] for e in r["eval_log"][:L]] for r in runs], 0)
    Y = np.array([[e["mean_return"] for e in r["eval_log"][:L]] for r in runs])
    return X, Y


def band(ax, tag):
    X, Y = eval_curve(load(tag))
    m, s = Y.mean(0), Y.std(0)
    ax.plot(X, m, color=COL[tag], label=LAB[tag], lw=1.8)
    ax.fill_between(X, m - s, m + s, color=COL[tag], alpha=0.15)


def refline(ax):
    ax.axhline(SOLVED, color="gray", ls=":", lw=1)
    ax.text(0.99, SOLVED + 8, "solved (+200)", color="gray", fontsize=8,
            ha="right", transform=ax.get_yaxis_transform())


def row(tag):
    runs = load(tag)
    m = [r["final_mean"] for r in runs]
    sv = sum(x >= SOLVED for x in m)
    return (f"| {LAB[tag]} | {np.mean(m):.1f} ± {np.std(m):.1f} | "
            f"{np.mean([r['final_success'] for r in runs]):.0%} | {sv} / {len(m)} |")


def main():
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for tag in ["main", "explore_eps01", "explore_greedy", "explore_boltzmann"]:
        band(ax, tag)
    refline(ax)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("greedy eval return (10 episodes)")
    ax.set_title("Exploration schemes, same DQN underneath (mean ± std across seeds)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig("figures/scratch/ablation_exploration.pdf")
    fig.savefig("figures/scratch/ablation_exploration.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for tag in ["main", "reward_nofuel"]:
        band(ax, tag)
    refline(ax)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("greedy eval return (native reward)")
    ax.set_title("Reward design: cancelling the fuel penalty (training signal only)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig("figures/scratch/ablation_reward.pdf")
    fig.savefig("figures/scratch/ablation_reward.png", dpi=150)

    print("| Exploration | Return (mean ± std) | Success | Solved |")
    print("|---|---|---|---|")
    for tag in ["main", "explore_eps01", "explore_greedy", "explore_boltzmann"]:
        print(row(tag))
    print()
    print("| Training signal | Return (mean ± std) | Success | Solved |")
    print("|---|---|---|---|")
    for tag in ["main", "reward_nofuel"]:
        print(row(tag))


if __name__ == "__main__":
    main()
