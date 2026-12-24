"""Aggregate the from-scratch DQN runs (results/scratch/) and the target/buffer
ablations, draw report-quality figures and print LaTeX + markdown summary tables.

This is the companion to src/analyze.py for the hand-written DQN agent
(src/dqn_scratch.py). It never touches src/analyze.py; the small set of shared
helpers (moving average, step extraction, seed-band plotting) is re-implemented
here so the two analyses stay independent.

Groups analysed
  main                 : 5 seeds, SB3-matched config, 50k replay buffer, target net ON
  notarget_smallbuf    : 3 seeds, target net OFF + 2k buffer (aggressive combo)
  buf2k                : 3 seeds, target net ON, 2k buffer
  buf500               : 3 seeds, target net ON, 500 buffer

Figures written to figures/scratch/ (PNG + PDF):
  scratch_curves       : scratch main 5-seed eval band vs SB3 reference (same config)
  ablation_target      : main vs notarget_smallbuf training curves (the collapse)
  ablation_buffer      : main(50k) vs buf2k vs buf500 training curves
  ablation_final_bars  : final-mean bar/strip across the four groups

Usage: .venv/bin/python src/analyze_scratch.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

SOLVED = 200.0      # LunarLander "solved" threshold
RANDOM_REF = -180.8  # random-agent mean return (from report/main.tex, results/main/random_*)
HEURISTIC_REF = 241.0
SB3_BEST = 248.5     # SB3 DQN, best-checkpoint selection (results/best/)
SB3_LAST = 55.7      # SB3 DQN, last network (one seed collapses -> huge std)

COL = {"main": "#2ca02c", "buf2k": "#ff7f0e", "buf500": "#9467bd",
       "notarget_smallbuf": "#d62728", "sb3": "#1f77b4"}


def load(pattern):
    # Original seeds only (main 0-4, ablations 0-2): later replication seeds of the
    # from-scratch runs are analysed by src/stats_scratch.py, so the published figures
    # of this script stay reproducible. The SB3 reference in results/main is unaffected.
    files = sorted(glob.glob(pattern))
    if pattern.startswith("results/scratch/"):
        n = 5 if "dqn_main_s" in pattern else 3
        files = [f for f in files if int(f.rsplit("_s", 1)[1].split(".")[0]) < n]
    return [json.load(open(f)) for f in files]


def movavg(x, w=50):
    x = np.asarray(x, float)
    c = np.cumsum(np.insert(x, 0, 0))
    out = np.empty_like(x)
    for i in range(len(x)):
        lo = max(0, i - w + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def steps_of(run):
    if "train_steps" in run:
        return np.array(run["train_steps"])
    if "train_lengths" in run:
        return np.cumsum(run["train_lengths"])
    return None


def band(ax, x, Y, color, label, ls="-", alpha=0.2):
    """Plot mean +-1 std band over the seed axis (rows of Y)."""
    m, s = np.nanmean(Y, 0), np.nanstd(Y, 0)
    ax.plot(x, m, color=color, label=label, lw=1.8, ls=ls)
    ax.fill_between(x, m - s, m + s, color=color, alpha=alpha, lw=0)


def eval_curve(runs):
    """Greedy-evaluation mean_return per checkpoint, (steps, Y[seed, ckpt])."""
    L = min(len(r["eval_log"]) for r in runs)
    X = np.mean([[e["step"] for e in r["eval_log"][:L]] for r in runs], 0)
    Y = np.array([[e["mean_return"] for e in r["eval_log"][:L]] for r in runs])
    return X, Y


def train_curve(runs, w=50):
    """Moving-average training return vs env steps, interpolated on a common grid."""
    last = min(steps_of(r)[-1] for r in runs)
    grid = np.linspace(2000, last, 300)
    Y = np.array([np.interp(grid, steps_of(r), movavg(r["train_returns"], w)) for r in runs])
    return grid, Y


def stat_row(label, runs, thr=SOLVED):
    finals = np.array([r["final_mean"] for r in runs])
    succ = np.array([100.0 * r["final_success"] for r in runs])
    return {
        "label": label,
        "n": len(runs),
        "final_mean": float(finals.mean()),
        "final_std": float(finals.std()),
        "per_seed": [round(float(x), 1) for x in finals],
        "succ_mean": float(succ.mean()),
        "succ_std": float(succ.std()),
        "solved": int(np.sum(finals >= thr)),
    }


def refline(ax):
    ax.axhline(SOLVED, color="k", lw=0.9, ls=":", label=f"solved (+{int(SOLVED)})")
    ax.axhline(RANDOM_REF, color="#7f7f7f", lw=0.9, ls="--", label=f"random ({RANDOM_REF})")


def main():
    fig_dir = "figures/scratch"
    os.makedirs(fig_dir, exist_ok=True)

    G = {
        "main": load("results/scratch/dqn_main_s*.json"),
        "notarget_smallbuf": load("results/scratch/dqn_notarget_smallbuf_s*.json"),
        "buf2k": load("results/scratch/dqn_buf2k_s*.json"),
        "buf500": load("results/scratch/dqn_buf500_s*.json"),
    }
    sb3 = load("results/main/dqn_s*.json")  # SB3 reference, same config

    # ---------------------------------------------------------------- tables
    rows = {
        "main": stat_row("from-scratch DQN, 50k buffer [main]", G["main"]),
        "notarget_smallbuf": stat_row("no target net + 2k buffer (aggressive)",
                                      G["notarget_smallbuf"]),
        "buf2k": stat_row("2k buffer, target net on", G["buf2k"]),
        "buf500": stat_row("500 buffer, target net on", G["buf500"]),
    }
    print("=== From-scratch DQN summary (100 greedy eval episodes/seed; mean +- std over seeds) ===")
    for k, r in rows.items():
        print(f"{r['label']:42s} n={r['n']}  final {r['final_mean']:7.1f} +- {r['final_std']:5.1f}"
              f"  success {r['succ_mean']:5.1f} +- {r['succ_std']:4.1f}%"
              f"  solved(>=200) {r['solved']}/{r['n']}  per-seed {r['per_seed']}")

    # SB3 reference (last-net + best-ckpt) printed for the honesty comparison
    sb3_last = np.array([r["final_mean"] for r in sb3])
    print(f"\nSB3 reference (same config): last-net per-seed {[round(x, 1) for x in sb3_last]}"
          f"  mean {sb3_last.mean():.1f} +- {sb3_last.std():.1f}"
          f"  | best-checkpoint mean {SB3_BEST} (results/best/)")

    json.dump(rows, open("results/summary_scratch.json", "w"), indent=1)

    # LaTeX rows
    def tex(r):
        name = r["label"].replace("_", r"\_")
        pm = r"\pm"
        eol = r"\\"
        return (f"{name} & {r['n']} & "
                f"${r['final_mean']:.1f} {pm} {r['final_std']:.1f}$ & "
                f"${r['succ_mean']:.1f} {pm} {r['succ_std']:.1f}$ & {r['solved']}/{r['n']} {eol}")
    print("\n--- LaTeX table rows (final_mean +- std, success %, solved/N) ---")
    for k in ["main", "buf500", "buf2k", "notarget_smallbuf"]:
        print(tex(rows[k]))

    # Markdown table
    print("\n--- Markdown table ---")
    print("| Configuration | N | Final return (mean +- std) | Success % | Solved (>=200) |")
    print("|---|---|---|---|---|")
    for k in ["main", "buf500", "buf2k", "notarget_smallbuf"]:
        r = rows[k]
        print(f"| {r['label']} | {r['n']} | {r['final_mean']:.1f} +- {r['final_std']:.1f} "
              f"| {r['succ_mean']:.1f} +- {r['succ_std']:.1f} | {r['solved']}/{r['n']} |")

    # ---------------------------------------- FIG 1: scratch main vs SB3 reference
    fig, ax = plt.subplots(figsize=(7, 4))
    X, Y = eval_curve(G["main"])
    band(ax, X, Y, COL["main"], "from-scratch DQN (ours, 5 seeds)")
    Xs, Ys = eval_curve(sb3)
    band(ax, Xs, Ys, COL["sb3"], "Stable-Baselines3 DQN (same config, 5 seeds)", ls="--")
    refline(ax)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Greedy evaluation return")
    ax.set_title("Same configuration, two implementations")
    ax.set_ylim(-650, 320)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/scratch_curves.pdf")
    fig.savefig(f"{fig_dir}/scratch_curves.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------- FIG 2: target-network ablation (collapse)
    fig, ax = plt.subplots(figsize=(7, 4))
    gm, Ym = train_curve(G["main"])
    band(ax, gm, Ym, COL["main"], "with target net + 50k buffer [main]")
    gn, Yn = train_curve(G["notarget_smallbuf"])
    band(ax, gn, Yn, COL["notarget_smallbuf"], "no target net + 2k buffer")
    refline(ax)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Training return (50-ep. moving avg.)")
    ax.set_title("Turn the target network off and shrink the buffer: the net diverges")
    ax.set_ylim(-900, 300)   # chosen to show the full collapse of the no-target runs
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/ablation_target.pdf")
    fig.savefig(f"{fig_dir}/ablation_target.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------- FIG 3: buffer-size sweep
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, lbl in [("main", "50k buffer [main]"), ("buf2k", "2k buffer"),
                   ("buf500", "500 buffer")]:
        g, Y = train_curve(G[k])
        band(ax, g, Y, COL[k], lbl)
    refline(ax)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Training return (50-ep. moving avg.)")
    ax.set_title("Replay-buffer sweep (target network on in all three)")
    ax.set_ylim(-350, 300)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/ablation_buffer.pdf")
    fig.savefig(f"{fig_dir}/ablation_buffer.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------- FIG 4: final-mean bars + seed strips
    fig, ax = plt.subplots(figsize=(7.5, 4))
    order = ["main", "buf500", "buf2k", "notarget_smallbuf"]
    labels = ["main\n(50k buf)", "buf500", "buf2k", "notarget\n+2k buf"]
    for i, k in enumerate(order):
        r = rows[k]
        ax.bar(i, r["final_mean"], color=COL[k], alpha=0.5,
               yerr=r["final_std"], capsize=4, width=0.6)
        seeds = np.array(r["per_seed"], float)
        jitter = (np.arange(len(seeds)) - (len(seeds) - 1) / 2) * 0.08
        ax.scatter(i + jitter, seeds, color=COL[k], edgecolor="k",
                   zorder=3, s=36, linewidth=0.6)
    ax.axhline(SOLVED, color="k", lw=0.9, ls=":", label=f"solved (+{int(SOLVED)})")
    ax.axhline(RANDOM_REF, color="#7f7f7f", lw=0.9, ls="--", label=f"random ({RANDOM_REF})")
    ax.axhline(SB3_BEST, color=COL["sb3"], lw=0.9, ls="-.", label=f"SB3 best-ckpt ({SB3_BEST})")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Final greedy evaluation return")
    ax.set_title("Final return by configuration (bar = seed mean +- std, dots = seeds)")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/ablation_final_bars.pdf")
    fig.savefig(f"{fig_dir}/ablation_final_bars.png", dpi=150)
    plt.close(fig)

    print(f"\nWrote figures to {fig_dir}/: scratch_curves, ablation_target, "
          f"ablation_buffer, ablation_final_bars (PNG + PDF each)")


if __name__ == "__main__":
    main()
