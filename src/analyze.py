"""Aggregate results over seeds, print LaTeX-ready tables and draw all figures.

Usage: python src/analyze.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
COL = {"qlearning": "#1f77b4", "sarsa": "#2ca02c", "dqn": "#d62728",
       "random": "#7f7f7f", "heuristic": "#9467bd"}
NAME = {"qlearning": "Q-learning (tabular)", "sarsa": "SARSA (tabular)", "dqn": "DQN",
        "random": "Random agent", "heuristic": "Heuristic controller"}
SMOOTH = 100  # moving-average window (episodes)


def load(pattern):
    runs = [json.load(open(f)) for f in sorted(glob.glob(pattern))]
    return runs


def movavg(x, w=SMOOTH):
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


def curve_vs_steps(runs, grid):
    ys = []
    for r in runs:
        st = steps_of(r)
        if st is None:
            continue
        ys.append(np.interp(grid, st, movavg(r["train_returns"]), left=np.nan, right=np.nan))
    return np.array(ys)


def curve_vs_episodes(runs, n=None):
    L = min(len(r["train_returns"]) for r in runs) if n is None else n
    return np.array([movavg(r["train_returns"])[:L] for r in runs])


def band(ax, x, Y, color, label, ls="-"):
    m, s = np.nanmean(Y, 0), np.nanstd(Y, 0)
    ax.plot(x, m, color=color, label=label, lw=1.6, ls=ls)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.2, lw=0)


def first_reach(run, thr):
    for e in run["eval_log"]:
        if e["mean_return"] >= thr:
            return e["episode"], e.get("step")
    return None, None


def summary(runs, label, thr=0.0):
    finals = np.array([r["final_mean"] for r in runs])
    succ = np.array([100 * r["final_success"] for r in runs])
    row = {"label": label, "n": len(runs), "ret": (finals.mean(), finals.std()),
           "succ": (succ.mean(), succ.std())}
    if "eval_log" in runs[0]:
        eps = []
        steps = []
        for r in runs:
            e, st = first_reach(r, thr)
            if e is not None:
                eps.append(e)
                if st is None and "train_lengths" in r:
                    st = int(np.sum(r["train_lengths"][:e]))
                if st is not None:
                    steps.append(st)
        row["reach"] = (len(eps), np.mean(eps) if eps else np.nan, np.std(eps) if eps else np.nan,
                        np.mean(steps) if steps else np.nan)
    if "train_time_s" in runs[0]:
        row["time"] = np.mean([r["train_time_s"] for r in runs]) / 60
    return row


def fmt(row):
    s = (f"{row['label']:28s} n={row['n']}  return {row['ret'][0]:7.1f} ± {row['ret'][1]:5.1f}"
         f"   success {row['succ'][0]:5.1f} ± {row['succ'][1]:4.1f}%")
    if "reach" in row:
        k, m, sd, st = row["reach"]
        s += f"   reach>=thr {k}/{row['n']} ep {m:.0f} ± {sd:.0f} (steps {st:,.0f})"
    if "time" in row:
        s += f"   time {row['time']:.1f} min"
    return s


def main():
    os.makedirs("figures", exist_ok=True)
    R = {k: load(f"results/main/{k}_s*.json") for k in NAME}
    R = {k: v for k, v in R.items() if v}

    print("=== Main results (100 greedy evaluation episodes per seed; mean ± std over seeds) ===")
    rows = {}
    for k, runs in R.items():
        rows[k] = summary(runs, NAME[k], thr=0.0)
        print(fmt(rows[k]))
    best = load("results/best/dqn_s*.json")
    if best:
        rows["dqn_best"] = summary(best, "DQN + best checkpoint", thr=0.0)
        print(fmt(rows["dqn_best"]))
        print("   best-checkpoint steps:", [r["best_step"] for r in best],
              "per-seed test:", [round(r["final_mean"], 1) for r in best])
    for k in ["qlearning", "sarsa", "dqn"]:
        if k in R:
            print(f"   {k} per-seed test return:", [round(r["final_mean"], 1) for r in R[k]],
                  "success:", [r["final_success"] for r in R[k]],
                  "steps:", [int(steps_of(r)[-1]) if steps_of(r) is not None else None for r in R[k]],
                  "episodes:", [len(r["train_returns"]) for r in R[k]])
    print("DQN reaching eval >= 200:")
    if "dqn" in R:
        print(fmt(summary(R["dqn"], "DQN thr=200", thr=200.0)))
    json.dump({k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()}
               for k, v in rows.items()}, open("results/summary_main.json", "w"), indent=1,
              default=float)

    # ---------- Figure: (a) training return, (b) greedy evaluation return, vs env steps ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for k in ["qlearning", "sarsa", "dqn"]:
        if k not in R:
            continue
        runs = [r for r in R[k] if steps_of(r) is not None]
        if not runs:
            continue
        last = min(steps_of(r)[-1] for r in runs)  # only where all seeds have data
        grid = np.logspace(3.5, np.log10(last), 300)
        w = 20 if k == "dqn" else SMOOTH
        Y = np.array([np.interp(grid, steps_of(r), movavg(r["train_returns"], w)) for r in runs])
        band(axes[0], grid, Y, COL[k], NAME[k])
        # greedy evaluation checkpoints
        L = min(len(r["eval_log"]) for r in runs)
        X, E = [], []
        for r in runs:
            if k == "dqn":
                X.append([e["step"] for e in r["eval_log"][:L]])
            else:
                cs = np.cumsum(r["train_lengths"])
                X.append([cs[e["episode"] - 1] for e in r["eval_log"][:L]])
            E.append([e["mean_return"] for e in r["eval_log"][:L]])
        X, E = np.mean(X, 0), np.array(E)
        if k == "dqn":
            for row in E:
                axes[1].plot(X, row, color=COL[k], lw=0.6, alpha=0.45)
        band(axes[1], X, E, COL[k], NAME[k])
    for k in ["random", "heuristic"]:
        if k in R:
            m = np.mean([r["final_mean"] for r in R[k]])
            for ax in axes:
                ax.axhline(m, color=COL[k], ls="--", lw=1, label=NAME[k])
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Environment steps (log scale)")
        ax.axhline(200, color="k", lw=0.6, ls=":")
    axes[0].set_ylabel("Training return (moving avg.)")
    axes[0].set_title("(a) Training return (with exploration)")
    axes[1].set_ylabel("Greedy evaluation return")
    axes[1].set_title("(b) Greedy evaluation during training")
    axes[0].set_ylim(-300, 300)
    axes[1].set_ylim(-500, 320)
    axes[0].legend(loc="upper left", fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig("figures/curves.pdf")
    fig.savefig("figures/curves.png", dpi=150)
    plt.close(fig)

    # ---------- Ablations ----------
    print("\n=== Ablations (3 seeds) ===")
    q_main3 = [r for r in R.get("qlearning", []) if r["seed"] < 3]
    groups = {
        "Discretization": [("4 bins (K=16,384)", load("results/abl/q_bins4_s*.json")),
                           ("6 bins (K=186,624) [main]", q_main3),
                           ("8 bins (K=1,048,576)", load("results/abl/q_bins8_s*.json"))],
        "Exploration decay": [("fast, d=0.999", load("results/abl/q_fastdecay_s*.json")),
                              ("medium, d=0.9997 [main]", q_main3),
                              ("slow, d=0.99985", load("results/abl/q_slowdecay_s*.json"))],
        "DQN target network": [("target update C=250 [main]",
                                [r for r in R.get("dqn", []) if r["seed"] < 3]),
                               ("no target net (C=1)", load("results/abl/dqn_notarget_s*.json"))],
    }
    abl_rows = {}
    for g, items in groups.items():
        print(f"-- {g}")
        abl_rows[g] = []
        for label, runs in items:
            if runs:
                row = summary(runs, label, thr=0.0)
                if "dqn" not in runs[0]["algo"] and "train_lengths" not in runs[0]:
                    pass
                abl_rows[g].append(row)
                print(fmt(row))
                if g == "Discretization" and "visited_states" in runs[0]:
                    print("    visited states:", np.mean([r["visited_states"] for r in runs]))
    json.dump(abl_rows, open("results/summary_abl.json", "w"), indent=1, default=float)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    palette = ["#ff7f0e", "#1f77b4", "#8c564b"]
    for ax, (g, items) in zip(axes, groups.items()):
        for (label, runs), c in zip(items, palette):
            if not runs:
                continue
            Y = curve_vs_episodes(runs)
            x = np.arange(1, Y.shape[1] + 1)
            step = 20 if Y.shape[1] > 2000 else 1  # thin out long curves (smaller PDF)
            band(ax, x[::step], Y[:, ::step], c, label)
        ax.set_title(g)
        ax.set_xlabel("Training episode")
        ax.legend(fontsize=7.5, loc="lower right")
        ax.set_ylim(-350, 300)
    axes[0].set_ylabel(f"Training return ({SMOOTH}-ep. MA)")
    fig.tight_layout()
    fig.savefig("figures/ablations.pdf")
    fig.savefig("figures/ablations.png", dpi=150)
    plt.close(fig)

    # ---------- Distribution of final evaluation returns ----------
    fig, ax = plt.subplots(figsize=(7, 3.2))
    if best:
        R["dqn_best"] = best
        NAME["dqn_best"] = "DQN + best ckpt"
    NAME["dqn"] = "DQN (last)"
    order = [k for k in ["random", "qlearning", "sarsa", "dqn", "dqn_best", "heuristic"] if k in R]
    data = [np.concatenate([r["final_returns"] for r in R[k]]) for k in order]
    ax.boxplot(data, showfliers=True, flierprops=dict(markersize=2))
    ax.set_xticks(range(1, len(order) + 1), [NAME[k].replace(' (tabular)', '').replace(' controller', '') for k in order], fontsize=8)
    ax.axhline(200, color="k", lw=0.6, ls=":")
    ax.set_ylabel("Evaluation return")
    fig.tight_layout()
    fig.savefig("figures/final_dist.pdf")
    fig.savefig("figures/final_dist.png", dpi=150)
    plt.close(fig)
    for k, d in zip(order, data):
        print(f"{k}: crashes (return < -100): {np.mean(d < -100)*100:.1f}%  "
              f"median {np.median(d):.1f}")


if __name__ == "__main__":
    main()
