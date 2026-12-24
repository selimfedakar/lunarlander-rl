"""Wind robustness: saved agents tested in wind with no retraining.

The wind500k and wind_s500k tags were trained with --train-wind (wind levels mixed
during training; wind_s500k also uses Double DQN, gradient clipping and lr decay);
all other tags were trained in still air.

Every agent in this repo was trained on gym.make("LunarLander-v3") with the
default enable_wind=False. This script re-runs the final test protocol
(100 greedy episodes, env.reset(seed=20_000_000 + i)) on windy variants of the
environment and records how much of the performance survives.

Wind mapping (Gymnasium 1.x LunarLander-v3):
    wind_power W in {0, 5, 10, 15, 20}, turbulence_power T = W / 10
    W = 0 means enable_wind=False (the training environment itself);
    W > 0 means enable_wind=True, wind_power=W, turbulence_power=W/10.
Gymnasium recommends 0 <= wind_power <= 20 and 0 <= turbulence_power <= 2,
so W = 20, T = 2.0 is the strongest recommended setting. Wind and turbulence
are only applied on steps where neither leg is in ground contact.

Agents:
    (a) saved scratch DQN networks results/scratch/dqn_<tag>_s<seed>_model.pt
        for each tag in --tags (missing seeds are skipped with a note);
    (b) Gymnasium's hand-written heuristic controller (deterministic, one run).

Outcome classes follow src/failure_analysis.py (mutually exclusive, in order):
    success  : return >= 200
    timeout  : truncated (1000 steps) and not terminated
    crash    : last reward == -100 (crash or flew out of screen)
    landed   : anything else (came to rest with return < 200)

At W = 0 each DQN's mean return must equal the stored final_mean in
results/scratch/dqn_<tag>_s<seed>.json to 1e-6 (asserted).

Usage:
    python src/eval_wind.py            # main,s500k_all,wind_ft -> results/wind_robustness.json
    python src/eval_wind.py --tags s500k_all,wind500k,wind_s500k,wind_ft \
        --out-json results/wind_training_attempts.json \
        --out-fig figures/scratch/wind_training_attempts.png
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

WINDS = [0, 5, 10, 15, 20]
N_EPISODES = 100
SEED0 = 20_000_000
RES_DIR = "results/scratch"
# readable legend labels per group; unknown tags fall back to "DQN '<tag>'"
LABELS = {"main": "DQN, still air, 150k steps",
          "long500k": "DQN, still air, 500k steps",
          "wind500k": "DQN, trained in wind from scratch, no stabilisers",
          "s500k_all": "DQN, still air, 500k steps, stabilised",
          "wind_s500k": "DQN, trained in wind from scratch, stabilised",
          "wind_ft": "DQN, stabilised agent fine-tuned in wind (150k steps)",
          "heuristic": "Hand-written rules"}


def turbulence_for(w):
    return w / 10.0


def make_env(w):
    import gymnasium as gym
    if w == 0:
        return gym.make("LunarLander-v3")
    return gym.make("LunarLander-v3", enable_wind=True, wind_power=float(w),
                    turbulence_power=turbulence_for(w))


def run_cell(job):
    """job = (group, seed, wind). Returns per-episode returns and outcome counts."""
    group, seed, w = job
    import torch
    torch.set_num_threads(1)
    from gymnasium.envs.box2d.lunar_lander import heuristic

    if group == "heuristic":
        def policy(env, obs):
            return heuristic(env.unwrapped, obs)
    else:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from dqn_scratch import QNet
        net = QNet()
        net.load_state_dict(torch.load(f"{RES_DIR}/dqn_{group}_s{seed}_model.pt",
                                       map_location="cpu"))
        net.eval()

        def policy(env, obs):
            with torch.no_grad():
                q = net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            return int(q.argmax(1).item())

    env = make_env(w)
    rets, counts = [], {"success": 0, "timeout": 0, "crash": 0, "landed": 0}
    for i in range(N_EPISODES):
        obs, _ = env.reset(seed=SEED0 + i)
        done, G = False, 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(policy(env, obs))
            G += r
            done = term or trunc
        rets.append(G)
        if G >= 200:
            counts["success"] += 1
        elif trunc and not term:
            counts["timeout"] += 1
        elif r == -100:
            counts["crash"] += 1
        else:
            counts["landed"] += 1
    env.close()
    return group, seed, w, rets, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="main,s500k_all,wind_ft")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out-json", "--out", dest="out", default="results/wind_robustness.json")
    ap.add_argument("--out-fig", "--fig", dest="fig", default="figures/scratch/wind_robustness.png")
    a = ap.parse_args()
    workers = max(1, min(a.workers, 2))
    t0 = time.time()

    print("Wind mapping: wind_power W in", WINDS,
          "; turbulence_power = W / 10; W = 0 means enable_wind=False")

    groups = {}  # group -> list of seeds
    for tag in [t.strip() for t in a.tags.split(",") if t.strip()]:
        seeds = []
        for s in range(5):
            if os.path.exists(f"{RES_DIR}/dqn_{tag}_s{s}_model.pt"):
                seeds.append(s)
            else:
                print(f"note: {RES_DIR}/dqn_{tag}_s{s}_model.pt not found, skipping")
        if seeds:
            groups[tag] = seeds
        else:
            print(f"note: no saved models for tag '{tag}', group skipped")
    groups["heuristic"] = [0]

    jobs = [(g, s, w) for g, seeds in groups.items() for s in seeds for w in WINDS]
    with Pool(workers) as pool:
        results = pool.map(run_cell, jobs, chunksize=1)

    cells = {}
    for g, s, w, rets, counts in results:
        cells[(g, s, w)] = (rets, counts)

    # wind-0 reproduction check against the stored final test
    for g, seeds in groups.items():
        if g == "heuristic":
            continue
        for s in seeds:
            stored = json.load(open(f"{RES_DIR}/dqn_{g}_s{s}.json"))["final_mean"]
            got = float(np.mean(cells[(g, s, 0)][0]))
            assert abs(got - stored) < 1e-6, (g, s, got, stored)
            print(f"wind-0 check {g} s{s}: {got:.6f} == stored {stored:.6f} PASS")

    out = {"protocol": {"env": "LunarLander-v3", "episodes": N_EPISODES,
                        "reset_seeds": f"{SEED0} + i, i = 0..{N_EPISODES - 1}",
                        "wind_power": WINDS,
                        "turbulence_power": [turbulence_for(w) for w in WINDS],
                        "mapping": "turbulence_power = wind_power / 10; "
                                   "wind_power 0 means enable_wind=False",
                        "outcome_rules": "success: return >= 200; timeout: truncated "
                                         "and not terminated; crash: last reward == -100; "
                                         "else landed (same order as failure_analysis.py)"},
           "groups": {}}
    for g, seeds in groups.items():
        out["groups"][g] = {"seeds": seeds, "wind": {}}
        for w in WINDS:
            means = np.array([np.mean(cells[(g, s, w)][0]) for s in seeds])
            rate = {k: np.array([cells[(g, s, w)][1][k] for s in seeds], float)
                    / N_EPISODES * 100 for k in ["success", "crash", "timeout", "landed"]}
            entry = {"turbulence_power": turbulence_for(w),
                     "return_mean": float(means.mean()), "return_std": float(means.std()),
                     "per_seed_mean_return": {str(s): float(m) for s, m in zip(seeds, means)},
                     "per_seed_returns": {str(s): [float(x) for x in cells[(g, s, w)][0]]
                                          for s in seeds}}
            for k, v in rate.items():
                entry[f"{k}_pct_mean"] = float(v.mean())
                entry[f"{k}_pct_std"] = float(v.std())
                entry[f"per_seed_{k}_pct"] = {str(s): float(x) for s, x in zip(seeds, v)}
            out["groups"][g]["wind"][str(w)] = entry
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)

    plot(out, a.fig)

    # compact markdown table
    print()
    print("| agent (seeds) | " + " | ".join(f"W={w}, T={turbulence_for(w):g}" for w in WINDS) + " |")
    print("|---|" + "---|" * len(WINDS))
    for g, d in out["groups"].items():
        row = [f"{d['wind'][str(w)]['return_mean']:.1f} ({d['wind'][str(w)]['success_pct_mean']:.0f}%)"
               for w in WINDS]
        print(f"| {g} ({len(d['seeds'])}) | " + " | ".join(row) + " |")
    print()
    print("| agent: crash % / timeout % | " + " | ".join(f"W={w}" for w in WINDS) + " |")
    print("|---|" + "---|" * len(WINDS))
    for g, d in out["groups"].items():
        row = [f"{d['wind'][str(w)]['crash_pct_mean']:.0f} / {d['wind'][str(w)]['timeout_pct_mean']:.0f}"
               for w in WINDS]
        print(f"| {g} | " + " | ".join(row) + " |")
    print()
    print("| agent / seed | " + " | ".join(f"W={w}: return (crash % / timeout %)" for w in WINDS) + " |")
    print("|---|" + "---|" * len(WINDS))
    for g, d in out["groups"].items():
        for s in d["seeds"]:
            row = [f"{d['wind'][str(w)]['per_seed_mean_return'][str(s)]:.1f} "
                   f"({d['wind'][str(w)]['per_seed_crash_pct'][str(s)]:.0f} / "
                   f"{d['wind'][str(w)]['per_seed_timeout_pct'][str(s)]:.0f})" for w in WINDS]
            print(f"| {g} / s{s} | " + " | ".join(row) + " |")
    print(f"\nwrote {a.out} and {a.fig}; runtime {time.time() - t0:.0f}s")


def plot(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Okabe-Ito colour-blind-safe palette
    palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00"]
    markers = ["o", "s", "^", "D", "v", "P"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 4.0), dpi=150, facecolor="white")
    x = np.array(WINDS)
    for idx, (g, d) in enumerate(out["groups"].items()):
        c = "#000000" if g == "heuristic" else palette[idx % len(palette)]
        ls = "--" if g == "heuristic" else "-"
        n = len(d["seeds"])
        label = LABELS.get(g, f"DQN '{g}'")
        for ax, key in zip(axes, ["return", "success_pct"]):
            mean = np.array([d["wind"][str(w)][f"{key}_mean"] for w in WINDS])
            std = np.array([d["wind"][str(w)][f"{key}_std"] for w in WINDS])
            ax.plot(x, mean, ls, color=c, marker=markers[idx % len(markers)],
                    ms=4, lw=1.6, label=label)
            if g != "heuristic" and n > 1:
                ax.fill_between(x, mean - std, mean + std, color=c, alpha=0.18, lw=0)
    axes[0].axhline(200, color="grey", ls=":", lw=1.2, label="+200 (solved)")
    axes[0].set_ylabel("mean test return")
    axes[1].set_ylabel("success rate (%)")
    axes[1].set_ylim(-3, 103)
    for ax in axes:
        ax.set_facecolor("white")
        ax.set_xticks(WINDS)
        ax.set_xticklabels([f"{w}\n(T={turbulence_for(w):g})" for w in WINDS], fontsize=7)
        ax.set_xlabel("wind_power (turbulence_power)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.yaxis.label.set_size(8)
        ax.grid(alpha=0.3, lw=0.5)
    axes[0].set_title("Mean return (band: +-1 std over seeds)", fontsize=8)
    axes[1].set_title("Success rate (return >= 200)", fontsize=8)
    # one shared legend below both panels so it never covers data
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=7, frameon=False)
    n_seeds = sorted({len(d["seeds"]) for g, d in out["groups"].items() if g != "heuristic"})
    fig.suptitle("Tested in wind, no fine-tuning (DQN: mean over "
                 + "/".join(map(str, n_seeds)) + " seeds)", fontsize=10)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
