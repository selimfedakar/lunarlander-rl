"""Classify how the 100 greedy test episodes end for the saved from-scratch DQN agents.

For every tag in --tags and every seed 0-4 with a saved final network at
results/scratch/dqn_<tag>_s<seed>_model.pt, this script replays exactly the final
test of src/dqn_scratch.py (100 greedy episodes, env.reset(seed=20_000_000 + i) on
LunarLander-v3) and assigns each episode to one of four outcomes. The outcome
definitions are copied from src/failure_analysis.py so the categories match
results/failure_analysis.json:
  success              return >= 200
  landed, return < 200 terminated without the -100 crash reward, return < 200
  timeout              truncated at 1000 steps (not terminated); labelled
                       "timeout (1000 steps)" here because most of these agents'
                       timeouts are landed-and-still-firing, not hovering
  crash / out of screen terminated with the final reward == -100

As a proof that the replay is the same test, the mean return measured here must
equal final_mean stored in results/scratch/dqn_<tag>_s<seed>.json to within 1e-6.

long500k_best is tested on its best periodic-eval checkpoint; the 1e-6 check
also proves that its saved _model.pt is that checkpoint and not the last network.

Usage:
    python src/analyze_failures_scratch.py      # tags main,long500k,long500k_best,s500k_all
    python src/analyze_failures_scratch.py --tags main
"""
import argparse
import json
import os
import sys
import time

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from dqn_scratch import QNet  # noqa: E402

torch.set_num_threads(1)

TEST_SEED = 20_000_000
N_TEST = 100
SEEDS = range(5)
OUTCOMES = ["success (return >= 200)", "landed, return < 200",
            "timeout (1000 steps)", "crash / out of screen"]
# readable row labels in the figure; unknown tags fall back to the tag name
ROW_LABELS = {"main": "150k steps", "long500k": "500k steps, last network",
              "long500k_best": "500k steps, best-eval network",
              "s500k_all": "500k steps, all three stabilisers",
              "s500k_double": "500k steps, Double DQN", "s500k_clip": "500k steps, gradient clipping",
              "s500k_lrdecay": "500k steps, learning-rate decay"}
SHORT = {OUTCOMES[0]: "success", OUTCOMES[1]: "landed<200",
         OUTCOMES[2]: "timeout", OUTCOMES[3]: "crash"}


def classify_episode(G, term, trunc, last_r):
    """Same decision order as src/failure_analysis.py:classify."""
    if G >= 200:
        return OUTCOMES[0]
    if trunc and not term:
        return OUTCOMES[2]
    if last_r == -100:
        return OUTCOMES[3]
    return OUTCOMES[1]


@torch.no_grad()
def replay(net, env):
    """Replay the 100 test episodes greedily and return per-episode records.

    Returns are accumulated as a Python float in the same order as
    dqn_scratch.evaluate, so the mean must reproduce final_mean exactly.
    """
    episodes = []
    for i in range(N_TEST):
        obs, _ = env.reset(seed=TEST_SEED + i)
        done, G, n, main, side = False, 0.0, 0, 0, 0
        term = trunc = False
        r = 0.0
        while not done:
            q = net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            a = int(q.argmax(1).item())
            obs, r, term, trunc, _ = env.step(a)
            G += r
            n += 1
            main += int(a == 2)
            side += int(a in (1, 3))
            done = term or trunc
        # observation: x, y, vx, vy, angle, angular vel, leg1 contact, leg2 contact
        # (x and velocities are in the env's normalised observation units; the pad
        # centre is at x = 0)
        episodes.append({
            "episode": i,
            "return": float(G),
            "length": n,
            "main_engine_steps": main,
            "side_engine_steps": side,
            "final_abs_x": float(abs(obs[0])),
            "final_speed": float(np.hypot(obs[2], obs[3])),
            "both_legs": bool(obs[6] > 0.5 and obs[7] > 0.5),
            "terminated": bool(term),
            "truncated": bool(trunc),
            "outcome": classify_episode(G, term, trunc, r),
        })
    return episodes


def summarise(episodes):
    counts = {o: sum(e["outcome"] == o for e in episodes) for o in OUTCOMES}
    out = dict(counts)
    out["mean return"] = float(np.mean([e["return"] for e in episodes]))
    out["mean episode length"] = float(np.mean([e["length"] for e in episodes]))
    out["mean main-engine steps"] = float(np.mean([e["main_engine_steps"] for e in episodes]))
    out["mean side-engine steps"] = float(np.mean([e["side_engine_steps"] for e in episodes]))
    out["mean final |x|"] = float(np.mean([e["final_abs_x"] for e in episodes]))
    out["mean final speed"] = float(np.mean([e["final_speed"] for e in episodes]))
    out["both legs down at end"] = int(sum(e["both_legs"] for e in episodes))
    # per-outcome means of the diagnostic quantities
    by = {}
    for o in OUTCOMES:
        sub = [e for e in episodes if e["outcome"] == o]
        if not sub:
            continue
        by[SHORT[o]] = {
            "n": len(sub),
            "mean return": float(np.mean([e["return"] for e in sub])),
            "mean length": float(np.mean([e["length"] for e in sub])),
            "mean main-engine steps": float(np.mean([e["main_engine_steps"] for e in sub])),
            "mean side-engine steps": float(np.mean([e["side_engine_steps"] for e in sub])),
            "mean final |x|": float(np.mean([e["final_abs_x"] for e in sub])),
            "mean final speed": float(np.mean([e["final_speed"] for e in sub])),
            "both legs down": int(sum(e["both_legs"] for e in sub)),
        }
    out["by outcome"] = by
    return out


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Okabe-Ito colour-blind-safe palette
    colours = {OUTCOMES[0]: "#009E73", OUTCOMES[1]: "#56B4E9",
               OUTCOMES[2]: "#E69F00", OUTCOMES[3]: "#D55E00"}
    rows, labels, gaps = [], [], []
    for tag, per_seed in results.items():
        if rows:
            gaps.append(len(rows) + len(gaps))
        for seed, s in per_seed["seeds"].items():
            rows.append(s)
            labels.append(f"{ROW_LABELS.get(tag, tag)}, s{seed}  (return {s['mean return']:.0f})")
    # y positions with one blank slot between tag groups, top to bottom
    ys, y, gi = [], 0, 0
    for k in range(len(rows)):
        while gi < len(gaps) and gaps[gi] == y:
            y += 1
            gi += 1
        ys.append(y)
        y += 1
    ys = [max(ys) - v for v in ys]

    fig, ax = plt.subplots(figsize=(7.0, 0.42 * (max(ys) + 1) + 1.6), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    for yv, s in zip(ys, rows):
        left = 0
        for o in OUTCOMES:
            w = s[o]
            ax.barh(yv, w, left=left, color=colours[o], edgecolor="white",
                    linewidth=0.8, height=0.75)
            if w >= 6:
                ax.text(left + w / 2, yv, str(w), ha="center", va="center",
                        fontsize=7, color="black")
            left += w
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, max(ys) + 0.6)
    ax.set_xlabel("share of the 100 test episodes (%)", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("How the 100 test episodes end, per seed", fontsize=10, pad=34)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colours[o]) for o in OUTCOMES]
    # legend sits between title and bars so its position does not depend on row count
    ax.legend(handles, OUTCOMES, ncol=2, fontsize=7, frameon=False,
              loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tags", default="main,long500k,long500k_best,s500k_all")
    p.add_argument("--results-dir", default="results/scratch")
    p.add_argument("--out-json", default="results/failure_analysis_scratch.json")
    p.add_argument("--out-fig", default="figures/scratch/failure_outcomes.png")
    a = p.parse_args()

    t0 = time.time()
    env = gym.make("LunarLander-v3")
    results = {}
    for tag in [t.strip() for t in a.tags.split(",") if t.strip()]:
        per_seed = {}
        for seed in SEEDS:
            base = os.path.join(a.results_dir, f"dqn_{tag}_s{seed}")
            if not (os.path.exists(base + "_model.pt") and os.path.exists(base + ".json")):
                print(f"note: skipping {tag} seed {seed} (model or json missing)")
                continue
            with open(base + ".json") as f:
                stored = json.load(f)
            if stored.get("config", {}).get("keep_best"):
                print(f"note: {tag} seed {seed} was tested on its best checkpoint "
                      f"(step {stored.get('best_step')}); the 1e-6 check below verifies "
                      f"that the saved model is that checkpoint")
            net = QNet()
            net.load_state_dict(torch.load(base + "_model.pt", map_location="cpu"))
            net.eval()
            eps = replay(net, env)
            s = summarise(eps)
            diff = abs(s["mean return"] - stored["final_mean"])
            assert diff <= 1e-6, (
                f"{tag} s{seed}: replay mean {s['mean return']!r} != stored final_mean "
                f"{stored['final_mean']!r} (diff {diff:.3e})")
            s["stored final_mean"] = stored["final_mean"]
            s["abs diff vs stored final_mean"] = diff
            s["episodes"] = eps
            per_seed[str(seed)] = s
        if not per_seed:
            continue
        agg = {}
        for o in OUTCOMES:
            pct = np.array([v[o] for v in per_seed.values()], dtype=float)  # n = 100
            agg[o] = {"mean %": float(pct.mean()), "std %": float(pct.std(ddof=0))}
        rets = np.array([v["mean return"] for v in per_seed.values()])
        agg["mean return"] = {"mean": float(rets.mean()), "std": float(rets.std(ddof=0))}
        agg["n seeds"] = len(per_seed)
        agg["std convention"] = "population std (ddof=0) across seeds"
        results[tag] = {"seeds": per_seed, "aggregate": agg}

    if not results:
        print("nothing to analyse")
        return

    os.makedirs(os.path.dirname(a.out_json), exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump(results, f, indent=1)
    plot(results, a.out_fig)

    print("| tag / seed | return | success % | landed<200 % | timeout % | crash % |")
    print("|---|---:|---:|---:|---:|---:|")
    for tag, r in results.items():
        for seed, s in r["seeds"].items():
            print(f"| {tag} / s{seed} | {s['mean return']:.1f} | "
                  + " | ".join(str(s[o]) for o in OUTCOMES) + " |")
        g = r["aggregate"]
        print(f"| {tag} / mean+-std | {g['mean return']['mean']:.1f} +- {g['mean return']['std']:.1f} | "
              + " | ".join(f"{g[o]['mean %']:.1f} +- {g[o]['std %']:.1f}" for o in OUTCOMES) + " |")
    print(f"replay matches stored final_mean within 1e-6 for all "
          f"{sum(len(r['seeds']) for r in results.values())} models")
    print(f"wrote {a.out_json} and {a.out_fig} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
