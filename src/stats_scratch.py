"""Seed-level statistics for the from-scratch DQN runs in results/scratch/.

What it computes (for every tag that exists on disk; missing tags are skipped
with a printed note, so the script can be re-run as new runs arrive):

  1. Per-tag summary: number of seeds, mean of the per-seed final_mean (the
     100-episode greedy test mean of each run), the across-seed std with both
     conventions (sample, ddof=1, and population, ddof=0), a 95% t-interval for
     the mean across seeds, mean success rate, seeds solved (final_mean >= 200),
     and a 95% hierarchical bootstrap interval over all pooled test episodes
     (resample seeds with replacement, then the 100 episodes within each drawn
     seed with replacement; 10000 resamples, rng seed 0).
  2. Pairwise comparisons on per-seed means: difference of means, Welch t with
     Welch-Satterthwaite df and a two-sided p, and an exact two-sided
     permutation test that enumerates every assignment of the pooled per-seed
     means to the two groups. For main vs long500k (same seeds, identical first
     150k steps) also the paired per-seed differences with a paired t-interval
     and an exact sign-flip test.
  3. Determinism check (if long500k exists): long500k's periodic evals at
     10k..150k must equal main's eval_log exactly (max abs diff < 1e-9).
  4. figures/scratch/budget_500k.png (if long500k exists): periodic greedy
     eval return vs steps 0..500k.

Seed subsets. main and the three exploration tags were first published with
seeds 0-4 (main) and 0-2 (exploration). A later replication added seeds 5-9
(main) and 3-9 (exploration). The headline rows in sections 1-2 always use the
ORIGINAL seeds, so they reproduce the published numbers no matter how many
seeds are on disk. Further sections report the same tags on "replication
seeds only" and "all seeds", with the same pairwise comparisons; the
replication seeds were not looked at when the original claims were written,
so the replication-only comparison is an out-of-sample check.

500k section. Summary rows for long500k, long500k_best, the stability study
(s500k_double, s500k_clip, s500k_lrdecay, s500k_all) and the wind-trained runs
(wind500k, wind_s500k); comparisons of long500k against each s500k_* variant,
main (seeds 0-4) vs s500k_all, long500k vs long500k_best and long500k_best vs
s500k_all, each with Welch, exact permutation and a paired-by-seed analysis.
A stability metric from eval_log (after step 150k: share of evals >= 200,
minimum eval, and drop from the best eval to the final eval), mean over seeds.
Figures: figures/scratch/stability_500k.png and
figures/scratch/replication_10seeds.png. Every printed table is also written
to results/stats_scratch.md.

Bootstrap reproducibility: the headline pass draws from one generator seeded
with RNG_SEED, in the original tag order, exactly as before; every additional
group uses its own generator default_rng([RNG_SEED, k]) with a fixed k, so
adding groups never changes an existing interval.

Student t CDF and quantiles are computed without scipy: the CDF uses the
identity P(|T| > t) = I_{df/(df+t^2)}(df/2, 1/2), with the regularized
incomplete beta function I evaluated by the Lentz continued fraction
(Numerical Recipes betacf) and log-gamma from math.lgamma; quantiles invert
the CDF by bisection. If scipy is importable it is used only as a cross-check.

Outputs: results/stats_scratch.json, results/stats_scratch.md (markdown tables,
also on stdout), figures/scratch/budget_500k.png (+ .pdf),
figures/scratch/stability_500k.png, figures/scratch/replication_10seeds.png.

Usage: .venv/bin/python src/stats_scratch.py
"""
import glob
import itertools
import json
import math
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

SOLVED = 200.0
N_BOOT = 10000
RNG_SEED = 0
HEADLINE_STEPS = 150_000

TAGS = ["main", "explore_eps01", "explore_greedy", "explore_boltzmann", "reward_nofuel",
        "buf2k", "buf500", "notarget_smallbuf", "long500k", "long500k_best", "wind500k"]

PAIRS = [("main", "explore_eps01"), ("main", "explore_greedy"), ("main", "explore_boltzmann"),
         ("main", "reward_nofuel"), ("main", "long500k"), ("long500k", "long500k_best"),
         ("long500k", "wind500k")]

EXPLORE_TAGS = ["main", "explore_eps01", "explore_greedy", "explore_boltzmann"]
# seeds used when the original claims were written, and the later replication seeds
SUBSETS = {"main": {"original": [0, 1, 2, 3, 4], "replication": [5, 6, 7, 8, 9]}}
for _t in EXPLORE_TAGS[1:]:
    SUBSETS[_t] = {"original": [0, 1, 2], "replication": [3, 4, 5, 6, 7, 8, 9]}
README_QUOTES = {"main": (216.8, 40.2), "explore_eps01": (196.3, 29.3),
                 "explore_greedy": (95.8, 39.7), "explore_boltzmann": (-8.7, 115.3)}

G500 = ["long500k", "long500k_best", "s500k_double", "s500k_clip", "s500k_lrdecay",
        "s500k_all", "wind500k", "wind_s500k", "wind_ft"]
STAB_VARIANTS = ["s500k_double", "s500k_clip", "s500k_lrdecay", "s500k_all"]
NAMES_500K = {"long500k": "baseline (last network)", "s500k_double": "+ Double DQN",
              "s500k_clip": "+ gradient clipping", "s500k_lrdecay": "+ learning-rate decay",
              "s500k_all": "all three"}
NAMES_EXPLORE = {"main": "decaying eps\n(1.0 -> 0.1)", "explore_eps01": "constant\neps = 0.1",
                 "explore_greedy": "pure greedy\n(eps = 0)", "explore_boltzmann": "Boltzmann\nsoftmax(Q/tau)"}

# Okabe-Ito (colour-blind-safe)
OI_BLUE, OI_ORANGE, OI_GREEN, OI_GREY = "#0072B2", "#E69F00", "#009E73", "#7f7f7f"
OI_VERM, OI_PURPLE, OI_SKY = "#D55E00", "#CC79A7", "#56B4E9"
COL_500K = {"long500k": OI_BLUE, "s500k_double": OI_ORANGE, "s500k_clip": OI_PURPLE,
            "s500k_lrdecay": OI_VERM, "s500k_all": OI_GREEN}
COL_EXPLORE = {"main": OI_GREEN, "explore_eps01": OI_BLUE, "explore_greedy": OI_VERM,
               "explore_boltzmann": OI_PURPLE}

# exploration repeated on the stabilised learner; the decaying-eps arm is s500k_all
SX_TAGS = ["s500k_all", "sx_eps01", "sx_greedy", "sx_boltzmann"]
NAMES_SX = {"s500k_all": "decaying eps (1.0 to 0.1)", "sx_eps01": "constant eps = 0.1",
            "sx_greedy": "pure greedy (eps = 0)", "sx_boltzmann": "Boltzmann softmax(Q/tau)"}
COL_SX = {"s500k_all": OI_GREEN, "sx_eps01": OI_BLUE, "sx_greedy": OI_VERM, "sx_boltzmann": OI_PURPLE}
LATE_WINDOW = (110_000, 150_000)  # last five periodic evals of a 150k run

# wind evaluations written by src/eval_wind.py (read only; this script never reruns them)
WIND_JSONS = [
    ("results/wind_robustness.json", "Wind robustness (results/wind_robustness.json)",
     "Saved networks tested in wind with no further training; 100 test episodes per seed and wind level. "
     "wind_power W, turbulence_power T = W / 10, W = 0 is still air. Heuristic = Gymnasium's hand-written "
     "controller (one deterministic run)."),
    ("results/wind_training_attempts.json", "Wind training attempts (results/wind_training_attempts.json)",
     "The three ways of training with wind compared against the still-air stabilised agent: wind500k "
     "(baseline settings, trained in randomised wind), wind_s500k (all three stabilisers, trained in "
     "randomised wind from scratch) and wind_ft (s500k_all of the same seed fine-tuned 150k steps in "
     "randomised wind). Same test protocol as above."),
]

LINES = []  # every printed line, written to results/stats_scratch.md at the end


def out(s=""):
    print(s)
    LINES.append(s)


# ---------------------------------------------------------------- t distribution
def _betacf(a, b, x, max_iter=300, eps=1e-15):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc_reg(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    bt = math.exp(lbt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_sf2(t, df):
    """Two-sided p = P(|T| >= |t|) for Student t with (possibly fractional) df."""
    t = abs(float(t))
    if not np.isfinite(t):
        return 0.0
    return betainc_reg(df / 2.0, 0.5, df / (df + t * t))


def t_ppf(q, df):
    """Quantile of Student t (q in (0.5, 1)) by bisection on the CDF."""
    target = 2.0 * (1.0 - q)  # two-sided tail mass at the quantile
    lo, hi = 0.0, 1.0
    while t_sf2(hi, df) > target:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_sf2(mid, df) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _scipy_crosscheck():
    try:
        from scipy import stats  # noqa: F401
    except ImportError:
        return "scipy not installed; t CDF via regularized incomplete beta (Lentz continued fraction)"
    worst = 0.0
    for df in (2, 2.7, 4, 7.3, 30):
        for t in (0.3, 1.0, 2.5, 6.0):
            worst = max(worst, abs(t_sf2(t, df) - 2 * stats.t.sf(t, df)))
    return f"numpy t CDF cross-checked against scipy: max abs diff {worst:.2e}"


# ---------------------------------------------------------------- data
def load(tag):
    runs = []
    for f in sorted(glob.glob(f"results/scratch/dqn_{tag}_s*.json")):
        if not re.fullmatch(rf"dqn_{re.escape(tag)}_s\d+\.json", os.path.basename(f)):
            continue
        runs.append(json.load(open(f)))
    runs.sort(key=lambda r: r["seed"])
    return runs


def summarize(tag, runs, rng):
    m = np.array([r["final_mean"] for r in runs], float)
    n = len(m)
    sd1 = float(m.std(ddof=1)) if n > 1 else float("nan")
    sd0 = float(m.std(ddof=0))
    if n > 1:
        half = t_ppf(0.975, n - 1) * sd1 / math.sqrt(n)
        tci = [float(m.mean() - half), float(m.mean() + half)]
    else:
        tci = [float("nan")] * 2
    # hierarchical bootstrap: seeds, then episodes within seed
    E = np.array([r["final_returns"] for r in runs], float)  # (n, 100)
    k = E.shape[1]
    si = rng.integers(0, n, size=(N_BOOT, n))
    ei = rng.integers(0, k, size=(N_BOOT, n, k))
    boot = E[si[:, :, None], ei].mean(axis=(1, 2))
    bci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    return {"tag": tag, "seeds": [int(r["seed"]) for r in runs], "n": n,
            "per_seed_final_mean": m.tolist(), "mean": float(m.mean()),
            "std_sample_ddof1": sd1, "std_population_ddof0": sd0, "t95_ci": tci,
            "success_mean": float(np.mean([r["final_success"] for r in runs])),
            "solved": int((m >= SOLVED).sum()),
            "pooled_episode_mean": float(E.mean()), "hier_boot95_ci": bci}


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    t = (a.mean() - b.mean()) / se
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return float(t), float(df), float(t_sf2(t, df))


def perm_exact(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    pool = np.concatenate([a, b])
    N, na = len(pool), len(a)
    obs = abs(a.mean() - b.mean())
    # every assignment of na of the N pooled values to group A (vectorised; 10 vs 10
    # gives C(20, 10) = 184756 assignments)
    combos = np.array(list(itertools.combinations(range(N), na)), dtype=np.int64)
    sa = pool[combos].sum(axis=1)
    diffs = np.abs(sa / na - (pool.sum() - sa) / (N - na))
    tol = 1e-9 * max(1.0, obs)
    p = float(np.mean(diffs >= obs - tol))
    # smallest attainable p: share of assignments tying the most extreme |diff|
    pmin = float(np.mean(diffs >= diffs.max() - tol))
    return p, pmin, len(diffs)


def paired(a, b):
    """Paired analysis of d = b - a (same seeds)."""
    d = np.asarray(b, float) - np.asarray(a, float)
    n = len(d)
    sd = d.std(ddof=1)
    se = sd / math.sqrt(n)
    half = t_ppf(0.975, n - 1) * se
    t = d.mean() / se if se > 0 else float("inf")
    # exact sign-flip test
    obs = abs(d.mean())
    flips = np.array([abs((d * np.array(s)).mean()) for s in itertools.product([1, -1], repeat=n)])
    p_sf = float(np.mean(flips >= obs - 1e-9 * max(1.0, obs)))
    return {"diffs": d.tolist(), "mean_diff": float(d.mean()), "sd_diff_ddof1": float(sd),
            "t95_ci": [float(d.mean() - half), float(d.mean() + half)], "t": float(t),
            "df": n - 1, "p_two_sided": float(t_sf2(t, n - 1)),
            "signflip_exact_p": p_sf, "signflip_min_p": 2.0 / 2 ** n}


def determinism(main_runs, long_runs):
    mm = {r["seed"]: r for r in main_runs}
    out = {}
    for r in long_runs:
        s = r["seed"]
        if s not in mm:
            continue
        ref = {e["step"]: e for e in mm[s]["eval_log"]}
        diffs, steps = [], []
        for e in r["eval_log"]:
            if e["step"] <= HEADLINE_STEPS and e["step"] in ref:
                diffs.append(abs(e["mean_return"] - ref[e["step"]]["mean_return"]))
                diffs.append(abs(e["success_rate"] - ref[e["step"]]["success_rate"]))
                steps.append(e["step"])
        out[int(s)] = {"n_steps_compared": len(steps), "max_abs_diff": float(max(diffs)) if diffs else float("nan")}
    return out


# ---------------------------------------------------------------- subsets and stability
def by_seeds(runs, seeds):
    keep = set(seeds)
    return [r for r in runs if r["seed"] in keep]


def original_runs(tag, runs):
    """Headline subset: the seeds the original claims were based on."""
    return by_seeds(runs, SUBSETS[tag]["original"]) if tag in SUBSETS else runs


def stability(runs):
    """Per-seed stability from eval_log (10-episode greedy evals every 10k steps).

    Returns None when some run has no eval after step 150k (e.g. a 150k fine-tuning run)."""
    per = []
    if any(not any(e["step"] > HEADLINE_STEPS for e in r["eval_log"]) for r in runs):
        return None
    for r in runs:
        ev = r["eval_log"]
        vals = np.array([e["mean_return"] for e in ev], float)
        late = np.array([e["mean_return"] for e in ev if e["step"] > HEADLINE_STEPS], float)
        ib = int(np.argmax(vals))
        per.append({"seed": int(r["seed"]), "n_evals_after_150k": int(len(late)),
                    "frac_evals_ge200_after_150k": float(np.mean(late >= SOLVED)),
                    "min_eval_after_150k": float(late.min()),
                    "best_eval": float(vals[ib]), "best_eval_step": int(ev[ib]["step"]),
                    "final_eval": float(vals[-1]),
                    "drop_best_to_final": float(vals[ib] - vals[-1])})
    keys = ["frac_evals_ge200_after_150k", "min_eval_after_150k", "best_eval",
            "final_eval", "drop_best_to_final"]
    agg = {k: float(np.mean([p[k] for p in per])) for k in keys}
    return {"per_seed": per, "mean_over_seeds": agg}


def fisher_exact_2x2(a, b, c, d):
    """Two-sided Fisher exact test for [[a, b], [c, d]] (rows = groups, cols = solved / not).

    Sums the hypergeometric probabilities of every table with the same margins that is
    no more likely than the observed one (math.comb, no scipy)."""
    n1, n2, k = a + b, c + d, a + c
    N = n1 + n2
    den = math.comb(N, k)

    def pr(x):
        return math.comb(n1, x) * math.comb(n2, k - x) / den

    p_obs = pr(a)
    p = sum(pr(x) for x in range(max(0, k - n2), min(n1, k) + 1) if pr(x) <= p_obs * (1 + 1e-9))
    return min(1.0, p)


def late_window(runs, lo=LATE_WINDOW[0], hi=LATE_WINDOW[1]):
    """Per seed: mean of the periodic evals in [lo, hi], and whether any eval reached +200."""
    per = []
    for r in runs:
        w = [e["mean_return"] for e in r["eval_log"] if lo <= e["step"] <= hi]
        per.append({"seed": int(r["seed"]), "n_evals": len(w), "late_mean": float(np.mean(w)),
                    "best_eval": float(max(e["mean_return"] for e in r["eval_log"])),
                    "ever_200": bool(max(e["mean_return"] for e in r["eval_log"]) >= SOLVED)})
    v = np.array([p["late_mean"] for p in per])
    n = len(v)
    half = t_ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
    return {"per_seed": per, "n": n, "mean": float(v.mean()), "std_population_ddof0": float(v.std(ddof=0)),
            "t95_ci": [float(v.mean() - half), float(v.mean() + half)],
            "seeds_ever_200": int(sum(p["ever_200"] for p in per))}


def stability_table(stab):
    out("| tag | seeds | evals >= 200 after 150k | min eval after 150k | best eval | final eval | "
        "drop best to final | per-seed share >= 200 |")
    out("|---|---|---|---|---|---|---|---|")
    for t, st in stab.items():
        g = st["mean_over_seeds"]
        out(f"| {t} | {seedstr([p['seed'] for p in st['per_seed']])} | {g['frac_evals_ge200_after_150k']:.0%} | "
            f"{g['min_eval_after_150k']:.1f} | {g['best_eval']:.1f} | {g['final_eval']:.1f} | "
            f"{g['drop_best_to_final']:.1f} | "
            + ", ".join(f"{p['frac_evals_ge200_after_150k']:.0%}" for p in st["per_seed"]) + " |")
    out()


def wind_section(path, title, desc):
    """Emit the tables of one eval_wind.py json (returns the parsed json, or None if missing)."""
    if not os.path.exists(path):
        out(f"note: {path} not found, wind section skipped")
        out()
        return None
    d = json.load(open(path))
    winds = d["protocol"]["wind_power"]
    turb = d["protocol"]["turbulence_power"]
    out(f"## {title}")
    out()
    out(desc)
    out()
    out("Mean return across seeds (success %):")
    out()
    out("| agent (seeds) | " + " | ".join(f"W={w}, T={t:g}" for w, t in zip(winds, turb)) + " |")
    out("|---|" + "---|" * len(winds))
    for g, gd in d["groups"].items():
        out(f"| {g} ({len(gd['seeds'])}) | " + " | ".join(
            f"{gd['wind'][str(w)]['return_mean']:.1f} ({gd['wind'][str(w)]['success_pct_mean']:.0f}%)"
            for w in winds) + " |")
    out()
    out("Crash % / timeout % (mean across seeds):")
    out()
    out("| agent | " + " | ".join(f"W={w}" for w in winds) + " |")
    out("|---|" + "---|" * len(winds))
    for g, gd in d["groups"].items():
        out(f"| {g} | " + " | ".join(
            f"{gd['wind'][str(w)]['crash_pct_mean']:.0f} / {gd['wind'][str(w)]['timeout_pct_mean']:.0f}"
            for w in winds) + " |")
    out()
    out("Per seed, mean return (crash % / timeout %):")
    out()
    out("| agent / seed | " + " | ".join(f"W={w}" for w in winds) + " |")
    out("|---|" + "---|" * len(winds))
    for g, gd in d["groups"].items():
        for sd in gd["seeds"]:
            k = str(sd)
            out(f"| {g} / s{sd} | " + " | ".join(
                f"{gd['wind'][str(w)]['per_seed_mean_return'][k]:.1f} "
                f"({gd['wind'][str(w)]['per_seed_crash_pct'][k]:.0f} / "
                f"{gd['wind'][str(w)]['per_seed_timeout_pct'][k]:.0f})" for w in winds) + " |")
    out()
    return d


def compare(a, ra, b, rb, do_paired):
    """Welch + exact permutation on per-seed means (diff = B - A); optional pairing by seed."""
    xa = [r["final_mean"] for r in ra]
    xb = [r["final_mean"] for r in rb]
    t, df, p = welch(xb, xa)
    pp, pmin, nass = perm_exact(xa, xb)
    c = {"A": a, "B": b, "seeds_A": [int(r["seed"]) for r in ra],
         "seeds_B": [int(r["seed"]) for r in rb], "nA": len(xa), "nB": len(xb),
         "mean_A": float(np.mean(xa)), "mean_B": float(np.mean(xb)),
         "diff": float(np.mean(xb) - np.mean(xa)), "welch_t": t, "welch_df": df, "welch_p": p,
         "perm_p": pp, "perm_min_p": pmin, "perm_assignments": nass}
    if do_paired:
        ma = {r["seed"]: r["final_mean"] for r in ra}
        mb = {r["seed"]: r["final_mean"] for r in rb}
        common = sorted(s for s in mb if s in ma)
        if len(common) >= 2:
            c["paired"] = paired([ma[s] for s in common], [mb[s] for s in common])
            c["paired"]["seeds"] = [int(s) for s in common]
    return c


def print_comp_table(comps):
    out("| A | B | seeds A | seeds B | mean A | mean B | diff | Welch t | df | p (Welch) | "
        "p (exact perm) | min attainable p | assignments |")
    out("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in comps:
        out(f"| {c['A']} | {c['B']} | {seedstr(c['seeds_A'])} | {seedstr(c['seeds_B'])} | "
            f"{c['mean_A']:.1f} | {c['mean_B']:.1f} | {c['diff']:+.1f} | {c['welch_t']:+.2f} | "
            f"{c['welch_df']:.2f} | {c['welch_p']:.3f} | {c['perm_p']:.4f} | {fmt_p(c['perm_min_p'])} | "
            f"{c['perm_assignments']} |")
    out()


def fmt_p(p):
    return f"{p:.4f}" if p >= 1e-3 else f"{p:.1e}"


def print_per_seed(tags, runs, orig_marker):
    out("| tag | per-seed final_mean (seed: value) |")
    out("|---|---|")
    for t in tags:
        if t not in runs:
            continue
        orig = set(SUBSETS[t]["original"]) if (orig_marker and t in SUBSETS) else set()
        out(f"| {t} | " + ", ".join(f"s{r['seed']}{'*' if r['seed'] in orig else ''}: {r['final_mean']:.1f}"
                                    for r in runs[t]) + " |")
    out()


def print_paired_table(comps):
    rows = [c for c in comps if "paired" in c]
    if not rows:
        return
    out("Paired by seed (d = B - A per seed; exact sign-flip test over all 2^n sign patterns):")
    out()
    out("| A | B | seeds | per-seed d | mean d | 95% paired t-CI | p (paired t) | "
        "p (sign-flip) | min attainable p |")
    out("|---|---|---|---|---|---|---|---|---|")
    for c in rows:
        pr = c["paired"]
        out(f"| {c['A']} | {c['B']} | {seedstr(pr['seeds'])} | "
            + ", ".join(f"{d:+.1f}" for d in pr["diffs"])
            + f" | {pr['mean_diff']:+.1f} | {fmt_ci(pr['t95_ci'])} | {pr['p_two_sided']:.3f} | "
              f"{pr['signflip_exact_p']:.4f} | {pr['signflip_min_p']:.4f} |")
    out()


def seedstr(seeds):
    s = sorted(seeds)
    if s and s == list(range(s[0], s[-1] + 1)) and len(s) > 2:
        return f"{s[0]}-{s[-1]}"
    return ",".join(str(x) for x in s)


def print_summary_header(first_col="tag"):
    out(f"| {first_col} | seeds | n | mean | std ddof=1 | std ddof=0 | 95% t-CI (seeds) | success | "
        "solved | pooled ep. mean | 95% hier. bootstrap |")
    out("|---|---|---|---|---|---|---|---|---|---|---|")


def print_summary_row(label, s):
    out(f"| {label} | {seedstr(s['seeds'])} | {s['n']} | {s['mean']:.1f} | {s['std_sample_ddof1']:.1f} | "
        f"{s['std_population_ddof0']:.1f} | {fmt_ci(s['t95_ci'])} | {s['success_mean']:.0%} | "
        f"{s['solved']} / {s['n']} | {s['pooled_episode_mean']:.1f} | {fmt_ci(s['hier_boot95_ci'])} |")


def eval_curves(runs):
    L = min(len(r["eval_log"]) for r in runs)
    X = np.array([e["step"] for e in runs[0]["eval_log"][:L]], float)
    Y = np.array([[e["mean_return"] for e in r["eval_log"][:L]] for r in runs])
    return X, Y


# ---------------------------------------------------------------- figures
def budget_figure(main_s, long_s, long_runs, best_s=None):
    X, Y = eval_curves(long_runs)
    m, s = Y.mean(0), Y.std(0)

    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    for i, y in enumerate(Y):
        ax.plot(X, y, color=OI_BLUE, lw=0.7, alpha=0.35,
                label=f"single seed ({len(Y)} seeds)" if i == 0 else None)
    ax.fill_between(X, m - s, m + s, color=OI_BLUE, alpha=0.15, lw=0)
    ax.plot(X, m, color=OI_BLUE, lw=2.0, label="mean across seeds (band: ± 1 std, ddof=0)")
    ax.axvline(HEADLINE_STEPS, color="black", ls="--", lw=1)
    ax.text(HEADLINE_STEPS + 6000, 0.97, "headline budget (150k)", fontsize=8,
            transform=ax.get_xaxis_transform(), ha="left", va="top")
    ax.axhline(SOLVED, color=OI_GREY, ls=":", lw=1)
    ax.text(0.99, SOLVED + 8, "solved (+200)", color=OI_GREY, fontsize=8,
            ha="right", transform=ax.get_yaxis_transform())
    ax.plot([], [], " ", label=f"100-ep test @150k: {main_s['mean']:.1f} ± {main_s['std_population_ddof0']:.1f}")
    ax.plot([], [], " ", label=f"100-ep test @500k: {long_s['mean']:.1f} ± {long_s['std_population_ddof0']:.1f}")
    if best_s is not None:
        ax.plot([], [], " ", label=f"100-ep test, best-eval network: {best_s['mean']:.1f} ± "
                                   f"{best_s['std_population_ddof0']:.1f}")
    ax.set_xlim(0, 500_000)
    ax.set_xticks(np.arange(0, 500_001, 100_000))
    ax.set_xticklabels([f"{int(t / 1000)}k" for t in np.arange(0, 500_001, 100_000)])
    ax.set_xlabel("environment steps")
    ax.set_ylabel("greedy eval return (10 episodes)")
    ax.set_title("Training budget: the same DQN run on to 500k steps")
    ax.legend(fontsize=7.5, loc="lower left", framealpha=0.9)
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    fig.savefig("figures/scratch/budget_500k.pdf", facecolor="white")
    fig.savefig("figures/scratch/budget_500k.png", dpi=150, facecolor="white")
    plt.close(fig)


def stability_figure(runs, summ):
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    for tag in ["long500k"] + STAB_VARIANTS:
        if tag not in runs:
            continue
        X, Y = eval_curves(runs[tag])
        m, s = Y.mean(0), Y.std(0)
        c = COL_500K[tag]
        if tag in ("long500k", "s500k_all"):
            ax.fill_between(X, m - s, m + s, color=c, alpha=0.13, lw=0)
        st = summ[tag]
        ax.plot(X, m, color=c, lw=2.0,
                label=f"{NAMES_500K[tag]}: test {st['mean']:.1f} ± {st['std_population_ddof0']:.1f}")
    ax.axvline(HEADLINE_STEPS, color="black", ls="--", lw=1)
    ax.text(HEADLINE_STEPS + 6000, 0.97, "headline budget (150k)", fontsize=8,
            transform=ax.get_xaxis_transform(), ha="left", va="top")
    ax.axhline(SOLVED, color=OI_GREY, ls=":", lw=1)
    ax.text(0.01, SOLVED + 8, "solved (+200)", color=OI_GREY, fontsize=8,
            ha="left", transform=ax.get_yaxis_transform())
    ax.set_xlim(0, 500_000)
    ax.set_xticks(np.arange(0, 500_001, 100_000))
    ax.set_xticklabels([f"{int(t / 1000)}k" for t in np.arange(0, 500_001, 100_000)])
    ax.set_xlabel("environment steps")
    ax.set_ylabel("greedy eval return (10 episodes)")
    n = sorted({len(runs[t]) for t in ["long500k"] + STAB_VARIANTS if t in runs})
    ax.set_title("Stabilisers at 500k steps (mean of " + "/".join(map(str, n)) + " seeds)")
    # legend below the axes so it never hides the early learning curves
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False,
              title="final network, 100-episode test mean ± std (ddof=0); "
                    "bands: ± 1 std across seeds, baseline and all three only",
              title_fontsize=7.5)
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    fig.savefig("figures/scratch/stability_500k.png", dpi=150, facecolor="white")
    plt.close(fig)


def replication_figure(runs, sub_summ):
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    jit = np.random.default_rng(12345)
    for i, tag in enumerate(EXPLORE_TAGS):
        if tag not in runs:
            continue
        c = COL_EXPLORE[tag]
        orig = set(SUBSETS[tag]["original"])
        for r in runs[tag]:
            x = i + jit.uniform(-0.17, 0.17)
            filled = r["seed"] in orig
            ax.plot(x, r["final_mean"], "o", ms=6, mec=c, mew=1.4,
                    mfc=c if filled else "white", zorder=3)
        s = sub_summ[tag]["all"]
        ax.plot([i - 0.3, i + 0.3], [s["mean"]] * 2, color=c, lw=3, solid_capstyle="butt", zorder=2)
        if s["n"] > 1:
            ax.plot([i + 0.34] * 2, s["t95_ci"], color=c, lw=1.4, zorder=2)
            for yy in s["t95_ci"]:
                ax.plot([i + 0.30, i + 0.38], [yy] * 2, color=c, lw=1.4, zorder=2)
        ax.text(i, 1.0, f"{s['mean']:.0f} [{s['t95_ci'][0]:.0f}, {s['t95_ci'][1]:.0f}]",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7.5, color=c)
    ax.axhline(SOLVED, color=OI_GREY, ls=":", lw=1)
    ax.set_xticks(range(len(EXPLORE_TAGS)))
    ax.set_xticklabels([NAMES_EXPLORE[t] + f"\nn = {sub_summ[t]['all']['n'] if t in sub_summ else 0}"
                        for t in EXPLORE_TAGS], fontsize=8)
    ax.set_xlim(-0.55, len(EXPLORE_TAGS) - 0.45)
    ax.set_ylabel("100-episode test mean per seed")
    ax.set_title("Exploration schemes at 150k steps, every seed", pad=18)
    h = [plt.Line2D([], [], ls="", marker="o", ms=6, mec="black", mfc="black"),
         plt.Line2D([], [], ls="", marker="o", ms=6, mec="black", mfc="white"),
         plt.Line2D([], [], color="black", lw=3),
         plt.Line2D([], [], color="black", lw=1.4),
         plt.Line2D([], [], color=OI_GREY, ls=":", lw=1)]
    ax.legend(h, ["original seeds", "replication seeds", "mean, all seeds",
                  "95% t-interval (all seeds)", "solved (+200)"],
              fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    fig.savefig("figures/scratch/replication_10seeds.png", dpi=150, facecolor="white")
    plt.close(fig)


def exploration_stable_figure(runs, summ_sx):
    tags = [t for t in SX_TAGS if t in runs]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.0, 4.4), gridspec_kw={"width_ratios": [1.45, 1]})
    for t in tags:
        X, Y = eval_curves(runs[t])
        m, sd = Y.mean(0), Y.std(0)
        c = COL_SX[t]
        ax.fill_between(X, m - sd, m + sd, color=c, alpha=0.10, lw=0)
        ax.plot(X, m, color=c, lw=2.0, label=NAMES_SX[t])
    ax.axvline(HEADLINE_STEPS, color="black", ls="--", lw=1)
    ax.text(HEADLINE_STEPS + 6000, 0.97, "150k", fontsize=8, transform=ax.get_xaxis_transform(),
            ha="left", va="top")
    ax.axhline(SOLVED, color=OI_GREY, ls=":", lw=1)
    ax.set_xlim(0, 500_000)
    ax.set_xticks(np.arange(0, 500_001, 100_000))
    ax.set_xticklabels([f"{int(v / 1000)}k" for v in np.arange(0, 500_001, 100_000)])
    ax.set_xlabel("environment steps")
    ax.set_ylabel("greedy eval return (10 episodes)")
    ax.set_title("Periodic evals (mean, band: ± 1 std, ddof=0)", fontsize=9)

    jit = np.random.default_rng(54321)
    for i, t in enumerate(tags):
        c = COL_SX[t]
        for r in runs[t]:
            bx.plot(i + jit.uniform(-0.15, 0.15), r["final_mean"], "o", ms=5.5, mec=c, mfc=c, mew=1.2, zorder=3)
        st = summ_sx[t]
        bx.plot([i - 0.28, i + 0.28], [st["mean"]] * 2, color=c, lw=3, solid_capstyle="butt", zorder=2)
        if st["n"] > 1:
            bx.plot([i + 0.33] * 2, st["t95_ci"], color=c, lw=1.4)
            for yy in st["t95_ci"]:
                bx.plot([i + 0.29, i + 0.37], [yy] * 2, color=c, lw=1.4)
        bx.text(i, 1.0, f"{st['mean']:.0f}\n[{st['t95_ci'][0]:.0f}, {st['t95_ci'][1]:.0f}]",
                transform=bx.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=c)
    bx.axhline(SOLVED, color=OI_GREY, ls=":", lw=1)
    bx.set_xticks(range(len(tags)))
    short = {"s500k_all": "decaying eps\n(1.0 to 0.1)", "sx_eps01": "constant\neps = 0.1",
             "sx_greedy": "pure greedy\n(eps = 0)", "sx_boltzmann": "Boltzmann\nsoftmax(Q/tau)"}
    bx.set_xticklabels([short[t] for t in tags], fontsize=7.5)
    bx.set_xlim(-0.5, len(tags) - 0.4)
    bx.set_ylabel("100-episode test mean per seed")
    bx.set_title("Final network, every seed", fontsize=9, pad=26)
    h, lab = ax.get_legend_handles_labels()
    h += [plt.Line2D([], [], color="black", lw=3), plt.Line2D([], [], color="black", lw=1.4),
          plt.Line2D([], [], color=OI_GREY, ls=":", lw=1)]
    lab += ["group mean (right)", "95% t-interval (right)", "solved (+200)"]
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=7.5, frameon=False)
    n = sorted({len(runs[t]) for t in tags})
    fig.suptitle("Exploration schemes on the stabilised learner (500k steps, Double DQN + clip + lr decay; "
                 + "/".join(map(str, n)) + " seeds)", fontsize=10)
    fig.patch.set_facecolor("white")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig("figures/scratch/exploration_stable_500k.png", dpi=150, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- conclusions
def _find(comps, a, b):
    for c in comps:
        if c["A"] == a and c["B"] == b:
            return c
    return None


def _pm(s):
    return f"{s['mean']:.1f} ± {s['std_population_ddof0']:.1f}"


def make_conclusions(v):
    """Careful one-line conclusions; every number is read from the computed results.

    The wording was written against the final data; the numbers are re-read on every run.
    Returns [] if a required group is missing."""
    S, SS, S5, SX = v["summ"], v["sub_summ"], v["summ500"], v["summ_sx"]
    need = EXPLORE_TAGS + ["long500k", "long500k_best", "s500k_all", "s500k_double", "s500k_lrdecay",
                           "s500k_clip", "wind_ft"]
    if not all(t in S or t in S5 or t in SS for t in need) or not all("all" in SS.get(t, {}) for t in EXPLORE_TAGS):
        return []
    C = []
    ma, mr = SS["main"]["all"], SS["main"]["replication"]
    C.append(f"Headline reproduces: the original-seed rows give {_pm(S['main'])}, {_pm(S['explore_eps01'])}, "
             f"{_pm(S['explore_greedy'])} and {_pm(S['explore_boltzmann'])} (ddof=0), and training is "
             "bit-deterministic (max abs diff 0 in both determinism checks).")
    nneg = sum(x < 0 for x in mr["per_seed_final_mean"])
    C.append(f"UNFAVOURABLE: the headline agent does worse out of sample. Replication seeds 5-9 give {_pm(mr)} "
             f"({nneg} seed(s) below 0, worst {min(mr['per_seed_final_mean']):.1f}), all 10 seeds {_pm(ma)} with t-CI {fmt_ci(ma['t95_ci'])} and "
             f"{ma['solved']} / {ma['n']} seeds solved; 216.8 was an optimistic draw.")
    cg, cb = _find(v["comps_rep"], "main", "explore_greedy"), _find(v["comps_rep"], "main", "explore_boltzmann")
    C.append(f"UNFAVOURABLE: the exploration ranking does not survive the out-of-sample check. On replication "
             f"seeds pure greedy is {cg['diff']:+.1f} vs decaying eps (perm p {cg['perm_p']:.2f}) and Boltzmann "
             f"{cb['diff']:+.1f} (p {cb['perm_p']:.2f}); the original greedy result (perm p 0.018) did not replicate.")
    ce, cg2, cb2 = (_find(v["comps_all"], "main", t) for t in EXPLORE_TAGS[1:])
    C.append(f"On all 10 seeds no scheme is distinguishable from decaying eps on the final test mean: constant "
             f"eps 0.1 {ce['diff']:+.1f} (perm p {ce['perm_p']:.2f}), greedy {cg2['diff']:+.1f} "
             f"(p {cg2['perm_p']:.2f}), Boltzmann {cb2['diff']:+.1f} (p {cb2['perm_p']:.2f}).")
    R = v["robust"]
    C.append("The robust view agrees: the mean of the last five evals (110k to 150k) is "
             + ", ".join(f"{t} {R[t]['mean']:.1f}" for t in EXPLORE_TAGS)
             + (", every alternative inside the decaying-eps t-CI " if all(
                 R["main"]["t95_ci"][0] <= R[t]["mean"] <= R["main"]["t95_ci"][1] for t in EXPLORE_TAGS[1:])
                else ", NOT all inside the decaying-eps t-CI ")
             + f"{fmt_ci(R['main']['t95_ci'])}; the widest spread is in seeds whose best 10-episode eval ever "
             "reached +200 (untested, and a single 10-episode eval is noisy): "
             + ", ".join(f"{t} {R[t]['seeds_ever_200']}/{R[t]['n']}" for t in EXPLORE_TAGS) + ".")
    F = {f_["B"]: f_ for f_ in v["fisher"] if f_["subset"] == "all seeds"}
    C.append("Seeds solved, Fisher exact on all 10 seeds: decaying eps "
             f"{F['explore_greedy']['solved_A']}/10 vs greedy {F['explore_greedy']['solved_B']}/10 "
             f"(p {F['explore_greedy']['fisher_p_two_sided']:.3f}, the closest call but not below 0.05), vs "
             f"Boltzmann {F['explore_boltzmann']['solved_B']}/10 (p {F['explore_boltzmann']['fisher_p_two_sided']:.2f}), "
             f"vs constant eps {F['explore_eps01']['solved_B']}/10 (p {F['explore_eps01']['fisher_p_two_sided']:.2f}).")
    cl = _find(v["comps500"], "long500k", "s500k_all")
    st = v["stab"]
    C.append(f"All three stabilisers remove the late collapse: s500k_all {_pm(S5['s500k_all'])}, "
             f"{S5['s500k_all']['solved']}/5 solved, best-to-final eval drop "
             f"{st['s500k_all']['mean_over_seeds']['drop_best_to_final']:.1f} vs "
             f"{st['long500k']['mean_over_seeds']['drop_best_to_final']:.1f} for the baseline "
             f"({_pm(S5['long500k'])}); the test is only suggestive (perm p {cl['perm_p']:.3f}, Welch p "
             f"{cl['welch_p']:.3f}, sign-flip p {cl['paired']['signflip_exact_p']:.3f} with floor 0.0625).")
    C.append(f"Learning-rate decay carries most of the gain ({_pm(S5['s500k_lrdecay'])}); clipping alone gives "
             f"{_pm(S5['s500k_clip'])}; UNFAVOURABLE for Double DQN alone: {_pm(S5['s500k_double'])} with "
             f"{st['s500k_double']['mean_over_seeds']['frac_evals_ge200_after_150k']:.0%} of late evals >= 200, "
             f"below the baseline's {st['long500k']['mean_over_seeds']['frac_evals_ge200_after_150k']:.0%}; no single "
             "stabiliser differs significantly from the baseline.")
    cb_ = _find(v["comps500"], "long500k_best", "s500k_all")
    C.append(f"Keeping the best checkpoint is as good as stabilising: long500k_best {_pm(S5['long500k_best'])} vs "
             f"s500k_all {_pm(S5['s500k_all'])}, diff {cb_['diff']:+.1f}, perm p {cb_['perm_p']:.2f}, "
             "indistinguishable.")
    if all(t in SX for t in SX_TAGS):
        ce_, cg_, cb_x = (_find(v["comps_sx"], "s500k_all", t) for t in SX_TAGS[1:])
        FX = {f_["B"]: f_ for f_ in v["fisher_sx"]}
        stx = v["stab_sx"]
        C.append(f"On the stabilised learner (500k steps) constant eps 0.1 is indistinguishable from decaying eps: "
                 f"{_pm(SX['sx_eps01'])} vs {_pm(SX['s500k_all'])}, diff {ce_['diff']:+.1f}, perm p "
                 f"{ce_['perm_p']:.2f}, {SX['sx_eps01']['solved']}/5 vs {SX['s500k_all']['solved']}/5 solved. At 150k "
                 "the same scheme had two catastrophic seeds out of 10; that the stabilised learner has none is "
                 "consistent with those failures coming from training instability rather than from exploration, "
                 "but this is a hypothesis, not a tested result.")
        C.append(f"Boltzmann falls behind decaying eps on the stabilised learner: {_pm(SX['sx_boltzmann'])}, diff "
                 f"{cb_x['diff']:+.1f}, {sum(d < 0 for d in cb_x['paired']['diffs'])} of 5 paired differences "
                 f"negative, perm p {cb_x['perm_p']:.3f}, Welch p {cb_x['welch_p']:.3f}, sign-flip p "
                 f"{cb_x['paired']['signflip_exact_p']:.4f} (floor). Moderate evidence from one 5-seed experiment "
                 "with no multiple-comparison correction; the 150k exploration ranking failed to replicate, so this "
                 "one needs replication too.")
        lo = sorted(SX["sx_greedy"]["per_seed_final_mean"])
        C.append(f"Pure greedy is bimodal on the stabilised learner: {_pm(SX['sx_greedy'])} with per-seed values "
                 + ", ".join(f"{x:.0f}" for x in lo)
                 + f"; diff {cg_['diff']:+.1f} vs decaying eps, perm p {cg_['perm_p']:.3f} but Welch p "
                 f"{cg_['welch_p']:.3f} and sign-flip p {cg_['paired']['signflip_exact_p']:.3f}, so it is borderline. "
                 f"Its late evals reach 200 in only {stx['sx_greedy']['mean_over_seeds']['frac_evals_ge200_after_150k']:.0%} "
                 f"of cases vs {stx['s500k_all']['mean_over_seeds']['frac_evals_ge200_after_150k']:.0%}. Seeds-solved "
                 f"Fisher tests are not significant for either greedy ({FX['sx_greedy']['solved_B']}/5, p "
                 f"{FX['sx_greedy']['fisher_p_two_sided']:.2f}) or Boltzmann ({FX['sx_boltzmann']['solved_B']}/5, p "
                 f"{FX['sx_boltzmann']['fisher_p_two_sided']:.2f}).")
    cw = _find(v["comps500"], "s500k_all", "wind_ft")
    W = v["wind"].get("results/wind_training_attempts.json")
    if cw is not None and W is not None:
        g = W["groups"]
        w20 = {k: g[k]["wind"]["20"] for k in ("s500k_all", "wind_ft") if k in g}
        w15 = {k: g[k]["wind"]["15"] for k in ("s500k_all", "wind_ft") if k in g}
        C.append(f"UNFAVOURABLE: fine-tuning in wind costs still-air performance. wind_ft {_pm(S5['wind_ft'])} vs "
                 f"s500k_all {_pm(S5['s500k_all'])}: {sum(d < 0 for d in cw['paired']['diffs'])} of "
                 f"{len(cw['paired']['diffs'])} paired differences negative (mean {cw['diff']:+.1f}, "
                 f"paired t-CI {fmt_ci(cw['paired']['t95_ci'])}), perm p {cw['perm_p']:.3f}, Welch p "
                 f"{cw['welch_p']:.3f}, sign-flip p at its floor {cw['paired']['signflip_exact_p']:.4f}.")
        C.append(f"What wind fine-tuning buys is fewer crashes in strong wind, not more return: at W=20 crash "
                 f"{w20['wind_ft']['crash_pct_mean']:.0f}% vs {w20['s500k_all']['crash_pct_mean']:.0f}% and success "
                 f"{w20['wind_ft']['success_pct_mean']:.0f}% vs {w20['s500k_all']['success_pct_mean']:.0f}%, but mean "
                 f"return {w20['wind_ft']['return_mean']:.1f} vs {w20['s500k_all']['return_mean']:.1f} (at W=15 "
                 f"{w15['wind_ft']['return_mean']:.1f} vs {w15['s500k_all']['return_mean']:.1f}); timeouts rise instead, "
                 "and with 5 seeds and wide per-seed spread no wind-level difference was tested for significance.")
        ws = S5.get("wind_s500k")
        if ws is not None:
            C.append(f"UNFAVOURABLE: training in wind from scratch fails even with the stabilisers (wind_s500k "
                     f"{_pm(ws)}, {ws['solved']}/5 solved, no better than wind500k {_pm(S5['wind500k'])}); "
                     f"by contrast {sum(x > 0 for x in S5['wind_ft']['per_seed_final_mean'])}/5 wind_ft seeds keep a "
                     f"positive still-air test mean (wind_s500k: {sum(x > 0 for x in ws['per_seed_final_mean'])}/5).")
    return C


# ---------------------------------------------------------------- main
def fmt_ci(ci):
    return f"[{ci[0]:.1f}, {ci[1]:.1f}]"


def main():
    rng = np.random.default_rng(RNG_SEED)
    all_tags = list(dict.fromkeys(TAGS + G500 + SX_TAGS))
    runs = {}
    for tag in all_tags:
        r = load(tag)
        if not r:
            out(f"note: no runs found for tag '{tag}', skipped")
            continue
        runs[tag] = r
    for tag in G500:
        if tag in runs and len(runs[tag]) < 5:
            out(f"note: {tag} has only {len(runs[tag])} of 5 seeds on disk")
    out(_scipy_crosscheck())
    out()

    # ---------------- 1. headline pass: original seeds, legacy tag order, one rng
    summ = {t: summarize(t, original_runs(t, runs[t]), rng) for t in TAGS if t in runs}
    out("## Per-tag summary (per-seed final_mean = 100 greedy test episodes per seed)")
    out()
    out("Headline rows: main and the exploration tags use their ORIGINAL seeds only "
        "(main 0-4, exploration 0-2), so these rows do not move when replication seeds arrive.")
    out()
    print_summary_header()
    for t, s in summ.items():
        print_summary_row(t, s)
    out()

    conv = {}
    out("## README check (README quotes mean ± std, original seeds)")
    out()
    for t, (mu, sd) in README_QUOTES.items():
        if t not in summ:
            continue
        s = summ[t]
        ok0 = abs(round(s["std_population_ddof0"], 1) - sd) < 0.051
        ok1 = abs(round(s["std_sample_ddof1"], 1) - sd) < 0.051
        conv[t] = {"readme": [mu, sd], "mean_matches": abs(round(s["mean"], 1) - mu) < 0.051,
                   "ddof0_matches": ok0, "ddof1_matches": ok1, "seeds": s["seeds"]}
        out(f"- {t}: README {mu} ± {sd}; computed mean {s['mean']:.1f}, ddof=0 {s['std_population_ddof0']:.1f}"
            f" ({'match' if ok0 else 'no match'}), ddof=1 {s['std_sample_ddof1']:.1f}"
            f" ({'match' if ok1 else 'no match'})")
    readme_ok = bool(conv) and all(v["mean_matches"] and v["ddof0_matches"] for v in conv.values())
    out(f"- headline reproduction (mean and ddof=0 std): {'PASS' if readme_ok else 'FAIL'}")
    out()

    comps = []
    out("## Pairwise comparisons on per-seed means, original seeds (diff = B - A)")
    out()
    out("| A | B | nA | nB | diff | Welch t | df | p (Welch) | p (exact perm) | min attainable p | assignments |")
    out("|---|---|---|---|---|---|---|---|---|---|---|")
    for a, b in PAIRS:
        if a not in summ or b not in summ:
            out(f"| {a} | {b} | skipped: missing tag | | | | | | | | |")
            continue
        c = compare(a, original_runs(a, runs[a]), b, original_runs(b, runs[b]),
                    do_paired=(a, b) == ("main", "long500k"))
        comps.append(c)
        out(f"| {a} | {b} | {c['nA']} | {c['nB']} | {c['diff']:+.1f} | {c['welch_t']:+.2f} | "
            f"{c['welch_df']:.2f} | {c['welch_p']:.3f} | {c['perm_p']:.3f} | {c['perm_min_p']:.4f} | "
            f"{c['perm_assignments']} |")
    out()
    for c in comps:
        if "paired" in c:
            pr = c["paired"]
            out(f"## Paired: {c['B']} - {c['A']}, seeds {pr['seeds']}")
            out()
            out("- per-seed differences: " + ", ".join(f"{d:+.1f}" for d in pr["diffs"]))
            out(f"- mean difference {pr['mean_diff']:+.1f}, sd {pr['sd_diff_ddof1']:.1f}, "
                f"95% paired t-CI {fmt_ci(pr['t95_ci'])}, t = {pr['t']:+.2f} (df {pr['df']}), "
                f"p = {pr['p_two_sided']:.3f}")
            out(f"- exact sign-flip test p = {pr['signflip_exact_p']:.4f} "
                f"(smallest attainable with n = {len(pr['diffs'])}: {pr['signflip_min_p']:.4f})")
            out()

    # ---------------- 2. seed subsets for the exploration comparison
    sub_summ = {}
    k = 1
    for t in EXPLORE_TAGS:
        if t not in runs:
            continue
        sub_summ[t] = {"original": summ[t]}
        for name, seeds in (("replication", SUBSETS[t]["replication"]),
                            ("all", sorted(r["seed"] for r in runs[t]))):
            rr = by_seeds(runs[t], seeds)
            if rr:
                sub_summ[t][name] = summarize(t, rr, np.random.default_rng([RNG_SEED, k]))
            k += 1
    out("## Exploration comparison by seed subset")
    out()
    out("Original seeds: main 0-4, exploration tags 0-2 (the published claims). Replication seeds: "
        "main 5-9, exploration tags 3-9. All seeds: everything on disk (up to 10).")
    out()
    print_summary_header("tag / subset")
    for name in ("original", "replication", "all"):
        for t in EXPLORE_TAGS:
            if t in sub_summ and name in sub_summ[t]:
                print_summary_row(f"{t} / {name}", sub_summ[t][name])
    out()
    n_rep = {t: len(by_seeds(runs.get(t, []), SUBSETS[t]["replication"])) for t in EXPLORE_TAGS}
    out("Per-seed values (* marks an original seed):")
    out()
    print_per_seed(EXPLORE_TAGS, runs, True)
    out("Note: the replication seeds were not looked at when the original claims were written, so the "
        "replication-only rows and comparisons are an out-of-sample check of those claims. "
        "Replication seeds on disk: " + ", ".join(f"{t} {n}/{len(SUBSETS[t]['replication'])}"
                                                  for t, n in n_rep.items()) + ".")
    out()

    comps_all, comps_rep = [], []
    for b in EXPLORE_TAGS[1:]:
        if "main" in runs and b in runs:
            comps_all.append(compare("main", runs["main"], b, runs[b], False))
            ra = by_seeds(runs["main"], SUBSETS["main"]["replication"])
            rb = by_seeds(runs[b], SUBSETS[b]["replication"])
            if len(ra) >= 2 and len(rb) >= 2:
                comps_rep.append(compare("main", ra, b, rb, False))
    out("## Pairwise comparisons, all seeds (diff = B - A)")
    out()
    print_comp_table(comps_all)
    out("## Pairwise comparisons, replication seeds only (out-of-sample; diff = B - A)")
    out()
    if comps_rep:
        print_comp_table(comps_rep)
    else:
        out("not enough replication seeds on disk yet")
        out()

    robust = {t: late_window(runs[t]) for t in EXPLORE_TAGS if t in runs}
    out("## Robust view of the 150k exploration runs (does not hinge on the final snapshot)")
    out()
    out(f"Per seed: mean of the last five periodic 10-episode evals (steps {LATE_WINDOW[0] // 1000}k to "
        f"{LATE_WINDOW[1] // 1000}k), then mean, std (ddof=0) and 95% t-interval across all seeds; and the "
        "number of seeds whose best periodic eval reached +200 at any point during training.")
    out()
    out("| tag | seeds | mean of last 5 evals | std ddof=0 | 95% t-CI (seeds) | seeds ever >= 200 | "
        "per-seed mean of last 5 evals |")
    out("|---|---|---|---|---|---|---|")
    for t, rb in robust.items():
        out(f"| {t} | {seedstr([p['seed'] for p in rb['per_seed']])} | {rb['mean']:.1f} | "
            f"{rb['std_population_ddof0']:.1f} | {fmt_ci(rb['t95_ci'])} | {rb['seeds_ever_200']} / {rb['n']} | "
            + ", ".join(f"s{p['seed']}: {p['late_mean']:.0f}" for p in rb["per_seed"]) + " |")
    out()

    fisher = []
    for name, sel in (("all seeds", None), ("original seeds", "original"), ("replication seeds", "replication")):
        for b in EXPLORE_TAGS[1:]:
            if "main" not in runs or b not in runs:
                continue
            ra = runs["main"] if sel is None else by_seeds(runs["main"], SUBSETS["main"][sel])
            rb_ = runs[b] if sel is None else by_seeds(runs[b], SUBSETS[b][sel])
            sa = sum(r["final_mean"] >= SOLVED for r in ra)
            sb = sum(r["final_mean"] >= SOLVED for r in rb_)
            fisher.append({"subset": name, "A": "main", "B": b, "solved_A": int(sa), "n_A": len(ra),
                           "solved_B": int(sb), "n_B": len(rb_),
                           "fisher_p_two_sided": fisher_exact_2x2(sa, len(ra) - sa, sb, len(rb_) - sb)})
    out("## Seeds solved (final 100-episode mean >= 200): Fisher exact test, decaying eps vs each alternative")
    out()
    out("2x2 table per comparison (rows: scheme, columns: solved / not solved); two-sided Fisher exact p "
        "computed from the hypergeometric distribution with math.comb.")
    out()
    out("| subset | A | B | solved A | solved B | Fisher p (two-sided) |")
    out("|---|---|---|---|---|---|")
    for f_ in fisher:
        out(f"| {f_['subset']} | {f_['A']} | {f_['B']} | {f_['solved_A']} / {f_['n_A']} | "
            f"{f_['solved_B']} / {f_['n_B']} | {f_['fisher_p_two_sided']:.3f} |")
    out()

    # ---------------- 3. 500k groups
    summ500 = {}
    for j, t in enumerate(G500):
        if t not in runs:
            continue
        summ500[t] = summ[t] if t in summ else summarize(
            t, runs[t], np.random.default_rng([RNG_SEED, 100 + j]))
    out("## 500k-step groups (test = 100 greedy episodes in still air)")
    out()
    out("long500k: baseline, last network tested. long500k_best: identical training, the network with the "
        "best periodic eval is tested. s500k_*: last network, with Double DQN target (double), gradient-norm "
        "clip 10 (clip), linear lr decay 6.3e-4 to 1e-5 (lrdecay), or all three (all). wind500k: trained in "
        "randomised wind, baseline settings. wind_s500k: trained in randomised wind with all three stabilisers. "
        "wind_ft: s500k_all of the same seed fine-tuned for 150k more steps in randomised wind (500k + 150k "
        "steps in total; Double DQN, clip 10, lr 1e-4 decaying to 1e-5, eps 0.1 to 0.05), tested in still air.")
    out()
    print_summary_header()
    for t, s in summ500.items():
        print_summary_row(t, s)
    out()
    print_per_seed(G500, runs, False)

    stab = {t: stability(runs[t]) for t in G500 if t in runs}
    stab_skipped = [t for t, v in stab.items() if v is None]
    stab = {t: v for t, v in stab.items() if v is not None}
    out("## Stability over training, from eval_log (10-episode greedy evals every 10k steps)")
    out()
    out("Per seed: share of evals after step 150k with mean return >= 200, the minimum eval after 150k, "
        "and the drop from the best eval to the final (500k) eval; the table shows the mean over seeds. "
        "long500k_best shares its training run with long500k, so its eval_log (and this row) describes "
        "the same training trajectory, not the tested checkpoint."
        + (f" Not shown: {', '.join(stab_skipped)} (its eval_log covers only its own 150k training steps, "
           "so there are no evals after step 150k)." if stab_skipped else ""))
    out()
    stability_table(stab)

    pairs500 = [("long500k", v) for v in STAB_VARIANTS] + [
        ("main", "s500k_all"), ("long500k", "long500k_best"), ("long500k_best", "s500k_all"),
        ("wind500k", "wind_s500k"), ("s500k_all", "wind_ft")]
    comps500 = []
    for a, b in pairs500:
        if a in runs and b in runs:
            comps500.append(compare(a, original_runs(a, runs[a]), b, runs[b], True))
    out("## Pairwise comparisons at 500k (diff = B - A; main uses its original seeds 0-4)")
    out()
    print_comp_table(comps500)
    print_paired_table(comps500)
    out("Pairing note: the paired rows match runs by seed, i.e. by network initialisation and environment "
        "seeding. Once a flag changes the updates (Double DQN, clipping, lr decay from the first update), the "
        "two training trajectories diverge, so a pair shares initial conditions only, not a trajectory. "
        "long500k and long500k_best are the exception: same training run, different tested network. "
        "s500k_all and wind_ft are also closely linked: each wind_ft seed starts from the s500k_all network "
        "of the same seed. "
        "With 5 seeds the smallest attainable sign-flip p is 2/32 = 0.0625, so no paired test at n = 5 can "
        "reach p < 0.05.")
    out()

    # ---------------- 3b. exploration on the stabilised learner
    summ_sx, stab_sx, comps_sx = {}, {}, []
    sx_ready = all(t in runs for t in SX_TAGS)
    out("## Exploration on the stabilised learner (500k steps)")
    out()
    out("The exploration comparison repeated with Double DQN target, gradient-norm clip 10 and linear lr decay "
        "6.3e-4 to 1e-5, 500k steps, last network tested. The decaying-eps arm is s500k_all; sx_eps01 uses "
        "constant eps 0.1, sx_greedy eps = 0, sx_boltzmann softmax(Q/tau) with tau decaying 1.0 to 0.05.")
    out()
    if not sx_ready:
        out("note: not all arms on disk yet (" + ", ".join(f"{t}: {len(runs.get(t, []))}" for t in SX_TAGS) + ")")
        out()
    for j, t in enumerate(SX_TAGS):
        if t in runs:
            summ_sx[t] = summ500[t] if t in summ500 else summarize(
                t, runs[t], np.random.default_rng([RNG_SEED, 200 + j]))
            st = stability(runs[t])
            if st is not None:
                stab_sx[t] = st
    print_summary_header("arm (tag)")
    for t, sm in summ_sx.items():
        print_summary_row(f"{NAMES_SX[t]} ({t})", sm)
    out()
    out("Stability over training (same definitions as the 500k stability table):")
    out()
    stability_table(stab_sx)
    print_per_seed([t for t in SX_TAGS if t in runs], runs, False)
    for b in SX_TAGS[1:]:
        if "s500k_all" in runs and b in runs:
            comps_sx.append(compare("s500k_all", runs["s500k_all"], b, runs[b], True))
    if comps_sx:
        out("Pairwise comparisons, decaying eps (s500k_all) vs each alternative (diff = B - A):")
        out()
        print_comp_table(comps_sx)
        print_paired_table(comps_sx)
        out("Pairing is by seed (initialisation and environment seeding) only; the exploration scheme changes "
            "the data from the first step, so paired runs do not share a trajectory.")
        out()
    fisher_sx = []
    for b in SX_TAGS[1:]:
        if "s500k_all" in runs and b in runs:
            sa = sum(r["final_mean"] >= SOLVED for r in runs["s500k_all"])
            sb = sum(r["final_mean"] >= SOLVED for r in runs[b])
            na, nb = len(runs["s500k_all"]), len(runs[b])
            fisher_sx.append({"A": "s500k_all", "B": b, "solved_A": int(sa), "n_A": na, "solved_B": int(sb),
                              "n_B": nb, "fisher_p_two_sided": fisher_exact_2x2(sa, na - sa, sb, nb - sb)})
    if fisher_sx:
        out("Seeds solved, Fisher exact (two-sided):")
        out()
        out("| A | B | solved A | solved B | Fisher p |")
        out("|---|---|---|---|---|")
        for f_ in fisher_sx:
            out(f"| {f_['A']} | {f_['B']} | {f_['solved_A']} / {f_['n_A']} | {f_['solved_B']} / {f_['n_B']} | "
                f"{f_['fisher_p_two_sided']:.3f} |")
        out()

    # ---------------- 3c. wind evaluations (read from eval_wind.py outputs)
    wind = {}
    for path, title, desc in WIND_JSONS:
        wind[path] = wind_section(path, title, desc)

    # ---------------- 4. determinism checks
    det = None
    if "main" in runs and "long500k" in runs:
        det = determinism(original_runs("main", runs["main"]), runs["long500k"])
        worst = max(v["max_abs_diff"] for v in det.values()) if det else float("nan")
        out("## Determinism check: long500k eval_log vs main at steps 10k..150k")
        out()
        for s, v in det.items():
            out(f"- seed {s}: {v['n_steps_compared']} evals compared, max abs diff {v['max_abs_diff']:.3g}")
        passed = bool(det) and worst < 1e-9
        out(f"- overall max abs diff {worst:.3g}: {'PASS' if passed else 'FAIL'}")
        if not passed:
            out("  DETERMINISM CHECK FAILED: long500k does not reproduce main over the first 150k steps.")
        det = {"per_seed": det, "max_abs_diff": worst, "passed": passed}
        out()
        budget_figure(summ["main"], summ["long500k"], runs["long500k"], summ500.get("long500k_best"))
        print("wrote figures/scratch/budget_500k.png (+ .pdf)")
    else:
        out("note: long500k or main missing, determinism check and budget figure skipped")

    det_best = None
    if "long500k" in runs and "long500k_best" in runs:
        lm = {r["seed"]: r for r in runs["long500k"]}
        per = {}
        for r in runs["long500k_best"]:
            if r["seed"] in lm:
                d = [abs(x["mean_return"] - y["mean_return"])
                     for x, y in zip(r["eval_log"], lm[r["seed"]]["eval_log"])]
                same_len = len(r["eval_log"]) == len(lm[r["seed"]]["eval_log"])
                per[int(r["seed"])] = {"max_abs_diff": float(max(d)), "same_length": same_len,
                                       "best_step": r.get("best_step"), "best_eval": r.get("best_eval")}
        worst_b = max(v["max_abs_diff"] for v in per.values())
        ok_b = worst_b < 1e-9 and all(v["same_length"] for v in per.values())
        det_best = {"per_seed": per, "max_abs_diff": worst_b, "passed": ok_b}
        out("## Determinism check: long500k_best eval_log vs long500k over the full 500k steps")
        out()
        for s, v in per.items():
            out(f"- seed {s}: max abs diff {v['max_abs_diff']:.3g}; tested checkpoint from step "
                f"{v['best_step']} (eval {v['best_eval']:.1f})")
        out(f"- overall: {'PASS' if ok_b else 'FAIL'} (same training run, only the tested network differs)")
        out()

    if "long500k" in runs and all(v in runs for v in STAB_VARIANTS):
        stability_figure(runs, summ500)
        print("wrote figures/scratch/stability_500k.png")
    if all(t in sub_summ for t in EXPLORE_TAGS):
        replication_figure(runs, sub_summ)
        print("wrote figures/scratch/replication_10seeds.png")
    if summ_sx:
        exploration_stable_figure(runs, summ_sx)
        print("wrote figures/scratch/exploration_stable_500k.png")

    conclusions = make_conclusions(locals())
    if conclusions:
        out()
        out("## Conclusions")
        out()
        out("n = 5 to 10 seeds per group and no multiple-comparison correction, so a single p near 0.04 is weak "
            "evidence. UNFAVOURABLE marks results that go against an earlier claim or a hoped-for effect.")
        out()
        for i, c in enumerate(conclusions, 1):
            out(f"{i}. {c}")
        out()

    res = {"n_bootstrap": N_BOOT, "rng_seed": RNG_SEED, "solved_threshold": SOLVED,
           "t_distribution": _scipy_crosscheck(), "seed_subsets": SUBSETS,
           "summary": summ, "readme_check": conv, "readme_check_passed": readme_ok,
           "comparisons": comps, "determinism": det,
           "summary_subsets": sub_summ, "comparisons_all_seeds": comps_all,
           "comparisons_replication_only": comps_rep,
           "summary_500k": summ500, "stability_500k": stab, "comparisons_500k": comps500,
           "determinism_long500k_best": det_best, "robust_150k": robust, "fisher_solved": fisher,
           "summary_exploration_stable": summ_sx, "stability_exploration_stable": stab_sx,
           "comparisons_exploration_stable": comps_sx, "fisher_solved_exploration_stable": fisher_sx,
           "conclusions": conclusions}
    with open("results/stats_scratch.json", "w") as f:
        json.dump(res, f, indent=2)
    print("wrote results/stats_scratch.json")

    header = ["# Seed-level statistics for the from-scratch DQN runs", "",
              "Generated by `src/stats_scratch.py` from `results/scratch/dqn_<tag>_s<seed>.json`; "
              "machine-readable copy in `results/stats_scratch.json`. Each per-seed value is the mean of "
              "100 greedy test episodes in still air (reset seeds 20000000 + i). Std across seeds is given "
              "with ddof=1 and ddof=0; the README quotes ddof=0.", "",
              "Figures: `figures/scratch/budget_500k.png`, `figures/scratch/stability_500k.png`, "
              "`figures/scratch/replication_10seeds.png`.", ""]
    body = LINES
    with open("results/stats_scratch.md", "w") as f:
        f.write("\n".join(header + body).rstrip() + "\n")
    print("wrote results/stats_scratch.md")

    assert readme_ok, "headline rows no longer reproduce the README numbers"
    if det is not None:
        assert det["passed"], "determinism check failed (see report above)"
    if det_best is not None:
        assert det_best["passed"], "long500k_best does not share long500k's training run"


if __name__ == "__main__":
    main()
