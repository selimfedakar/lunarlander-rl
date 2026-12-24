"""Split-screen README GIFs for the 500k-step extension experiments.

Every frame is a real greedy rollout of a saved from-scratch DQN, drawn by
src/pretty_render.py; overlays reuse the fonts, colours and result banner of
src/make_showreel.py. Outcome labels come from the env's terminal reward
(+100 landed, -100 crashed, time limit = timed out; leaving the screen
sideways is labelled FLEW OFF).
A lander that climbs above the top edge of the frame gets an "above view" marker.

GIFs (written to videos/extension/):
  collapse  collapse_vs_stabilised.gif
            long500k seed 3 (no stabilisers, collapsed late) vs
            s500k_all seed 3 (Double DQN target + grad clipping + lr decay)
  wind      wind_still_air_vs_wind_trained.gif
            wind_power 15: s500k_all seed S (trained in still air) vs
            wind_s500k seed S (trained in randomised wind); S = --pair, default 3.
            A small gauge above each panel shows the wind force the env applies,
            recomputed from env.unwrapped.wind_idx with LunarLander's own formula.
  wind10    wind10_150k_vs_stabilised.gif
            wind_power 10, turbulence 1.0: main (150k) vs s500k_all (500k, stabilised),
            neither trained in wind; seed 3 unless unrepresentative (see make_wind10).

The test seed of each GIF is chosen by an explicit rule from a headless
evaluation on the repo's test seeds (env.reset(seed=20_000_000 + i)); the
evaluation table and the choice are printed and saved to
videos/extension/extension_gifs.json.

Usage:
  .venv/bin/python src/make_extension_gifs.py eval-collapse   # table only
  .venv/bin/python src/make_extension_gifs.py eval-wind [--pair S]   # table only
  .venv/bin/python src/make_extension_gifs.py eval-wind-all   # all seeds, both groups
  .venv/bin/python src/make_extension_gifs.py collapse [--seed N]
  .venv/bin/python src/make_extension_gifs.py wind [--pair S] [--seed N]
  .venv/bin/python src/make_extension_gifs.py wind10 [--seed N]
Needs ffmpeg on PATH.
"""
import json
import math
import os
import subprocess
import sys

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw

torch.set_num_threads(1)

sys.path.insert(0, os.path.dirname(__file__))
from make_showreel import (AMBER, BG, GREEN, GREY, RED, WHITE, _font,  # noqa: E402
                           load_net, net_policy, outcome, pill, result_banner)
from pretty_render import PrettyRenderer  # noqa: E402

OUT = "videos/extension"
META = os.path.join(OUT, "extension_gifs.json")
TEST_BASE = 20_000_000
SIM_FPS = 50
GIF_FPS = 25
GIF_W = 720
WIND = dict(enable_wind=True, wind_power=15.0, turbulence_power=1.5)

# Canvas composed at 2x the GIF size, then downscaled with lanczos by ffmpeg.
CW = 1440
PW, PH = 690, 388          # each panel keeps the renderer's 16:9
MARGIN = 20
PANEL_Y = 196             # the wind GIF adds a gauge strip above the panels (set_layout)
CH = PANEL_Y + PH + 20
GAUGE_H = 56


def set_layout(gauge_strip):
    global PANEL_Y, CH
    PANEL_Y = 196 + (GAUGE_H + 12 if gauge_strip else 0)
    CH = PANEL_Y + PH + 20
TOP_WORLD_Y = 13.333      # pretty_render: world y at the top edge of the frame

TITLE = _font("InterDisplay-Bold.otf", 40)
SUB = _font("Inter-SemiBold.otf", 28)
HEAD = _font("Inter-SemiBold.otf", 30)
SMALL = _font("JetBrainsMono-Bold.ttf", 26)

PANEL_X = (MARGIN, CW - MARGIN - PW)


def model(tag, seed):
    return f"results/scratch/dqn_{tag}_s{seed}_model.pt"


# ---------------------------------------------------------------- evaluation
def episode_outcome(obs, last_r, term, trunc):
    """make_showreel.outcome, plus a separate label for leaving the screen sideways
    (LunarLander terminates when |x| >= 1 in normalised state units)."""
    if term and abs(float(obs[0])) >= 1.0:
        return "FLEW OFF", RED
    return outcome(last_r, trunc and not term)


def run_headless(pi, seed, wind=False):
    env = gym.make("LunarLander-v3", **(WIND if wind else {}))
    obs, _ = env.reset(seed=seed)
    G, n, done = 0.0, 0, False
    while not done:
        obs, r, term, trunc, _ = env.step(pi(env, obs))
        G += r
        n += 1
        done = term or trunc
    env.close()
    label, _ = episode_outcome(obs, r, term, trunc)
    return G, n, label


def evaluate(path, n_eps, wind=False):
    pi = net_policy(load_net(path))
    rows = []
    for i in range(n_eps):
        G, n, label = run_headless(pi, TEST_BASE + i, wind)
        rows.append({"i": i, "seed": TEST_BASE + i, "return": round(G, 1), "steps": n,
                     "outcome": label})
    return rows


def print_table(name_a, a, name_b, b):
    print(f"{'i':>3} {'test seed':>10} | {name_a:>28} | {name_b:>28}")
    for ra, rb in zip(a, b):
        print(f"{ra['i']:>3} {ra['seed']:>10} | {ra['outcome']:>9} {ra['return']:+8.1f} "
              f"{ra['steps']:>5} st | {rb['outcome']:>9} {rb['return']:+8.1f} {rb['steps']:>5} st")
    ma = np.mean([r["return"] for r in a])
    mb = np.mean([r["return"] for r in b])
    la = sum(r["outcome"] == "LANDED" for r in a)
    lb = sum(r["outcome"] == "LANDED" for r in b)
    print(f"mean: {name_a} {ma:+.1f} (landed {la}/{len(a)}) | {name_b} {mb:+.1f} "
          f"(landed {lb}/{len(b)})")
    return ma, mb


def load_meta():
    if os.path.exists(META):
        with open(META) as fh:
            return json.load(fh)
    return {}


def save_meta(key, value):
    meta = load_meta()
    meta[key] = value
    os.makedirs(OUT, exist_ok=True)
    with open(META, "w") as fh:
        json.dump(meta, fh, indent=1)


# ---------------------------------------------------------------- rendering
def wind_force(u):
    """Wind force the env is about to apply this step (same formula as LunarLander.step)."""
    if not u.enable_wind or u.legs[0].ground_contact or u.legs[1].ground_contact:
        return 0.0
    i = u.wind_idx
    return math.tanh(math.sin(0.02 * i) + math.sin(math.pi * 0.01 * i)) * u.wind_power


def render_side(pi, seed, wind, stride):
    """Panels (PIL, PW x PH) for every `stride`-th sim step plus the terminal one,
    the wind force at each kept frame, and the episode result."""
    env = gym.make("LunarLander-v3", render_mode="rgb_array", **(WIND if wind else {}))
    obs, _ = env.reset(seed=seed)
    rend = PrettyRenderer(seed=0)
    rend.reset(env)

    def shrink(f):
        return Image.fromarray(f).resize((PW, PH), Image.LANCZOS)

    u = env.unwrapped

    def pos():
        return (float(u.lander.position.x), float(u.lander.position.y))

    frames, winds, poss = [shrink(rend.frame(env))], [wind_force(u)], [pos()]
    G, n, done = 0.0, 0, False
    while not done:
        wf = wind_force(u)
        a = pi(env, obs)
        obs, r, term, trunc, _ = env.step(a)
        G += r
        n += 1
        done = term or trunc
        f = rend.frame(env, a)  # every step, so particle decay stays physical
        if done or n % stride == 0:
            frames.append(shrink(f))
            winds.append(wf)
            poss.append(pos())
    env.close()
    label, col = episode_outcome(obs, r, term, trunc)
    return frames, winds, poss, (G, n, label, col)


def background():
    t = np.linspace(0, 1, CH)[:, None, None]
    top, bot = np.array(BG), np.array([22, 26, 52])
    arr = (top * (1 - t) + bot * t).astype(np.uint8)
    return Image.fromarray(np.repeat(arr, CW, axis=1))


def wind_gauge(d, x0, y0, force, power):
    """Arrow above a panel; length and direction follow the wind force on the lander
    (zero once a leg touches the ground, as in the env)."""
    w, h = 300, GAUGE_H
    pill(d, [x0, y0, x0 + w, y0 + h], alpha=255, radius=16)
    d.text((x0 + 16, y0 + 13), "WIND", font=SMALL, fill=GREY)
    cx, cy, half = x0 + 200, y0 + h / 2, 84
    d.line([(cx - half, cy), (cx + half, cy)], fill=(52, 56, 78), width=8)
    d.line([(cx, cy - 16), (cx, cy + 16)], fill=(110, 116, 140), width=2)
    L = half * force / power
    if abs(L) > 4:
        tip = cx + L
        sgn = 1 if L > 0 else -1
        d.line([(cx, cy), (tip - sgn * 12, cy)], fill=AMBER, width=8)
        d.polygon([(tip, cy), (tip - sgn * 18, cy - 13), (tip - sgn * 18, cy + 13)], fill=AMBER)


def offscreen_marker(d, x0, lander_xy):
    """The renderer's top edge is the spawn height; mark a lander that climbed above it."""
    lx, ly = lander_xy
    if ly <= TOP_WORLD_Y + 0.5:
        return
    px = x0 + float(np.clip(lx / 20.0, 0.03, 0.97)) * PW
    y = PANEL_Y + 8
    d.polygon([(px, y), (px - 16, y + 22), (px + 16, y + 22)], fill=WHITE)
    txt = "above view"
    tw = d.textlength(txt, font=SMALL)
    tx = float(np.clip(px - tw / 2, x0 + 8, x0 + PW - tw - 8))
    d.text((tx, y + 28), txt, font=SMALL, fill=WHITE)


def compose(left, right, heads, banner_l, banner_r, top_line, wind_vals=None, poss=None):
    img = background()
    for x, panel in zip(PANEL_X, (left, right)):
        img.paste(panel, (x, PANEL_Y))
    d = ImageDraw.Draw(img, "RGBA")
    if poss is not None:
        for x, xy in zip(PANEL_X, poss):
            offscreen_marker(d, x, xy)
    d.text((MARGIN, 18), top_line, font=SUB, fill=GREY)
    for x, (title, sub, col) in zip(PANEL_X, heads):
        d.text((x, 74), title, font=TITLE, fill=col)
        d.text((x + 2, 140), sub, font=SUB, fill=GREY)
    for x, b in zip(PANEL_X, (banner_l, banner_r)):
        if b is not None:
            label, col, G = b
            result_banner(img, label, col, G, cx=x + PW // 2, y=PANEL_Y + 96, scale=0.7)
    if wind_vals is not None:
        for x, wf in zip(PANEL_X, wind_vals):
            wind_gauge(d, x, PANEL_Y - GAUGE_H - 10, wf, WIND["wind_power"])
    return img


def encode_gif(frames, path):
    """Raw RGB frames -> palettegen/paletteuse GIF (one ffmpeg call, two filter branches)."""
    tmp = path + ".raw.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{CW}x{CH}", "-r", str(GIF_FPS), "-i", "-", "-c:v", "libx264rgb",
           "-crf", "0", "-preset", "ultrafast", tmp]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg (intermediate) failed")
    vf = (f"scale={GIF_W}:-2:flags=lanczos,split[a][b];"
          "[a]palettegen=max_colors=256:stats_mode=full[p];"
          "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-filter_complex", vf,
                    "-loop", "0", path], check=True)
    os.remove(tmp)
    print(f"wrote {path}: {os.path.getsize(path) / 1e6:.2f} MB, "
          f"{len(frames) / GIF_FPS:.1f}s, {len(frames)} frames", flush=True)


def split_gif(path, pi_l, pi_r, seed, wind, heads, top_line, pre_s=0.8, hold_s=1.8,
              max_s=9.5, slowmo_below_s=None):
    n_l = run_headless(pi_l, seed, wind)[1]
    n_r = run_headless(pi_r, seed, wind)[1]
    base = SIM_FPS // GIF_FPS                      # 2 sim steps per GIF frame = real time
    stride = base * max(1, math.ceil(max(n_l, n_r) / base / (max_s * GIF_FPS)))
    if slowmo_below_s is not None:
        short = max(n_l, n_r) / SIM_FPS < slowmo_below_s
    else:
        short = max(n_l, n_r) / base / GIF_FPS + pre_s + hold_s < 6.5
    if short:
        stride = 1                                 # short episode: half-speed slow motion
    speed = stride / base
    fl, wl, pl, res_l = render_side(pi_l, seed, wind, stride)
    fr, wr, pr, res_r = render_side(pi_r, seed, wind, stride)
    m = max(len(fl), len(fr))
    top = top_line + ("  |  real time" if speed == 1 else f"  |  {speed:g}x speed")
    top = top.replace("0.5x speed", "slow motion 0.5x")
    out = []
    for i in range(m):
        il, ir = min(i, len(fl) - 1), min(i, len(fr) - 1)
        bl = (res_l[2], res_l[3], res_l[0]) if il == len(fl) - 1 else None
        br = (res_r[2], res_r[3], res_r[0]) if ir == len(fr) - 1 else None
        winds = None
        if wind:
            winds = [wl[il] if il < len(fl) - 1 else 0.0, wr[ir] if ir < len(fr) - 1 else 0.0]
        img = np.asarray(compose(fl[il], fr[ir], heads, bl, br, top, winds, (pl[il], pr[ir])))
        reps = 1
        if i == 0:
            reps = int(pre_s * GIF_FPS)
        if i == m - 1:
            reps = int(hold_s * GIF_FPS)
        out.extend([img] * reps)
    encode_gif(out, path)
    return {"left": {"return": round(res_l[0], 1), "steps": res_l[1], "outcome": res_l[2]},
            "right": {"return": round(res_r[0], 1), "steps": res_r[1], "outcome": res_r[2]},
            "speed": speed, "duration_s": round(len(out) / GIF_FPS, 2),
            "size_bytes": os.path.getsize(path)}


# ---------------------------------------------------------------- GIFs
COLLAPSE_L, COLLAPSE_R = ("long500k", 3), ("s500k_all", 3)


def arg_int(flag, default=None):
    if flag in sys.argv:
        return int(sys.argv[sys.argv.index(flag) + 1])
    return default


PAIR = arg_int("--pair", 3)  # training seed shown in the wind GIF (same seed on both sides)
WIND_L, WIND_R = ("s500k_all", PAIR), ("wind_s500k", PAIR)


def eval_wind_all(n=20):
    """Context for the seed choice: every available seed of both groups at wind 15."""
    out = {}
    for tag in ("s500k_all", "wind_s500k"):
        for s in range(5):
            if not os.path.exists(model(tag, s)):
                print(f"{tag} s{s}: missing")
                continue
            rows = evaluate(model(tag, s), n, wind=True)
            rets = [r["return"] for r in rows]
            landed = sum(r["outcome"] == "LANDED" for r in rows)
            out[f"{tag}_s{s}"] = {"mean": round(float(np.mean(rets)), 1),
                                  "median": round(float(np.median(rets)), 1),
                                  "landed": landed, "n": n}
            print(f"{tag} s{s}: mean {np.mean(rets):+7.1f}  median {np.median(rets):+7.1f}  "
                  f"landed {landed}/{n}", flush=True)
    save_meta("wind15_first20_all_seeds", out)
    return out


def eval_collapse(n=10):
    a = evaluate(model(*COLLAPSE_L), n)
    b = evaluate(model(*COLLAPSE_R), n)
    print_table("long500k s3 (no stabilisers)", a, "s500k_all s3 (stabilised)", b)
    # rule: first test seed where the collapsed agent crashes and the stabilised one lands
    pick = next((ra["i"] for ra, rb in zip(a, b)
                 if ra["outcome"] == "CRASHED" and rb["outcome"] == "LANDED"), None)
    print(f"chosen test index: {pick}")
    return a, b, pick


def eval_wind(n=20):
    a = evaluate(model(*WIND_L), n, wind=True)
    b = evaluate(model(*WIND_R), n, wind=True)
    ma, mb = print_table("s500k_all s3 (still air)", a, "wind_s500k s3 (wind)", b)
    # rule: representative, not an outlier. Take the episode whose per-side returns are
    # jointly closest to the two medians (normalised by each side's spread); ties -> lower i.
    ra = np.array([r["return"] for r in a])
    rb = np.array([r["return"] for r in b])
    sa, sb = max(ra.std(), 1.0), max(rb.std(), 1.0)
    dist = np.hypot((ra - np.median(ra)) / sa, (rb - np.median(rb)) / sb)
    pick = int(np.argmin(dist))
    print(f"medians: still-air {np.median(ra):+.1f}, wind-trained {np.median(rb):+.1f}; "
          f"chosen test index: {pick} ({ra[pick]:+.1f} vs {rb[pick]:+.1f})")
    return a, b, pick, ma, mb


def arg_seed():
    return arg_int("--seed")


def make_collapse():
    a, b, pick = eval_collapse()
    i = arg_seed() if arg_seed() is not None else pick
    if i is None:
        raise SystemExit("no test seed in the first 10 where one crashes and the other lands")
    seed = TEST_BASE + i
    res = split_gif(
        f"{OUT}/collapse_vs_stabilised.gif",
        net_policy(load_net(model(*COLLAPSE_L))), net_policy(load_net(model(*COLLAPSE_R))),
        seed, False,
        heads=[("500k steps, no stabilisers (seed 3)", "plain DQN, last network", RED),
               ("500k steps, with stabilisers (seed 3)",
                "Double DQN target, grad clipping, lr decay", GREEN)],
        top_line=f"same terrain (test seed {seed}), greedy policy")
    res.update({"test_index": i, "test_seed": seed,
                "left_model": model(*COLLAPSE_L), "right_model": model(*COLLAPSE_R),
                "eval_first10": {"left": a, "right": b}})
    save_meta("collapse_vs_stabilised", res)


def make_wind():
    for tag, s in (WIND_L, WIND_R):
        if not os.path.exists(model(tag, s)):
            raise SystemExit(f"missing {model(tag, s)} (still training?)")
    a, b, pick, ma, mb = eval_wind()
    set_layout(gauge_strip=True)
    i = arg_seed() if arg_seed() is not None else pick
    seed = TEST_BASE + i
    res = split_gif(
        f"{OUT}/wind_still_air_vs_wind_trained.gif",
        net_policy(load_net(model(*WIND_L))), net_policy(load_net(model(*WIND_R))),
        seed, True,
        heads=[("wind power 15, no retraining",
                f"stabilised agent trained in still air (seed {PAIR})", AMBER),
               ("trained with wind",
                f"same recipe, random wind 0-20 in training (seed {PAIR})", GREEN)],
        top_line=f"wind power 15, turbulence 1.5, same terrain and gusts (test seed {seed})")
    res.update({"test_index": i, "test_seed": seed,
                "left_model": model(*WIND_L), "right_model": model(*WIND_R),
                "eval_first20_wind15": {"left": a, "right": b,
                                        "left_mean": round(float(ma), 1),
                                        "right_mean": round(float(mb), 1)}})
    save_meta("wind_still_air_vs_wind_trained", res)


# ---------------------------------------------------------------- wind 10: 150k vs stabilised
WIND10 = dict(enable_wind=True, wind_power=10.0, turbulence_power=1.0)
W10_L, W10_R = "main", "s500k_all"
W10_SEEDS = range(5)


def summarise(rows):
    rets = [r["return"] for r in rows]
    return {"mean": round(float(np.mean(rets)), 1), "median": round(float(np.median(rets)), 1),
            "landed": sum(r["outcome"] == "LANDED" for r in rows), "n": len(rows)}


def make_wind10():
    """Wind 10 (turbulence 1.0), neither agent trained in wind. Training seed: 3, unless
    seed 3 is unrepresentative of the five-seed picture (its right-minus-left gap has the
    other sign, or lies more than one seed-std away from the group gap); then the seed
    whose two means are jointly closest to the group means. Episode: same median rule."""
    WIND.clear()
    WIND.update(WIND10)          # run_headless / render_side / wind_gauge read WIND at call time
    per_seed = {}
    for s in W10_SEEDS:
        a = evaluate(model(W10_L, s), 20, wind=True)
        b = evaluate(model(W10_R, s), 20, wind=True)
        per_seed[s] = {"left": a, "right": b, "left_sum": summarise(a), "right_sum": summarise(b)}
        print(f"seed {s}: {W10_L} {per_seed[s]['left_sum']} | {W10_R} {per_seed[s]['right_sum']}",
              flush=True)
    ml = np.array([per_seed[s]["left_sum"]["mean"] for s in W10_SEEDS])
    mr = np.array([per_seed[s]["right_sum"]["mean"] for s in W10_SEEDS])
    gaps = mr - ml
    group = {"left_mean_of_seed_means": round(float(ml.mean()), 1),
             "right_mean_of_seed_means": round(float(mr.mean()), 1),
             "gap_mean": round(float(gaps.mean()), 1), "gap_std": round(float(gaps.std()), 1)}
    print(f"group: {group}")
    g3 = gaps[list(W10_SEEDS).index(3)]
    rep3 = np.sign(g3) == np.sign(gaps.mean()) and abs(g3 - gaps.mean()) <= max(gaps.std(), 1.0)
    if rep3:
        pair = 3
    else:
        dist = np.hypot((ml - ml.mean()) / max(ml.std(), 1.0), (mr - mr.mean()) / max(mr.std(), 1.0))
        pair = list(W10_SEEDS)[int(np.argmin(dist))]
    print(f"seed 3 representative: {bool(rep3)}; training seed used: {pair}")
    a, b = per_seed[pair]["left"], per_seed[pair]["right"]
    print_table(f"{W10_L} s{pair} (150k)", a, f"{W10_R} s{pair} (500k stab.)", b)
    ra = np.array([r["return"] for r in a])
    rb = np.array([r["return"] for r in b])
    dist = np.hypot((ra - np.median(ra)) / max(ra.std(), 1.0),
                    (rb - np.median(rb)) / max(rb.std(), 1.0))
    i = arg_seed() if arg_seed() is not None else int(np.argmin(dist))
    seed = TEST_BASE + i
    print(f"chosen test index {i}: {ra[i]:+.1f} vs {rb[i]:+.1f}")
    set_layout(gauge_strip=True)
    res = split_gif(
        f"{OUT}/wind10_150k_vs_stabilised.gif",
        net_policy(load_net(model(W10_L, pair))), net_policy(load_net(model(W10_R, pair))),
        seed, True,
        heads=[("150k steps", f"headline DQN, trained in still air (seed {pair})", AMBER),
               ("500k steps, stabilised",
                f"Double DQN, grad clip, lr decay, still air (seed {pair})", GREEN)],
        top_line=f"wind power 10, neither agent ever saw wind (test seed {seed})",
        slowmo_below_s=5.0)
    res.update({"test_index": i, "test_seed": seed, "training_seed": pair,
                "seed3_representative": bool(rep3), "env": dict(WIND10),
                "left_model": model(W10_L, pair), "right_model": model(W10_R, pair),
                "eval_first20_wind10": {str(s): {"left": per_seed[s]["left_sum"],
                                                 "right": per_seed[s]["right_sum"]}
                                        for s in W10_SEEDS},
                "eval_first20_wind10_group": group,
                "eval_first20_wind10_episodes": {"left": a, "right": b}})
    save_meta("wind10_150k_vs_stabilised", res)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "collapse"
    {"eval-collapse": eval_collapse, "eval-wind": eval_wind, "eval-wind-all": eval_wind_all,
     "collapse": make_collapse, "wind": make_wind, "wind10": make_wind10}[cmd]()
