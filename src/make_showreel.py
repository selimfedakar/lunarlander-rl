"""Build the training showreel: real rollouts of our agents, rendered in 1080p.

Every frame shows the agent's *actual* trajectory: the physics state of the
Gymnasium env is drawn by src/pretty_render.py (no generative video). Outcome
labels come from the env's terminal reward (+100 landed, -100 crashed,
time-limit = timed out).

Segments (1920x1080 @ 50 fps, silent; voiceover is recorded separately):
  00_title            title over the landing site
  01_ladder           every algorithm in the repo, one by one, same terrain
  02_coldopen         our DQN at 2k steps, three attempts
  03_montage          one attempt per checkpoint 5k..140k, same terrain
  04_final_realtime   the finished agent, real time
  05_splitscreen      never-explored (eps=0) vs explore-then-fade, 3 terrains
  06_curve            the 475-attempt training curve drawing itself
  07_scoreboard       all algorithms, animated bars
  08_endcard          the four exploration strategies, animated bars
Concatenated into videos/showreel/showreel_full.mp4.

Needs: results/scratch/dqn_showreel_s0_step*.pt (+ _model.pt),
       results/scratch/dqn_greedyvid_s0_model.pt,
       results/scratch/dqn_notarget_smallbuf_s0_model.pt,
       results/main/{qlearning,sarsa}_s0_Q.npy, ffmpeg, Pillow.
Usage: .venv/bin/python src/make_showreel.py [segment ...]
"""
import json
import os
import subprocess
import sys

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(__file__))
from dqn_scratch import QNet  # noqa: E402
from pretty_render import PrettyRenderer  # noqa: E402

OUT = "videos/showreel"
W, H = 1920, 1080
FPS = 50                  # LunarLander's native simulation rate
TERRAIN_SEED = 7          # same terrain as the README stage clips
FADE = 12                 # frames of fade in/out per segment
FACECAM = (W - 350, 30, W - 30, 350)  # top-right circle reserved for the narrator's camera
PLAN = "--plan" in sys.argv  # compute the timeline only: no drawing, no encoding

CHECKPOINTS = [2000, 5000, 10000, 15000, 20000, 30000, 40000, 50000,
               60000, 80000, 100000, 120000, 140000]

FONT_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "fonts")


def _font(name, size):
    path = os.path.join(FONT_DIR, name)
    if os.path.exists(path):
        return ImageFont.truetype(path, size)
    return ImageFont.load_default()


MONO_XL = _font("JetBrainsMono-ExtraBold.ttf", 76)
MONO_L = _font("JetBrainsMono-Bold.ttf", 52)
MONO_M = _font("JetBrainsMono-Bold.ttf", 38)
MONO_S = _font("JetBrainsMono-Medium.ttf", 28)
SANS_XL = _font("InterDisplay-Bold.otf", 110)
SANS_L = _font("InterDisplay-Bold.otf", 64)
SANS_M = _font("Inter-SemiBold.otf", 38)
SANS_S = _font("Inter-SemiBold.otf", 26)

WHITE = (245, 247, 252)
GREY = (150, 156, 175)
GREEN = (96, 230, 140)
RED = (255, 104, 88)
AMBER = (255, 200, 64)
BLUE = (120, 180, 255)
BG = (6, 7, 16)

RENDERER = PrettyRenderer(seed=0)


# ---------------------------------------------------------------- video I/O
class Writer:
    """Streams frames to ffmpeg; applies a fade-in and a fade-out."""

    def __init__(self, path):
        self.path = path
        self.n = 0
        self.tail = []
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
               "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "19", path]
        self.p = None if PLAN else subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.events = []

    def mark(self, text):
        """Timestamp an on-screen event (seconds from segment start) for the timeline."""
        self.events.append((round(self.n / FPS, 2), text))

    def _emit(self, f):
        self.p.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())

    def write(self, f):
        if PLAN:
            self.n += 1
            return
        if self.n < FADE:
            f = (np.asarray(f, dtype=np.float32) * (self.n + 1) / FADE).astype(np.uint8)
        self.n += 1
        self.tail.append(f)
        if len(self.tail) > FADE:
            self._emit(self.tail.pop(0))

    def hold(self, f, seconds):
        for _ in range(int(seconds * FPS)):
            self.write(f)

    def close(self):
        if PLAN:
            with open(self.path.replace(".mp4", ".events.json"), "w") as fh:
                json.dump({"duration": self.n / FPS, "events": self.events}, fh, indent=1)
            print(f"planned {self.path} ({self.n / FPS:.1f}s)", flush=True)
            return
        k = len(self.tail)
        for i, f in enumerate(self.tail):
            self._emit((np.asarray(f, dtype=np.float32) * (k - i) / (k + 1)).astype(np.uint8))
        self.p.stdin.close()
        self.p.wait()
        with open(self.path.replace(".mp4", ".events.json"), "w") as fh:
            json.dump({"duration": self.n / FPS, "events": self.events}, fh, indent=1)
        print(f"wrote {self.path} ({self.n / FPS:.1f}s)", flush=True)


# ---------------------------------------------------------------- policies / rollouts
def load_net(path):
    net = QNet(8, 4)
    net.load_state_dict(torch.load(path))
    net.eval()
    return net


def net_policy(net):
    @torch.no_grad()
    def pi(env, obs):
        return int(net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).argmax(1).item())
    return pi


def outcome(last_r, trunc):
    if trunc:
        return "TIMED OUT", AMBER
    if last_r >= 99:
        return "LANDED", GREEN
    return "CRASHED", RED


def episode_length(pi, seed):
    """Fast headless pass (trajectory is identical to the rendered one)."""
    env = gym.make("LunarLander-v3")
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    n, done = 0, False
    while not done:
        obs, r, term, trunc, _ = env.step(pi(env, obs))
        n += 1
        done = term or trunc
    env.close()
    return n


def rollout(pi, seed, every=1):
    """Yields (frame, done, G, label, colour) for every `every`-th step and the last one."""
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    if not PLAN:
        RENDERER.reset(env)
    yield (None if PLAN else RENDERER.frame(env)), False, 0.0, None, None
    G, n, done = 0.0, 0, False
    while not done:
        a = pi(env, obs)
        obs, r, term, trunc, _ = env.step(a)
        G += r
        n += 1
        done = term or trunc
        frame = None if PLAN else RENDERER.frame(env, a)  # every step: particle decay stays physical
        if done:
            label, col = outcome(r, trunc and not term)
            yield frame, True, G, label, col
        elif n % every == 0:
            yield frame, False, G, None, None
    env.close()


def speed_for(n_steps, target_seconds):
    k = int(np.ceil(n_steps / (target_seconds * FPS)))
    for s in (1, 2, 3, 4, 6, 8, 12, 16, 25):
        if k <= s:
            return s
    return 25


# ---------------------------------------------------------------- overlay drawing
def pill(d, box, alpha=165, radius=22):
    d.rounded_rectangle(box, radius=radius, fill=(8, 10, 22, alpha))


def speed_badge(d, k, x0, y=40, h=132):
    """Left-anchored speed pill; the top-right corner stays free for the facecam."""
    txt, col, glyphs = ("REAL TIME", WHITE, 1) if k <= 1 else (f"{k}x", GREEN, 2)
    tw = d.textlength(txt, font=MONO_L)
    gw = 26 * glyphs + 40
    pill(d, [x0, y, x0 + gw + tw + 30, y + h])
    cy = y + h / 2
    for j in range(glyphs):  # play / fast-forward glyph
        ox = x0 + 26 + j * 26
        d.polygon([(ox, cy - 18), (ox, cy + 18), (ox + 26, cy)], fill=col)
    d.text((x0 + gw, cy - 32), txt, font=MONO_L, fill=col)


def hud(frame, step=None, attempt=None, speed=None, title=None, subtitle=None,
        title_col=WHITE):
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img, "RGBA")
    x = 60
    if title:
        tw = max(d.textlength(title, font=SANS_L), d.textlength(subtitle or "", font=SANS_S))
        pill(d, [x - 6, 34, x + tw + 50, 34 + (150 if subtitle else 100)])
        d.text((x + 20, 44), title, font=SANS_L, fill=title_col)
        if subtitle:
            d.text((x + 22, 130), subtitle, font=SANS_S, fill=GREY)
        x += tw + 50 + 24
    if step is not None:
        val = f"{step:,}"
        tw = d.textlength(val, font=MONO_XL)
        pill(d, [x, 40, x + tw + 56, 172])
        d.text((x + 28, 50), "TRAINING STEP", font=SANS_S, fill=GREY)
        d.text((x + 26, 78), val, font=MONO_XL, fill=WHITE)
        x += tw + 56 + 24
    if attempt is not None:
        val = f"#{attempt}"
        tw = max(d.textlength(val, font=MONO_XL), d.textlength("ATTEMPTS SO FAR", font=SANS_S))
        pill(d, [x, 40, x + tw + 56, 172])
        d.text((x + 28, 50), "ATTEMPTS SO FAR", font=SANS_S, fill=GREY)
        d.text((x + 26, 78), val, font=MONO_XL, fill=AMBER)
        x += tw + 56 + 24
    if speed is not None:
        speed_badge(d, speed, x0=x, y=40, h=150 if title else 132)
    return img


def result_banner(img, label, col, G, cx=W // 2, y=380, scale=1.0):
    d = ImageDraw.Draw(img, "RGBA")
    f1 = MONO_XL if scale >= 1 else MONO_L
    f2 = MONO_M if scale >= 1 else MONO_S
    t1, t2 = label, f"return {G:+.1f}"
    w = max(d.textlength(t1, font=f1), d.textlength(t2, font=f2)) + 90
    h = 150 if scale >= 1 else 112
    pill(d, [cx - w / 2, y, cx + w / 2, y + h], alpha=200, radius=28)
    d.rounded_rectangle([cx - w / 2, y, cx + w / 2, y + h], radius=28, outline=col, width=4)
    d.text((cx - d.textlength(t1, font=f1) / 2, y + 12), t1, font=f1, fill=col)
    d.text((cx - d.textlength(t2, font=f2) / 2, y + h - (58 if scale >= 1 else 44)), t2,
           font=f2, fill=WHITE)
    return img


def dark_canvas():
    t = np.linspace(0, 1, H)[:, None, None]
    top, bot = np.array(BG), np.array([22, 26, 52])
    arr = (top * (1 - t) + bot * t).astype(np.uint8)
    return Image.fromarray(np.repeat(arr, W, axis=1))


def centered(d, y, text, font, fill=WHITE):
    d.text(((W - d.textlength(text, font=font)) / 2, y), text, font=font, fill=fill)


# ---------------------------------------------------------------- segments
def play_episode(wr, pi, seed, target_s, overlay, hold_s=0.9, name="", pre_s=0.0):
    """Hold the start frame pre_s seconds (room to introduce it), play the episode
    sped up to ~target_s seconds, then hold the result."""
    n = episode_length(pi, seed)
    k = speed_for(n, target_s)
    wr.mark(f"{name} starts ({'real time' if k == 1 else f'{k}x'}, {n} sim steps"
            f" = {n / FPS:.1f}s of flight)")
    last = None
    first = True
    for frame, done, G, label, col in rollout(pi, seed, every=k):
        if first and pre_s > 0:
            wr.hold(None if PLAN else np.asarray(overlay(frame, k)), pre_s)
            wr.mark(f"{name}: lift-off")
        first = False
        if PLAN:
            if done:
                wr.mark(f"{name}: {label}, return {G:+.1f}")
                wr.hold(None, hold_s)
                last = (G, label)
            else:
                wr.write(None)
            continue
        img = overlay(frame, k)
        if done:
            wr.mark(f"{name}: {label}, return {G:+.1f}")
            img = result_banner(img, label, col, G)
            wr.hold(np.asarray(img), hold_s)
            last = (G, label)
        else:
            wr.write(np.asarray(img))
    return last


def seg_title():
    wr = Writer(f"{OUT}/00_title.mp4")
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    env.reset(seed=TERRAIN_SEED)
    if PLAN:
        env.close()
        wr.mark("title card")
        wr.hold(None, 9.0)
        wr.close()
        return
    RENDERER.reset(env)
    base = RENDERER.bg.copy()  # the landing site, before the lander arrives
    env.close()
    base = Image.blend(base, Image.new("RGB", (W, H), BG), 0.35)
    d = ImageDraw.Draw(base, "RGBA")
    centered(d, 300, "TEACHING A NEURAL NETWORK", SANS_M, GREY)
    centered(d, 360, "TO LAND ON THE MOON", SANS_XL, WHITE)
    centered(d, 520, "Deep Q-Network written from scratch  ·  150,000 steps  ·  475 attempts",
             SANS_S, GREY)
    centered(d, 580, "every frame in this video is the real agent", SANS_S, (110, 116, 140))
    wr.mark("title card")
    wr.hold(np.asarray(base), 9.0)
    wr.close()


def seg_ladder():
    from gymnasium.envs.box2d.lunar_lander import heuristic as heur
    from tabular import Discretizer
    phi = Discretizer(6)
    Qq = np.load("results/main/qlearning_s0_Q.npy")
    Qs = np.load("results/main/sarsa_s0_Q.npy")
    entries = [
        ("RANDOM", "no rules, no learning", RED,
         lambda env, o: env.action_space.sample()),
        ("HAND-WRITTEN RULES", "a heuristic controller: good, but it can never improve", BLUE,
         lambda env, o: heur(env.unwrapped, o)),
        ("TABULAR Q-LEARNING", "186,000 discretized states: the table is too coarse", AMBER,
         lambda env, o: int(np.argmax(Qq[phi(o)]))),
        ("SARSA", "the on-policy sibling: same table, same problem", AMBER,
         lambda env, o: int(np.argmax(Qs[phi(o)]))),
        ("DQN, STABILIZERS REMOVED", "no target network, tiny replay buffer: Q diverges", RED,
         net_policy(load_net("results/scratch/dqn_notarget_smallbuf_s0_model.pt"))),
    ]
    wr = Writer(f"{OUT}/01_ladder.mp4")
    for name, tag, col, pi in entries:
        res = play_episode(wr, pi, TERRAIN_SEED, 7.5,
                           lambda f, k: hud(f, title=name, subtitle=tag, title_col=col, speed=k),
                           hold_s=2.5, name=name, pre_s=4.5)
        print(f"  ladder {name}: {res[1]} {res[0]:+.1f}", flush=True)
    img = dark_canvas()
    d = ImageDraw.Draw(img)
    centered(d, 380, "OUR CONTENDER", SANS_M, GREY)
    centered(d, 440, "a neural network that starts knowing nothing", SANS_L, WHITE)
    centered(d, 560, "8 numbers in  →  256  →  256  →  4 engine choices out", MONO_S, GREEN)
    wr.mark("card: OUR CONTENDER")
    wr.hold(np.asarray(img), 6.0)
    wr.close()


def seg_coldopen(log):
    pi = net_policy(load_net("results/scratch/dqn_showreel_s0_step2000.pt"))
    wr = Writer(f"{OUT}/02_coldopen.mp4")
    base = attempts_by(2000, log)
    for seed in (3, 11, TERRAIN_SEED):  # one checkpoint, three test terrains
        play_episode(wr, pi, seed, 5.0,
                     lambda f, k: hud(f, step=2000, attempt=base, speed=k), hold_s=1.5,
                     name=f"step 2,000 (terrain {seed})", pre_s=2.5 if seed == 3 else 0.0)
    wr.close()


def seg_montage(log):
    wr = Writer(f"{OUT}/03_montage.mp4")
    for step in CHECKPOINTS[1:]:
        pi = net_policy(load_net(f"results/scratch/dqn_showreel_s0_step{step}.pt"))
        att = attempts_by(step, log)
        key = step in (40000, 50000, 140000)  # first landing, relapse, late crash
        res = play_episode(wr, pi, TERRAIN_SEED, 11.0 if key else 9.0,
                           lambda f, k: hud(f, step=step, attempt=att, speed=k),
                           hold_s=4.0 if key else 2.8,
                           name=f"step {step:,} / attempt #{att}")
        print(f"  montage {step}: {res[1]} {res[0]:+.1f}", flush=True)
    wr.close()


def seg_final(log):
    pi = net_policy(load_net("results/scratch/dqn_showreel_s0_model.pt"))
    att = len(log)
    wr = Writer(f"{OUT}/04_final_realtime.mp4")
    wr.mark("step 150,000 final agent on screen (pre-roll)")
    first = True
    for frame, done, G, label, col in rollout(pi, TERRAIN_SEED):
        if first:
            wr.hold(None if PLAN else np.asarray(hud(frame, step=150000, attempt=att, speed=1)), 2.5)
            wr.mark("final: lift-off (real time)")
            first = False
        if PLAN:
            if done:
                wr.mark(f"final: {label}, return {G:+.1f}")
                wr.hold(None, 5.0)
            else:
                wr.write(None)
            continue
        img = hud(frame, step=150000, attempt=att, speed=1)
        if done:
            wr.mark(f"final: {label}, return {G:+.1f}")
            wr.hold(np.asarray(result_banner(img, label, col, G)), 5.0)
        else:
            wr.write(np.asarray(img))
    wr.close()


def seg_split():
    greedy = net_policy(load_net("results/scratch/dqn_greedyvid_s0_model.pt"))
    decay = net_policy(load_net("results/scratch/dqn_showreel_s0_model.pt"))
    wr = Writer(f"{OUT}/05_splitscreen.mp4")
    pw, ph = 900, 506
    for seed in (TERRAIN_SEED, 21, 42):
        n = max(episode_length(greedy, seed), episode_length(decay, seed))
        k = speed_for(n, 9.0)
        wr.mark(f"split screen, terrain {seed} starts ({'real time' if k == 1 else f'{k}x'})")
        ga = list(rollout(greedy, seed, every=k))
        da = list(rollout(decay, seed, every=k))
        m = max(len(ga), len(da))
        ga += [ga[-1]] * (m - len(ga))
        da += [da[-1]] * (m - len(da))
        for i, ((fg, dg, Gg, lg, cg), (fd, dd, Gd, ld, cd)) in enumerate(zip(ga, da)):
            last = i == m - 1
            if PLAN:
                if i == 0:
                    wr.hold(None, 3.0)
                    wr.mark(f"split terrain {seed}: lift-off")
                if last:
                    wr.mark(f"split terrain {seed}: never-explored {lg} {Gg:+.1f} | "
                            f"explore-then-fade {ld} {Gd:+.1f}")
                    wr.hold(None, 4.5)
                else:
                    wr.write(None)
                continue
            img = dark_canvas()
            img.paste(Image.fromarray(fg).resize((pw, ph), Image.BILINEAR), (40, 380))
            img.paste(Image.fromarray(fd).resize((pw, ph), Image.BILINEAR), (W - pw - 40, 380))
            d = ImageDraw.Draw(img, "RGBA")
            d.text((40, 60), "same network · same terrain · only exploration differs",
                   font=SANS_S, fill=GREY)
            speed_badge(d, k, x0=780, y=40, h=84)
            d.text((40, 200), "NEVER EXPLORED", font=SANS_L, fill=RED)
            d.text((42, 280), "ε = 0: always its current best guess", font=SANS_S, fill=GREY)
            d.text((W - pw - 40, 200), "EXPLORED FIRST", font=SANS_L, fill=GREEN)
            d.text((W - pw - 38, 280), "ε: 1.0 → 0.1, then mostly greedy", font=SANS_S, fill=GREY)
            if dg or last:
                result_banner(img, lg or "", cg or WHITE, Gg, cx=40 + pw // 2, y=910, scale=0.7)
            if dd or last:
                result_banner(img, ld or "", cd or WHITE, Gd, cx=W - 40 - pw // 2, y=910, scale=0.7)
            if i == 0:
                wr.hold(np.asarray(img), 3.0)
                wr.mark(f"split terrain {seed}: lift-off")
            if last:
                wr.mark(f"split terrain {seed}: never-explored {lg} {Gg:+.1f} | "
                        f"explore-then-fade {ld} {Gd:+.1f}")
                wr.hold(np.asarray(img), 4.5)
            else:
                wr.write(np.asarray(img))
        print(f"  split seed {seed} done", flush=True)
    wr.close()


def seg_curve():
    with open("results/scratch/dqn_showreel_s0.json") as fh:
        rets = np.asarray(json.load(fh)["train_returns"], dtype=float)
    k = 20
    smooth = np.convolve(rets, np.ones(k) / k, mode="valid")
    n = len(smooth)
    x0, x1, y0, y1 = 160, W - 120, H - 150, 400
    lo, hi = -350.0, 320.0

    def xy(i, v):
        v = float(np.clip(v, lo, hi))
        return (x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * (v - lo) / (hi - lo))

    pts = [xy(i, v) for i, v in enumerate(smooth)]
    ys = xy(0, 200.0)[1]
    yz = xy(0, 0.0)[1]
    wr = Writer(f"{OUT}/06_curve.mp4")
    total = int(16.0 * FPS)
    wr.mark("training curve starts drawing (attempt 1 at left)")
    for f in range(total + int(9.0 * FPS)):
        if PLAN:
            if f in (total // 4, total // 2, total):
                wr.mark({total // 4: "curve at ~attempt 120", total // 2: "curve at ~attempt 240",
                         total: "curve complete (attempt 475), hold"}[f])
            wr.write(None)
            continue
        if f == total // 4:
            wr.mark("curve at ~attempt 120")
        if f == total // 2:
            wr.mark("curve at ~attempt 240")
        if f == total:
            wr.mark("curve complete (attempt 475), hold")
        upto = min(n, max(2, int(n * min(1.0, f / total))))
        img = dark_canvas()
        d = ImageDraw.Draw(img, "RGBA")
        d.text((x0, 60), "475 ATTEMPTS, ONE CURVE", font=SANS_L, fill=WHITE)
        d.text((x0 + 2, 140), "score per training attempt (20-attempt average) · exploration noise "
               "included · greedy test score: 216.8", font=SANS_S, fill=GREY)
        for xd in range(x0, x1, 30):
            d.line([(xd, ys), (xd + 16, ys)], fill=(220, 220, 230), width=3)
        d.text((x0 + 10, ys - 44), "SOLVED  +200", font=MONO_S, fill=(220, 220, 230))
        d.line([(x0, yz), (x1, yz)], fill=(70, 74, 96), width=2)
        d.text((x0 - 70, yz - 18), "0", font=MONO_S, fill=GREY)
        d.line([(x0, y0), (x1, y0)], fill=(70, 74, 96), width=2)
        d.text((x0, y0 + 18), "attempt 1", font=MONO_S, fill=GREY)
        d.text((x1 - 230, y0 + 18), f"attempt {n + k - 1}", font=MONO_S, fill=GREY)
        poly = pts[:upto]
        d.line(poly, fill=(96, 230, 140, 70), width=14)  # soft glow
        d.line(poly, fill=GREEN, width=5)
        cx, cy = poly[-1]
        d.ellipse([cx - 11, cy - 11, cx + 11, cy + 11], fill=GREEN)
        wr.write(np.asarray(img))
    wr.close()


def bars(path, title, subtitle, rows, lo, hi, footer, solved=200.0):
    """Animated horizontal bar chart; rows = (label, value, colour, note)."""
    wr = Writer(path)
    wr.mark(f"card: {title}")
    x0, x1 = 760, W - 260
    zero = x0 + (x1 - x0) * (0 - lo) / (hi - lo)
    xs = x0 + (x1 - x0) * (solved - lo) / (hi - lo)
    grow, hold = int(2.5 * FPS), int(8.5 * FPS)
    for f in range(grow + hold):
        if PLAN:
            wr.write(None)
            continue
        t = min(1.0, f / grow)
        t = 1 - (1 - t) ** 3
        img = dark_canvas()
        d = ImageDraw.Draw(img, "RGBA")
        d.text((120, 70), title, font=SANS_L, fill=WHITE)
        d.text((122, 150), subtitle, font=SANS_S, fill=GREY)
        top = 420
        gap = min(130, (H - top - 150) // len(rows))
        for i, (label, v, col, note) in enumerate(rows):
            y = top + i * gap
            d.text((120, y + 8), label, font=SANS_M, fill=WHITE)
            if note:
                d.text((122, y + 56), note, font=SANS_S, fill=GREY)
            xv = zero + (x0 + (x1 - x0) * (v - lo) / (hi - lo) - zero) * t
            d.rounded_rectangle([min(zero, xv), y + 10, max(zero, xv), y + 62], radius=10, fill=col)
            val = f"{v * t:+.1f}"
            tx = (max(zero, xv) + 18) if v >= 0 else (min(zero, xv) - d.textlength(val, font=MONO_M) - 18)
            d.text((tx, y + 14), val, font=MONO_M, fill=WHITE)
        d.line([(zero, top - 20), (zero, top + gap * len(rows))], fill=(90, 94, 120), width=2)
        for yd in range(top - 20, top + gap * len(rows), 26):
            d.line([(xs, yd), (xs, yd + 13)], fill=(230, 230, 240), width=3)
        d.text((xs - 60, top - 62), "SOLVED", font=MONO_S, fill=(230, 230, 240))
        centered(d, H - 110, footer, SANS_M, GREEN)
        wr.write(np.asarray(img))
    wr.close()


def seg_scoreboard():
    bars(f"{OUT}/07_scoreboard.mp4", "THE SCOREBOARD",
         "average score over a 100-episode test, mean across seeds",
         [("Hand-written rules", 241.0, BLUE, "told exactly what to do"),
          ("Our DQN, from scratch", 216.8, GREEN, "told nothing · solved in 3 of 5 seeds"),
          ("Tabular Q-learning", -4.6, AMBER, None),
          ("SARSA", -17.0, AMBER, None),
          ("Random", -180.8, RED, None)],
         lo=-220, hi=300, footer="the network learned what the rules had to be told")


def seg_endcard():
    bars(f"{OUT}/08_endcard.mp4", "SAME NETWORK, FOUR WAYS TO EXPLORE",
         "everything else identical · mean of 3-5 seeds",
         [("Decaying ε  (1.0 → 0.1)", 216.8, GREEN, "explore hard early, then exploit"),
          ("Constant ε = 0.1", 196.3, BLUE, "pays an exploration tax forever"),
          ("Pure greedy  (ε = 0)", 95.8, AMBER, "never tests its first wrong beliefs"),
          ("Boltzmann softmax(Q/τ)", -8.7, RED, "untuned temperature: too confident too soon")],
         lo=-60, hi=260, footer="explore while you know nothing — then trust what you learned")


def attempts_by(step, log):
    """Training episodes started by env step `step` (the HUD's ATTEMPTS SO FAR)."""
    return int(np.searchsorted(log, step)) + 1


def concat():
    if PLAN:
        segs = sorted(f.replace(".events.json", ".mp4") for f in os.listdir(OUT)
                      if f.endswith(".events.json") and f[:2].isdigit())
        write_timeline(segs)
        return
    segs = sorted(f for f in os.listdir(OUT) if f.endswith(".mp4") and f[:2].isdigit())
    lst = os.path.join(OUT, "concat.txt")
    with open(lst, "w") as fh:
        for s in segs:
            fh.write(f"file '{s}'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", lst, "-c", "copy", f"{OUT}/showreel_full.mp4"], check=True)
    os.remove(lst)
    print(f"wrote {OUT}/showreel_full.mp4", flush=True)
    write_timeline(segs)


def mmss(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def write_timeline(segs):
    """Absolute timecodes of every on-screen event, for syncing the narration."""
    lines = ["# Showreel timeline (generated by make_showreel.py)", "",
             "| time | segment | event |", "|---|---|---|"]
    t0 = 0.0
    for seg in segs:
        with open(os.path.join(OUT, seg.replace(".mp4", ".events.json"))) as fh:
            ev = json.load(fh)
        for t, text in ev["events"]:
            lines.append(f"| {mmss(t0 + t)} | {seg[:-4]} | {text} |")
        t0 += ev["duration"]
    lines += ["", f"Total: {mmss(t0)}"]
    with open(os.path.join(OUT, "timeline.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {OUT}/timeline.md (total {mmss(t0)})", flush=True)


SEGMENTS = {
    "title": lambda log: seg_title(),
    "ladder": lambda log: seg_ladder(),
    "coldopen": seg_coldopen,
    "montage": seg_montage,
    "final": seg_final,
    "split": lambda log: seg_split(),
    "curve": lambda log: seg_curve(),
    "scoreboard": lambda log: seg_scoreboard(),
    "endcard": lambda log: seg_endcard(),
}

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with open("results/scratch/dqn_showreel_s0.json") as fh:
        log = np.asarray(json.load(fh)["train_steps"])
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    for name in (names or list(SEGMENTS)):
        SEGMENTS[name](log)
    concat()
