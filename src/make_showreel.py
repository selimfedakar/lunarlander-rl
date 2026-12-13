"""Build the narrated-video showreel: the SAME from-scratch DQN watched across
training, AI-Warehouse style — big step counter, attempt counter, speed badge.

Segments (all 1200x800 @ 50 fps, silent; voiceover is recorded separately):
  00_title            title card
  01_coldopen         untrained net (2k steps), 3 attempts, sped up
  02_montage          one episode per checkpoint 5k..140k, same terrain (seed 7)
  03_final_realtime   the finished agent, real time, same terrain
  04_splitscreen      pure-greedy (eps=0) final vs decayed-eps final, same seeds
  05_curve            the 475-attempt learning curve drawing itself
  06_endcard          the exploration table (the instructor's requested comparison)
Then everything is concatenated into videos/showreel/showreel_full.mp4
(1920x1080, padded) ready for upload.

Needs: results/scratch/dqn_showreel_s0_step*.pt (+ _model.pt),
       results/scratch/dqn_greedyvid_s0_model.pt, ffmpeg, Pillow.
Usage: .venv/bin/python src/make_showreel.py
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

OUT = "videos/showreel"
W, H = 1200, 800          # canvas; single 600x400 env frame is scaled 2x
FPS = 50                  # LunarLander native sim rate
TERRAIN_SEED = 7          # same terrain as the README stage clips

CHECKPOINTS = [2000, 5000, 10000, 15000, 20000, 30000, 40000, 50000,
               60000, 80000, 100000, 120000, 140000]


def font(size):
    for path in ("/System/Library/Fonts/Menlo.ttc",
                 "/System/Library/Fonts/Monaco.ttf",
                 "/Library/Fonts/Courier New.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


F_BIG, F_MID, F_SMALL = font(56), font(34), font(24)


def episodes_done_by(step, log):
    """How many training episodes had finished by env step `step` (attempt counter)."""
    return int(np.searchsorted(log, step))


def load_net(path):
    net = QNet(8, 4)
    net.load_state_dict(torch.load(path))
    net.eval()
    return net


@torch.no_grad()
def rollout_frames(net, ep_seed):
    """One greedy episode; returns (frames at native 50fps, return, n_steps)."""
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    obs, _ = env.reset(seed=ep_seed)
    frames, G, done = [env.render()], 0.0, False
    while not done:
        q = net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        obs, r, term, trunc, _ = env.step(int(q.argmax(1).item()))
        G += r
        frames.append(env.render())
        done = term or trunc
    env.close()
    return frames, G, len(frames) - 1


def nice_speed(k):
    for s in (1, 2, 4, 8, 12, 16, 25, 50):
        if k <= s:
            return s
    return 50


def compose(frame, step=None, attempt=None, speed=None, caption=None, ret=None):
    """600x400 env frame -> 1200x800 canvas with the overlay bar."""
    img = Image.fromarray(frame).resize((W, H), Image.NEAREST)
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle([0, 0, W, 86], fill=(0, 0, 0, 170))
    if step is not None:
        draw.text((24, 16), f"STEP {step:,}", font=F_BIG, fill=(255, 255, 255))
    if attempt is not None:
        draw.text((560, 28), f"ATTEMPT {attempt}", font=F_MID, fill=(255, 210, 60))
    if speed is not None and speed > 1:
        draw.text((W - 150, 22), f"x{speed}", font=F_BIG, fill=(90, 220, 120))
    if caption:
        draw.rectangle([0, H - 64, W, H], fill=(0, 0, 0, 170))
        draw.text((24, H - 52), caption, font=F_MID, fill=(255, 255, 255))
    if ret is not None:
        draw.rectangle([0, H - 64, W, H], fill=(0, 0, 0, 170))
        col = (90, 220, 120) if ret >= 200 else (255, 120, 90)
        draw.text((24, H - 52), f"RETURN {ret:+.1f}", font=F_MID, fill=col)
    return np.asarray(img)


def card(lines, seconds, fill=(255, 255, 255)):
    img = Image.new("RGB", (W, H), (8, 8, 12))
    draw = ImageDraw.Draw(img)
    y = H // 2 - 40 * len(lines)
    for text, f in lines:
        bbox = draw.textbbox((0, 0), text, font=f)
        draw.text(((W - bbox[2]) // 2, y), text, font=f, fill=fill)
        y += (bbox[3] - bbox[1]) + 36
    return [np.asarray(img)] * int(seconds * FPS)


def write_mp4(frames, path):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
           "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "21", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()
    print(f"wrote {path} ({len(frames)/FPS:.1f}s)")


def seg_title():
    frames = card([("LUNAR LANDER", F_BIG), ("a neural network learns to land", F_MID),
                   ("DQN written from scratch - 150,000 steps", F_SMALL)], 3.0)
    write_mp4(frames, f"{OUT}/00_title.mp4")


def seg_coldopen(log):
    net = load_net("results/scratch/dqn_showreel_s0_step2000.pt")
    out = []
    for i, seed in enumerate((3, 11, TERRAIN_SEED)):
        frames, G, n = rollout_frames(net, seed)
        k = nice_speed(int(np.ceil(len(frames) / (4.0 * FPS))))
        att = episodes_done_by(2000, log) + i
        out += [compose(f, step=2000, attempt=att, speed=k) for f in frames[::k]]
        out += [compose(frames[-1], step=2000, attempt=att, ret=G)] * (FPS // 2)
    write_mp4(out, f"{OUT}/01_coldopen.mp4")


def seg_montage(log):
    out = []
    for step in CHECKPOINTS[1:]:  # 2k already shown in the cold open
        net = load_net(f"results/scratch/dqn_showreel_s0_step{step}.pt")
        frames, G, n = rollout_frames(net, TERRAIN_SEED)
        k = nice_speed(int(np.ceil(len(frames) / (4.0 * FPS))))
        att = episodes_done_by(step, log)
        out += [compose(f, step=step, attempt=att, speed=k) for f in frames[::k]]
        out += [compose(frames[-1], step=step, attempt=att, ret=G)] * (FPS // 2)
    write_mp4(out, f"{OUT}/02_montage.mp4")


def seg_final(log):
    net = load_net("results/scratch/dqn_showreel_s0_model.pt")
    frames, G, n = rollout_frames(net, TERRAIN_SEED)
    att = episodes_done_by(10**9, log)
    out = [compose(f, step=150000, attempt=att, speed=1) for f in frames]
    out += [compose(frames[-1], step=150000, attempt=att, ret=G)] * (2 * FPS)
    write_mp4(out, f"{OUT}/03_final_realtime.mp4")


def seg_split():
    greedy = load_net("results/scratch/dqn_greedyvid_s0_model.pt")
    decay = load_net("results/scratch/dqn_showreel_s0_model.pt")
    out = []
    for seed in (TERRAIN_SEED, 21, 42):
        fg, Gg, _ = rollout_frames(greedy, seed)
        fd, Gd, _ = rollout_frames(decay, seed)
        n = max(len(fg), len(fd))
        fg += [fg[-1]] * (n - len(fg))
        fd += [fd[-1]] * (n - len(fd))
        k = nice_speed(int(np.ceil(n / (5.0 * FPS))))
        for a, b in zip(fg[::k], fd[::k]):
            img = Image.new("RGB", (W, H), (8, 8, 12))
            img.paste(Image.fromarray(a).resize((600, 400)), (0, 200))
            img.paste(Image.fromarray(b).resize((600, 400)), (600, 200))
            d = ImageDraw.Draw(img, "RGBA")
            d.rectangle([0, 0, W, 86], fill=(0, 0, 0, 170))
            d.text((24, 26), "NEVER EXPLORED (eps=0)", font=F_MID, fill=(255, 120, 90))
            d.text((640, 26), "EXPLORED, THEN FADED", font=F_MID, fill=(90, 220, 120))
            if k > 1:
                d.text((W - 110, 700), f"x{k}", font=F_MID, fill=(255, 255, 255))
            d.line([(600, 86), (600, H)], fill=(60, 60, 70), width=3)
            out.append(np.asarray(img))
        img = Image.fromarray(out[-1].copy())
        d = ImageDraw.Draw(img, "RGBA")
        d.rectangle([0, H - 64, W, H], fill=(0, 0, 0, 170))
        d.text((24, H - 52), f"RETURN {Gg:+.1f}", font=F_MID, fill=(255, 120, 90))
        d.text((640, H - 52), f"RETURN {Gd:+.1f}", font=F_MID, fill=(90, 220, 120))
        out += [np.asarray(img)] * FPS
    write_mp4(out, f"{OUT}/04_splitscreen.mp4")


def seg_curve():
    """The 475-attempt training curve drawing itself left to right."""
    with open("results/scratch/dqn_showreel_s0.json") as fh:
        rets = np.asarray(json.load(fh)["train_returns"], dtype=float)
    k = 20  # rolling mean
    smooth = np.convolve(rets, np.ones(k) / k, mode="valid")
    n = len(smooth)
    x0, x1, y0, y1 = 100, W - 60, H - 110, 110  # plot box (y inverted)
    lo, hi = -350.0, 320.0

    def to_xy(i, v):
        v = float(np.clip(v, lo, hi))
        return (x0 + (x1 - x0) * i / (n - 1),
                y0 + (y1 - y0) * (v - lo) / (hi - lo))

    pts = [to_xy(i, v) for i, v in enumerate(smooth)]
    ysolved = to_xy(0, 200.0)[1]
    frames, draw_secs, hold_secs = [], 10.0, 3.0
    total = int(draw_secs * FPS)
    for f in range(total + int(hold_secs * FPS)):
        upto = min(n, max(2, int(n * min(1.0, f / total))))
        img = Image.new("RGB", (W, H), (8, 8, 12))
        d = ImageDraw.Draw(img)
        d.text((24, 20), "475 ATTEMPTS, ONE CURVE", font=F_MID, fill=(255, 255, 255))
        d.text((24, 64), "training returns, exploration noise included - greedy test: 216.8",
               font=F_SMALL, fill=(130, 130, 140))
        for xd in range(x0, x1, 28):  # dashed solved line
            d.line([(xd, ysolved), (xd + 14, ysolved)], fill=(200, 200, 200), width=2)
        d.text((x1 - 230, ysolved - 36), "SOLVED +200", font=F_SMALL, fill=(200, 200, 200))
        d.line([(x0, y0), (x1, y0)], fill=(70, 70, 80), width=2)
        d.text((x0, y0 + 14), "attempt 1", font=F_SMALL, fill=(130, 130, 140))
        d.text((x1 - 170, y0 + 14), f"attempt {n + k - 1}", font=F_SMALL, fill=(130, 130, 140))
        d.line(pts[:upto], fill=(90, 220, 120), width=4)
        cx, cy = pts[upto - 1]
        d.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=(90, 220, 120))
        frames.append(np.asarray(img))
    write_mp4(frames, f"{OUT}/05_curve.mp4")


def seg_endcard():
    frames = card([("SAME NETWORK, FOUR WAYS OF EXPLORING", F_MID),
                   ("decaying eps      216.8   solved", F_MID),
                   ("constant eps=0.1  196.3", F_MID),
                   ("pure greedy        95.8", F_MID),
                   ("Boltzmann          -8.7", F_MID),
                   ("explore hard, then fade it out", F_SMALL)], 5.0)
    write_mp4(frames, f"{OUT}/06_endcard.mp4")


def concat():
    segs = sorted(f for f in os.listdir(OUT) if f.endswith(".mp4")
                  and f[0].isdigit())
    with open(f"{OUT}/concat.txt", "w") as fh:
        for s in segs:
            fh.write(f"file '{s}'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", f"{OUT}/concat.txt", "-vf",
                    "scale=1620:1080,pad=1920:1080:(ow-iw)/2:(oh-ih)/2",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                    "-pix_fmt", "yuv420p", f"{OUT}/showreel_full.mp4"], check=True)
    print(f"wrote {OUT}/showreel_full.mp4")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with open("results/scratch/dqn_showreel_s0.json") as fh:
        log = np.asarray(json.load(fh)["train_steps"])
    seg_title()
    seg_coldopen(log)
    seg_montage(log)
    seg_final(log)
    seg_split()
    seg_curve()
    seg_endcard()
    concat()
