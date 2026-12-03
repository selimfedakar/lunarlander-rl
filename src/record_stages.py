"""Record the SAME from-scratch DQN agent at three training stages
(15k / 60k / 150k env steps of the seed-0 'stages' run) on the SAME terrain,
so the README can show learning as a visible progression.

Needs: results/scratch/dqn_stages_s0_step{15000,60000}.pt,
       results/scratch/dqn_stages_s0_model.pt, ffmpeg on PATH.
Usage: .venv/bin/python src/record_stages.py
"""
import os
import sys

import gymnasium as gym
import torch

sys.path.insert(0, os.path.dirname(__file__))
from dqn_scratch import QNet  # noqa: E402
from record_videos import write_mp4  # noqa: E402

EPISODE_SEED = 7  # same terrain for all three stages

STAGES = [
    ("stage_early_15k", "results/scratch/dqn_stages_s0_step15000.pt"),
    ("stage_mid_60k", "results/scratch/dqn_stages_s0_step60000.pt"),
    ("stage_final_150k", "results/scratch/dqn_stages_s0_model.pt"),
]


@torch.no_grad()
def record(name, ckpt):
    net = QNet(8, 4)
    net.load_state_dict(torch.load(ckpt))
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    obs, _ = env.reset(seed=EPISODE_SEED)
    frames, G, done, n = [], 0.0, False, 0
    while not done:
        q = net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        obs, r, term, trunc, _ = env.step(int(q.argmax(1).item()))
        G += r
        n += 1
        if n % 2 == 0:  # 25 fps
            frames.append(env.render())
        done = term or trunc
    env.close()
    path = f"videos/{name}.mp4"
    write_mp4(frames, path, fps=25)
    print(f"{path}: return {G:.1f}, {n} steps, {len(frames)/25:.1f}s")


if __name__ == "__main__":
    os.makedirs("videos", exist_ok=True)
    for name, ckpt in STAGES:
        record(name, ckpt)
