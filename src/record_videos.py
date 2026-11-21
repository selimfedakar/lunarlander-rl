"""Record rollout videos (mp4) of trained agents and baselines.

Usage: python src/record_videos.py
Needs: results/main/dqn_s0_model.zip, results/main/qlearning_s0_Q.npy, ffmpeg on PATH.
"""
import os
import subprocess
import sys

import gymnasium as gym
import numpy as np
from gymnasium.envs.box2d.lunar_lander import heuristic

sys.path.insert(0, os.path.dirname(__file__))
from tabular import Discretizer  # noqa: E402


def write_mp4(frames, path, fps=50):
    h, w, _ = frames[0].shape
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
           "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "26", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()


def rollout(policy, seed, render=False):
    """Run one episode. Frames are only kept when render=True (they need a lot of memory)."""
    env = gym.make("LunarLander-v3", render_mode="rgb_array" if render else None)
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    frames, G, done, n = [], 0.0, False, 0
    while not done:
        a = policy(env, obs)
        obs, r, term, trunc, _ = env.step(a)
        G += r
        n += 1
        if render and n % 2 == 0:  # every 2nd frame -> 25 fps video
            frames.append(env.render())
        done = term or trunc
    env.close()
    return frames, G, n


def main():
    os.makedirs("videos", exist_ok=True)
    from stable_baselines3 import DQN
    dqn = DQN.load("results/main/dqn_s0_model.zip", device="cpu")
    phi = Discretizer(6)
    Qq = np.load("results/main/qlearning_s0_Q.npy")
    Qs = np.load("results/main/sarsa_s0_Q.npy")
    policies = {
        "random": lambda env, o: env.action_space.sample(),
        "heuristic": lambda env, o: heuristic(env.unwrapped, o),
        "qlearning": lambda env, o: int(np.argmax(Qq[phi(o)])),
        "sarsa": lambda env, o: int(np.argmax(Qs[phi(o)])),
        "dqn": lambda env, o: int(dqn.predict(o, deterministic=True)[0]),
    }
    for name, pol in policies.items():
        scores = sorted((rollout(pol, seed)[0:3][1], seed)
                        for seed in range(20_000_000, 20_000_000 + 20))
        G, seed = scores[len(scores) // 2]
        frames, G2, n = rollout(pol, seed, render=True)
        write_mp4(frames, f"videos/{name}.mp4", fps=25)
        print(f"{name}: median-return rollout G={G2:.1f} (seed {seed}, {n} steps)")
        if name in ("dqn", "qlearning"):  # worst rollout = failure case
            G, seed = scores[0]
            frames, G2, n = rollout(pol, seed, render=True)
            write_mp4(frames, f"videos/{name}_failure.mp4", fps=25)
            print(f"{name}: worst rollout G={G2:.1f} (seed {seed}, {n} steps)")
    # still image of the environment for the report
    import imageio.v2 as imageio  # noqa
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    env.reset(seed=3)
    for _ in range(40):
        env.step(0)
    imageio.imwrite("figures/env.png", env.render())


if __name__ == "__main__":
    main()
