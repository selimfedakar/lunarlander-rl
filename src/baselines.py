"""Baselines: uniform random agent and Gymnasium's hand-written heuristic controller.
Each is evaluated for 100 episodes per seed on the same evaluation seeds as the learners.

Usage: python src/baselines.py
"""
import json
import os

import gymnasium as gym
import numpy as np
from gymnasium.envs.box2d.lunar_lander import heuristic


def run(policy_name, seed):
    env = gym.make("LunarLander-v3")
    env.action_space.seed(seed)
    rets, lens = [], []
    for i in range(100):
        obs, _ = env.reset(seed=20_000_000 + seed * 1000 + i)
        done, G, n = False, 0.0, 0
        while not done:
            if policy_name == "random":
                a = env.action_space.sample()
            else:
                a = heuristic(env.unwrapped, obs)
            obs, r, term, trunc, _ = env.step(a)
            G += r
            n += 1
            done = term or trunc
        rets.append(G)
        lens.append(n)
    return {"algo": policy_name, "seed": seed, "final_returns": rets,
            "final_mean": float(np.mean(rets)),
            "final_success": float(np.mean(np.array(rets) >= 200)),
            "episode_lengths": lens}


if __name__ == "__main__":
    os.makedirs("results/main", exist_ok=True)
    for name in ["random", "heuristic"]:
        for s in range(5):
            out = run(name, s)
            with open(f"results/main/{name}_s{s}.json", "w") as f:
                json.dump(out, f)
            print(name, s, round(out["final_mean"], 1), out["final_success"])
