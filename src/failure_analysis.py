"""Classify the outcome of 100 greedy test episodes for the saved seed-0 agents.

Usage: python src/failure_analysis.py
"""
import json
import os
import sys

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN

sys.path.insert(0, os.path.dirname(__file__))
from tabular import Discretizer  # noqa: E402


def classify(policy):
    env = gym.make("LunarLander-v3")
    out = {"success (return >= 200)": 0, "landed, return < 200": 0,
           "timeout (1000 steps, hovering)": 0, "crash / out of screen": 0}
    lens, fuel = [], []
    for i in range(100):
        obs, _ = env.reset(seed=20_000_000 + i)
        done, G, n, main = False, 0.0, 0, 0
        while not done:
            a = policy(obs)
            obs, r, term, trunc, _ = env.step(a)
            G += r
            n += 1
            main += int(a == 2)
            done = term or trunc
        lens.append(n)
        fuel.append(main)
        if G >= 200:
            out["success (return >= 200)"] += 1
        elif trunc and not term:
            out["timeout (1000 steps, hovering)"] += 1
        elif r == -100:
            out["crash / out of screen"] += 1
        else:
            out["landed, return < 200"] += 1
    out["mean episode length"] = float(np.mean(lens))
    out["mean main-engine steps"] = float(np.mean(fuel))
    return out


if __name__ == "__main__":
    phi = Discretizer(6)
    Qq = np.load("results/main/qlearning_s0_Q.npy")
    Qs = np.load("results/main/sarsa_s0_Q.npy")
    dqn = DQN.load("results/main/dqn_s0_model.zip", device="cpu")
    res = {
        "qlearning": classify(lambda o: int(np.argmax(Qq[phi(o)]))),
        "sarsa": classify(lambda o: int(np.argmax(Qs[phi(o)]))),
        "dqn": classify(lambda o: int(dqn.predict(o, deterministic=True)[0])),
    }
    for k, v in res.items():
        print(k, v)
    json.dump(res, open("results/failure_analysis.json", "w"), indent=1)
