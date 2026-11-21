"""DQN on LunarLander-v3 (raw 8-dim state) using Stable-Baselines3.

Usage:
    python src/dqn.py --seed 0 --steps 200000
    python src/dqn.py --seed 0 --target_update 1      # ablation: (almost) no target network
    python src/dqn.py --seed 0 --keep_best --eval_episodes 20   # test the best checkpoint
"""
import argparse
import json
import os
import time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

torch.set_num_threads(1)


def evaluate(model, env, n_episodes, seed):
    returns = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        done, G = False, 0.0
        while not done:
            a, _ = model.predict(obs, deterministic=True)  # greedy, eps = 0
            obs, r, term, trunc, _ = env.step(int(a))
            G += r
            done = term or trunc
        returns.append(G)
    return returns


class LogCallback(BaseCallback):
    def __init__(self, eval_env, eval_every, eval_episodes, keep_best=False):
        super().__init__()
        self.keep_best, self.best_score, self.best_params, self.best_step = keep_best, -1e9, None, 0
        self.eval_env, self.eval_every, self.eval_episodes = eval_env, eval_every, eval_episodes
        self.train_returns, self.train_steps, self.eval_log = [], [], []
        self.t0 = time.time()

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                self.train_returns.append(float(info["episode"]["r"]))
                self.train_steps.append(int(self.num_timesteps))
        if self.num_timesteps % self.eval_every == 0:
            rets = evaluate(self.model, self.eval_env, self.eval_episodes, seed=10_000_000)
            self.eval_log.append({"step": int(self.num_timesteps),
                                  "episode": len(self.train_returns),
                                  "mean_return": float(np.mean(rets)),
                                  "success_rate": float(np.mean(np.array(rets) >= 200))})
            if self.keep_best and np.mean(rets) > self.best_score:
                # model selection: remember the weights with the best periodic evaluation
                self.best_score, self.best_step = float(np.mean(rets)), int(self.num_timesteps)
                self.best_params = {k: v.clone() for k, v in
                                    self.model.policy.state_dict().items()}
            print(f"[dqn] step {self.num_timesteps} ep {len(self.train_returns)} "
                  f"train100 {np.mean(self.train_returns[-100:]):7.1f} eval {np.mean(rets):7.1f} "
                  f"({time.time()-self.t0:.0f}s)", flush=True)
        return True


def main(a):
    env = Monitor(gym.make("LunarLander-v3"))
    eval_env = gym.make("LunarLander-v3")
    model = DQN("MlpPolicy", env, seed=a.seed, verbose=0, device="cpu",
                learning_rate=a.lr, buffer_size=a.buffer, learning_starts=a.learning_starts,
                batch_size=128, gamma=a.gamma, train_freq=4, gradient_steps=a.grad_steps,
                target_update_interval=a.target_update,
                exploration_fraction=a.expl_frac, exploration_initial_eps=1.0,
                exploration_final_eps=a.eps_min,
                policy_kwargs=dict(net_arch=[256, 256]))
    cb = LogCallback(eval_env, a.eval_every, a.eval_episodes, a.keep_best)
    t0 = time.time()
    model.learn(total_timesteps=a.steps, callback=cb)
    if a.keep_best and cb.best_params is not None:
        model.policy.load_state_dict(cb.best_params)  # test the best checkpoint, not the last
    rets = evaluate(model, eval_env, 100, seed=20_000_000)
    out = {"algo": "dqn", "seed": a.seed, "config": vars(a),
           "train_returns": cb.train_returns, "train_steps": cb.train_steps,
           "eval_log": cb.eval_log, "final_returns": rets,
           "final_mean": float(np.mean(rets)),
           "final_success": float(np.mean(np.array(rets) >= 200)),
           "best_step": cb.best_step, "best_eval": cb.best_score,
           "train_time_s": time.time() - t0}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f)
    if a.save_model:
        model.save(a.out.replace(".json", "_model"))
    print(f"DONE {a.out}: final {out['final_mean']:.1f}, success {out['final_success']:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--lr", type=float, default=6.3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--buffer", type=int, default=50_000)
    p.add_argument("--learning_starts", type=int, default=0)
    p.add_argument("--grad_steps", type=int, default=-1)
    p.add_argument("--target_update", type=int, default=250)
    p.add_argument("--expl_frac", type=float, default=0.12)
    p.add_argument("--eps_min", type=float, default=0.1)
    p.add_argument("--eval_every", type=int, default=10_000)
    p.add_argument("--eval_episodes", type=int, default=10)
    p.add_argument("--keep_best", action="store_true",
                   help="test the checkpoint with the best periodic evaluation return")
    p.add_argument("--save_model", action="store_true")
    p.add_argument("--out", default="results/main/dqn_s0.json")
    main(p.parse_args())
