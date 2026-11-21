"""Tabular Q-learning and SARSA for LunarLander-v3 with a discretized state.

Usage:
    python src/tabular.py --algo qlearning --seed 0 --episodes 10000
    python src/tabular.py --algo sarsa --seed 0 --episodes 10000 --bins 6 --decay 0.9995
"""
import argparse
import json
import os
import time

import gymnasium as gym
import numpy as np

# Clipping ranges for the 6 continuous state variables:
# x, y, vx, vy, angle, angular velocity
LOW = np.array([-1.0, -0.2, -1.5, -2.0, -1.0, -2.0])
HIGH = np.array([1.0, 1.5, 1.5, 0.5, 1.0, 2.0])


class Discretizer:
    """phi: R^8 -> {0, ..., K-1}. Each continuous variable is clipped to
    [LOW, HIGH] and split into `bins` equal-width bins; the two leg-contact
    flags are kept as binary variables. K = bins^6 * 4."""

    def __init__(self, bins):
        self.bins = bins
        self.edges = [np.linspace(LOW[i], HIGH[i], bins + 1)[1:-1] for i in range(6)]
        self.n_states = bins ** 6 * 4

    def __call__(self, obs):
        idx = 0
        for i in range(6):
            b = int(np.digitize(obs[i], self.edges[i]))
            idx = idx * self.bins + b
        idx = idx * 2 + int(obs[6] > 0.5)
        idx = idx * 2 + int(obs[7] > 0.5)
        return idx


def eps_greedy(Q, s, eps, rng, n_actions):
    if rng.random() < eps:
        return int(rng.integers(n_actions))
    q = Q[s]
    return int(rng.choice(np.flatnonzero(q == q.max())))  # random tie-break


def evaluate(env, Q, phi, n_episodes, seed):
    """Greedy policy (eps = 0), returns list of episode returns and landings."""
    returns, successes = [], []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        done, G = False, 0.0
        while not done:
            a = int(np.argmax(Q[phi(obs)]))
            obs, r, term, trunc, _ = env.step(a)
            G += r
            done = term or trunc
        returns.append(G)
        successes.append(G >= 200)
    return returns, successes


def train(args):
    rng = np.random.default_rng(args.seed)
    env = gym.make("LunarLander-v3")
    eval_env = gym.make("LunarLander-v3")
    phi = Discretizer(args.bins)
    nA = env.action_space.n
    Q = np.zeros((phi.n_states, nA), dtype=np.float32)

    ep_returns, ep_lengths, eval_log = [], [], []
    t0 = time.time()
    for k in range(args.episodes):
        eps = max(args.eps_min, args.eps0 * args.decay ** k)  # Eq. (epsilon)
        obs, _ = env.reset(seed=args.seed * 100000 + k)
        s = phi(obs)
        a = eps_greedy(Q, s, eps, rng, nA)
        done, G, n = False, 0.0, 0
        while not done:
            n += 1
            obs2, r, term, trunc, _ = env.step(a)
            G += r
            s2 = phi(obs2)
            a2 = eps_greedy(Q, s2, eps, rng, nA)
            if term:
                target = r  # no bootstrap from terminal state
            elif args.algo == "qlearning":
                target = r + args.gamma * Q[s2].max()  # off-policy
            else:
                target = r + args.gamma * Q[s2, a2]  # on-policy (SARSA)
            Q[s, a] += args.alpha * (target - Q[s, a])
            s, a = s2, a2
            done = term or trunc
        ep_returns.append(G)
        ep_lengths.append(n)
        if (k + 1) % args.eval_every == 0:
            rets, succ = evaluate(eval_env, Q, phi, args.eval_episodes, seed=10_000_000)
            eval_log.append({"episode": k + 1, "mean_return": float(np.mean(rets)),
                             "success_rate": float(np.mean(succ))})
            print(f"[{args.algo} s{args.seed}] ep {k+1} eps {eps:.3f} "
                  f"train100 {np.mean(ep_returns[-100:]):7.1f} eval {np.mean(rets):7.1f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    # final evaluation: 100 greedy episodes on fixed unseen seeds
    rets, succ = evaluate(eval_env, Q, phi, 100, seed=20_000_000)
    out = {"algo": args.algo, "seed": args.seed, "config": vars(args),
           "train_returns": ep_returns, "train_lengths": ep_lengths, "eval_log": eval_log,
           "final_returns": rets, "final_mean": float(np.mean(rets)),
           "final_success": float(np.mean(succ)),
           "visited_states": int((np.abs(Q).sum(1) > 0).sum()),
           "train_time_s": time.time() - t0}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f)
    if args.save_q:
        np.save(args.out.replace(".json", "_Q.npy"), Q)
    print(f"DONE {args.out}: final {out['final_mean']:.1f}, success {out['final_success']:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["qlearning", "sarsa"], default="qlearning")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=10000)
    p.add_argument("--bins", type=int, default=6)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--eps0", type=float, default=1.0)
    p.add_argument("--eps_min", type=float, default=0.01)
    p.add_argument("--decay", type=float, default=0.9995)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--eval_episodes", type=int, default=20)
    p.add_argument("--save_q", action="store_true")
    p.add_argument("--out", default="results/main/qlearning_s0.json")
    train(p.parse_args())
