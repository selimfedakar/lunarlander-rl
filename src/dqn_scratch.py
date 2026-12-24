"""Library-free DQN on LunarLander-v3 (raw 8-dim state), implemented in plain PyTorch.

This is our own-code companion to src/dqn.py (which uses Stable-Baselines3). The
default hyper-parameters are chosen to match the SB3 configuration one-for-one, so
that reproducing the SB3 result with this hand-written agent is evidence that the
implementation is correct. The main pedagogical payload is the ablation switches:
  * --no-target        : collapse the target network onto the online network
  * --buffer-size N    : shrink the experience-replay buffer
which let us measure *why* the target network and replay buffer matter.

Usage:
    python src/dqn_scratch.py --seed 0 --total-steps 150000 --out-dir results/scratch --tag main
    python src/dqn_scratch.py --seed 0 --no-target --buffer-size 2000 --tag notarget_smallbuf
"""
import argparse
import json
import os
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

TRAIN_WINDS = [0, 5, 10, 15, 20]  # wind_power levels for --train-wind


class QNet(nn.Module):
    """MLP state-action value function: 8 -> 256 -> 256 -> 4 (ReLU hidden)."""

    def __init__(self, n_obs=8, n_act=4, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_obs, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_act),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    """Fixed-capacity ring buffer over (s, a, r, s', done), stored in numpy."""

    def __init__(self, capacity, n_obs, rng):
        self.capacity, self.rng = capacity, rng
        self.obs = np.zeros((capacity, n_obs), dtype=np.float32)
        self.next_obs = np.zeros((capacity, n_obs), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos, self.full = 0, False

    def add(self, s, a, r, s2, done):
        i = self.pos
        self.obs[i], self.next_obs[i] = s, s2
        self.actions[i], self.rewards[i], self.dones[i] = a, r, float(done)
        self.pos += 1
        if self.pos >= self.capacity:
            self.pos, self.full = 0, True

    def __len__(self):
        return self.capacity if self.full else self.pos

    def sample(self, batch_size):
        idx = self.rng.integers(0, len(self), size=batch_size)
        return (torch.as_tensor(self.obs[idx]),
                torch.as_tensor(self.actions[idx]),
                torch.as_tensor(self.rewards[idx]),
                torch.as_tensor(self.next_obs[idx]),
                torch.as_tensor(self.dones[idx]))


def epsilon(step, eps_start, eps_min, decay_steps):
    """Linear decay from eps_start to eps_min over `decay_steps` environment steps."""
    if step >= decay_steps:
        return eps_min
    return eps_start + (eps_min - eps_start) * (step / decay_steps)


@torch.no_grad()
def evaluate(online, env, n_episodes, seed):
    """Greedy policy (eps = 0). Returns the list of episode returns."""
    returns = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        done, G = False, 0.0
        while not done:
            q = online(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            a = int(q.argmax(1).item())
            obs, r, term, trunc, _ = env.step(a)
            G += r
            done = term or trunc
        returns.append(G)
    return returns


def train(a):
    # --- reproducibility: one rng drives torch, env resets and action sampling ---
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    env = gym.make("LunarLander-v3")
    # --train-wind: the training env of each episode is drawn uniformly from five wind
    # levels (turbulence = W / 10, W = 0 is still air). Evaluation and test stay in still air.
    wind_envs, train_wind_levels = None, []
    if a.train_wind:
        wind_envs = [gym.make("LunarLander-v3") if w == 0 else
                     gym.make("LunarLander-v3", enable_wind=True, wind_power=float(w),
                              turbulence_power=w / 10.0) for w in TRAIN_WINDS]
    eval_env = gym.make("LunarLander-v3")
    n_obs = env.observation_space.shape[0]
    n_act = env.action_space.n

    online = QNet(n_obs, n_act)
    if a.init_from:
        # --init-from: start from a saved network instead of random weights (fine-tuning)
        online.load_state_dict(torch.load(a.init_from))
    target = QNet(n_obs, n_act)
    target.load_state_dict(online.state_dict())
    opt = torch.optim.Adam(online.parameters(), lr=a.lr)
    buffer = ReplayBuffer(a.buffer_size, n_obs, rng)

    train_returns, train_steps, eval_log, losses = [], [], [], []
    best_score, best_state, best_step = -1e9, None, 0

    if a.train_wind:
        # one extra rng draw per episode, only on this path; reset seeding is unchanged
        k = int(rng.integers(len(TRAIN_WINDS)))
        env = wind_envs[k]
        train_wind_levels.append(TRAIN_WINDS[k])
    obs, _ = env.reset(seed=a.seed)
    ep_ret, ep_idx = 0.0, 0
    t0 = time.time()

    checkpoint_steps = sorted(int(s) for s in a.checkpoint_steps.split(",")) if a.checkpoint_steps else []

    for step in range(1, a.total_steps + 1):
        if a.exploration == "boltzmann":
            # Boltzmann (softmax) exploration: a ~ softmax(Q / tau), tau decays like eps
            tau = max(epsilon(step - 1, a.tau_start, a.tau_min, a.eps_decay_steps), 1e-3)
            eps = tau  # logged under the same key
            with torch.no_grad():
                q = online(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
                probs = F.softmax(q.squeeze(0) / tau, dim=0).numpy().astype(np.float64)
                probs /= probs.sum()
            action = int(rng.choice(n_act, p=probs))
        else:
            eps = epsilon(step - 1, a.eps_start, a.eps_min, a.eps_decay_steps)
            # epsilon-greedy action selection
            if rng.random() < eps:
                action = int(rng.integers(n_act))
            else:
                with torch.no_grad():
                    q = online(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
                    action = int(q.argmax(1).item())

        next_obs, reward, term, trunc, _ = env.step(action)
        done = term or trunc
        # --no-fuel-cost: cancel the engine penalties in the TRAINING signal only
        # (main engine -0.3/frame on action 2, side engines -0.03/frame on actions 1,3);
        # episode returns and evaluation stay in the native reward scale for comparability
        r_train = reward
        if a.no_fuel_cost:
            r_train = reward + (0.3 if action == 2 else 0.03 if action in (1, 3) else 0.0)
        # store with the *termination* flag only (time-limit truncation still bootstraps)
        buffer.add(obs, action, r_train, next_obs, term)
        obs = next_obs
        ep_ret += reward

        if checkpoint_steps and step == checkpoint_steps[0]:
            checkpoint_steps.pop(0)
            os.makedirs(a.out_dir, exist_ok=True)
            ck = os.path.join(a.out_dir, f"dqn_{a.tag}_s{a.seed}_step{step}.pt")
            torch.save(online.state_dict(), ck)
            print(f"[dqn_scratch s{a.seed}] checkpoint saved: {ck}", flush=True)

        if done:
            train_returns.append(float(ep_ret))
            train_steps.append(int(step))
            ep_ret, ep_idx = 0.0, ep_idx + 1
            if a.train_wind:
                k = int(rng.integers(len(TRAIN_WINDS)))
                env = wind_envs[k]
                train_wind_levels.append(TRAIN_WINDS[k])
            obs, _ = env.reset(seed=a.seed * 100000 + ep_idx + 1)

        # SB3 equivalence: train_freq=4, gradient_steps=-1 -> 4 grad steps every 4 env steps.
        if step % a.train_freq == 0 and len(buffer) >= a.batch_size:
            for _ in range(a.train_freq):
                s, act, r, s2, d = buffer.sample(a.batch_size)
                with torch.no_grad():
                    # --no-target uses the online net as its own target (C = 1 each step)
                    net = online if a.no_target else target
                    if a.double:
                        # Double DQN: the online net picks the action, the target net scores it
                        a_star = online(s2).argmax(1, keepdim=True)
                        q_next = net(s2).gather(1, a_star).squeeze(1)
                    else:
                        q_next = net(s2).max(1).values
                    y = r + a.gamma * (1.0 - d) * q_next
                q = online(s).gather(1, act.unsqueeze(1)).squeeze(1)
                loss = F.smooth_l1_loss(q, y)  # Huber loss
                opt.zero_grad()
                loss.backward()
                if a.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(online.parameters(), a.grad_clip)
                opt.step()
                losses.append(float(loss.item()))

        # --lr-final: linear learning-rate decay from --lr to --lr-final over the run
        if a.lr_final is not None:
            lr_now = a.lr + (a.lr_final - a.lr) * (step / a.total_steps)
            for g in opt.param_groups:
                g["lr"] = lr_now

        # hard target update every C steps (skipped when --no-target)
        if not a.no_target and step % a.target_update == 0:
            target.load_state_dict(online.state_dict())

        # periodic greedy evaluation on the fixed eval seed
        if step % a.eval_every == 0:
            rets = evaluate(online, eval_env, a.eval_episodes, seed=10_000_000)
            mean_ret = float(np.mean(rets))
            eval_log.append({"step": int(step), "episode": len(train_returns),
                             "mean_return": mean_ret,
                             "success_rate": float(np.mean(np.array(rets) >= 200))})
            if a.keep_best and mean_ret > best_score:
                best_score, best_step = mean_ret, int(step)
                best_state = {k: v.clone() for k, v in online.state_dict().items()}
            print(f"[dqn_scratch s{a.seed}] step {step} ep {len(train_returns)} "
                  f"train100 {np.mean(train_returns[-100:]) if train_returns else 0:7.1f} "
                  f"eval {mean_ret:7.1f} eps {eps:.3f} "
                  f"loss {np.mean(losses[-200:]) if losses else 0:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    # test the best checkpoint if keep_best, else the final weights
    if a.keep_best and best_state is not None:
        online.load_state_dict(best_state)
    rets = evaluate(online, eval_env, 100, seed=20_000_000)

    out = {"algo": "dqn", "impl": "scratch", "seed": a.seed, "config": vars(a),
           "train_returns": train_returns, "train_steps": train_steps,
           "eval_log": eval_log, "final_returns": rets,
           "final_mean": float(np.mean(rets)),
           "final_success": float(np.mean(np.array(rets) >= 200)),
           "best_step": best_step, "best_eval": best_score if a.keep_best else None,
           "loss_mean": float(np.mean(losses)) if losses else None,
           "loss_last": float(np.mean(losses[-200:])) if losses else None,
           "train_time_s": time.time() - t0}
    if a.train_wind:
        # wind level of every started training episode (last entry may be unfinished)
        out["train_wind_levels"] = train_wind_levels
    out_path = os.path.join(a.out_dir, f"dqn_{a.tag}_s{a.seed}.json")
    os.makedirs(a.out_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f)
    if a.save_model:
        torch.save(online.state_dict(), out_path.replace(".json", "_model.pt"))
    print(f"DONE {out_path}: final {out['final_mean']:.1f}, "
          f"success {out['final_success']:.2f}", flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-steps", dest="total_steps", type=int, default=150_000)
    p.add_argument("--lr", type=float, default=6.3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--buffer-size", dest="buffer_size", type=int, default=50_000)
    p.add_argument("--batch-size", dest="batch_size", type=int, default=128)
    p.add_argument("--train-freq", dest="train_freq", type=int, default=4)
    p.add_argument("--target-update", dest="target_update", type=int, default=250)
    p.add_argument("--no-target", dest="no_target", action="store_true",
                   help="use the online net as its own target (C=1, every step)")
    p.add_argument("--eps-decay-steps", dest="eps_decay_steps", type=int, default=18_000,
                   help="linear eps 1->eps_min over this many env steps (SB3 frac 0.12 of 150k)")
    p.add_argument("--eps-start", dest="eps_start", type=float, default=1.0,
                   help="eps at step 0 (set equal to --eps-min for a constant eps)")
    p.add_argument("--eps-min", dest="eps_min", type=float, default=0.1)
    p.add_argument("--exploration", choices=["epsgreedy", "boltzmann"], default="epsgreedy",
                   help="boltzmann samples a ~ softmax(Q/tau); tau decays like eps")
    p.add_argument("--tau-start", dest="tau_start", type=float, default=1.0)
    p.add_argument("--tau-min", dest="tau_min", type=float, default=0.05)
    p.add_argument("--init-from", dest="init_from", default="",
                   help="path to a saved state_dict to start from (fine-tuning) instead of random weights")
    p.add_argument("--double", action="store_true",
                   help="Double DQN target: online net selects the next action, target net evaluates it")
    p.add_argument("--grad-clip", dest="grad_clip", type=float, default=0.0,
                   help="clip the gradient norm to this value (0 = off)")
    p.add_argument("--lr-final", dest="lr_final", type=float, default=None,
                   help="if set, decay the learning rate linearly from --lr to this value over the run")
    p.add_argument("--no-fuel-cost", dest="no_fuel_cost", action="store_true",
                   help="cancel engine fuel penalties in the training reward (reward-design ablation)")
    p.add_argument("--train-wind", dest="train_wind", action="store_true",
                   help="draw each training episode's wind_power uniformly from 0,5,10,15,20 "
                        "(turbulence W/10); periodic eval and final test stay in still air")
    p.add_argument("--checkpoint-steps", dest="checkpoint_steps", default="",
                   help="comma-separated env steps at which to save the online net (stage videos)")
    p.add_argument("--eval-every", dest="eval_every", type=int, default=10_000)
    p.add_argument("--eval-episodes", dest="eval_episodes", type=int, default=10)
    p.add_argument("--keep-best", dest="keep_best", action="store_true")
    p.add_argument("--save-model", dest="save_model", action="store_true")
    p.add_argument("--out-dir", dest="out_dir", default="results/scratch")
    p.add_argument("--tag", default="main")
    train(p.parse_args())
