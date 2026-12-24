"""Behavioural tests for evaluate() and train() in src/dqn_scratch.py.

The TD update lives inline inside train(), so these tests observe it from the
outside: they wrap ReplayBuffer.sample and F.smooth_l1_loss to capture the batch
and the regression target actually used, without modifying src/.
"""
import json
import os

import gymnasium as gym
import numpy as np
import pytest
import torch

import dqn_scratch
from dqn_scratch import QNet, ReplayBuffer, evaluate

TINY = ("--total-steps", "1200", "--eval-every", "600", "--eval-episodes", "3",
        "--buffer-size", "2000", "--batch-size", "32", "--eps-decay-steps", "600")


@pytest.fixture
def cheap_final_eval(monkeypatch):
    """train() always runs a 100-episode final evaluation; cap it at 3 episodes."""
    real = dqn_scratch.evaluate

    def capped(online, env, n_episodes, seed):
        return real(online, env, min(n_episodes, 3), seed)

    monkeypatch.setattr(dqn_scratch, "evaluate", capped)


# ---------------------------------------------------------------- TD target

def td_target(r, d, q_next_all, gamma):
    """Reference statement of the DQN target: r + gamma * (1 - done) * max_a Q_target(s', a)."""
    return r + gamma * (1.0 - d) * q_next_all.max(1).values


def test_td_target_hand_computed():
    r = torch.tensor([1.0, -2.0, 0.5])
    d = torch.tensor([0.0, 1.0, 0.0])
    q_next = torch.tensor([[0.0, 3.0, 1.0, -1.0],
                           [9.0, 9.0, 9.0, 9.0],    # terminal: must be ignored
                           [-4.0, -2.0, -3.0, -5.0]])
    y = td_target(r, d, q_next, gamma=0.5)
    assert torch.allclose(y, torch.tensor([1.0 + 0.5 * 3.0, -2.0, 0.5 + 0.5 * -2.0]))


@pytest.mark.parametrize("no_target", [False, True])
def test_train_regression_target_matches_formula(dqn_args, monkeypatch, cheap_final_eval, no_target):
    """The first gradient step in train() must regress Q(s,a) onto
    r + gamma*(1-done)*max_a Q_target(s',a), where Q_target equals the initial network."""
    captured = {"batches": [], "calls": []}
    real_sample = ReplayBuffer.sample
    real_loss = dqn_scratch.F.smooth_l1_loss

    def spy_sample(self, batch_size):
        out = real_sample(self, batch_size)
        captured["batches"].append(out)
        return out

    def spy_loss(q, y, *args, **kwargs):
        captured["calls"].append((q.detach().clone(), y.detach().clone()))
        return real_loss(q, y, *args, **kwargs)

    monkeypatch.setattr(ReplayBuffer, "sample", spy_sample)
    monkeypatch.setattr(dqn_scratch.F, "smooth_l1_loss", spy_loss)

    extra = ["--no-target"] if no_target else []
    args = dqn_args("--seed", "7", "--total-steps", "40", "--batch-size", "16",
                    "--eval-every", "100000", "--gamma", "0.9", *extra)
    dqn_scratch.train(args)
    assert captured["calls"], "no gradient step happened"

    # rebuild the network exactly as train() initialises it (same seed, same order)
    torch.manual_seed(7)
    init_net = QNet()
    s, a, r, s2, d = captured["batches"][0]
    q_first, y_first = captured["calls"][0]
    with torch.no_grad():
        expected_y = td_target(r, d, init_net(s2), gamma=0.9)
        expected_q = init_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
    assert torch.allclose(y_first, expected_y, atol=1e-6)
    assert torch.allclose(q_first, expected_q, atol=1e-6)


def test_train_stores_termination_flag_in_buffer(dqn_args, monkeypatch, cheap_final_eval):
    """Every episode end in a short run is a crash/landing (termination, not the 1000-step
    time limit), so the buffer must hold done=1 exactly at those steps and 0 elsewhere."""
    buffers = []
    real_init = ReplayBuffer.__init__

    def spy_init(self, *a, **k):
        real_init(self, *a, **k)
        buffers.append(self)

    monkeypatch.setattr(ReplayBuffer, "__init__", spy_init)
    out = dqn_scratch.train(dqn_args("--seed", "3", *TINY))
    buf = buffers[0]
    assert len(buf) == 1200  # capacity 2000 > total steps: nothing overwritten
    done_steps = (np.flatnonzero(buf.dones[:1200]) + 1).tolist()  # buffer row i = env step i+1
    assert len(out["train_steps"]) >= 3
    assert done_steps == out["train_steps"]


# ---------------------------------------------------------------- evaluate()

def test_evaluate_is_deterministic_greedy_and_read_only():
    torch.manual_seed(0)
    net = QNet()
    before = {k: v.clone() for k, v in net.state_dict().items()}
    env = gym.make("LunarLander-v3")
    try:
        r1 = evaluate(net, env, 2, seed=123)
        r2 = evaluate(net, env, 2, seed=123)
    finally:
        env.close()
    assert len(r1) == 2 and all(np.isfinite(r1))
    assert r1 == r2
    for k, v in net.state_dict().items():
        assert torch.equal(v, before[k])


def test_evaluate_uses_argmax_action(monkeypatch):
    """A network that always prefers action 2 must make evaluate() send only action 2."""

    class Fixed(torch.nn.Module):
        def forward(self, x):
            return torch.tensor([[0.0, 0.1, 5.0, 0.2]]).expand(x.shape[0], 4)

    env = gym.make("LunarLander-v3")
    sent = []
    real_step = env.step

    def spy_step(a):
        sent.append(a)
        return real_step(a)

    monkeypatch.setattr(env, "step", spy_step)
    try:
        evaluate(Fixed(), env, 1, seed=5)
    finally:
        env.close()
    assert sent and set(sent) == {2}


# ---------------------------------------------------------------- end to end

def test_train_same_seed_is_reproducible_and_writes_json(dqn_args, cheap_final_eval, tmp_path):
    out1 = dqn_scratch.train(dqn_args("--seed", "0", "--tag", "a", *TINY))
    out2 = dqn_scratch.train(dqn_args("--seed", "0", "--tag", "b", *TINY))
    assert out1["final_mean"] == out2["final_mean"]
    assert out1["eval_log"] == out2["eval_log"]
    assert out1["train_returns"] == out2["train_returns"]
    assert [e["step"] for e in out1["eval_log"]] == [600, 1200]

    path = os.path.join(str(tmp_path), "dqn_a_s0.json")
    with open(path) as f:
        saved = json.load(f)
    assert saved["final_mean"] == out1["final_mean"]
    assert saved["eval_log"] == out1["eval_log"]
    assert saved["loss_mean"] is not None and np.isfinite(saved["loss_mean"])
    assert 0.0 <= saved["final_success"] <= 1.0


def test_train_different_seed_differs(dqn_args, cheap_final_eval):
    out0 = dqn_scratch.train(dqn_args("--seed", "0", *TINY))
    out1 = dqn_scratch.train(dqn_args("--seed", "1", *TINY))
    assert out0["train_returns"] != out1["train_returns"]
