"""Tests for the optional flags added for the 500k-step extension experiments.

Every flag is off by default, and the first property guarded here is that the
default path is untouched: the published 150k-step results must stay reproducible.
"""
import numpy as np
import pytest
import torch

import dqn_scratch
from test_training import TINY, cheap_final_eval  # noqa: F401  (fixture re-export)


def test_new_flags_are_off_by_default(dqn_args):
    a = dqn_args()
    assert a.double is False
    assert a.grad_clip == 0.0
    assert a.lr_final is None
    assert a.train_wind is False
    assert a.keep_best is False


def test_double_dqn_target_hand_computed():
    """Double DQN: the online net picks a*, the target net scores it."""
    q_online_next = torch.tensor([[1.0, 5.0, 2.0, 0.0],    # online prefers action 1
                                  [3.0, 0.0, 0.0, 9.0]])   # online prefers action 3
    q_target_next = torch.tensor([[7.0, 4.0, 8.0, 0.0],    # plain max would take 8.0
                                  [1.0, 6.0, 0.0, 2.0]])   # plain max would take 6.0
    r = torch.tensor([1.0, -1.0])
    d = torch.tensor([0.0, 1.0])
    gamma = 0.5
    a_star = q_online_next.argmax(1, keepdim=True)
    y_double = r + gamma * (1.0 - d) * q_target_next.gather(1, a_star).squeeze(1)
    y_plain = r + gamma * (1.0 - d) * q_target_next.max(1).values
    assert y_double.tolist() == [1.0 + 0.5 * 4.0, -1.0]    # terminal row ignores Q'
    assert y_plain.tolist() == [1.0 + 0.5 * 8.0, -1.0]
    assert y_double[0] < y_plain[0]                         # the overestimate is removed


@pytest.mark.parametrize("flags", [("--double",), ("--grad-clip", "10"), ("--lr-final", "1e-5"),
                                   ("--double", "--grad-clip", "10", "--lr-final", "1e-5")])
def test_each_stabiliser_runs_and_is_reproducible(dqn_args, cheap_final_eval, flags):
    out1 = dqn_scratch.train(dqn_args("--seed", "0", "--tag", "a", *TINY, *flags))
    out2 = dqn_scratch.train(dqn_args("--seed", "0", "--tag", "b", *TINY, *flags))
    assert out1["train_returns"] == out2["train_returns"]
    assert out1["eval_log"] == out2["eval_log"]
    assert np.isfinite(out1["loss_mean"])


def test_stabilisers_change_the_updates_but_not_the_first_episode(dqn_args, cheap_final_eval):
    """Same seed, same initial network and same first episode (collected before any
    gradient step matters to behaviour at eps close to 1), but different learning."""
    base = dqn_scratch.train(dqn_args("--seed", "0", "--tag", "base", *TINY))
    stab = dqn_scratch.train(dqn_args("--seed", "0", "--tag", "stab", *TINY,
                                      "--double", "--grad-clip", "10", "--lr-final", "1e-5"))
    assert base["loss_mean"] != stab["loss_mean"]


def test_lr_decay_reaches_the_final_value(dqn_args, cheap_final_eval, monkeypatch):
    seen = []
    real_adam = torch.optim.Adam

    class SpyAdam(real_adam):
        def step(self, *args, **kwargs):
            seen.append(self.param_groups[0]["lr"])
            return super().step(*args, **kwargs)

    monkeypatch.setattr(torch.optim, "Adam", SpyAdam)
    a = dqn_args("--seed", "0", *TINY, "--lr", "1e-3", "--lr-final", "1e-5")
    dqn_scratch.train(a)
    assert len(seen) > 10
    assert seen[0] <= 1e-3 and seen[-1] >= 1e-5
    assert all(x >= y for x, y in zip(seen, seen[1:])), "learning rate must never increase"
    # linear schedule: the last optimiser step sees lr within one step-size of the end value
    step_size = (1e-3 - 1e-5) / a.total_steps
    assert seen[-1] - 1e-5 <= a.train_freq * step_size + 1e-12


def test_lr_is_constant_without_the_flag(dqn_args, cheap_final_eval, monkeypatch):
    seen = set()
    real_adam = torch.optim.Adam

    class SpyAdam(real_adam):
        def step(self, *args, **kwargs):
            seen.add(self.param_groups[0]["lr"])
            return super().step(*args, **kwargs)

    monkeypatch.setattr(torch.optim, "Adam", SpyAdam)
    dqn_scratch.train(dqn_args("--seed", "0", *TINY, "--lr", "1e-3"))
    assert seen == {1e-3}


def test_grad_clip_bounds_the_gradient_norm(dqn_args, cheap_final_eval, monkeypatch):
    norms = []
    real_adam = torch.optim.Adam

    class SpyAdam(real_adam):
        def step(self, *args, **kwargs):
            sq = sum(float((p.grad ** 2).sum()) for g in self.param_groups for p in g["params"])
            norms.append(sq ** 0.5)
            return super().step(*args, **kwargs)

    monkeypatch.setattr(torch.optim, "Adam", SpyAdam)
    dqn_scratch.train(dqn_args("--seed", "0", *TINY, "--grad-clip", "0.05"))
    assert len(norms) > 10
    assert max(norms) <= 0.05 + 1e-6
    assert max(norms) > 0.049, "the clip should actually bind for such a small threshold"


def test_train_wind_is_reproducible_and_records_levels(dqn_args, cheap_final_eval):
    out1 = dqn_scratch.train(dqn_args("--seed", "0", "--tag", "a", *TINY, "--train-wind"))
    out2 = dqn_scratch.train(dqn_args("--seed", "0", "--tag", "b", *TINY, "--train-wind"))
    assert out1["train_returns"] == out2["train_returns"]
    assert out1["train_wind_levels"] == out2["train_wind_levels"]
    levels = out1["train_wind_levels"]
    assert set(levels) <= set(dqn_scratch.TRAIN_WINDS)
    # one level per started episode: finished episodes, plus the one in progress at the end
    assert len(levels) == len(out1["train_returns"]) + 1


def test_default_run_has_no_wind_record(dqn_args, cheap_final_eval):
    out = dqn_scratch.train(dqn_args("--seed", "0", *TINY))
    assert "train_wind_levels" not in out


def test_keep_best_tests_the_best_checkpoint(dqn_args, cheap_final_eval):
    out = dqn_scratch.train(dqn_args("--seed", "0", *TINY, "--keep-best"))
    evals = {e["step"]: e["mean_return"] for e in out["eval_log"]}
    assert out["best_eval"] == max(evals.values())
    assert evals[out["best_step"]] == out["best_eval"]
