"""Tests for the state discretisation and the update rule of src/tabular.py.

The Q-learning / SARSA update is inline inside tabular.train(); the formula tests
below check a minimal re-statement of it on a toy table, and the episode test
drives the real train() loop on a scripted fake environment and checks the
learned table against hand-computed values.
"""
import json

import numpy as np
import pytest

import tabular
from tabular import HIGH, LOW, Discretizer, eps_greedy


def test_discretizer_state_count():
    assert Discretizer(6).n_states == 6 ** 6 * 4
    assert Discretizer(3).n_states == 3 ** 6 * 4


def test_discretizer_in_and_out_of_range_give_valid_indices():
    phi = Discretizer(6)
    rng = np.random.default_rng(0)
    obs = rng.uniform(-10, 10, size=(2000, 8))  # mostly far outside [LOW, HIGH]
    obs[:, 6:] = rng.integers(0, 2, size=(2000, 2))
    idx = [phi(o) for o in obs]
    assert all(0 <= i < phi.n_states for i in idx)
    assert all(isinstance(i, int) for i in idx)


def test_discretizer_extremes_hit_first_and_last_cell():
    phi = Discretizer(6)
    lo = np.concatenate([LOW - 5.0, [0.0, 0.0]])
    hi = np.concatenate([HIGH + 5.0, [1.0, 1.0]])
    assert phi(lo) == 0
    assert phi(hi) == phi.n_states - 1


def test_discretizer_leg_flags_are_lowest_bits():
    phi = Discretizer(4)
    base = np.zeros(8)
    i00 = phi(base)
    assert phi(np.r_[base[:6], 0.0, 1.0]) == i00 + 1
    assert phi(np.r_[base[:6], 1.0, 0.0]) == i00 + 2
    assert phi(np.r_[base[:6], 1.0, 1.0]) == i00 + 3


def test_eps_greedy_greedy_breaks_ties_only_among_maxima():
    Q = np.array([[1.0, 3.0, 3.0, 0.0]], dtype=np.float32)
    rng = np.random.default_rng(0)
    picks = {eps_greedy(Q, 0, 0.0, rng, 4) for _ in range(200)}
    assert picks == {1, 2}


def q_update(Q, s, a, r, s2, a2, term, alpha, gamma, algo):
    """Re-statement of the update inside tabular.train()."""
    if term:
        target = r
    elif algo == "qlearning":
        target = r + gamma * Q[s2].max()
    else:
        target = r + gamma * Q[s2, a2]
    Q[s, a] += alpha * (target - Q[s, a])


@pytest.mark.parametrize("algo,expected", [
    ("qlearning", 0.5 + 0.1 * ((1.0 + 0.9 * 4.0) - 0.5)),  # bootstraps from max_a Q[s2]
    ("sarsa", 0.5 + 0.1 * ((1.0 + 0.9 * 2.0) - 0.5)),      # bootstraps from Q[s2, a2]
])
def test_single_update_hand_computed(algo, expected):
    Q = np.zeros((2, 4), dtype=np.float64)
    Q[0, 1] = 0.5
    Q[1] = [2.0, 4.0, -1.0, 0.0]
    q_update(Q, s=0, a=1, r=1.0, s2=1, a2=0, term=False, alpha=0.1, gamma=0.9, algo=algo)
    assert Q[0, 1] == pytest.approx(expected)


def test_terminal_update_does_not_bootstrap():
    Q = np.zeros((2, 4))
    Q[1] = 100.0
    q_update(Q, s=0, a=0, r=-1.0, s2=1, a2=0, term=True, alpha=0.5, gamma=0.99, algo="qlearning")
    assert Q[0, 0] == pytest.approx(-0.5)


class ScriptedEnv:
    """Deterministic 2-step episode: s0 --(r=1)--> s1 --(r=10, terminal)--> s2."""

    action_space = type("A", (), {"n": 4})()

    def __init__(self):
        self.t = 0

    @staticmethod
    def obs(k):
        o = np.zeros(8)
        o[0] = [-0.9, 0.0, 0.9][k]  # three distinct x bins when bins=3
        return o

    def reset(self, seed=None):
        self.t = 0
        return self.obs(0), {}

    def step(self, a):
        self.t += 1
        if self.t == 1:
            return self.obs(1), 1.0, False, False, {}
        return self.obs(2), 10.0, True, False, {}


@pytest.mark.parametrize("algo", ["qlearning", "sarsa"])
def test_real_train_loop_matches_hand_computed_values(tmp_path, monkeypatch, algo):
    """Drive the real tabular.train() loop for two episodes on a scripted env (eps=0,
    alpha=0.5, gamma=0.9, zero-initialised table) and check the learned table by hand.

    Episode 1: Q[s0,a0] = 0.5*(1 + 0.9*0) = 0.5 ; Q[s1,a1] = 0.5*10 = 5 (terminal, no bootstrap)
    Episode 2: greedy repeats a0, a1. Q[s0,a0] = 0.5 + 0.5*((1 + 0.9*5) - 0.5) = 3.0
               Q[s1,a1] = 5 + 0.5*(10 - 5) = 7.5
    With eps=0 the SARSA next action is the greedy one, so both algorithms agree here.
    """
    monkeypatch.setattr(tabular.gym, "make", lambda name: ScriptedEnv())
    saved = {}
    monkeypatch.setattr(tabular.np, "save", lambda path, arr: saved.setdefault("Q", arr.copy()))

    class Args:
        pass
    args = Args()
    args.algo, args.seed, args.episodes, args.bins = algo, 0, 2, 3
    args.alpha, args.gamma, args.eps0, args.eps_min, args.decay = 0.5, 0.9, 0.0, 0.0, 1.0
    args.eval_every, args.eval_episodes, args.save_q = 1000, 1, True
    args.out = str(tmp_path / f"{algo}.json")
    tabular.train(args)

    Q = saved["Q"].astype(np.float64)
    phi = Discretizer(3)
    s0, s1, s2 = (phi(ScriptedEnv.obs(k)) for k in range(3))
    assert len({s0, s1, s2}) == 3
    assert np.count_nonzero(Q) == 2
    assert Q[s0].max() == pytest.approx(3.0)
    assert Q[s1].max() == pytest.approx(7.5)
    assert not Q[s2].any()  # the terminal state is never updated
    with open(args.out) as f:
        out = json.load(f)
    assert out["train_returns"] == [11.0, 11.0]
    assert out["final_mean"] == pytest.approx(11.0)
