"""Unit tests for the building blocks of src/dqn_scratch.py: epsilon, ReplayBuffer, QNet."""
import numpy as np
import pytest
import torch

from dqn_scratch import QNet, ReplayBuffer, epsilon


# ---------------------------------------------------------------- epsilon schedule

def test_epsilon_endpoints_and_midpoint():
    assert epsilon(0, 1.0, 0.1, 1000) == pytest.approx(1.0)
    assert epsilon(500, 1.0, 0.1, 1000) == pytest.approx(0.55)
    assert epsilon(1000, 1.0, 0.1, 1000) == pytest.approx(0.1)
    assert epsilon(10_000, 1.0, 0.1, 1000) == pytest.approx(0.1)


def test_epsilon_monotone_non_increasing_and_bounded():
    vals = [epsilon(s, 1.0, 0.05, 300) for s in range(0, 600)]
    assert all(b <= a + 1e-12 for a, b in zip(vals, vals[1:]))
    assert min(vals) == pytest.approx(0.05)
    assert max(vals) == pytest.approx(1.0)
    assert all(0.05 - 1e-12 <= v <= 1.0 + 1e-12 for v in vals)


def test_epsilon_constant_when_start_equals_min():
    assert {epsilon(s, 0.2, 0.2, 100) for s in (0, 1, 50, 99, 100, 5000)} == {0.2}


# ---------------------------------------------------------------- ReplayBuffer

def _transition(k, n_obs=8):
    """Identifiable transition: every field encodes the integer k."""
    s = np.full(n_obs, k, dtype=np.float32)
    return s, k % 4, float(k), s + 0.5, k % 2 == 0


def test_buffer_length_grows_then_saturates():
    buf = ReplayBuffer(5, 8, np.random.default_rng(0))
    lengths = []
    for k in range(12):
        buf.add(*_transition(k))
        lengths.append(len(buf))
    assert lengths == [1, 2, 3, 4, 5, 5, 5, 5, 5, 5, 5, 5]


def test_buffer_ring_overwrites_oldest():
    buf = ReplayBuffer(4, 8, np.random.default_rng(0))
    for k in range(6):  # entries 0 and 1 must be overwritten by 4 and 5
        buf.add(*_transition(k))
    assert sorted(buf.rewards.tolist()) == [2.0, 3.0, 4.0, 5.0]
    assert buf.rewards[0] == 4.0 and buf.rewards[1] == 5.0
    np.testing.assert_array_equal(buf.obs[0], np.full(8, 4, dtype=np.float32))
    np.testing.assert_array_equal(buf.next_obs[1], np.full(8, 5.5, dtype=np.float32))


def test_buffer_sample_shapes_and_dtypes():
    buf = ReplayBuffer(32, 8, np.random.default_rng(0))
    for k in range(10):
        buf.add(*_transition(k))
    s, a, r, s2, d = buf.sample(16)
    assert s.shape == (16, 8) and s.dtype == torch.float32
    assert a.shape == (16,) and a.dtype == torch.int64
    assert r.shape == (16,) and r.dtype == torch.float32
    assert s2.shape == (16, 8) and s2.dtype == torch.float32
    assert d.shape == (16,) and d.dtype == torch.float32
    assert set(d.tolist()) <= {0.0, 1.0}


def test_buffer_samples_only_added_transitions_and_rows_stay_aligned():
    buf = ReplayBuffer(100, 8, np.random.default_rng(1))
    for k in range(7):  # buffer is far from full: unused zero rows must never be drawn
        buf.add(*_transition(k + 1))
    s, a, r, s2, d = buf.sample(500)
    ks = r.numpy().astype(int)
    assert set(ks.tolist()) <= set(range(1, 8))
    # every field of a sampled row must belong to the same transition
    np.testing.assert_array_equal(s.numpy(), np.repeat(ks[:, None], 8, axis=1).astype(np.float32))
    np.testing.assert_array_equal(s2.numpy(), s.numpy() + 0.5)
    np.testing.assert_array_equal(a.numpy(), ks % 4)
    np.testing.assert_array_equal(d.numpy(), (ks % 2 == 0).astype(np.float32))


def test_buffer_same_seed_same_sample():
    def draw(seed):
        buf = ReplayBuffer(50, 8, np.random.default_rng(seed))
        for k in range(30):
            buf.add(*_transition(k))
        return buf.sample(20)[2]
    assert torch.equal(draw(3), draw(3))
    assert not torch.equal(draw(3), draw(4))


# ---------------------------------------------------------------- QNet

def test_qnet_output_shape():
    torch.manual_seed(0)
    net = QNet()
    assert net(torch.zeros(5, 8)).shape == (5, 4)
    assert net(torch.zeros(1, 8)).shape == (1, 4)


def test_qnet_parameter_count_matches_formula():
    n_obs, h, n_act = 8, 256, 4
    expected = (n_obs * h + h) + (h * h + h) + (h * n_act + n_act)
    assert sum(p.numel() for p in QNet().parameters()) == expected == 69_124


def test_target_net_loaded_from_online_is_identical_and_independent():
    torch.manual_seed(0)
    online, target = QNet(), QNet()
    x = torch.randn(10, 8)
    assert not torch.allclose(online(x), target(x))
    target.load_state_dict(online.state_dict())
    assert torch.equal(online(x), target(x))
    # load_state_dict copies: changing online afterwards must not move the target
    before = target(x).clone()
    with torch.no_grad():
        for p in online.parameters():
            p.add_(1.0)
    assert torch.equal(target(x), before)

