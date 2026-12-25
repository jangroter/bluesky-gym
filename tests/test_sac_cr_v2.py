"""Run with: python -m pytest tests, or python tests/test_sac_cr_v2.py"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sac_cr_v2.policy import Actor, closest_approach
from sac_cr_v2.replay_buffer import ReplayBuffer
from sac_cr_v2.sac import SAC, TwinCritic

CONFIG = dict(num_heads=5, hidden_dims=[256, 256], layer_norm=False, activation="relu", max_neighbours=10)
CONFIG_B = dict(CONFIG, encoder_dims=[32, 8], cpa_features=True, no_neighbour=True)


def filled_buffer(size, episodes, **kwargs):
    """obs value = transition id, next obs = id + 0.5, reward = id. Ids stay exact in float32."""
    buffer, t = ReplayBuffer(11, 2, 3, size, **kwargs), 0
    rng = np.random.default_rng(0)
    for _ in range(episodes):
        for _ in range(rng.integers(1, 12)):
            # inside an episode the next observation is overwritten by the same value in practice
            buffer.store(np.full((3, 11), t), np.zeros((3, 2)), np.full(3, t), np.full((3, 11), t + 1))
            t += 1
        buffer.end_episode()
        t += 1  # gap, so that mixing episodes is detected
    return buffer, t


def test_buffer_transitions_match_also_after_wrapping():
    np.random.seed(0)
    for episodes in (3, 200):
        buffer, last = filled_buffer(100, episodes, batch_size=64)
        assert buffer.stored == buffer.valid.sum()
        for _ in range(200):
            s = buffer.sample()
            assert (s["next_obs"][:, 0, 0] == s["obs"][:, 0, 0] + 1).all()
            assert (s["rews"][:, 0] == s["obs"][:, 0, 0]).all()
            assert (s["obs"][:, 0, 0] >= last - 220).all()


def test_uniform_sampling_has_weight_one_and_is_uniform():
    np.random.seed(0)
    buffer, _ = filled_buffer(100, 8, batch_size=1000, uniform_ratio=1.0)
    buffer.priorities[buffer.valid] = np.random.lognormal(size=buffer.stored)
    counts = np.zeros(100)
    for _ in range(100):
        s = buffer.sample()
        assert (s["weights"] == 1).all()
        np.add.at(counts, s["idx"], 1)
    share = counts[buffer.valid] / counts.sum() * buffer.stored
    assert counts[~buffer.valid].sum() == 0 and abs(share - 1).max() < 0.1


def test_weights_match_the_sampling_probability():
    for u in (0.0, 0.5):
        np.random.seed(0)
        buffer, _ = filled_buffer(100, 8, batch_size=1000, uniform_ratio=u, beta=1.0)
        buffer.priorities[buffer.valid] = np.random.lognormal(size=buffer.stored)
        p = np.where(buffer.valid, buffer.priorities, 0) ** buffer.alpha
        p = np.where(buffer.valid, p, 0) / p[buffer.valid].sum()
        q = (1 - u) * p + u * buffer.valid / buffer.stored
        counts = np.zeros(100)
        for _ in range(200):
            s = buffer.sample()
            np.add.at(counts, s["idx"], 1)
            expected = 1 / q[s["idx"]]
            assert np.allclose(s["weights"], expected / expected.max(), rtol=1e-5)
        assert abs(counts[buffer.valid] / counts.sum() / q[buffer.valid] - 1).max() < 0.1


def test_critics_are_separate():
    for config in (CONFIG, CONFIG_B):
        critic = TwinCritic(config)
        first = {id(p) for p in critic.q1.parameters()}
        assert not first & {id(p) for p in critic.q2.parameters()}


def test_update_changes_everything_and_target_follows():
    for config in (CONFIG, CONFIG_B):
        check_update(config)


def check_update(config):
    torch.manual_seed(0)
    np.random.seed(0)
    buffer = ReplayBuffer(11, 2, 10, 500, batch_size=64)
    for _ in range(300):
        buffer.store(np.random.randn(10, 11), np.random.rand(10, 2), np.random.randn(10), np.random.randn(10, 11))
    model = SAC(Actor(config, init_std=0.05), TwinCritic(config), buffer)
    old = {n: [p.clone() for p in getattr(model, n).parameters()] for n in ("actor", "critic", "critic_target")}
    model.update()
    for name in ("actor", "critic"):
        assert all((a != b).any() for a, b in zip(old[name], getattr(model, name).parameters()))
    for before, target, critic in zip(old["critic_target"], model.critic_target.parameters(), model.critic.parameters()):
        assert torch.allclose(target, before * 0.995 + critic * 0.005, atol=1e-6)
    assert all(p.requires_grad for p in model.critic.parameters())


def test_initial_std():
    for config in (CONFIG, CONFIG_B):
        std = Actor(config, init_std=0.05).distribution(torch.randn(4, 10, 11))[1].exp()
        assert abs(std.mean() - 0.05) < 0.01


def test_closest_approach():
    def cpa(*values):  # km and m/s in, seconds and km out
        dx, dy, dvx, dvy = (torch.tensor(v, dtype=torch.float64) for v in values)
        t, d = closest_approach(dx / 50, dy / 50, dvx / 150, dvy / 150)
        return t.item() * 600, torch.atanh(d).item() * 0.4 * 50

    assert np.allclose(cpa(30., 0., -100., 0.), (300, 0), atol=0.05)  # head-on
    assert np.allclose(cpa(30., 8., -100., 0.), (300, 8), atol=0.05)  # passes at 8 km
    assert np.allclose(cpa(10., 0., 100., 0.), (0, 10), atol=0.05)  # moving away
    assert np.allclose(cpa(10., 0., 0., 0.), (0, 10), atol=0.05)  # same speed and heading
    assert np.allclose(cpa(30., 0., -10., 0.), (600, 24), atol=0.05)  # slower than 10 minutes


def test_single_aircraft_gives_finite_actions():
    for config in (CONFIG, CONFIG_B):
        assert Actor(config).deterministic(torch.randn(1, 1, 11)).isfinite().all()


def test_policy_ignores_order_position_and_rotation():
    for config in (CONFIG, CONFIG_B):
        check_symmetries(config)


def check_symmetries(config):
    torch.manual_seed(0)
    actor = Actor(config).double()
    actor.mu_layer.weight.data *= 100
    state = torch.randn(2, 14, 11, dtype=torch.float64)  # more than 10 neighbours
    action = actor.deterministic(state)
    order = torch.randperm(14)
    assert torch.allclose(actor.deterministic(state[:, order]), action[:, order])
    c, s = math.cos(0.7), math.sin(0.7)
    rot = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)
    moved = state.clone()
    moved[..., 7:9] = state[..., 7:9] @ rot.T + 2
    moved[..., 9:11] = state[..., 9:11] @ rot.T
    assert torch.allclose(actor.deterministic(moved), action)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
