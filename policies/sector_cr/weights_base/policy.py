"""
Self-contained sector CR policy: observations, network and action scaling.

This file is copied next to the weights of every saved model, so it may only
import numpy and torch. A saved model keeps working when this file changes later.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

ACTIVATIONS = {"relu": nn.ReLU, "silu": nn.SiLU}


def observe(traffic, center):
    """Build the (n_aircraft, 11) observation from raw traffic values.

    traffic: dict of arrays with one value per aircraft:
        lat, lon, hdg, target_hdg [deg], cas, gs, cas_min, cas_max [m/s], alt [m]
    """
    t = {k: np.asarray(v, dtype=np.float64) for k, v in traffic.items()}
    drift = np.radians(t["hdg"] - t["target_hdg"])
    hdg = np.radians(t["hdg"])
    # lat/lon -> m in a flat projection around center, x is north and y is east
    x = (t["lat"] - center[0]) * 60 * 1852
    y = (t["lon"] - center[1]) * 60 * np.cos(np.radians(center[0])) * 1852
    return np.stack([
        np.cos(drift),
        np.sin(drift),
        (t["cas"] - 150) / 50,
        (t["gs"] - 150) / 50,
        (t["alt"] - 1500) / 3000,
        (t["cas_min"] - 150) / 50,
        (t["cas_max"] - 150) / 50,
        x / 50000,
        y / 50000,
        np.cos(hdg) * t["gs"] / 150,
        np.sin(hdg) * t["gs"] / 150,
    ], axis=-1)


def own_and_neighbours(state, max_neighbours):
    """Split (batch, n, 11) into own features (batch, n, 7) and neighbour
    features (batch, n, k, 7), the latter relative to the own position and heading."""
    b, n, _ = state.shape
    pos, vel = state[..., 7:9], state[..., 9:11]
    direction = vel / (vel.norm(dim=-1, keepdim=True) + 1e-8)
    rot = torch.stack([direction, torch.stack([-direction[..., 1], direction[..., 0]], -1)], -2)

    # [i, j] is aircraft j as seen from aircraft i
    rel_pos = (rot.unsqueeze(2) @ (pos.unsqueeze(1) - pos.unsqueeze(2)).unsqueeze(-1)).squeeze(-1)
    rel_vel = (rot.unsqueeze(2) @ (vel.unsqueeze(1) - vel.unsqueeze(2)).unsqueeze(-1)).squeeze(-1)
    others = ~torch.eye(n, dtype=torch.bool, device=state.device)
    rel_pos = rel_pos[:, others].reshape(b, n, n - 1, 2)
    rel_vel = rel_vel[:, others].reshape(b, n, n - 1, 2)
    drift = state[:, None, :, 0:2].expand(-1, n, -1, -1)[:, others].reshape(b, n, n - 1, 2)

    dist = torch.sqrt(rel_pos[..., 0:1] ** 2 + rel_pos[..., 1:2] ** 2)
    closeness = 1 / (1 + torch.exp(-1 + 5. * (dist - 0.2)))
    neighbours = torch.cat([rel_pos, rel_vel, closeness, drift], -1)

    if max_neighbours is not None and n - 1 > max_neighbours:
        idx = closeness.squeeze(-1).topk(max_neighbours, dim=2).indices
        neighbours = neighbours.gather(2, idx.unsqueeze(-1).expand(-1, -1, -1, neighbours.shape[-1]))
    return state[..., 0:7], neighbours


class AdditiveAttention(nn.Module):
    """Multi-head additive attention of each aircraft over its neighbours."""

    def __init__(self, q_dim, kv_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.tokeys = nn.Linear(kv_dim, kv_dim * num_heads, bias=False)
        self.toqueries = nn.Linear(q_dim, kv_dim * num_heads, bias=False)
        self.tovalues = nn.Linear(kv_dim, kv_dim * num_heads, bias=False)
        self.bias = nn.Parameter(torch.rand(kv_dim).uniform_(-0.1, 0.1))
        self.score_proj = nn.Linear(kv_dim, 1)

    def forward(self, q, kv):
        b, n, k, d = kv.shape
        h = self.num_heads
        keys = self.tokeys(kv).view(b, n, k, h, d)
        queries = self.toqueries(q).view(b, n, 1, h, d)
        values = self.tovalues(kv).view(b, n, k, h, d)
        weights = self.score_proj(torch.tanh(keys + queries + self.bias)).softmax(dim=2)
        return (weights * values).sum(dim=2).reshape(b, n, h * d)


class AttentionBlock(nn.Module):
    """Only there to keep the parameter names of the original weight files."""

    def __init__(self, q_dim, kv_dim, num_heads):
        super().__init__()
        self.att = AdditiveAttention(q_dim, kv_dim, num_heads)


class AttentionNet(nn.Module):
    """Attention over neighbours followed by an MLP, shared by actor and critic."""

    def __init__(self, config, extra_q=0):
        super().__init__()
        self.max_neighbours = config["max_neighbours"]
        q_dim, kv_dim, heads = 7 + extra_q, 7, config["num_heads"]
        self.block1 = AttentionBlock(q_dim, kv_dim, heads)
        self.layers = nn.ModuleList()
        dim = kv_dim * heads + q_dim
        for hidden in config["hidden_dims"]:
            layer = nn.Linear(dim, hidden)
            nn.init.kaiming_normal_(layer.weight)
            self.layers.append(layer)
            if config["layer_norm"]:
                self.layers.append(nn.LayerNorm(hidden))
            self.layers.append(ACTIVATIONS[config["activation"]]())
            if config["layer_norm"]:
                self.layers.append(nn.Identity())  # was dropout(0), keeps the layer numbering
            dim = hidden
        self.out_dim = dim

    def features(self, state, action=None):
        q, kv = own_and_neighbours(state, self.max_neighbours)
        if action is not None:
            q = torch.cat([q, action], -1)
        x = torch.cat([self.block1.att(q, kv), q], -1)
        for layer in self.layers:
            x = layer(x)
        return x


def small_init(layer, bias=None):
    nn.init.uniform_(layer.weight, -3e-3, 3e-3)
    if bias is None:
        nn.init.uniform_(layer.bias, -3e-3, 3e-3)
    else:
        nn.init.constant_(layer.bias, bias)
    return layer


class Actor(AttentionNet):
    LOG_STD_MIN, LOG_STD_MAX = -20, 2

    def __init__(self, config, init_std=None):
        super().__init__(config)
        bias = None
        if init_std is not None:
            half = 0.5 * (self.LOG_STD_MAX - self.LOG_STD_MIN)
            bias = float(np.arctanh((np.log(init_std) - self.LOG_STD_MIN) / half - 1))
        self.log_std_layer = small_init(nn.Linear(self.out_dim, 2), bias)
        self.mu_layer = small_init(nn.Linear(self.out_dim, 2))

    def distribution(self, state):
        x = self.features(state)
        half = 0.5 * (self.LOG_STD_MAX - self.LOG_STD_MIN)
        log_std = self.LOG_STD_MIN + half * (self.log_std_layer(x).tanh() + 1)
        return self.mu_layer(x), log_std

    def forward(self, state):
        """Sample actions, returns (action, log probability)."""
        mu, log_std = self.distribution(state)
        dist = Normal(mu, log_std.exp())
        z = dist.rsample()
        action = z.tanh()
        log_prob = dist.log_prob(z) - torch.log(1 - action.pow(2) + 1e-7)
        return action, log_prob.sum(-1, keepdim=True)

    def deterministic(self, state):
        return self.distribution(state)[0].tanh()


class Policy:
    """Deterministic policy on raw traffic values."""

    def __init__(self, actor, config):
        self.actor = actor
        self.config = config

    @classmethod
    def load(cls, weights, config):
        actor = Actor(config)
        actor.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        actor.eval()
        return cls(actor, config)

    def act(self, traffic):
        """Returns (heading change [deg], speed change [m/s, CAS]) per aircraft."""
        state = torch.as_tensor(observe(traffic, self.config["center"])[None], dtype=torch.float32)
        with torch.no_grad():
            action = self.actor.deterministic(state)[0].numpy().astype(np.float64)
        return action[:, 0] * self.config["d_heading"], action[:, 1] * self.config["d_velocity"]
