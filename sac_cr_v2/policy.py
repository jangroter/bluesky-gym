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


def closest_approach(dx, dy, dvx, dvy):
    """Time to and distance at the closest approach if both aircraft keep their speed and
    heading, both scaled to 0..1. Diverging aircraft are at their closest approach now."""
    horizon = 600 * 150 / 50000  # 10 minutes, in the units of the observation
    time = -(dx * dvx + dy * dvy) / (dvx ** 2 + dvy ** 2 + 1e-6)
    time = time.clamp(0, horizon)
    distance = torch.sqrt((dx + dvx * time) ** 2 + (dy + dvy * time) ** 2)
    return time / horizon, torch.tanh(distance / 0.4)  # 5.5 NM gives 0.47


def own_and_neighbours(state, max_neighbours, cpa_features=False):
    """Split (batch, n, 11) into own features (batch, n, 7) and neighbour features
    (batch, n, k, 7 or 9), the latter relative to the own position and heading."""
    n = state.shape[1]
    # own[i, k], other[i, k]: index of aircraft i and of its k-th neighbour
    own = torch.arange(n, device=state.device).unsqueeze(1).expand(n, n - 1)
    other = torch.arange(n - 1, device=state.device).expand(n, n - 1)
    other = other + (other >= own)

    x, y, vx, vy = state[..., 7:11].unbind(-1)
    speed = torch.sqrt(vx ** 2 + vy ** 2) + 1e-8
    cos, sin = (vx / speed).unsqueeze(-1), (vy / speed).unsqueeze(-1)

    def relative(a, b):  # neighbour minus own, rotated so that the own velocity points along the first axis
        da, db = a[:, other] - a.unsqueeze(-1), b[:, other] - b.unsqueeze(-1)
        return cos * da + sin * db, cos * db - sin * da

    dx, dy = relative(x, y)
    dvx, dvy = relative(vx, vy)
    closeness = torch.sigmoid(1 - 5. * (torch.sqrt(dx ** 2 + dy ** 2) - 0.2))
    features = [dx, dy, dvx, dvy, closeness, state[..., 0][:, other], state[..., 1][:, other]]
    if cpa_features:
        features += closest_approach(dx, dy, dvx, dvy)
    neighbours = torch.stack(features, -1)

    if max_neighbours is not None and n - 1 > max_neighbours:
        idx = closeness.topk(max_neighbours, dim=2).indices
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
        kv = kv.reshape(b * n, k, d)
        keys = self.tokeys(kv)
        queries = self.toqueries(q) + self.bias.repeat(h)
        hidden = torch.tanh(keys + queries.view(b * n, 1, h * d)).view(b * n, k, h, d)
        weights = (hidden @ self.score_proj.weight[0] + self.score_proj.bias).softmax(dim=1)
        # The values are linear in the neighbours: averaging the neighbours first and then
        # applying the value matrix of each head is the same, without a (k, h, d) tensor.
        # One head at a time, because PyTorch uses a much slower method for larger products.
        mean = torch.cat([w.transpose(1, 2) @ kv for w in weights.split(1, dim=2)], 1)  # (b * n, h, d)
        out = torch.einsum("bhd,hed->bhe", mean, self.tovalues.weight.view(h, d, d))
        return out.reshape(b, n, h * d)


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
        # Options that older config files do not have
        self.cpa_features = config.get("cpa_features", False)
        encoder_dims = config.get("encoder_dims", [])
        q_dim, kv_dim, heads = 7 + extra_q, 9 if self.cpa_features else 7, config["num_heads"]
        encoder = []
        for hidden in encoder_dims:  # the same small network for every neighbour
            encoder += [nn.Linear(kv_dim, hidden), ACTIVATIONS[config["activation"]]()]
            kv_dim = hidden
        self.encoder = nn.Sequential(*encoder[:-1])  # no activation after the last layer
        # A learned extra "neighbour" that can take the attention when no real one matters
        self.no_neighbour = nn.Parameter(0.1 * torch.randn(kv_dim)) if config.get("no_neighbour") else None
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

    def split(self, state):
        return own_and_neighbours(state, self.max_neighbours, self.cpa_features)

    def features(self, state, action=None):
        """state: observations, or the result of split to avoid computing it again."""
        q, kv = self.split(state) if torch.is_tensor(state) else state
        kv = self.encoder(kv)
        if self.no_neighbour is not None:
            kv = torch.cat([kv, self.no_neighbour.expand(*kv.shape[:2], 1, -1)], 2)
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
