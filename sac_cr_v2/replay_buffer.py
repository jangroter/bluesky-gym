"""Replay buffer with optional prioritised sampling that stores every observation once."""
import tempfile

import numpy as np


def disk_array(shape):
    """Array in a temporary file. The system keeps what fits in memory, and the file
    disappears when the process ends."""
    with tempfile.TemporaryFile() as f:
        return np.memmap(f, dtype=np.float32, mode="w+", shape=shape)


class ReplayBuffer:
    """
    Slot i holds (obs, action, reward) and slot i+1 holds the next observation. The last
    observation of an episode gets its own slot, which is never sampled as a transition.

    uniform_ratio: share of each batch drawn uniformly, the rest is drawn by TD error.
    """

    def __init__(self, obs_dim, action_dim, n_agents, size, batch_size=1024,
                 uniform_ratio=1.0, alpha=0.4, beta=0.4, beta_increment=1e-5):
        # one row per slot with obs, action and reward together, so a sample is one disk read
        self.data = disk_array((size, n_agents, obs_dim + action_dim + 1))
        self.obs = self.data[..., :obs_dim]
        self.acts = self.data[..., obs_dim:-1]
        self.rews = self.data[..., -1]
        self.valid = np.zeros(size, dtype=bool)
        self.priorities = np.zeros(size, dtype=np.float64)
        self.max_priority = 1.0
        self.max_size, self.batch_size = size, batch_size
        self.uniform_ratio = uniform_ratio
        self.alpha, self.beta, self.beta_increment = alpha, beta, beta_increment
        self.ptr = 0
        self.slots = 0   # slots in use
        self.stored = 0  # transitions that can be sampled

    def _set_valid(self, i, value):
        self.stored += int(value) - int(self.valid[i])
        self.valid[i] = value
        self.priorities[i] = self.max_priority if value else 0.

    def store(self, obs, act, rew, next_obs):
        i, j = self.ptr, (self.ptr + 1) % self.max_size
        self._set_valid(j, False)
        self.obs[i], self.acts[i], self.rews[i], self.obs[j] = obs, act, rew, next_obs
        self._set_valid(i, True)
        self.ptr = j
        self.slots = min(max(self.slots, i + 2), self.max_size)

    def end_episode(self):
        """Call after the last transition, so its next observation isn't overwritten."""
        self.ptr = (self.ptr + 1) % self.max_size
        self._set_valid(self.ptr, False)

    def _uniform(self, n):
        idx = np.random.randint(self.slots, size=n)
        while not (ok := self.valid[idx]).all():
            idx[~ok] = np.random.randint(self.slots, size=int((~ok).sum()))
        return idx

    def sample(self):
        n_uniform = int(round(self.batch_size * self.uniform_ratio))
        idx = self._uniform(n_uniform)
        if n_uniform == self.batch_size:
            weights = np.ones(self.batch_size, dtype=np.float32)
        else:
            u = n_uniform / self.batch_size
            p = np.where(self.valid[:self.slots], self.priorities[:self.slots], 0.) ** self.alpha
            p[~self.valid[:self.slots]] = 0.
            p /= p.sum()
            idx = np.concatenate([idx, np.random.choice(self.slots, size=self.batch_size - n_uniform, p=p)])
            # importance weights for the mixture the batch is really drawn from
            mixture = (1 - u) * p[idx] + u / self.stored
            weights = (self.stored * mixture) ** -self.beta
            weights = (weights / weights.max()).astype(np.float32)
            self.beta = min(1., self.beta + self.beta_increment)
        rows = np.array(self.data[idx])
        d = self.obs.shape[-1]
        return dict(obs=rows[..., :d], acts=rows[..., d:-1], rews=rows[..., -1],
                    next_obs=np.array(self.obs[(idx + 1) % self.max_size]), weights=weights, idx=idx)

    def update_priorities(self, idx, td_error):
        self.priorities[idx] = td_error + 1e-5
        self.max_priority = max(self.max_priority, float(td_error.max()))

    def __len__(self):
        return self.stored
