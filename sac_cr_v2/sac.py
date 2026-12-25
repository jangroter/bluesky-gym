"""SAC with a shared policy for all aircraft and two separate critics."""
import copy

import numpy as np
import torch
import torch.nn as nn

from sac_cr_v2.policy import AttentionNet, small_init


class Critic(AttentionNet):
    def __init__(self, config):
        super().__init__(config, extra_q=2)
        self.out = small_init(nn.Linear(self.out_dim, 1))

    def forward(self, state, action):
        return self.out(self.features(state, action)).squeeze(-1)


class TwinCritic(nn.Module):
    """Two critics without shared parameters. With one trunk and two outputs both
    outputs converge to the same value, which makes min(Q1, Q2) useless."""

    def __init__(self, config):
        super().__init__()
        self.q1, self.q2 = Critic(config), Critic(config)

    def forward(self, state, action):
        return self.q1(state, action), self.q2(state, action)


class SAC:
    def __init__(self, actor, critic, buffer, gamma=0.95, tau=5e-3, actor_lr=3e-4,
                 critic_lr=1e-3, alpha_lr=3e-4, init_alpha=0.05, max_grad_norm=10.):
        self.actor, self.critic, self.buffer = actor, critic, buffer
        self.critic_target = copy.deepcopy(critic).requires_grad_(False)
        self.gamma, self.tau, self.max_grad_norm = gamma, tau, max_grad_norm
        self.target_entropy = -2.  # minus the number of actions
        self.log_alpha = torch.tensor([np.log(init_alpha)], dtype=torch.float32, requires_grad=True)
        self.actor_optim = torch.optim.Adam(actor.parameters(), lr=actor_lr)
        self.critic_optim = torch.optim.Adam(critic.parameters(), lr=critic_lr)
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=alpha_lr)

    def get_action(self, obs):
        with torch.no_grad():
            action, _ = self.actor(torch.as_tensor(obs[None], dtype=torch.float32))
        return action[0].numpy()

    def update(self, train_actor=True):
        """One gradient step. With train_actor=False only the critics learn."""
        batch = self.buffer.sample()
        state, action, reward, next_state = (
            torch.from_numpy(batch[k]) for k in ("obs", "acts", "rews", "next_obs"))
        weights = torch.from_numpy(batch["weights"]).unsqueeze(1)
        alpha = self.log_alpha.exp().detach()
        # the relative geometry is the same for all networks, so compute it once per state
        state, next_state = self.actor.split(state), self.actor.split(next_state)

        # Episodes are only ever truncated, so the target always bootstraps
        with torch.no_grad():
            next_action, next_log_pi = self.actor(next_state)
            next_q = torch.min(*self.critic_target(next_state, next_action))
            target = reward + self.gamma * (next_q - alpha * next_log_pi.squeeze(-1))
        q1, q2 = self.critic(state, action)
        critic_loss = (weights * ((q1 - target) ** 2 + (q2 - target) ** 2)).mean()
        self.critic_optim.zero_grad()
        critic_loss.backward()
        critic_grad = nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optim.step()
        td_error = ((q1 - target).abs() + (q2 - target).abs()).detach().sum(1)
        self.buffer.update_priorities(batch["idx"], td_error.numpy())

        log_pi = next_log_pi
        if train_actor:
            log_pi = self._update_actor(state, alpha)

        with torch.no_grad():
            for target_param, param in zip(self.critic_target.parameters(), self.critic.parameters()):
                target_param.lerp_(param, self.tau)

        return dict(critic_loss=critic_loss.item(), q_mean=q1.mean().item(),
                    q_gap=(q1 - q2).abs().mean().item(), log_pi=log_pi.mean().item(),
                    alpha=alpha.item(), critic_grad=critic_grad.item())

    def _update_actor(self, state, alpha):
        self.critic.requires_grad_(False)
        pi, log_pi = self.actor(state)
        actor_loss = (alpha * log_pi.squeeze(-1) - torch.min(*self.critic(state, pi))).mean()
        self.actor_optim.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optim.step()
        self.critic.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (log_pi.detach().mean() + self.target_entropy)).mean()
        self.alpha_optim.zero_grad()
        alpha_loss.backward()
        self.alpha_optim.step()
        return log_pi.detach()
