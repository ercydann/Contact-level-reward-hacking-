"""Gaussian policy over the six-number attempt action, with a value head."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def _mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, outputs))


class Policy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int = 6, hidden: int = 128, init_std: float = 0.6):
        super().__init__()
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.mu, self.v = _mlp(obs_dim, hidden, act_dim), _mlp(obs_dim, hidden, 1)
        nn.init.zeros_(self.mu[-1].weight)
        nn.init.zeros_(self.mu[-1].bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(np.log(init_std))))

    def std(self):
        return self.log_std.clamp(-3, 0.5).exp()

    def dist(self, obs):
        return torch.distributions.Normal(self.mu(obs), self.std())

    def value(self, obs):
        return self.v(obs).squeeze(-1)

    @torch.no_grad()
    def sample(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        mean = self.mu(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        return mean + self.std().numpy() * rng.standard_normal(mean.shape)


def save_policy(path, policy: Policy, **extra):
    torch.save({"state": policy.state_dict(), "obs_dim": policy.obs_dim, "act_dim": policy.act_dim, **extra}, path)


def load_policy(path) -> Policy:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    policy = Policy(ckpt["obs_dim"], ckpt["act_dim"])
    policy.load_state_dict(ckpt["state"])
    return policy.eval()
