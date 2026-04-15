from __future__ import annotations

from typing import Iterable

import torch
from torch import nn
from torch.distributions import Categorical

from models.mlp import MLP


class Actor(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Iterable[int],
        activation: str = "tanh",
        orthogonal_init: bool = False,
        head_gain: float = 1.0,
    ) -> None:
        super().__init__()
        self.policy = MLP(
            obs_dim,
            hidden_sizes,
            action_dim,
            activation=activation,
            orthogonal_init=orthogonal_init,
            output_gain=head_gain,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.policy(obs)

    def distribution(self, obs: torch.Tensor) -> Categorical:
        logits = self.forward(obs)
        return Categorical(logits=logits)

    def act(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        dist = self.distribution(obs)
        if deterministic:
            actions = torch.argmax(dist.logits, dim=-1)
        else:
            actions = dist.sample()
        log_probs = dist.log_prob(actions)
        return actions, log_probs

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dist = self.distribution(obs)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, entropy
