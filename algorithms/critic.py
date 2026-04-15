from __future__ import annotations

from typing import Iterable

import torch
from torch import nn

from models.mlp import MLP


class Critic(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_sizes: Iterable[int],
        activation: str = "tanh",
        orthogonal_init: bool = False,
        head_gain: float = 1.0,
    ) -> None:
        super().__init__()
        self.value_net = MLP(
            input_dim,
            hidden_sizes,
            1,
            activation=activation,
            orthogonal_init=orthogonal_init,
            output_gain=head_gain,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.value_net(inputs).squeeze(-1)
