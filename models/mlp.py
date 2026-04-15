from __future__ import annotations

from typing import Iterable

import torch
from torch import nn


def build_activation(name: str) -> nn.Module:
    normalized = name.lower()
    if normalized == "relu":
        return nn.ReLU()
    if normalized == "gelu":
        return nn.GELU()
    return nn.Tanh()


def calculate_hidden_gain(activation: str) -> float:
    normalized = activation.lower()
    if normalized == "relu":
        return nn.init.calculate_gain("relu")
    if normalized == "gelu":
        return nn.init.calculate_gain("relu")
    return nn.init.calculate_gain("tanh")


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_sizes: Iterable[int],
        output_dim: int,
        activation: str = "tanh",
        orthogonal_init: bool = False,
        output_gain: float = 1.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current_dim = input_dim
        hidden_sizes = list(hidden_sizes)

        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(build_activation(activation))
            current_dim = hidden_dim

        layers.append(nn.Linear(current_dim, output_dim))
        self.network = nn.Sequential(*layers)
        if orthogonal_init:
            self._apply_orthogonal_init(activation=activation, output_gain=output_gain)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)

    def _apply_orthogonal_init(self, activation: str, output_gain: float) -> None:
        linear_layers = [module for module in self.network if isinstance(module, nn.Linear)]
        hidden_gain = calculate_hidden_gain(activation)
        for layer_idx, layer in enumerate(linear_layers):
            gain = output_gain if layer_idx == len(linear_layers) - 1 else hidden_gain
            nn.init.orthogonal_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)
