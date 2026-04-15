from __future__ import annotations

import torch
from torch import nn


class ValueNormalizer(nn.Module):
    def __init__(self, epsilon: float = 1e-4, clip_range: float = 10.0) -> None:
        super().__init__()
        self.epsilon = float(epsilon)
        self.clip_range = float(clip_range)
        self.register_buffer("mean", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("var", torch.ones(1, dtype=torch.float32))
        self.register_buffer("count", torch.full((1,), epsilon, dtype=torch.float32))

    def update(self, values: torch.Tensor) -> None:
        flat_values = values.detach().reshape(-1).to(self.mean.device, dtype=torch.float32)
        if flat_values.numel() == 0:
            return

        batch_mean = flat_values.mean()
        batch_var = flat_values.var(unbiased=False)
        batch_count = torch.tensor([float(flat_values.numel())], device=self.mean.device, dtype=torch.float32)

        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        correction = torch.square(delta) * self.count * batch_count / total_count
        new_var = (m_a + m_b + correction) / total_count

        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(new_var, min=self.epsilon))
        self.count.copy_(total_count)

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(self.var + self.epsilon)
        normalized = (values - self.mean) / std
        return torch.clamp(normalized, min=-self.clip_range, max=self.clip_range)

    def denormalize(self, values: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(self.var + self.epsilon)
        return values * std + self.mean
