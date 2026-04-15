from __future__ import annotations

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_values: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(last_values)

    for step in reversed(range(steps)):
        next_values = last_values if step == steps - 1 else values[step + 1]
        mask = 1.0 - dones[step]
        delta = rewards[step] + gamma * next_values * mask - values[step]
        gae = delta + gamma * gae_lambda * mask * gae
        advantages[step] = gae

    returns = advantages + values
    return advantages, returns


def normalize_advantages(advantages: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mean = advantages.mean()
    std = advantages.std(unbiased=False)
    return (advantages - mean) / (std + eps)


def clipped_policy_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_coef: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ratio = torch.exp(new_log_probs - old_log_probs)
    surrogate_1 = ratio * advantages
    surrogate_2 = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * advantages
    loss = -torch.min(surrogate_1, surrogate_2).mean()
    approx_kl = (old_log_probs - new_log_probs).mean().abs()
    clip_fraction = ((ratio - 1.0).abs() > clip_coef).float().mean()
    return loss, approx_kl, clip_fraction
