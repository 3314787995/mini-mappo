from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from algorithms.ppo_utils import compute_gae


@dataclass
class TrainingBatch:
    obs: torch.Tensor
    critic_inputs: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor


class RolloutBuffer:
    def __init__(self, rollout_length: int, num_agents: int, obs_dim: int, state_dim: int) -> None:
        self.rollout_length = rollout_length
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.reset()

    def reset(self) -> None:
        self.ptr = 0
        self.obs = np.zeros((self.rollout_length, self.num_agents, self.obs_dim), dtype=np.float32)
        self.states = np.zeros((self.rollout_length, self.state_dim), dtype=np.float32)
        self.actions = np.zeros((self.rollout_length, self.num_agents), dtype=np.int64)
        self.rewards = np.zeros((self.rollout_length, self.num_agents), dtype=np.float32)
        self.dones = np.zeros((self.rollout_length, self.num_agents), dtype=np.float32)
        self.values = np.zeros((self.rollout_length, self.num_agents), dtype=np.float32)
        self.log_probs = np.zeros((self.rollout_length, self.num_agents), dtype=np.float32)
        self.advantages = np.zeros((self.rollout_length, self.num_agents), dtype=np.float32)
        self.returns = np.zeros((self.rollout_length, self.num_agents), dtype=np.float32)

    def add(
        self,
        obs: np.ndarray,
        state: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        values: np.ndarray,
        log_probs: np.ndarray,
    ) -> None:
        if self.ptr >= self.rollout_length:
            raise RuntimeError("RolloutBuffer is full; reset before adding more samples.")

        self.obs[self.ptr] = obs
        self.states[self.ptr] = state
        self.actions[self.ptr] = actions
        self.rewards[self.ptr] = rewards
        self.dones[self.ptr] = dones
        self.values[self.ptr] = values
        self.log_probs[self.ptr] = log_probs
        self.ptr += 1

    def compute_returns_and_advantages(self, last_values: np.ndarray, gamma: float, gae_lambda: float) -> None:
        rewards = torch.as_tensor(self.rewards[: self.ptr], dtype=torch.float32)
        values = torch.as_tensor(self.values[: self.ptr], dtype=torch.float32)
        dones = torch.as_tensor(self.dones[: self.ptr], dtype=torch.float32)
        last_values_tensor = torch.as_tensor(last_values, dtype=torch.float32)
        advantages, returns = compute_gae(
            rewards=rewards,
            values=values,
            dones=dones,
            last_values=last_values_tensor,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )
        self.advantages[: self.ptr] = advantages.numpy()
        self.returns[: self.ptr] = returns.numpy()

    def _flatten_states(self) -> np.ndarray:
        valid_states = self.states[: self.ptr]
        expanded = np.repeat(valid_states[:, None, :], repeats=self.num_agents, axis=1)
        return expanded.reshape(-1, self.state_dim)

    def as_training_batch(self, device: torch.device, critic_input: str) -> TrainingBatch:
        obs = torch.as_tensor(self.obs[: self.ptr].reshape(-1, self.obs_dim), dtype=torch.float32, device=device)
        critic_inputs = obs
        if critic_input == "state":
            critic_inputs = torch.as_tensor(self._flatten_states(), dtype=torch.float32, device=device)

        actions = torch.as_tensor(self.actions[: self.ptr].reshape(-1), dtype=torch.long, device=device)
        old_log_probs = torch.as_tensor(self.log_probs[: self.ptr].reshape(-1), dtype=torch.float32, device=device)
        returns = torch.as_tensor(self.returns[: self.ptr].reshape(-1), dtype=torch.float32, device=device)
        advantages = torch.as_tensor(self.advantages[: self.ptr].reshape(-1), dtype=torch.float32, device=device)

        return TrainingBatch(
            obs=obs,
            critic_inputs=critic_inputs,
            actions=actions,
            old_log_probs=old_log_probs,
            returns=returns,
            advantages=advantages,
        )

    def summary(self) -> dict[str, Any]:
        valid_advantages = self.advantages[: self.ptr]
        return {
            "stored_steps": self.ptr,
            "advantage_mean": float(valid_advantages.mean()),
            "advantage_std": float(valid_advantages.std()),
        }
