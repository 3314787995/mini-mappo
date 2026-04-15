from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

from algorithms.actor import Actor
from algorithms.buffer import RolloutBuffer, TrainingBatch
from algorithms.critic import Critic
from algorithms.ppo_utils import clipped_policy_loss, normalize_advantages
from utils.value_norm import ValueNormalizer


class PPOBase:
    critic_input_mode = "obs"

    def __init__(self, obs_dim: int, state_dim: int, action_dim: int, config: dict[str, Any], device: str) -> None:
        self.config = config
        resolved_device = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
        self.device = torch.device(resolved_device)
        hidden_sizes = config["model"]["hidden_sizes"]
        activation = config["model"]["activation"]
        orthogonal_init = bool(config["model"].get("orthogonal_init", False))
        actor_head_gain = float(config["model"].get("actor_head_gain", 1.0))
        critic_head_gain = float(config["model"].get("critic_head_gain", 1.0))
        train_cfg = config["train"]

        critic_input_dim = obs_dim if self.critic_input_mode == "obs" else state_dim
        self.actor = Actor(
            obs_dim,
            action_dim,
            hidden_sizes,
            activation=activation,
            orthogonal_init=orthogonal_init,
            head_gain=actor_head_gain,
        ).to(self.device)
        self.critic = Critic(
            critic_input_dim,
            hidden_sizes,
            activation=activation,
            orthogonal_init=orthogonal_init,
            head_gain=critic_head_gain,
        ).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=train_cfg["actor_lr"])
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=train_cfg["critic_lr"])
        self.initial_actor_lr = float(train_cfg["actor_lr"])
        self.initial_critic_lr = float(train_cfg["critic_lr"])
        self.lr_anneal_mode = str(train_cfg.get("lr_anneal", "none")).lower()
        self.use_value_normalization = bool(train_cfg.get("use_value_normalization", False))
        self.value_normalizer = ValueNormalizer().to(self.device) if self.use_value_normalization else None

        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.action_dim = action_dim

    @property
    def algo_name(self) -> str:
        return self.config["algorithm"]["name"]

    def _critic_inputs_from_numpy(self, obs: np.ndarray, state: np.ndarray) -> torch.Tensor:
        if self.critic_input_mode == "state":
            repeated_state = np.repeat(state[None, :], repeats=obs.shape[0], axis=0)
            return torch.as_tensor(repeated_state, dtype=torch.float32, device=self.device)
        return torch.as_tensor(obs, dtype=torch.float32, device=self.device)

    def act(
        self,
        obs: np.ndarray,
        state: np.ndarray,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        critic_inputs = self._critic_inputs_from_numpy(obs, state)
        with torch.no_grad():
            actions, log_probs = self.actor.act(obs_tensor, deterministic=deterministic)
            values = self.critic(critic_inputs)
            if self.value_normalizer is not None:
                values = self.value_normalizer.denormalize(values)
        return actions.cpu().numpy(), log_probs.cpu().numpy(), values.cpu().numpy()

    def estimate_values(self, obs: np.ndarray, state: np.ndarray) -> np.ndarray:
        critic_inputs = self._critic_inputs_from_numpy(obs, state)
        with torch.no_grad():
            values = self.critic(critic_inputs)
            if self.value_normalizer is not None:
                values = self.value_normalizer.denormalize(values)
        return values.cpu().numpy()

    def build_buffer(self, rollout_length: int, num_agents: int) -> RolloutBuffer:
        return RolloutBuffer(rollout_length, num_agents, self.obs_dim, self.state_dim)

    def set_training_progress(self, completed_updates: int, total_updates: int) -> None:
        if self.lr_anneal_mode != "linear":
            return
        progress_remaining = 1.0 - (completed_updates / max(total_updates, 1))
        actor_lr = self.initial_actor_lr * progress_remaining
        critic_lr = self.initial_critic_lr * progress_remaining
        for optimizer, lr in ((self.actor_optimizer, actor_lr), (self.critic_optimizer, critic_lr)):
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

    def current_lrs(self) -> dict[str, float]:
        return {
            "actor_lr": float(self.actor_optimizer.param_groups[0]["lr"]),
            "critic_lr": float(self.critic_optimizer.param_groups[0]["lr"]),
        }

    def update(self, buffer: RolloutBuffer) -> dict[str, float]:
        batch = buffer.as_training_batch(self.device, critic_input=self.critic_input_mode)
        advantages = normalize_advantages(batch.advantages)
        critic_targets = batch.returns
        if self.value_normalizer is not None:
            self.value_normalizer.update(batch.returns)
            critic_targets = self.value_normalizer.normalize(batch.returns)
        batch = TrainingBatch(
            obs=batch.obs,
            critic_inputs=batch.critic_inputs,
            actions=batch.actions,
            old_log_probs=batch.old_log_probs,
            returns=critic_targets,
            advantages=advantages,
        )

        train_cfg = self.config["train"]
        metrics = defaultdict(list)
        total_samples = batch.obs.shape[0]
        minibatch_size = min(train_cfg["minibatch_size"], total_samples)

        for _ in range(train_cfg["update_epochs"]):
            indices = torch.randperm(total_samples, device=self.device)
            for start in range(0, total_samples, minibatch_size):
                batch_indices = indices[start : start + minibatch_size]
                mini = self._select_batch(batch, batch_indices)

                new_log_probs, entropy = self.actor.evaluate_actions(mini.obs, mini.actions)
                actor_loss, approx_kl, clip_fraction = clipped_policy_loss(
                    new_log_probs=new_log_probs,
                    old_log_probs=mini.old_log_probs,
                    advantages=mini.advantages,
                    clip_coef=train_cfg["clip_coef"],
                )
                entropy_bonus = entropy.mean()

                self.actor_optimizer.zero_grad(set_to_none=True)
                total_actor_loss = actor_loss - train_cfg["entropy_coef"] * entropy_bonus
                total_actor_loss.backward()
                clip_grad_norm_(self.actor.parameters(), train_cfg["max_grad_norm"])
                self.actor_optimizer.step()

                predicted_values = self.critic(mini.critic_inputs)
                critic_loss = F.mse_loss(predicted_values, mini.returns)
                self.critic_optimizer.zero_grad(set_to_none=True)
                (train_cfg["value_coef"] * critic_loss).backward()
                clip_grad_norm_(self.critic.parameters(), train_cfg["max_grad_norm"])
                self.critic_optimizer.step()

                metrics["actor_loss"].append(float(actor_loss.item()))
                metrics["critic_loss"].append(float(critic_loss.item()))
                metrics["entropy"].append(float(entropy_bonus.item()))
                metrics["approx_kl"].append(float(approx_kl.item()))
                metrics["clip_fraction"].append(float(clip_fraction.item()))

        return {name: float(np.mean(values)) for name, values in metrics.items()}

    def state_dict(self) -> dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "value_norm": None if self.value_normalizer is None else self.value_normalizer.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any], load_optimizers: bool = True) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        if self.value_normalizer is not None and state.get("value_norm") is not None:
            self.value_normalizer.load_state_dict(state["value_norm"])
        if load_optimizers:
            self.actor_optimizer.load_state_dict(state["actor_optimizer"])
            self.critic_optimizer.load_state_dict(state["critic_optimizer"])

    @staticmethod
    def _select_batch(batch: TrainingBatch, indices: torch.Tensor) -> TrainingBatch:
        return TrainingBatch(
            obs=batch.obs[indices],
            critic_inputs=batch.critic_inputs[indices],
            actions=batch.actions[indices],
            old_log_probs=batch.old_log_probs[indices],
            returns=batch.returns[indices],
            advantages=batch.advantages[indices],
        )


class IPPO(PPOBase):
    critic_input_mode = "obs"
