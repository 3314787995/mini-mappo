from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from envs.wrappers import concat_agent_obs, ordered_agent_values


def _build_parallel_env(
    n_agents: int,
    local_ratio: float,
    max_cycles: int,
    continuous_actions: bool,
    render_mode: str | None,
):
    try:
        from mpe2 import simple_spread_v3  # type: ignore
    except ImportError:
        from pettingzoo.mpe import simple_spread_v3  # type: ignore

    return simple_spread_v3.parallel_env(
        N=n_agents,
        local_ratio=local_ratio,
        max_cycles=max_cycles,
        continuous_actions=continuous_actions,
        render_mode=render_mode,
    )


@dataclass
class EnvStep:
    obs: np.ndarray
    state: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    infos: dict[str, Any]


class MultiAgentEnv:
    def __init__(self, config: dict[str, Any]) -> None:
        env_cfg = config["env"]
        self.env = _build_parallel_env(
            n_agents=env_cfg["n_agents"],
            local_ratio=env_cfg["local_ratio"],
            max_cycles=env_cfg["max_cycles"],
            continuous_actions=env_cfg["continuous_actions"],
            render_mode=env_cfg.get("render_mode"),
        )
        self.agent_ids = list(self.env.possible_agents)
        self.num_agents = len(self.agent_ids)
        self.episode_limit = env_cfg["max_cycles"]

        obs_space = self.env.observation_space(self.agent_ids[0])
        action_space = self.env.action_space(self.agent_ids[0])
        self.obs_dim = int(np.prod(obs_space.shape))
        self.action_dim = int(action_space.n)
        self.state_dim = self.obs_dim * self.num_agents

        self._last_obs_dict: dict[str, np.ndarray] = {}
        self._current_obs = np.zeros((self.num_agents, self.obs_dim), dtype=np.float32)

    def reset(self, seed: int | None = None) -> np.ndarray:
        reset_output = self.env.reset(seed=seed)
        if isinstance(reset_output, tuple):
            obs_dict = reset_output[0]
        else:
            obs_dict = reset_output
        self._last_obs_dict = {
            agent_id: np.asarray(obs, dtype=np.float32).reshape(-1)
            for agent_id, obs in obs_dict.items()
        }
        self._current_obs = concat_agent_obs(self.agent_ids, self._last_obs_dict, self.obs_dim)
        return self._current_obs.copy()

    def get_obs(self) -> np.ndarray:
        return self._current_obs.copy()

    def get_state(self) -> np.ndarray:
        return self._current_obs.reshape(-1).astype(np.float32, copy=True)

    def step(self, actions: np.ndarray | list[int]) -> EnvStep:
        actions = np.asarray(actions, dtype=np.int64).reshape(self.num_agents)
        action_dict = {agent_id: int(action) for agent_id, action in zip(self.agent_ids, actions)}

        obs_dict, reward_dict, termination_dict, truncation_dict, info_dict = self.env.step(action_dict)
        self._last_obs_dict = {
            agent_id: np.asarray(obs, dtype=np.float32).reshape(-1)
            for agent_id, obs in obs_dict.items()
        }
        next_obs = concat_agent_obs(self.agent_ids, self._last_obs_dict, self.obs_dim)
        rewards = ordered_agent_values(self.agent_ids, reward_dict, 0.0, dtype=np.float32).astype(np.float32)
        terminations = ordered_agent_values(self.agent_ids, termination_dict, False, dtype=bool)
        truncations = ordered_agent_values(self.agent_ids, truncation_dict, False, dtype=bool)
        dones = np.logical_or(terminations, truncations)

        self._current_obs = next_obs
        infos: dict[str, Any] = {
            "per_agent": info_dict,
            "episode_done": bool(dones.all()),
        }
        return EnvStep(
            obs=next_obs.copy(),
            state=self.get_state(),
            rewards=rewards.copy(),
            dones=dones.astype(np.float32),
            infos=infos,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "num_agents": self.num_agents,
            "obs_dim": self.obs_dim,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "episode_limit": self.episode_limit,
        }

    def close(self) -> None:
        self.env.close()
