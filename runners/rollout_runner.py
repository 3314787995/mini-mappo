from __future__ import annotations

from typing import Any

import numpy as np

from algorithms.buffer import RolloutBuffer
from envs.multiagent_env import MultiAgentEnv


class RolloutRunner:
    def __init__(self, env: MultiAgentEnv, algo: Any, rollout_length: int, seed: int | None = None) -> None:
        self.env = env
        self.algo = algo
        self.rollout_length = rollout_length
        self.current_obs = self.env.reset(seed=seed)
        self.episode_return = 0.0
        self.episode_length = 0
        self.total_env_steps = 0

    def collect(self, buffer: RolloutBuffer) -> dict[str, Any]:
        buffer.reset()
        finished_returns: list[float] = []
        finished_lengths: list[int] = []

        for _ in range(self.rollout_length):
            state = self.env.get_state()
            actions, log_probs, values = self.algo.act(self.current_obs, state)
            step = self.env.step(actions)
            buffer.add(
                obs=self.current_obs,
                state=state,
                actions=actions,
                rewards=step.rewards,
                dones=step.dones,
                values=values,
                log_probs=log_probs,
            )

            self.episode_return += float(np.mean(step.rewards))
            self.episode_length += 1
            self.total_env_steps += 1
            self.current_obs = step.obs

            if step.infos["episode_done"]:
                finished_returns.append(self.episode_return)
                finished_lengths.append(self.episode_length)
                self.current_obs = self.env.reset()
                self.episode_return = 0.0
                self.episode_length = 0

        last_state = self.env.get_state()
        last_values = self.algo.estimate_values(self.current_obs, last_state)
        buffer.compute_returns_and_advantages(
            last_values=last_values,
            gamma=self.algo.config["train"]["gamma"],
            gae_lambda=self.algo.config["train"]["gae_lambda"],
        )

        return {
            "episode_returns": finished_returns,
            "episode_lengths": finished_lengths,
            "total_env_steps": self.total_env_steps,
            "buffer_summary": buffer.summary(),
        }
