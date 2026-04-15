from __future__ import annotations

from typing import Any

import numpy as np

from envs.multiagent_env import MultiAgentEnv


class EvalRunner:
    def __init__(self, env: MultiAgentEnv, algo: Any) -> None:
        self.env = env
        self.algo = algo

    def run(self, num_episodes: int, seed: int | None = None, success_threshold: float | None = None) -> dict[str, float]:
        episode_returns: list[float] = []
        success_count = 0

        for episode_idx in range(num_episodes):
            obs = self.env.reset(seed=None if seed is None else seed + episode_idx)
            done = False
            episode_return = 0.0

            while not done:
                state = self.env.get_state()
                actions, _, _ = self.algo.act(obs, state, deterministic=True)
                step = self.env.step(actions)
                episode_return += float(np.mean(step.rewards))
                obs = step.obs
                done = bool(step.infos["episode_done"])

            episode_returns.append(episode_return)
            if success_threshold is not None and episode_return >= success_threshold:
                success_count += 1

        metrics = {
            "avg_episode_return": float(np.mean(episode_returns)),
            "std_episode_return": float(np.std(episode_returns)),
            "best_episode_return": float(np.max(episode_returns)),
            "worst_episode_return": float(np.min(episode_returns)),
        }
        if success_threshold is not None:
            metrics["success_rate"] = success_count / max(num_episodes, 1)
        return metrics
