from __future__ import annotations

from typing import Any, Callable, Iterable

import numpy as np


def _clone_default(default_value: Any) -> Any:
    if callable(default_value):
        return default_value()
    if isinstance(default_value, np.ndarray):
        return default_value.copy()
    return default_value


def ordered_agent_values(
    agent_ids: Iterable[str],
    values: dict[str, Any],
    default_value: Any,
    dtype: np.dtype | None = None,
) -> np.ndarray:
    ordered = [_clone_default(default_value) if agent_id not in values else values[agent_id] for agent_id in agent_ids]
    return np.asarray(ordered, dtype=dtype)


def concat_agent_obs(agent_ids: Iterable[str], obs_dict: dict[str, np.ndarray], obs_dim: int) -> np.ndarray:
    zero_obs_factory: Callable[[], np.ndarray] = lambda: np.zeros(obs_dim, dtype=np.float32)
    return ordered_agent_values(agent_ids, obs_dict, zero_obs_factory, dtype=np.float32)
