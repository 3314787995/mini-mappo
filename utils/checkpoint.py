from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    path: str | Path,
    algo_name: str,
    actor_state: dict[str, Any],
    critic_state: dict[str, Any],
    actor_optimizer_state: dict[str, Any],
    critic_optimizer_state: dict[str, Any],
    config: dict[str, Any],
    metadata: dict[str, Any],
    value_norm_state: dict[str, Any] | None = None,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "algo_name": algo_name,
            "actor_state_dict": actor_state,
            "critic_state_dict": critic_state,
            "actor_optimizer_state_dict": actor_optimizer_state,
            "critic_optimizer_state_dict": critic_optimizer_state,
            "config": config,
            "metadata": metadata,
            "value_norm_state": value_norm_state,
        },
        target,
    )


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(Path(path), map_location=map_location)
