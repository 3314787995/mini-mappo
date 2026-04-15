from __future__ import annotations

from algorithms.ippo import PPOBase


class MAPPO(PPOBase):
    critic_input_mode = "state"
