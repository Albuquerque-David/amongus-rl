"""The `amongus_v1` environment, PettingZoo style: `from amongus_rl import amongus_v1`.

It is the first production version. Changes that alter observations, actions or rewards become `amongus_v2`. The exact list of what the agent observes and can do is generated from the code (`spec_doc`).
"""

from __future__ import annotations

from typing import Any

from .env import AmongUsParallelEnv
from .single_agent import SingleAgentEnv


def parallel_env(**kwargs: Any) -> AmongUsParallelEnv:
    """The PettingZoo Parallel environment (every player is an agent). Keyword arguments: see `AmongUsParallelEnv`."""
    return AmongUsParallelEnv(**kwargs)


def single_agent_env(**kwargs: Any) -> SingleAgentEnv:
    """The Gymnasium environment: one controlled player, the others are fixed bots. Keyword arguments: see `SingleAgentEnv`."""
    return SingleAgentEnv(**kwargs)


__all__ = ["AmongUsParallelEnv", "SingleAgentEnv", "parallel_env", "single_agent_env"]
