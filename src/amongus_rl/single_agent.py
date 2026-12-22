"""Single-agent Gymnasium wrapper: you control one player, the others are fixed bots.

It is the way to train a single-agent algorithm (e.g. PPO) against bots.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import gymnasium as gym
import numpy as np

from .bots import BOTS, Bot
from .env import AmongUsParallelEnv


class SingleAgentEnv(gym.Env):
    """Gymnasium view of `AmongUsParallelEnv`: the action and observation are `agent`'s; every other player is driven by a bot from `bots.BOTS` (`bot=`).

    The other keyword arguments go to `AmongUsParallelEnv`; the wrapped environment is `self.env`."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, agent: str = "player_0", bot: str = "rule", **env_kwargs: Any):
        self.env = AmongUsParallelEnv(**env_kwargs)
        if agent not in self.env.possible_agents:
            raise ValueError(f"unknown agent: {agent!r}")
        self.agent = agent
        self.render_mode = self.env.render_mode
        self.observation_space = self.env.observation_space(agent)
        self.action_space = self.env.action_space(agent)
        bot_cls = BOTS[bot]
        self.bots: dict[str, Bot] = {
            a: bot_cls(self.env.layout) for a in self.env.possible_agents if a != agent
        }
        self._obs: dict[str, Any] = {}
        self._geometry: Any = None   # one map geometry for all the bots and all the episodes (it is read-only, and it keeps the path caches between resets)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self._obs, infos = self.env.reset(seed=seed)
        for i, (name, bot) in enumerate(sorted(self.bots.items())):
            bot.reset()
            bot.rng = np.random.default_rng(None if seed is None else seed * 1000 + i)
            if hasattr(bot, "bind"):  # bots with navigation: the map geometry (if any) and the player's task list
                self._bind_navigation(name, bot)
        return self._obs[self.agent], infos[self.agent]

    def _bind_navigation(self, name: str, bot: Bot) -> None:
        """Hands a navigating bot the map geometry and its player's pending tasks (only when the geometry file of the map exists)."""
        from .mapgeo import MapGeometry

        map_name = self.env.map_name
        if map_name and MapGeometry.available(map_name):
            if self._geometry is None:
                self._geometry = MapGeometry.load(map_name)
            bot.bind(self._geometry, self.env.map_size, partial(self.env.pending_tasks, name))

    def step(self, action: dict):
        actions = {name: bot.act(self._obs[name]) for name, bot in self.bots.items()}
        actions[self.agent] = action
        self._obs, rewards, terms, truncs, infos = self.env.step(actions)
        return (
            self._obs[self.agent],
            float(rewards[self.agent]),
            bool(terms[self.agent]),
            bool(truncs[self.agent]),
            infos[self.agent],
        )

    def progress(self) -> dict[str, int]:
        """Live objectives of the current match (see `AmongUsParallelEnv.progress`)."""
        return self.env.progress()

    def render(self):
        return self.env.render()

    def close(self) -> None:
        self.env.close()
