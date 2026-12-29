"""Single-agent Gymnasium wrapper: you control one player, the others are fixed bots.

It is the way to train a single-agent algorithm (e.g. PPO) against bots.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from .botapi import make_bot
from .bots import Bot
from .env import AmongUsParallelEnv


class SingleAgentEnv(gym.Env):
    """Gymnasium view of `AmongUsParallelEnv`: the action and observation are `agent`'s; every other player is driven by a scripted bot.

    `bot` is any registered bot, with its level if it has one (`rule`, `player:hard`, see `botapi.make_bot`), and `bot_options` goes to each of them
    (`{"kills": False, "sabotages": False}` makes peaceful `player` bots).

    The other keyword arguments go to `AmongUsParallelEnv`; the wrapped environment is `self.env`."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, agent: str = "player_0", bot: str = "rule", bot_options: dict[str, Any] | None = None, **env_kwargs: Any):
        self.env = AmongUsParallelEnv(**env_kwargs)
        if agent not in self.env.possible_agents:
            raise ValueError(f"unknown agent: {agent!r}")
        self.agent = agent
        self.render_mode = self.env.render_mode
        self.observation_space = self.env.observation_space(agent)
        self.action_space = self.env.action_space(agent)
        self.bots: dict[str, Bot] = {
            a: make_bot(bot, self.env.layout, index=i, **(bot_options or {})) for i, a in enumerate(self.env.possible_agents) if a != agent
        }
        self._obs: dict[str, Any] = {}
        self._infos: dict[str, Any] = {}   # the bots read the chat in them
        self._geometry: Any = None   # one map geometry for all the bots and all the episodes (it is read-only, and it keeps the path caches between resets)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self._obs, self._infos = self.env.reset(seed=seed)
        for i, (_, bot) in enumerate(sorted(self.bots.items())):
            bot.reset()
            bot.rng = np.random.default_rng(None if seed is None else seed * 1000 + i)
            if hasattr(bot, "bind"):  # bots with navigation: the map geometry, if there is one
                self._bind_navigation(bot)
        return self._obs[self.agent], self._infos[self.agent]

    def _bind_navigation(self, bot: Bot) -> None:
        """Hands a navigating bot the map geometry (only when the geometry file of the map exists)."""
        from .mapgeo import MapGeometry

        map_name = self.env.map_name
        if map_name and MapGeometry.available(map_name):
            if self._geometry is None:
                self._geometry = MapGeometry.load(map_name)
            bot.bind(geometry=self._geometry, map_size=self.env.map_size)

    def step(self, action: dict):
        actions = {name: bot.act(self._obs[name], self._infos.get(name)) for name, bot in self.bots.items()}
        actions[self.agent] = action
        self._obs, rewards, terms, truncs, self._infos = self.env.step(actions)
        return (
            self._obs[self.agent],
            float(rewards[self.agent]),
            bool(terms[self.agent]),
            bool(truncs[self.agent]),
            self._infos[self.agent],
        )

    def progress(self) -> dict[str, int]:
        """Live objectives of the current match (see `AmongUsParallelEnv.progress`)."""
        return self.env.progress()

    def render(self):
        return self.env.render()

    def close(self) -> None:
        self.env.close()
