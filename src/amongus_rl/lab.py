"""Lab shortcuts: what an experiment may set up in a match and a player cannot do, in one public place (`env.lab`).

    env.reset()
    env.lab.set_roles({"player_0": "Crewmate"})
    env.lab.teleport("player_0", (-9.0, -7.3))
    obs, *_ = env.step({})                       # observations from before the shortcut are out of date until the next step

Nothing here runs unless you call it: the environment and its defaults play by the game's rules. A result obtained with a shortcut has to say so.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from .director import MatchDirector

if TYPE_CHECKING:
    from .client import ModClient
    from .env import AmongUsParallelEnv


class Lab:
    """The lab shortcuts of one environment (`env.lab`). They need a running match: call `env.reset()` first."""

    def __init__(self, env: "AmongUsParallelEnv"):
        self._env = env

    @property
    def _client(self) -> "ModClient":
        if self._env._client is None or self._env._state is None:
            raise RuntimeError("call reset() before using env.lab: the shortcuts act on a running match")
        return self._env._client

    def _check(self, player: str) -> str:
        if player not in self._env.possible_agents:
            raise ValueError(f"unknown player {player!r}; the players are {self._env.possible_agents}")
        return player

    # ---- look
    @property
    def state(self) -> dict[str, Any]:
        """The whole game state of the last step, hidden information included (`protocol.State`): for rewards of your own, statistics and tests, never for an agent. Treat it as read-only."""
        if self._env._state is None:
            raise RuntimeError("call reset() before using env.lab: there is no match yet")
        return self._env._state

    def player(self, player: str) -> dict[str, Any]:
        """One player's entry in `state`: position, role, tasks done..."""
        self._check(player)
        return next(p for p in self.state["players"] if p["id"] == player)

    def status(self) -> dict[str, Any]:
        """The game's state right now, asked of the mod (`state` is the last step's)."""
        return self._client.admin("status")

    def tasks(self, player: str | None = None, max_age: int = 6) -> list[dict[str, Any]]:
        """The task list of a player (or of everybody): `type`, `type_id` (what `set_tasks` takes back), `room`, `step`, `max_step`, positions. Read again when a task is completed and at least
        every `max_age` steps."""
        if player is not None:
            self._check(player)
        return [t for t in self._env._task_report(max_age) if player is None or t.get("player") == player]

    # ---- change
    def command(self, op: str, **params: Any) -> dict[str, Any]:
        """Any other operation of the mod (see "Mod protocol" in the documentation), such as `command("set_option", name="KillCooldown", value=25.0)`; returns its reply."""
        return self._client.admin(op, **params)

    def teleport(self, player: str, pos: Sequence[float]) -> None:
        """Puts a player at `pos` (game units), or at the nearest free point if that one is inside a wall or furniture."""
        self._client.admin("teleport", player=self._check(player), pos=[float(pos[0]), float(pos[1])])

    def set_roles(self, roles: Mapping[str, str], attempts: int = 4) -> None:
        """Forces roles, overriding the game's draw (`{"player_0": "Engineer"}`, names from `protocol.ROLE_TYPES`), and waits until the game has applied them."""
        for p in roles:
            self._check(p)
        director = MatchDirector(self._client)
        director._force_roles(director.status(), dict(roles), attempts=attempts)

    def set_tasks(self, player: str, tasks: Iterable[int | str]) -> None:
        """Gives a player exactly these tasks: the `type_id` of each one, as `tasks` reports it, or its type's name (`"SwipeCard"`; `"DivertPower#2"` = the third one of that type on the map).
        The same numbers give the same tasks in another match on the same map and version of the game. The game still draws what it draws inside a task (the panels of Fix Wiring, for example)."""
        self._client.admin("set_tasks", player=self._check(player), types=[t if isinstance(t, str) else int(t) for t in tasks])
        self._env._tasks_cache = None
