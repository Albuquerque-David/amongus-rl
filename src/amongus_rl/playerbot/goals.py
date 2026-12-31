"""The pieces a brain is made of. A `Goal` says how much it matters now (`score`, 0 = not at all) and does one step of it (`act`); the brain follows the goal with the highest score.

A goal keeps its own small state (going, working, done). It is told when it is chosen (`enter`) and dropped (`leave`)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from ..botapi import Act, Percept, TaskView
from ..layout import move_towards
from ..mapgeo import Navigator
from .floorplan import INF, Console, Point
from .memory import icons

if TYPE_CHECKING:
    from .bot import PlayerBot

KEEP = 5.0   # bonus of the goal being followed, so that two close scores do not make the bot go back and forth


class Goal:
    """Something a player may want to do. Subclasses set `name` and write `score` and `act`."""

    name = "goal"

    def __init__(self, bot: "PlayerBot"):
        self.bot = bot

    @property
    def memory(self):
        return self.bot.memory

    @property
    def plan(self):
        return self.bot.plan

    def score(self, p: Percept) -> float:
        """How much it matters now; 0 = there is no reason to."""
        raise NotImplementedError

    def act(self, p: Percept, a: Act) -> None:
        """One step of it, written into the action `a`."""
        raise NotImplementedError

    def enter(self, p: Percept) -> None:
        """It was just chosen."""

    def leave(self) -> None:
        """Another goal took over."""

    def new_round(self) -> None:
        """A meeting ended: everyone is back at the table."""
        self.leave()


class Walker:
    """Walks to one place at a time with the map's paths; a ghost flies straight."""

    NUDGES = 6      # steps straight at a console that the map's path only gets near to

    def __init__(self, bot: "PlayerBot"):
        self.bot = bot
        self.target: Point | None = None
        self.nav: Navigator | None = None
        self._nudges = 0

    def stop(self) -> None:
        self.target = self.nav = None

    def to_console(self, p: Percept, console: Console, a: Act) -> str:
        """One step towards where `console` can be used: "going", "there" or "lost" (no way there)."""
        rules = self.bot.geometry.console_rules(console.pos)
        below = rules["pos"][1] - 0.1 if rules["only_from_below"] else None
        if not p.alive:
            goal = (console.pos[0], console.pos[1] - 0.6 * console.usable) if rules["only_from_below"] else console.pos
            return self._fly(p, goal, 0.6 * console.usable if below is None else 0.3 * console.usable, a)
        if self.target != console.pos:
            path, radius, _ = self.bot.geometry.path_to_console(p.pos, console.pos)
            if path is None:
                return "lost"
            self.target, self.nav, self._nudges = console.pos, Navigator(self.bot.geometry), 0
            self.nav.set_goal(console.pos, radius, need_los=rules["check_walls"], y_below=below)
        state = self._walk(p, a)
        if state == "there" and self._nudges < self.NUDGES and math.dist(p.pos, console.pos) > 0.95 * rules["usable_distance"]:
            self._nudges += 1       # the map keeps a margin from the walls and here it ends just out of reach: walk on against the wall, as a person would
            a.move_towards(console.pos[0] - p.pos[0], console.pos[1] - p.pos[1])
            return "going"
        return state

    def to_point(self, p: Percept, point: Point, a: Act, radius: float = 0.6) -> str:
        """The same, to within `radius` of a point."""
        if not p.alive:
            return self._fly(p, point, radius, a)
        if self.target is None or math.dist(self.target, point) > 0.5 or self.nav.radius != radius:
            self.target, self.nav = point, Navigator(self.bot.geometry)
            self.nav.set_goal(point, radius)
        return self._walk(p, a)

    def _walk(self, p: Percept, a: Act) -> str:
        move, there = self.nav.step(p.pos)
        a.move(move)
        return "there" if there else "lost" if self.nav.failed else "going"

    @staticmethod
    def _fly(p: Percept, point: Point, radius: float, a: Act) -> str:
        dx, dy = point[0] - p.pos[0], point[1] - p.pos[1]
        if math.hypot(dx, dy) <= radius:
            return "there"
        a.move(move_towards(dx, dy))
        return "going"


class TaskList:
    """The player's own tasks: which are left, where each one is done and in which order to do them.

    While communications are sabotaged the game hides the list; the bot goes on from what it remembers."""

    def __init__(self, bot: "PlayerBot"):
        self.bot = bot
        self.tasks: list[TaskView] = []
        self._route: list[tuple[TaskView, Console]] = []
        self._route_key: object = None
        self._avoid: dict[Point, int] = {}                     # console -> step until which the bot leaves it alone (it did not work)

    def update(self, p: Percept) -> None:
        hidden = p.sabotage["active"] and p.sabotage["kind"] == "comms" and not p.is_impostor
        if not hidden:
            self.tasks = [t for t in p.tasks if t.type not in _REPAIRS]

    def find(self, task: TaskView) -> TaskView | None:
        """The current line of a task seen earlier."""
        return next((t for t in self.tasks if t.type == task.type and t.room == task.room), None)

    def forget(self, console: Console, steps: int = 300) -> None:
        """The console did not work: try another one, or come back later."""
        self._avoid[console.pos] = self.bot.memory.now + steps
        self._route_key = None

    def locate(self, p: Percept, task: TaskView) -> Console | None:
        """Where the task is done: the console of the room that the task icons in sight point to, else the nearest candidate."""
        now = self.bot.memory.now
        options = [c for c in self.bot.plan.task_consoles(task.type, task.room) if self._avoid.get(c.pos, -1) <= now]
        if len(options) > 1:
            marks = icons(p)
            marked = [c for c in options if any(math.dist(c.pos, m) <= 0.8 for m in marks)]
            options = marked or [c for c in options if max(abs(c.pos[0] - p.pos[0]), abs(c.pos[1] - p.pos[1])) > 7.0] or options   # in range of the icons and without one: not this one
        return min(options, key=lambda c: self.bot.distance(p, c.pos), default=None)

    def route(self, p: Percept) -> list[tuple[TaskView, Console]]:
        """The tasks left, in the order with the shortest total walk."""
        left = [t for t in self.tasks if not t.done]
        spots = [(t, self.locate(p, t)) for t in left]
        key = tuple((t.type, t.room, c.pos if c else None) for t, c in spots)
        if key != self._route_key:
            self._route_key = key
            known = [(t, c) for t, c in spots if c is not None]
            self._route = [known[k] for k in self.bot.tour(p, [c.pos for _, c in known])]
        return self._route


_REPAIRS = ("FixLights", "FixComms", "ResetReactor", "RestoreOxy")

__all__ = ["Goal", "Walker", "TaskList", "KEEP", "INF"]
