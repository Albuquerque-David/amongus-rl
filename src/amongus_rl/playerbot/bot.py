"""The PlayerBot: a scripted player that plays a normal match of Among Us, as a crewmate or as an impostor, from what the agent's observation shows and nothing else.

Every few steps (the level's reaction time) it scores its goals and follows the highest; the goal says what to do at each step. See `goals.Goal`, `crew`, `impostor` and `meeting`."""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np

from ..botapi import Act, Perceiver, Percept
from ..bots import Bot
from ..layout import Layout
from .crew import crew_goals
from .floorplan import FloorPlan, Point, floor_plan
from .goals import KEEP, Goal, TaskList, Walker
from .impostor import Crime, SabotagePlan, impostor_goals
from .levels import Level, get_level
from .meeting import Meeting
from .memory import Memory


class PlayerBot(Bot):
    """Plays both roles. `skill` = "easy", "normal" or "hard" (or a `Level`). `kills=False` and `sabotages=False` make a peaceful impostor, which only pretends to do tasks.
    `engineers=True` tells it that the room has the Engineer role (a room option every player sees): then a player using a vent is a hint and not proof.

    `chat="llm"` with `llm=LLMChat(...)` (see `amongus_rl.llm`): when it is its turn to speak in a meeting, a language model writes the message from what this player observed, instead of
    the bot's fixed lines; `llm_options` go to its `LLMSpeaker` (e.g. `wait_for_response=True`). Everything else, its vote included, is unchanged.

    It needs the map (`bind(geometry=..., map_size=...)`) to walk anywhere; without it, it still reports, talks and votes."""

    league = "observation"

    def __init__(self, layout: Layout, seed: int | None = None, skill: Level | str = "normal", index: int = 0, kills: bool = True, sabotages: bool = True, engineers: bool = False,
                 chat: str = "template", llm: Any = None, llm_options: dict[str, Any] | None = None):
        if chat not in ("template", "llm"):
            raise ValueError("chat must be 'template' or 'llm'")
        if chat == "llm" and llm is None:
            raise ValueError("chat='llm' needs llm=LLMChat(...) (amongus_rl.llm)")
        super().__init__(layout, seed)
        self.chat_mode, self.speaker = chat, None
        if chat == "llm":
            from ..llm import LLMSpeaker

            self.speaker = LLMSpeaker(llm, layout, index, **dict(llm_options or {}, auto=False))
        self.level = get_level(skill)
        self.index, self.kills, self.sabotages, self.engineers = index, kills, sabotages, engineers
        self.geometry: Any = None
        self.plan: FloorPlan | None = None
        self.perceive = Perceiver(layout, 20.0)
        self._start()

    def bind(self, geometry: Any = None, map_size: float | None = None, **_: Any) -> None:
        """Hands over the map's floor plan, which every player knows."""
        self.geometry = geometry
        self.plan = floor_plan(geometry) if geometry is not None else None
        if map_size is not None:
            self.perceive = Perceiver(self.layout, float(map_size))
        self._start()

    def reset(self) -> None:
        super().reset()
        if self.speaker is not None:
            self.speaker.reset()
        self._start()

    def _start(self) -> None:
        self._step = 0
        self.memory = Memory(self.index, self.plan, self.level.memory, self.engineers)
        self.known_dead: set[int] = set()             # the deaths a meeting has shown
        self.crime = Crime()
        self.walker = Walker(self)
        self.tasks = TaskList(self)
        self.meeting = Meeting(self)
        self.sabotage_plan = SabotagePlan(self)
        self.goals: list[Goal] = []
        self.goal: Goal | None = None
        self._impostor: bool | None = None
        self._look_again = 0
        self.log: deque[tuple[int, str, dict[str, float]]] = deque(maxlen=400)       # (step, the goal chosen, all the scores), at each change of goal
        self.sabotage_log: list[tuple[int, str, str]] = []                            # (step, sabotage, reason)

    # ---- what the goals ask
    @property
    def current(self) -> str:
        """The name of the goal it is following."""
        return self.goal.name if self.goal else "none"

    @property
    def meeting_point(self) -> Point:
        """Where everybody passes: the emergency button."""
        return self.plan.button.pos if self.plan and self.plan.button else (0.0, 0.0)

    def distance(self, p: Percept, console: Point) -> float:
        """How far a console is: on foot, or straight for a ghost."""
        return self.plan.walk(p.pos, console) if p.alive else math.dist(p.pos, console)

    def tour(self, p: Percept, stops: list[Point]) -> list[int]:
        """The order to visit the consoles in."""
        if p.alive:
            return self.plan.shortest_tour(p.pos, stops)
        order, at, left = [], p.pos, set(range(len(stops)))
        while left:
            k = min(left, key=lambda j: math.dist(at, stops[j]))
            order.append(k)
            left.discard(k)
            at = stops[k]
        return order

    def refuge_from(self, p: Percept, threat: Point) -> Point | None:
        """A console far from `threat` that it reaches first, near other people if it can."""
        safe = [c for c in self.plan.consoles if math.dist(c.pos, threat) > 10.0 and self.plan.walk(p.pos, c.pos) < self.plan.walk(threat, c.pos)]
        seen = [s.pos for k in self.memory.sightings if k not in self.memory.culprits() and k not in self.memory.dead and (s := self.memory.last_seen(k)) is not None]
        crowd = seen or [self.meeting_point]
        return min(safe, key=lambda c: min(math.dist(c.pos, q) for q in crowd), default=None).pos if safe else None

    # ---- each step
    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any] | None = None) -> dict[str, Any]:
        self._step += 1
        p = self.perceive(obs, info, self._step, self.index)
        a = Act(self.spec)
        if self.speaker is not None:
            self.speaker.observe(obs, info)     # the chat it read and its own memory, for the model
        in_meeting = p.phase == "meeting" or (p.meeting is not None and p.meeting.active)
        if not in_meeting and self.meeting.active:
            self.meeting.end(p)
            self._new_round(p)
        self.memory.update(p)
        if in_meeting:
            self.meeting.act(p, a)
        elif p.phase == "playing" and self.plan is not None:
            self._play(p, a)
        elif p.phase == "playing" and p.can("report") and not p.is_impostor:
            a.press("report")
        out = a.build()
        return out if self.speaker is None else dict(out, chat=self.speaker.take())   # the model's reply when it is ready, "" otherwise

    def _new_round(self, p: Percept) -> None:
        self.memory.new_round(p.step)
        self.walker.stop()
        self.sabotage_plan.new_round()
        self.crime.over()
        for g in self.goals:
            g.new_round()
        self.goal = None
        self._look_again = 0

    def _play(self, p: Percept, a: Act) -> None:
        if p.is_impostor != self._impostor:
            self._impostor = p.is_impostor
            self.goals = impostor_goals(self) if p.is_impostor else crew_goals(self)
            self.goal = None
        self.tasks.update(p)
        if self.goal is None or p.step >= self._look_again:
            self._choose(p)
        if p.is_impostor and p.step % self.level.reaction == 0:
            chosen = self.sabotage_plan.choose(p)
            if chosen is not None:
                a.sabotage(chosen[0])
                self.sabotage_plan.last, self.sabotage_plan.ordered = chosen[0], p.step
                self.sabotage_log.append((p.step, *chosen))
        if self.goal is not None:
            self.goal.act(p, a)

    def _choose(self, p: Percept) -> None:
        self._look_again = p.step + self.level.reaction
        scores = {g.name: s + (KEEP if g is self.goal and s > 0 else 0.0) for g in self.goals if (s := g.score(p)) > 0 or g is self.goal}
        best = max((g for g in self.goals if scores.get(g.name, 0.0) > 0), key=lambda g: scores[g.name], default=None)
        if best is self.goal:
            return
        if self.goal is not None:
            self.goal.leave()
        self.walker.stop()
        self.goal = best
        if best is not None:
            best.enter(p)
        self.log.append((p.step, best.name if best else "none", {k: round(v, 1) for k, v in scores.items()}))

    # ---- for people
    def status(self) -> str:
        """What it is doing, in a few words (for the monitor and the scripts)."""
        return "in a meeting" if self.meeting.active else self.current

    def explain(self, last: int = 10) -> str:
        """Its last changes of goal, with the scores that decided them."""
        return "\n".join(f"step {s}: {name}  " + "  ".join(f"{k}={v:g}" for k, v in sorted(scores.items(), key=lambda kv: -kv[1])) for s, name, scores in list(self.log)[-last:])
