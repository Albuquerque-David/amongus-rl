"""What a PlayerBot remembers: who it saw, where, when and with whom, the bodies, what was said, and the evidence it all adds up to.

Everything here comes from the observation. Each piece of evidence is a `Fact` counted ONCE per suspect, however many steps it stays in sight."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

from ..botapi import Other, Percept
from ..layout import DEFAULT_MAP_VIEW, MAP_LAYERS
from .floorplan import FloorPlan, Point

# How much each kind of evidence weighs.
WEIGHTS = {
    "saw_kill": 10.0,        # it saw the kill
    "saw_vent": 10.0,        # it saw the player enter or leave a vent
    "vent_hint": 3.0,        # the same, in a room with Engineers, who use vents too
    "near_body": 3.0,        # next to the body when it was noticed, and not in the bot's company before that
    "last_with": 2.0,        # the last one seen with the victim
    "contradiction": 3.0,    # says it was in a room it cannot have been in
    "witness_says": 6.0,     # someone says it SAW this player kill or use a vent: more than a few clues from earlier meetings against the witness add up to
    "clue": 1.0,             # someone says it saw this player near the body, or with the victim
    "accused": 0.5,          # someone finds this player suspicious
}
CERTAIN = ("saw_kill", "saw_vent")
CLAIMS = ("witness_says", "clue", "accused")     # what others say, the heaviest first
SAME_STAY = 3                # steps out of sight that do not interrupt a sighting (someone passing behind a corner)
SETTLE = 6                   # steps it waits for a body to show up before it decides that someone who vanished at a vent used it
COMPANY = 3.5                # units within which two players are together


@dataclass
class Sighting:
    """A stretch of time with a player in sight, in one room."""
    start: int
    end: int
    pos: Point
    room: str | None
    company: set[int] = field(default_factory=set)   # who was next to it at the end


@dataclass
class Body:
    """A body the bot noticed."""
    pos: Point
    step: int
    room: str | None
    victim: int | None = None


@dataclass
class Lost:
    """A player that went out of sight: where it was, who was how near, and whether the bot was looking at the whole spot."""
    step: int
    index: int
    pos: Point
    near: list[tuple[float, int]]
    watched: bool


@dataclass(frozen=True)
class Fact:
    """One piece of evidence against `suspect`. `about` = the victim, the vent, or who said it: what makes it a different fact."""
    suspect: int
    kind: str
    about: int
    step: int
    room: str | None = None


class Memory:
    """The bot's notebook for one match. `horizon` = how many steps back it can still recall (None = all). `engineers` = the room has the Engineer role, so using a vent proves nothing."""

    def __init__(self, index: int, plan: FloorPlan | None, horizon: int | None, engineers: bool = False):
        self.index, self.plan, self.horizon, self.engineers = index, plan, horizon, engineers
        self.now = 0
        self.round_start = 0                                    # when the current round (the time between two meetings) began
        self.sightings: dict[int, list[Sighting]] = defaultdict(list)
        self.own_rooms: list[tuple[int, str]] = []              # (step it was last there, room), in order
        self.bodies: list[Body] = []                            # of this round
        self.dead: set[int] = set()                             # known dead (the meeting screen shows them; its own kills)
        self.facts: dict[tuple[int, str, int], Fact] = {}
        self.teammates: set[int] = set()
        self.speed = 0.45                                       # units per step: the longest step it has taken itself
        self._lost: list[Lost] = []
        self._last: Percept | None = None

    # ---- each step
    def update(self, p: Percept) -> None:
        """Takes in one step. Only a living player in the middle of the match is watching: at a meeting everyone sits at the table, and a ghost sees the whole ship."""
        self.now = p.step
        self.teammates |= {o.index for o in p.others if o.teammate}
        if p.phase != "playing" or not p.alive:
            self._last = None
            return
        last = self._last
        if last is not None:
            moved = math.dist(p.pos, last.pos)
            if self.speed < moved < 1.0:
                self.speed = moved
        self._watch_players(p)
        if not p.is_impostor:                                     # an impostor has nothing to find out
            if last is not None:
                self._watch_lost(p, last)
            self._watch_bodies(p)
            if last is not None:
                self._watch_vents(p, last)
        room = self.room_at(p.pos)
        if room is not None:
            if self.own_rooms and self.own_rooms[-1][1] == room:
                self.own_rooms.pop()
            self.own_rooms.append((p.step, room))
        self._last = p

    def new_round(self, step: int) -> None:
        """The meeting is over: everyone starts again from the table and the bodies are gone."""
        self.round_start = step
        self.bodies, self._lost = [], []
        self._last = None

    def room_at(self, pos: Point) -> str | None:
        return self.plan.room_at(pos) if self.plan is not None else None

    def _watch_players(self, p: Percept) -> None:
        seen = [(o, world(p, o)) for o in p.others if o.visible and o.alive]
        for o, pos in seen:
            room = self.room_at(pos)
            stays = self.sightings[o.index]
            if not stays or p.step - stays[-1].end > SAME_STAY or stays[-1].room != room or stays[-1].start < self.round_start:
                stays.append(Sighting(p.step, p.step, pos, room))
            stay = stays[-1]
            stay.end, stay.pos = p.step, pos
            stay.company = {q.index for q, at in seen if q is not o and math.dist(at, pos) <= COMPANY}

    def _watch_lost(self, p: Percept, last: Percept) -> None:
        """Notes who was in sight a step ago and is not any more, where, and who stood how near: a body or a vent explains it in the next steps."""
        self._lost = [x for x in self._lost if p.step - x.step <= SETTLE]
        for before in last.others:
            now = p.others[_slot(p, before.index)]
            if before.visible and before.alive and not now.visible and before.index not in self.teammates:
                spot = world(last, before)
                near = sorted((min(math.dist(world(last, last.others[_slot(last, o.index)]), spot) if last.others[_slot(last, o.index)].visible else math.inf, math.dist(world(p, o), spot)), o.index)
                              for o in p.others if o.visible and o.alive and o.index not in self.teammates)
                self._lost.append(Lost(p.step, before.index, spot, near, p.step - last.step == 1 and self._watched(p, spot) and self._watched(last, spot)))

    def _watch_bodies(self, p: Percept) -> None:
        for dx, dy in p.bodies:
            spot = (p.pos[0] + dx, p.pos[1] + dy)
            if any(math.dist(spot, b.pos) < 1.2 for b in self.bodies):
                continue
            body = Body(spot, p.step, self.room_at(spot))
            self.bodies.append(body)
            fell = min((x for x in self._lost if math.dist(x.pos, spot) < 1.5), key=lambda x: math.dist(x.pos, spot), default=None)
            if fell is not None:                                 # the victim was standing there a moment ago: the bot saw it happen
                self._lost.remove(fell)
                body.victim = fell.index
                self.dead.add(fell.index)
                close = [(d, k) for d, k in fell.near if d <= 1.6]      # a killer jumps onto its victim
                if close and (len(close) == 1 or close[1][0] - close[0][0] > 0.6):
                    self.add(close[0][1], "saw_kill", fell.index, body.room)
                else:
                    for _, k in close:
                        self.add(k, "near_body", fell.index, body.room)
                continue
            for o in p.others:                                   # found
                if o.visible and o.alive and o.index not in self.teammates and math.dist(world(p, o), spot) <= 3.0 and self.in_sight_since(o.index) > p.step - 18:
                    self.add(o.index, "near_body", -len(self.bodies) - 1000 * self.round_start, body.room)   # whoever has been in sight for 3 s did not do it

    def _watch_vents(self, p: Percept, last: Percept) -> None:
        """Someone standing at a vent vanishes, or appears at one out of nowhere, with the bot looking at the whole spot both times."""
        if self.plan is None:
            return
        for x in self._lost:
            seen = p.others[_slot(p, x.index)]
            if seen.visible and math.dist(world(p, seen), x.pos) <= (p.step - x.step + 2) * self.speed * 1.5:
                x.watched = False                                # it is still around: it had only stepped out of sight
            if p.step - x.step == SETTLE and x.watched:          # no body turned up: it did not die, it left
                self._maybe_vent(x.index, x.pos, 1.0)
        if p.step - last.step != 1:
            return
        for now in p.others:
            if now.visible and now.alive and now.index not in self.teammates and not last.others[_slot(last, now.index)].visible:
                spot = world(p, now)
                stays = self.sightings[now.index]                # the last one is this step's
                before = next((s for s in reversed(stays) if s.end < p.step), None)
                if before is not None and p.step - before.end <= SETTLE and math.dist(before.pos, spot) <= (p.step - before.end + 2) * self.speed * 1.5:
                    continue                                     # it was there a moment ago
                if self._watched(p, spot) and self._watched(last, spot):
                    self._maybe_vent(now.index, spot, 0.6)       # whoever comes out of a vent stands on it

    def _maybe_vent(self, k: int, spot: Point, reach: float) -> None:
        vent, d = self.plan.nearest_vent(spot)
        if vent is not None and d <= reach:
            self.add(k, "vent_hint" if self.engineers else "saw_vent", vent, self.room_at(spot))

    def _watched(self, p: Percept, spot: Point) -> bool:
        """The bot sees `spot` and everywhere someone could step to from it."""
        if self.plan is None or p.obs.get("map") is None:
            return False
        layer = p.obs["map"][MAP_LAYERS.index("visible")]
        size, cell = layer.shape[0], DEFAULT_MAP_VIEW[1]
        rows, cols = layer.nonzero()
        radius = cell * max((math.hypot(c + 0.5 - size / 2, r + 0.5 - size / 2) for r, c in zip(rows, cols)), default=0.0) - 1.5 * cell     # surely lit up to here
        around = [spot] + [(spot[0] + reach * math.sin(a), spot[1] + reach * math.cos(a)) for reach in (0.5 * self.speed, 1.2 * self.speed) for a in (k * math.pi / 8 for k in range(16))]
        return all(math.dist(p.pos, q) <= radius and in_view(p, q) and self.plan.geo.light_clear(p.pos, q) for i, q in enumerate(around) if i == 0 or self.plan.geo.is_walkable(*q))

    # ---- evidence
    def add(self, suspect: int, kind: str, about: int, room: str | None = None) -> None:
        """Notes a fact, once: the same fact again changes nothing."""
        if suspect != self.index:
            self.facts.setdefault((suspect, kind, about), Fact(suspect, kind, about, self.now, room))

    def hear(self, suspect: int, kind: str, speaker: int) -> None:
        """Notes what `speaker` says about a player (one of `CLAIMS`). Only the heaviest thing each speaker says counts."""
        if any((suspect, k, speaker) in self.facts for k in CLAIMS[:CLAIMS.index(kind) + 1]):
            return
        for k in CLAIMS:
            self.facts.pop((suspect, k, speaker), None)
        self.add(suspect, kind, speaker)

    def facts_about(self, suspect: int, kinds: tuple[str, ...] = tuple(WEIGHTS)) -> list[Fact]:
        """What it still remembers against a player, the heaviest first."""
        return sorted((f for f in self.facts.values() if f.suspect == suspect and f.kind in kinds and self.recalls(f.step)), key=lambda f: -WEIGHTS[f.kind])

    def suspicion(self, suspect: int, kinds: tuple[str, ...] = tuple(WEIGHTS)) -> float:
        return sum(WEIGHTS[f.kind] for f in self.facts_about(suspect, kinds))

    def culprits(self) -> list[int]:
        """The living players it KNOWS to be impostors."""
        return [k for k in dict.fromkeys(f.suspect for f in self.facts.values() if f.kind in CERTAIN and self.recalls(f.step)) if k not in self.dead]

    # ---- recall
    def recalls(self, step: int) -> bool:
        return self.horizon is None or self.now - step <= self.horizon

    def last_seen(self, k: int) -> Sighting | None:
        """The latest sighting of a player in this round, if it still remembers it."""
        stays = self.sightings.get(k)
        return stays[-1] if stays and stays[-1].end >= self.round_start and self.recalls(stays[-1].end) else None

    def in_sight_since(self, k: int) -> int:
        """The step since which the player has been in sight without a break (the current step + 1 if it is not)."""
        since, end = self.now + 1, self.now
        for s in reversed(self.sightings.get(k, [])):
            if end - s.end > SAME_STAY:
                break
            since = end = s.start
        return since

    def watched_during(self, k: int, start: int, end: int, gap: int = 12) -> bool:
        """The player was in sight from `start` to `end` with no break longer than `gap` steps: whatever happened elsewhere, it was not there."""
        at, seen = start, False
        for s in self.sightings.get(k, []):
            if s.end < start or not self.recalls(s.end):
                continue
            if s.start - at > gap:
                return False
            at, seen = max(at, s.end), True
        return seen and end - at <= gap                          # never seen in that time: it proves nothing, however short the time was

    def recent_rooms(self, seconds: float = 30.0) -> list[str]:
        """The rooms it was in during the last `seconds` of the round, the latest first."""
        since = max(self.round_start, self.now - int(seconds * 6))
        return list(dict.fromkeys(r for s, r in reversed(self.own_rooms) if s >= since))


# ---- helpers on a percept
def _slot(p: Percept, index: int) -> int:
    return index if index < p.index else index - 1


def world(p: Percept, o: Other) -> Point:
    """Where a visible player is on the map."""
    return p.pos[0] + o.dx, p.pos[1] + o.dy


def in_view(p: Percept, spot: Point) -> bool:
    """The spot is in the bot's field of view now (the `visible` layer of `map`)."""
    layer = p.obs["map"][MAP_LAYERS.index("visible")]
    size, cell = layer.shape[0], DEFAULT_MAP_VIEW[1]
    c, r = int(math.floor((spot[0] - p.pos[0]) / cell + size / 2)), int(math.floor(size / 2 - (spot[1] - p.pos[1]) / cell))
    return 0 <= r < size and 0 <= c < size and bool(layer[r, c] > 0.5)


def icons(p: Percept) -> list[Point]:
    """The task icons on the piece of map around the bot (the `tasks` layer of `map`)."""
    grid = p.obs.get("map")
    if grid is None:
        return []
    layer = grid[MAP_LAYERS.index("tasks")]
    size, cell = layer.shape[0], DEFAULT_MAP_VIEW[1]
    return [(p.pos[0] + (c + 0.5 - size / 2) * cell, p.pos[1] + (size - 1 - r + 0.5 - size / 2) * cell) for r, c in zip(*layer.nonzero())]
