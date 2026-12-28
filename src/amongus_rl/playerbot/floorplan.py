"""What every player knows about the ship: rooms, consoles, vents, the emergency button and how far things are on foot. Built once per map and shared by all the bots."""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from typing import Any

from ..mapgeo import MapGeometry

Point = tuple[float, float]

# The task type of the console that repairs each sabotage.
REPAIR_TASKS = {"lights": "FixLights", "comms": "FixComms", "reactor": "ResetReactor", "oxygen": "RestoreOxy"}
INF = float("inf")

# The names players use for the rooms whose internal name is not the one on the map.
_SPOKEN = {"LifeSupp": "O2", "Nav": "Navigation", "Comms": "Communications", "MedBay": "MedBay"}


@dataclass(frozen=True)
class Console:
    """A place where something is used, and from how far."""
    pos: Point
    room: str
    usable: float
    types: tuple[str, ...]


def spoken(room: str) -> str:
    """A room's name as a player says it (`UpperEngine` -> `Upper Engine`, `LifeSupp` -> `O2`)."""
    return _SPOKEN.get(room, re.sub(r"(?<=[a-z])(?=[A-Z])", " ", room))


class FloorPlan:
    """The map as a player knows it. Get it with `floor_plan(geometry)`, which keeps one per map."""

    def __init__(self, geometry: MapGeometry):
        self.geo = geometry
        meta = geometry.meta
        self.consoles = [Console((float(c["pos"][0]), float(c["pos"][1])), str(c.get("room")), float(c.get("usable_distance") or 1.0), tuple(c.get("task_types") or ())) for c in meta.get("consoles", [])]
        self.vents: dict[int, dict[str, Any]] = {int(v["id"]): dict(v, pos=(float(v["pos"][0]), float(v["pos"][1]))) for v in meta.get("vents", [])}
        button = next((c for c in meta.get("system_consoles") or [] if "Emergency" in str(c.get("name"))), None)
        self.button = Console((float(button["pos"][0]), float(button["pos"][1])), "Cafeteria", float(button.get("usable_distance") or 1.0), ()) if button else None
        self.door_rooms = list(dict.fromkeys(str(d["room"]) for d in meta.get("doors", [])))   # the room of each `door_N` slot, in the order the game lists its doors
        self.rooms = sorted({c.room for c in self.consoles} - {"Hallway"})
        self._said = {spoken(r).lower(): r for r in self.rooms} | {r.lower(): r for r in self.rooms}

    # ---- places
    def room_at(self, pos: Point) -> str | None:
        """The room at `pos`; None in a hallway or outside every room."""
        room = self.geo.room_at(*pos)
        return None if room in (None, "Hallway") else room

    def rooms_named_in(self, text: str) -> list[str]:
        """The rooms a chat message names, in the order they appear."""
        low = text.lower()
        found = [(m.start(), room) for name, room in self._said.items() if (m := re.search(rf"(?<!\w){re.escape(name)}(?!\w)", low))]
        return list(dict.fromkeys(room for _, room in sorted(found)))

    def task_consoles(self, task: str, room: str) -> list[Console]:
        """Where a task of the list can be done. The game does not name the task of the consoles that belong to tasks with several steps: for those, every unnamed console of the room is a candidate."""
        named = [c for c in self.consoles if c.room == room and task in c.types]
        return named or [c for c in self.consoles if c.room == room and not c.types]

    def repair_consoles(self, kind: str) -> list[Console]:
        """The consoles that repair a sabotage (two for the reactor and the oxygen), always in the same order."""
        return sorted((c for c in self.consoles if REPAIR_TASKS.get(kind) in c.types), key=lambda c: c.pos)

    def nearest_vent(self, pos: Point) -> tuple[int | None, float]:
        """The nearest vent and its distance."""
        best = min(self.vents.items(), key=lambda kv: math.dist(kv[1]["pos"], pos), default=None)
        return (None, INF) if best is None else (best[0], math.dist(best[1]["pos"], pos))

    # ---- distances
    def walk(self, start: Point, console: Point) -> float:
        """Walking distance around the walls to where a console can be used (inf = no way). The first call for a console measures it for the whole map; the next ones are a lookup."""
        d = self.geo.walk_distance_to_console(start, console)
        return INF if d is None else d

    def shortest_tour(self, start: Point, stops: list[Point]) -> list[int]:
        """The order to visit `stops` with the shortest total walk from `start` (exact up to 7 stops; beyond that, always the nearest next)."""
        n = len(stops)
        if n <= 1:
            return list(range(n))
        first = [self.walk(start, s) for s in stops]
        leg = [[0.0 if i == j else self.walk(stops[i], stops[j]) for j in range(n)] for i in range(n)]
        if n > 7:
            order, left = [], set(range(n))
            while left:
                k = min(left, key=lambda j: leg[order[-1]][j] if order else first[j])
                order.append(k)
                left.discard(k)
            return order
        best: dict[tuple[frozenset[int], int], tuple[float, tuple[int, ...]]] = {(frozenset([i]), i): (first[i], (i,)) for i in range(n)}
        for size in range(2, n + 1):
            for chosen in itertools.combinations(range(n), size):
                group = frozenset(chosen)
                for last in chosen:
                    rest = group - {last}
                    best[(group, last)] = min((best[(rest, k)][0] + leg[k][last], (*best[(rest, k)][1], last)) for k in rest)
        everything = frozenset(range(n))
        return list(min(best[(everything, i)] for i in range(n))[1])


def floor_plan(geometry: MapGeometry) -> FloorPlan:
    """The `FloorPlan` of a map: the same object for every bot that plays on it, so its measured distances are shared."""
    plan = geometry.__dict__.get("_floor_plan")
    if plan is None:
        plan = geometry.__dict__["_floor_plan"] = FloorPlan(geometry)
    return plan
