"""The impostor's goals: blend in with fake tasks, hunt someone who is alone, kill when nobody will know, get away, and sabotage for a reason."""

from __future__ import annotations

import math

from ..botapi import Act, Other, Percept
from .floorplan import INF, Console, Point
from .goals import Goal
from .levels import STEPS_PER_SECOND as SECOND
from .memory import world

ALMOST_READY = 0.2          # fraction of the kill cooldown left from which it starts to hunt
FAR = 14.0                  # units from the body at which it feels safe
TOO_CLOSE = 0.6 * FAR       # units from a body at which it had better leave, and near which it does no fake task
SAME_BODY = 1.5             # units: two bodies nearer than this are one
CLOSE_BY = 8.0              # units: someone seen this near a moment ago may walk in
LONG_TASKS = ("AlignEngineOutput", "ClearAsteroids", "EmptyChute", "EmptyGarbage", "FuelEngines", "InspectSample", "StartReactor", "SubmitScan")


def crewmates(p: Percept) -> list[Other]:
    """The living players in sight that are not on its team, the nearest first."""
    return sorted((o for o in p.others if o.visible and o.alive and not o.teammate), key=lambda o: o.dist)


class Crime:
    """What the impostor knows about its own last kill, and about the bodies lying around: the goals below share it."""

    def __init__(self):
        self.pos: Point | None = None
        self.step = -10_000
        self.victim: int | None = None
        self.clean = True                    # nobody saw it
        self.left = True                     # it got away from the body
        self.scapegoat: int | None = None    # an innocent who was near
        self.reported = False                # it already reported one of its own kills in this match
        self.bodies: list[Point] = []        # every body it knows of in this round, its own kills or not
        self.away: list[Point] = []          # those it already got away from: it does not run from the same body twice

    def over(self) -> None:
        """A meeting has passed: the body is gone."""
        self.pos = self.victim = self.scapegoat = None
        self.left = True
        self.bodies, self.away = [], []

    def notice(self, body: Point) -> None:
        if all(math.dist(body, b) > SAME_BODY for b in self.bodies):
            self.bodies.append(body)

    def got_away(self, body: Point) -> None:
        self.away.append(body)
        if self.pos is not None and math.dist(body, self.pos) <= SAME_BODY:
            self.left = True

    def recent(self, now: int, seconds: float) -> bool:
        return self.pos is not None and now - self.step <= seconds * SECOND


class Kill(Goal):
    """Decides ONCE per opportunity (this victim, with these people around), not at every step."""

    name = "kill"

    def __init__(self, bot):
        super().__init__(bot)
        self._decided: dict[tuple, bool] = {}
        self._offered = -10_000              # last step the game offered the kill
        self._since: int | None = None       # step since which the kill has been ready
        self._pressed: tuple[int, Point, bool, int | None] | None = None

    def new_round(self):
        self._decided.clear()
        self._since = self._pressed = None

    def nearby(self, p: Percept, but: int, seconds: float = 3.0) -> list[int]:
        """Crewmates that are not in sight but were, a moment ago and near: they can walk in."""
        out = []
        for k in self.memory.sightings:
            s = self.memory.last_seen(k)
            if k == but or k in self.memory.teammates or k in self.memory.dead or s is None or p.others[k if k < p.index else k - 1].visible:
                continue
            if p.step - s.end <= seconds * SECOND and math.dist(s.pos, p.pos) <= CLOSE_BY:
                out.append(k)
        return out

    def acceptable(self, p: Percept, victim: Other, witnesses: list[Other]) -> bool:
        """The level's idea of an acceptable risk."""
        if self._wins(p):
            return True
        level, near = self.bot.level, self.nearby(p, victim.index)
        if level.witnesses == "sometimes":
            return not witnesses or (len(witnesses) == 1 and self.bot.rng.random() < level.risk)
        if witnesses:
            return False
        if not near:
            return True
        if level.witnesses == "vent":
            return self.plan.nearest_vent(p.pos)[1] <= 4.0
        return "blame" in level.self_report and len(near) == 1 and not self.bot.crime.reported      # it will report the body itself and blame whoever was near

    def _wins(self, p: Percept) -> bool:
        """This kill leaves as many impostors as crewmates."""
        n = self.bot.layout.num_players
        impostors = {self.bot.index} | self.memory.teammates
        crew = n - len(impostors) - len(self.memory.dead - impostors)
        return crew - 1 <= len(impostors - self.memory.dead)

    def score(self, p):
        self._confirm(p)
        if not (self.bot.kills and p.alive and p.can("kill")):
            if p.step - self._offered > 2 * SECOND:
                self._decided.clear()                    # the opportunity is over
            return 0.0
        self._offered = p.step
        around = crewmates(p)
        if not around:
            return 0.0
        victim, witnesses = around[0], around[1:]
        key = (victim.index, frozenset(o.index for o in witnesses), frozenset(self.nearby(p, victim.index)))
        if key not in self._decided:
            self._decided[key] = self.acceptable(p, victim, witnesses)
        return 95.0 if self._decided[key] else 0.0

    def act(self, p, a):
        around = crewmates(p)
        if not around:
            return
        a.press("kill")
        near = self.nearby(p, around[0].index)
        self._pressed = (around[0].index, world(p, around[0]), len(around) == 1, near[0] if near else None)
        a.move_towards(around[0].dx, around[0].dy)

    def _confirm(self, p: Percept) -> None:
        """The kill happened: the button is on cooldown again."""
        if self._pressed is None:
            return
        victim, pos, clean, near = self._pressed
        gone = not p.others[victim if victim < p.index else victim - 1].visible
        if gone and not p.can("kill"):
            crime = self.bot.crime
            crime.pos, crime.step, crime.victim, crime.clean, crime.scapegoat, crime.left = pos, p.step, victim, clean, near, False
            crime.notice(pos)
            self.memory.dead.add(victim)
            self._pressed = None
            self._decided.clear()
        elif not p.can("kill"):
            self._pressed = None


class SelfReport(Goal):
    """Reports its own kill, at most once per match and only with a reason: someone is about to find it next to the body ("arrival"), or there is an innocent near to blame ("blame")."""

    name = "self-report"

    def reason(self, p: Percept) -> str | None:
        crime, reasons = self.bot.crime, self.bot.level.self_report
        if crime.reported or not crime.clean or not crime.recent(p.step, 8) or not p.alive or not p.can("report") or math.dist(p.pos, crime.pos) > 5.0:
            return None
        if "blame" in reasons and crime.scapegoat is not None:
            return "blame"
        if "arrival" in reasons and crewmates(p):
            return "arrival"
        return None

    def score(self, p):
        return 110.0 if self.reason(p) else 0.0

    def act(self, p, a):
        arrived = crewmates(p)
        if self.bot.crime.scapegoat is None and arrived:
            self.bot.crime.scapegoat = arrived[0].index
        self.bot.crime.reported = True
        a.press("report")


class Escape(Goal):
    """Leaves the body behind: by a vent if nobody is looking (and the level uses them), otherwise on foot, to a fake task far away.

    It remembers a body that goes out of sight, and runs from each one only once: otherwise it would turn back as soon as it does not see it, see it again and so on for ever."""

    name = "escape"
    PATIENCE = 15          # seconds after which it has done what it could

    def __init__(self, bot):
        super().__init__(bot)
        self._goal: Console | None = None
        self._hops = 0
        self._unreachable: set[Point] = set()
        self._since = 0

    def enter(self, p):
        self._since = p.step

    def leave(self):
        self._goal, self._hops = None, 0
        self._unreachable.clear()

    def _body(self, p: Percept) -> Point | None:
        crime = self.bot.crime
        if crime.pos is not None and not crime.left:
            return crime.pos
        others = [b for b in crime.bodies if all(math.dist(b, q) > SAME_BODY for q in crime.away)]
        return min(others, key=lambda q: math.dist(q, p.pos), default=None)      # somebody else's kill: being found next to it is just as bad

    def score(self, p):
        if not p.alive:
            return 0.0
        if p.me["in_vent"] > 0.5:
            return 100.0
        crime, fleeing = self.bot.crime, self.bot.goal is self
        for dx, dy in p.bodies:
            crime.notice((p.pos[0] + dx, p.pos[1] + dy))
        if crime.pos is not None and not crime.left and (math.dist(p.pos, crime.pos) >= FAR or not crime.recent(p.step, self.PATIENCE)):
            crime.got_away(crime.pos)                            # its next fake tasks are chosen far from the body
        body = self._body(p)
        if body is not None and fleeing and (math.dist(p.pos, body) >= FAR or p.step - self._since > self.PATIENCE * SECOND):
            crime.got_away(body)
            body, self._since = self._body(p), p.step            # and from the next one, if there is another near
        return 100.0 if body is not None and math.dist(p.pos, body) < (FAR if fleeing else TOO_CLOSE) else 0.0

    def act(self, p, a):
        if p.me["in_vent"] > 0.5:
            return self._inside(p, a)
        body = self._body(p)
        vent, d = self.plan.nearest_vent(p.pos)
        if self.bot.level.vents and vent is not None and d <= 6.0 and not crewmates(p) and self._hops == 0:
            if p.can("vent") and d <= 1.5:
                a.press("vent")
                return
            if d > 0.4 and self.bot.walker.to_point(p, self.plan.vents[vent]["pos"], a, radius=0.4) == "going":
                return
        state = self.bot.walker.to_console(p, self._goal, a) if self._goal is not None else None
        if state == "lost":
            self._unreachable.add(self._goal.pos)
        if state != "going":
            self._goal = self._hideout(p, body)
            if self._goal is not None:
                self.bot.walker.to_console(p, self._goal, a)

    def _hideout(self, p: Percept, body: Point | None) -> Console | None:
        """A console of its fake tasks away from the body, the nearest one to it; with none, any console."""
        fakes = [c for _, c in self.bot.tasks.route(p)] or [c for c in self.plan.consoles if c.room != "Hallway"]
        for places in (fakes, self.plan.consoles):
            far = [c for c in places if c.pos not in self._unreachable and (body is None or math.dist(c.pos, body) >= FAR)]
            if far:
                return min(far, key=lambda c: self.bot.distance(p, c.pos))
        return None

    def _inside(self, p: Percept, a: Act) -> None:
        """In the vents: move on to the one farthest from the body, wait until nobody is looking, and come out."""
        body = self._body(p)
        here, _ = self.plan.nearest_vent(p.pos)
        links = {d: self.plan.vents[here].get(d) for d in ("left", "center", "right")} if here is not None else {}
        ways = {d: self.plan.vents[k]["pos"] for d, k in links.items() if k in self.plan.vents}
        if ways and body is not None and self._hops < 3 and p.obs["action_mask"]["vent_to"].any():
            best = max(ways, key=lambda d: math.dist(ways[d], body))
            if math.dist(ways[best], body) > math.dist(p.pos, body) + 1.0 and p.obs["action_mask"]["vent_to"][_VENT_TO.index(best)]:
                self._hops += 1
                a.vent_to(best)
                return
        if not crewmates(p) or p.step % (10 * SECOND) == 0:
            self._hops = max(self._hops, 1)                     # it does not go back in
            a.press("vent")


class Hunt(Goal):
    """With the kill almost ready: go after whoever is most likely to be alone (or just the nearest one, at the lowest level), without sticking to them."""

    name = "hunt"
    TAIL = 3.0            # distance it keeps while the kill is not ready

    def __init__(self, bot):
        super().__init__(bot)
        self.prey: int | None = None

    def leave(self):
        self.prey = None

    def best(self, p: Percept) -> tuple[float, int] | None:
        """(how promising, who): alone counts most, then near and seen recently. The partner's company is left to the partner."""
        out = []
        for k in range(self.bot.layout.num_players):
            if k == self.bot.index or k in self.memory.teammates or k in self.memory.dead:
                continue
            s = self.memory.last_seen(k)
            if s is None or p.step - s.end > 20 * SECOND or s.company & self.memory.teammates:
                continue
            alone = not (s.company - self.memory.teammates) or not self.bot.level.stalks
            out.append(((20.0 if alone else 0.0) - 0.5 * math.dist(s.pos, p.pos) - 0.5 * (p.step - s.end) / SECOND + (3.0 if k == self.prey else 0.0), k))
        return max(out, default=None)

    def score(self, p):
        if not (self.bot.kills and p.alive) or p.cooldowns["kill"] > ALMOST_READY:
            return 0.0
        best = self.best(p)
        return 0.0 if best is None or best[0] <= 0.0 else 50.0

    def act(self, p, a):
        best = self.best(p)
        if best is None:
            return
        self.prey = best[1]
        s = self.memory.last_seen(self.prey)
        ready = p.cooldowns["kill"] <= 0.0
        if self.bot.walker.to_point(p, s.pos, a, radius=0.8 if ready else self.TAIL) == "there" and p.step - s.end > SECOND:
            self.memory.sightings[self.prey].clear()             # it is not there any more


class FakeTask(Goal):
    """Walks between the consoles of its fake task list and stands at each one for as long as the task would take."""

    name = "fake task"

    def __init__(self, bot):
        super().__init__(bot)
        self.goal: tuple | None = None
        self.arrived, self.until = 0, None
        self.visited: list[Point] = []

    def leave(self):
        self.goal = self.until = None

    def score(self, p):
        return 30.0 if p.alive else 0.0

    def _by_a_body(self, c: Console) -> bool:
        return any(math.dist(c.pos, b) < TOO_CLOSE for b in self.bot.crime.bodies)

    def _prowling(self, p: Percept) -> bool:
        return self.bot.level.prowls and self.bot.kills and p.cooldowns["kill"] <= ALMOST_READY

    def _beat(self, p: Percept) -> tuple | None:
        """The next console of its round of the ship: near, and in a room where it has not been for long."""
        been = {room: step for step, room in self.memory.own_rooms if step >= self.memory.round_start}       # the last time in each one
        here, body = self.memory.room_at(p.pos), self.bot.crime.pos if self.bot.crime.recent(p.step, 60) else None
        spots = [c for c in self.plan.consoles if c.room not in ("Hallway", here) and c.pos not in self.visited[-6:] and not self._by_a_body(c) and (body is None or math.dist(c.pos, body) >= FAR)]
        cost = {c.pos: self.bot.distance(p, c.pos) - min((p.step - been.get(c.room, -INF)) / SECOND, 60.0) for c in spots}       # a unit of walking for each second away
        best = min(spots, key=lambda c: cost[c.pos], default=None)
        return None if best is None or cost[best.pos] == INF else (best.types[0] if best.types else "", best)

    def _next(self, p: Percept) -> tuple | None:
        if self._prowling(p) and (beat := self._beat(p)) is not None:
            return beat
        spots = [(t.type, c) for t, c in self.bot.tasks.route(p)] or [(c.types[0], c) for c in self.plan.consoles if c.types and c.types[0] not in ("VentCleaning", "FixLights", "FixComms", "ResetReactor", "RestoreOxy")]
        spots = [x for x in spots if not self._by_a_body(x[1])] or spots
        if self.bot.crime.recent(p.step, 60):                    # not next to the body it left, nor past it
            body = self.bot.crime.pos
            spots = [x for x in spots if math.dist(x[1].pos, body) >= FAR] or spots
            spots = [x for x in spots if self.bot.distance(p, x[1].pos) < self.plan.walk(body, x[1].pos) + math.dist(p.pos, body) - 4.0] or spots
        fresh = [x for x in spots if x[1].pos not in self.visited]
        if not fresh:
            self.visited = self.visited[-1:]                     # it has "done" them all: around again
            fresh = [x for x in spots if x[1].pos not in self.visited] or spots
        return min(fresh, key=lambda x: self.bot.distance(p, x[1].pos), default=None)

    def act(self, p, a):
        if self.until is not None:
            if self.bot.kills and p.cooldowns["kill"] <= 0.0:    # it can kill and nobody is around: it moves on sooner, to come across someone
                self.until = min(self.until, self.arrived + (1 if self.bot.level.prowls else 3) * SECOND)
            if p.step >= self.until:
                self.visited.append(self.goal[1].pos)
                self.goal = self.until = None
            return
        if self.goal is None:
            self.goal = self._next(p)
            if self.goal is None:
                return
        state = self.bot.walker.to_console(p, self.goal[1], a)
        if state == "there":
            self.arrived, self.until = p.step, p.step + int((12 if self.goal[0] in LONG_TASKS else 7) * SECOND * self.bot.rng.uniform(0.9, 1.2))
        elif state == "lost":
            self.visited.append(self.goal[1].pos)
            self.goal = None


class GhostWatch(Goal):
    """A dead impostor has nothing to do on foot: it only goes on sabotaging (see `SabotagePlan`)."""

    name = "haunt"

    def score(self, p):
        return 0.0 if p.alive else 10.0

    def act(self, p, a):
        self.bot.walker.to_point(p, self.bot.meeting_point, a, radius=3.0)


class SabotagePlan:
    """Sabotages on the side, while it does something else, and always for a reason. It thinks about it once each time a sabotage becomes available or the situation changes, not at every step.

    hunt: lights out, when it is about to kill. lure: the reactor or the oxygen, whichever is farther from the body, right after a kill. isolate: shut the doors of the room where the victim is alone with it.
    slow: with the kill still far off, whatever keeps the crew from its tasks: the reactor and the oxygen make everyone walk, communications hide the task lists. The higher the level, the sooner."""

    def __init__(self, bot):
        self.bot = bot
        self.ready_since: int | None = None
        self.last: str | None = None         # the latest sabotage, so as not to repeat it
        self.ordered = -INF                  # when it asked for it

    def new_round(self) -> None:
        self.ready_since = None

    def choose(self, p: Percept) -> tuple[str, str] | None:
        """(sabotage, reason) to start now, or None."""
        systems = [k for k in ("lights", "comms", "reactor", "oxygen") if p.can_sabotage(k)]
        doors = [i for i in range(len(self.bot.plan.door_rooms)) if p.can_sabotage(f"door_{i}")]
        if not systems:
            self.ready_since = None
        elif self.ready_since is None:
            self.ready_since = p.step
        if not self.bot.sabotages or not (systems or doors):
            return None
        if p.sabotage["doors_closed"] or p.step - self.ordered < 2 * SECOND:      # with doors shut the game allows nothing but other doors; and the last order may not show yet
            return None
        reasons, crime, memory = self.bot.level.sabotages, self.bot.crime, self.bot.memory
        waited = p.step - self.ready_since if self.ready_since is not None else 0
        urgent = [k for k in ("reactor", "oxygen") if k in systems]
        if not p.alive:                                          # a ghost: keep the crew busy
            order = [k for k in ("reactor", "comms", "oxygen", "lights") if k in systems and k != self.last]
            return (order[int(self.bot.rng.integers(len(order)))], "haunt") if order and waited >= 3 * SECOND else None
        if "lure" in reasons and urgent and crime.recent(p.step, 10) and p.phase == "playing":
            far = max(urgent, key=lambda k: min((math.dist(c.pos, crime.pos) for c in self.bot.plan.repair_consoles(k)), default=0.0))
            return far, "lure"
        if self.bot.kills and p.cooldowns["kill"] <= ALMOST_READY:
            around = crewmates(p)
            if "isolate" in reasons and doors and len(around) == 1 and p.cooldowns["kill"] <= 0.0:
                room = memory.room_at(p.pos)
                if room in self.bot.plan.door_rooms and room == memory.room_at(world(p, around[0])) and self.bot.plan.door_rooms.index(room) in doors:
                    return f"door_{self.bot.plan.door_rooms.index(room)}", "isolate"
            if "hunt" in reasons and "lights" in systems and p.cooldowns["kill"] <= ALMOST_READY / 2 and (around or self.bot.current == "hunt"):
                return "lights", "hunt"
            return None                                          # it keeps the sabotage for the kill
        options = [k for k in ("comms", "reactor", "oxygen") if k in systems and k != self.last]
        if "slow" in reasons and options and waited >= 20 * self.bot.level.reaction:
            return options[int(self.bot.rng.integers(len(options)))], "slow"
        return None


_VENT_TO = ("none", "left", "center", "right")


def impostor_goals(bot) -> list[Goal]:
    """The goals of an impostor."""
    return [SelfReport(bot), Escape(bot), Kill(bot), Hunt(bot), FakeTask(bot), GhostWatch(bot)]


__all__ = ["Crime", "SabotagePlan", "impostor_goals", "INF"]
