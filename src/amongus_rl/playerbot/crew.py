"""The crewmate's goals, from the most to the least urgent: report a body, get away from a killer, repair, call the emergency button, stay with company, do tasks."""

from __future__ import annotations

import math

from ..botapi import Act, Percept
from .floorplan import INF, Console, Point
from .goals import Goal
from .levels import STEPS_PER_SECOND as SECOND
from .memory import world

URGENT = ("reactor", "oxygen")   # sabotages that end the match when their countdown runs out


class ReportBody(Goal):
    """A body in reach is reported at once; one in sight is walked to."""

    name = "report"
    PATIENCE = 15 * SECOND      # time it tries to get to a body in sight before it leaves it alone for as long

    def __init__(self, bot):
        super().__init__(bot)
        self.since: int | None = None
        self.blocked_until = 0

    def leave(self):
        self.since = None

    def score(self, p):
        if not p.alive:
            return 0.0
        if p.can("report"):
            return 110.0
        return 90.0 if p.bodies and p.step >= self.blocked_until else 0.0

    def act(self, p, a):
        if p.can("report"):
            a.press("report")
        elif p.bodies:
            self.since = p.step if self.since is None else self.since
            if p.step - self.since > self.PATIENCE:
                self.blocked_until, self.since = p.step + self.PATIENCE, None
                return
            dx, dy = min(p.bodies, key=lambda b: math.hypot(*b))
            self.bot.walker.to_point(p, (p.pos[0] + dx, p.pos[1] + dy), a, radius=1.0)


class Flee(Goal):
    """Someone it saw kill or use a vent is in sight (or was a moment ago): get away from them."""

    name = "flee"
    MEMORY = 3 * SECOND

    def __init__(self, bot):
        super().__init__(bot)
        self._refuge: Point | None = None

    def _threat(self) -> Point | None:
        seen = [s for s in (self.memory.last_seen(k) for k in self.memory.culprits()) if s is not None and self.memory.now - s.end <= self.MEMORY]
        return max(seen, key=lambda s: s.end).pos if seen else None

    def score(self, p):
        return 100.0 if p.alive and self._threat() is not None else 0.0

    def leave(self):
        self._refuge = None

    def act(self, p, a):
        threat = self._threat()
        if threat is None:
            return
        if self._refuge is None or self.bot.walker.to_point(p, self._refuge, a) != "going":
            self._refuge = self.bot.refuge_from(p, threat)
            if self._refuge is not None:
                self.bot.walker.to_point(p, self._refuge, a)


class Repair(Goal):
    """The reactor and the oxygen make everyone drop everything; lights and communications are for whoever is near, and for the others as time goes by."""

    name = "repair"
    AT = 1.6            # a player this close to a console is at it

    def __init__(self, bot):
        super().__init__(bot)
        self._reset()

    def _reset(self) -> None:
        self.kind: str | None = None
        self.since = 0
        self.target: Console | None = None
        self.pressed: int | None = None        # step at which it pressed `use` at the target
        self.done: set[Point] = set()          # oxygen: the consoles it has already done
        self.failed: dict[Point, int] = {}
        self.covered_until = 0                 # lights and communications: it saw someone at the console, and leaves it to them until then

    def leave(self):
        self.target = self.pressed = None

    def new_round(self):
        self._reset()

    def score(self, p):
        kind = p.sabotage["kind"] if p.sabotage["active"] else None
        if kind != self.kind:
            self._reset()
            self.kind, self.since = kind, p.step
        if not p.alive or kind is None or p.step - self.since < self.bot.level.reaction or not self.plan.repair_consoles(kind):
            return 0.0
        if self.pressed is not None:
            return 85.0                                                      # working at it: only a body or a killer interrupts
        if kind in URGENT:
            return 80.0
        spot = self.plan.repair_consoles(kind)[0]
        if self._others_at(p, spot):
            self.covered_until = p.step + 12 * SECOND                        # someone is already on it
        if p.step < self.covered_until:
            return 0.0
        return min(max(50.0 - self.bot.distance(p, spot.pos) + (p.step - self.since) / SECOND, 0.0), 79.0)

    def _others_at(self, p: Percept, c: Console) -> list[int]:
        return [o.index for o in p.others if o.visible and o.alive and math.dist(world(p, o), c.pos) <= self.AT]

    def _taken(self, p: Percept, c: Console) -> bool:
        """Someone else has this console (when two are at the same one, the lower player number stays)."""
        others = self._others_at(p, c)
        mine = math.dist(p.pos, c.pos) <= self.AT
        return bool(others) and not (mine and self.bot.index < min(others))

    def _choose(self, p: Percept) -> Console | None:
        consoles = self.plan.repair_consoles(self.kind)
        options = [c for c in consoles if c.pos not in self.done and self.failed.get(c.pos, -1) < p.step] or [c for c in consoles if c.pos not in self.done]
        # Two consoles: everyone goes to the nearer one, and who is as near to both goes by its player number.
        return min(options, key=lambda c: (100.0 if self._taken(p, c) else 0.0) + self.bot.distance(p, c.pos) + (0.0 if consoles.index(c) == self.bot.index % len(consoles) else 6.0), default=None)

    def act(self, p, a):
        if self.pressed is not None:
            if p.can("close") or p.step - self.pressed < SECOND or not p.can("use"):
                if p.step - self.pressed > 20 * SECOND and self.kind != "reactor":     # it is not working
                    self.failed[self.target.pos] = p.step + 10 * SECOND
                    self.target = self.pressed = None
                return                                                                 # busy at the console (a reactor console is held until the alarm stops)
            if self.kind == "oxygen":
                self.done.add(self.target.pos)
            self.target = self.pressed = None
        if self.target is None or (self._taken(p, self.target) and len(self.plan.repair_consoles(self.kind)) > 1 and not all(self._taken(p, c) for c in self.plan.repair_consoles(self.kind))):
            self.target = self._choose(p)
        if self.target is None:
            return
        near = math.dist(p.pos, self.target.pos) <= self.target.usable + 0.3
        if near and p.can("use"):
            a.press("use")
            self.pressed = p.step
            return
        if self.bot.walker.to_console(p, self.target, a) == "lost":
            self.failed[self.target.pos] = p.step + 10 * SECOND
            self.target = None


class CallMeeting(Goal):
    """It knows who an impostor is and has no body to report: the emergency button."""

    name = "button"

    def __init__(self, bot):
        super().__init__(bot)
        self.told: set[int] = set()        # whom it has already told a meeting about
        self.blocked_until = 0
        self.waiting: int | None = None

    def new_round(self):
        self.told |= set(self.memory.culprits())
        self.waiting = None

    def leave(self):
        self.waiting = None

    def score(self, p):
        news = set(self.memory.culprits()) - self.told
        return 70.0 if p.alive and self.plan.button and news and p.step >= self.blocked_until else 0.0

    def act(self, p, a):
        button = self.plan.button
        if math.dist(p.pos, button.pos) <= button.usable:
            if self.waiting is None:
                self.waiting = p.step
            if p.step - self.waiting > 10 * SECOND:        # used up, or blocked by the game: go on and come back later
                self.blocked_until, self.waiting = p.step + 60 * SECOND, None
                if p.can("close"):
                    a.press("close")
            elif p.can("use"):
                a.press("use")
            return
        if self.bot.walker.to_point(p, button.pos, a, radius=0.8 * button.usable) == "lost":
            self.blocked_until = p.step + 60 * SECOND


class SeekCompany(Goal):
    """Alone with someone suspicious: go where the others were."""

    name = "company"

    def score(self, p):
        seen = [o for o in p.others if o.visible and o.alive]
        if not p.alive or len(seen) != 1 or self.memory.suspicion(seen[0].index) < 3.0:
            return 0.0
        return 45.0

    def act(self, p, a):
        near = [o.index for o in p.others if o.visible]
        stays = [s for k in self.memory.sightings if k not in near and k not in self.memory.dead and (s := self.memory.last_seen(k)) is not None]
        goal = max(stays, key=lambda s: s.end).pos if stays else self.bot.meeting_point
        self.bot.walker.to_point(p, goal, a, radius=1.5)


class DoTasks(Goal):
    """Its own tasks, in the order with the shortest total walk. A ghost goes on with them, flying."""

    name = "task"
    TIMEOUT = 25 * SECOND     # longer than any task takes with assistance

    def __init__(self, bot):
        super().__init__(bot)
        self.target: tuple | None = None                # (task, console)
        self.working: tuple[int, float] | None = None   # (step it pressed `use`, progress it had then)
        self.tries = 0

    def leave(self):
        self.target = self.working = None

    def score(self, p):
        return 30.0 if any(not t.done for t in self.bot.tasks.tasks) and self.bot.tasks.route(p) else 0.0

    def act(self, p, a):
        if self.working is not None and self._still_working(p, a):
            return
        route = self.bot.tasks.route(p)
        if not route:
            return
        self.target = route[0]
        task, console = self.target
        if math.dist(p.pos, console.pos) <= console.usable + 0.3 and p.can("use"):
            a.press("use")
            self.working, self.tries = (p.step, task.progress), 0
            return
        state = self.bot.walker.to_console(p, console, a)
        if state == "lost" or (state == "there" and not p.can("use")):     # not this console
            self.bot.tasks.forget(console)

    def _still_working(self, p: Percept, a: Act) -> bool:
        """It stays at the console until the task advances."""
        since, before = self.working
        task, console = self.target
        now = self.bot.tasks.find(task)
        waited = p.step - since
        if now is None or now.done or now.progress > before + 1e-6:
            self.working = None
            return False
        if waited > self.TIMEOUT:
            self.bot.tasks.forget(console)
            self.working = None
            return False
        if p.can("use") and not p.can("close") and waited >= 3 * SECOND and waited % SECOND == 0 and self.tries < 3:     # the press did not take (the list can be 2 s late, so not before)
            self.tries += 1
            a.press("use")
        return True


class Wander(Goal):
    """Its tasks are done: it stays where the others are, because alone it is easy prey. Until it sees someone (or always, at the lowest level) it walks from room to room.

    After a while with nothing happening it goes and looks in another room: if everybody waited together, nobody would ever find a body."""

    name = "wander"
    LOOK_AGAIN = 5 * SECOND
    PATIENCE = 60 * SECOND

    def __init__(self, bot):
        super().__init__(bot)
        self.goal: Console | None = None
        self.looked = -INF
        self.waiting: int | None = None     # step since which it has been standing with the others
        self.patrolling = False             # on its way to look in another room

    def leave(self):
        self.goal, self.looked, self.waiting, self.patrolling = None, -INF, None, False

    def score(self, p):
        return 5.0

    def _company(self, p: Percept) -> Console | None:
        """The console next to where most of the people it has no reason to suspect were seen a moment ago."""
        seen = [s.pos for k in self.memory.sightings if k not in self.memory.dead and (s := self.memory.last_seen(k)) is not None and p.step - s.end <= 30 * SECOND and self.memory.suspicion(k) < 2.0]
        if not seen:
            return None
        spot = max(seen, key=lambda q: (sum(math.dist(q, r) <= 4.0 for r in seen), -math.dist(q, p.pos)))
        return min(self._places(p), key=lambda c: math.dist(c.pos, spot), default=None)

    def _places(self, p: Percept) -> list[Console]:
        return [c for c in self.plan.consoles if c.room != "Hallway" and self.bot.distance(p, c.pos) < INF]

    def act(self, p, a):
        company = p.alive and self.bot.level.company
        if company and not self.patrolling and p.step - self.looked >= self.LOOK_AGAIN:
            self.looked = p.step
            self.goal = self._company(p) or self.goal
        state = self.bot.walker.to_console(p, self.goal, a) if self.goal is not None else "lost"
        if state == "going":
            return
        self.patrolling, places = False, self._places(p)
        if state == "there" and company and any(o.visible and o.alive for o in p.others):
            self.waiting = p.step if self.waiting is None else self.waiting
            if p.step - self.waiting < self.PATIENCE:
                return
            here = self.memory.room_at(p.pos)
            self.waiting, self.patrolling = None, True
            places = [c for c in places if c.room != here] or places
        self.goal = places[int(self.bot.rng.integers(len(places)))] if places else None


def crew_goals(bot) -> list[Goal]:
    """The goals of a crewmate."""
    return [ReportBody(bot), Flee(bot), Repair(bot), CallMeeting(bot), SeekCompany(bot), DoTasks(bot), Wander(bot)]
