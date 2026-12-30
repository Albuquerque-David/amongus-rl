"""PlayerBot: memory, the goals of each role and the meeting, one behaviour per test, on a small made-up ship seen through the environment's real observation code."""

import dataclasses
import math

import numpy as np
import pytest

from amongus_rl import amongus_v1, protocol
from amongus_rl.botapi import BOT_REGISTRY, Act, make_bot
from amongus_rl.layout import DEFAULT_MAP_VIEW
from amongus_rl.localmap import LocalMap
from amongus_rl.mapgeo import MapGeometry
from amongus_rl.playerbot import LEVELS, PlayerBot
from amongus_rl.playerbot.floorplan import FloorPlan, floor_plan, spoken
from amongus_rl.playerbot.meeting import Heard, read_message

SPEED = 0.4167   # units per step, as in the game


def console(room, x, y, *types, cid=0):
    return {"id": cid, "room": room, "usable_distance": 1.0, "only_from_below": False, "check_walls": False, "pos": [x, y], "task_types": list(types)}


def ship() -> MapGeometry:
    """Three rooms in a row, 10 x 10 each, joined by corridors 2 units wide: Cafeteria (x 1-11), Storage (15-25), Electrical (29-39)."""
    res = 0.1
    walk = np.zeros((120, 400), bool)
    for x0 in (1, 15, 29):
        walk[10:110, x0 * 10:(x0 + 10) * 10] = True
    walk[50:70, 100:300] = True
    rooms = np.full(walk.shape, -1, np.int16)
    for k, x0 in enumerate((1, 15, 29)):
        rooms[10:110, x0 * 10:(x0 + 10) * 10] = k
    meta = {
        "ghost_bounds": {"min": [0.0, 0.0], "max": [40.0, 12.0]},
        "consoles": [console("Cafeteria", 2, 2, "SwipeCard"), console("Cafeteria", 10, 10, "PrimeShields"), console("Storage", 16, 2, "FuelEngines"), console("Storage", 24, 10, "InspectSample"),
                     console("Storage", 16, 10), console("Storage", 24, 2), console("Electrical", 38, 2, "FixLights"), console("Electrical", 38, 10, "CalibrateDistributor"),
                     console("Cafeteria", 6, 10, "ResetReactor", cid=0), console("Electrical", 34, 10, "ResetReactor", cid=1), console("Storage", 20, 10, "FixComms"),
                     console("Cafeteria", 2, 10, "RestoreOxy", cid=0), console("Electrical", 30, 2, "RestoreOxy", cid=1)],
        "vents": [{"id": 0, "pos": [31.0, 9.0], "left": 1, "center": None, "right": None}, {"id": 1, "pos": [3.0, 5.0], "left": None, "center": None, "right": 0}],
        "system_consoles": [{"name": "EmergencyConsole", "pos": [6.0, 6.0], "usable_distance": 1.75}],
        "doors": [{"id": 0, "room": "Storage", "pos": [15.0, 6.0]}, {"id": 0, "room": "Storage", "pos": [25.0, 6.0]}, {"id": 0, "room": "Electrical", "pos": [29.0, 6.0]}],
    }
    return MapGeometry("Ship", walk, (0.0, 0.0), res, room_id=rooms, rooms=["Cafeteria", "Storage", "Electrical"], walls=~walk, shadow=~walk, meta=meta)


GEO = ship()


class Scene:
    """A match posed by hand: the bot plays player `me`; the test moves the others and says what the game offers."""

    def __init__(self, level="normal", me=0, impostors=(1,), n=5, spots=None, tasks=(), seed=0, radius=8.0, **kw):
        self.env = amongus_v1.parallel_env(num_players=n, max_cycles=100_000, vision_radius=radius)
        self.env.reset(seed=0)
        self.env._localmap = LocalMap(GEO, DEFAULT_MAP_VIEW, radius)
        self.env.map_size = 40.0
        self.state, self.me = self.env._state, me
        self.players = self.state["players"]
        for i, p in enumerate(self.players):
            p.update(role="impostor" if i in impostors else "crew", role_type="Impostor" if i in impostors else "Crewmate", alive=True, tasks_done=0, tasks_total=0 if i in impostors else len(tasks),
                     pos=[33.0 + i, 3.0 + i], cooldowns={"kill": 0.0, "ability": 0.0, "ability2": 0.0, "sabotage": 0.0}, cooldown_full={"kill": 45.0, "ability": 0.0, "ability2": 0.0, "sabotage": 30.0})
        for i, at in (spots or {}).items():
            self.players[i]["pos"] = list(at)
        self.state.update(body_positions=[], phase="playing", meeting=None)
        self.sabotage(None)
        self.tasks = [{"player": f"player_{me}", "id": k, "type": t, "room": r, "step": 0, "max_step": 1, "locations": [[x, y]]} for k, (t, r, x, y) in enumerate(tasks)]
        self.offers: dict = {}
        self.bot = make_bot("player", self.env.layout, seed=seed, index=me, skill=level, **kw)
        self.bot.bind(geometry=GEO, map_size=40.0)
        self.busy = 0
        self.chat: list = []
        self.actions: list = []

    # ---- the world
    def sabotage(self, kind, doors=()):
        self.state["sabotage_info"] = {"active": kind is not None, "kind": kind, "countdown": -1.0, "timer": 0.0, "timer_full": 30.0, "doors_closed": list(doors), "doors": [], "by": -1}

    def kill(self, victim, killer=None):
        """`victim` dies where it stands; the killer, if given, jumps there as in the game."""
        self.players[victim]["alive"] = False
        self.state["body_positions"].append(list(self.players[victim]["pos"]))
        if killer is not None:
            self.players[killer]["pos"] = list(self.players[victim]["pos"])

    def say(self, who, text):
        self.chat.append({"from": f"player_{who}", "text": text, "tick": self.state["tick"]})

    def meeting(self, reporter=-1, state="NotVoted"):
        self.state.update(phase="meeting", body_positions=[])
        self.state["meeting"] = {"active": True, "state": state, "reporter": reporter, "body": -1, "anonymous": True,
                                 "players": [{"id": i, "dead": not p["alive"], "voted": False} for i, p in enumerate(self.players)], "results": None}

    def resume(self):
        self.state.update(phase="playing", meeting=None)

    # ---- one step
    def step(self, n=1, until=None):
        """Lets the bot act `n` times (or until the condition holds) and carries out what it does; returns the last action."""
        a = None
        for _ in range(n):
            me = self.players[self.me]
            in_meeting = self.state["phase"] == "meeting"
            at = [t for t in self.tasks if t["step"] < t["max_step"] and math.dist(me["pos"], t["locations"][0]) <= 1.0]
            can = {k: False for k in protocol.BUTTONS} | {"mouse": False, "chat": in_meeting, "targets": [], "skip": in_meeting, "sabotages": [], "vent_to": [], "spirit": False}
            can["use"] = bool(at) and not self.busy and me["role"] == "crew" and not in_meeting
            if in_meeting and me["alive"]:
                can["targets"] = [p["id"] for p in self.players if p["alive"]]
            can.update({k: v(self) if callable(v) else v for k, v in self.offers.items()})
            me["can"] = can
            done = sum(t["step"] >= t["max_step"] for t in self.tasks)
            me["tasks_done"] = done
            self.env._tasks_cache = (self.state["tick"], tuple(int(p["tasks_done"]) for p in self.players), self.tasks)
            obs = self.env._observe(me["id"])
            a = self.bot.act(obs, {"chat": self.chat, "names": [f"P{i}" for i in range(len(self.players))]})
            self.chat = []
            self.actions.append(a)
            self.state["tick"] += 1
            if self.busy:
                self.busy -= 1
                if not self.busy:
                    self.working["step"] = self.working["max_step"]
            elif self.pressed("use", a) and at:
                self.busy, self.working = 36, at[0]
            elif a["move"] and not in_meeting:
                ang = (a["move"] - 1) * math.pi / 4
                for _ in range(5):
                    dx, dy = math.sin(ang) * SPEED / 5, math.cos(ang) * SPEED / 5
                    x, y = me["pos"]
                    me["pos"] = list(next((q for q in ((x + dx, y + dy), (x + dx, y), (x, y + dy)) if not me["alive"] or GEO.is_walkable(*q)), (x, y)))
            if until is not None and until(self):
                return a
        assert until is None, f"it did not happen in {n} steps\n{self.bot.explain()}"
        return a

    @staticmethod
    def pressed(button, a):
        return bool(a["buttons"][protocol.BUTTONS.index(button)])

    def presses(self, button):
        return sum(self.pressed(button, a) for a in self.actions)

    @property
    def said(self):
        return [a["chat"] for a in self.actions if a["chat"]]

    @property
    def votes(self):
        """The votes cast: a player number, or None for skip."""
        n = len(self.players)
        return [None if a["target"] == n + 1 else a["target"] - 1 for a in self.actions if a["target"]]

    @property
    def sabotages(self):
        return [protocol.SABOTAGES[a["sabotage"]] for a in self.actions if a["sabotage"]]

    def pos(self, i=None):
        return tuple(self.players[self.me if i is None else i]["pos"])

    def facts(self, about=None):
        return sorted((f.kind, f.suspect) for f in self.bot.memory.facts.values() if about is None or f.suspect == about)


CAF, STO, ELE = (6.0, 4.0), (20.0, 5.0), (34.0, 5.0)


# ---------------------------------------------------------------- the floor plan
def test_floor_plan_knows_rooms_consoles_and_the_shortest_tour():
    plan = floor_plan(GEO)
    assert plan is floor_plan(GEO) and isinstance(plan, FloorPlan)
    assert plan.room_at(CAF) == "Cafeteria" and plan.room_at((12.5, 6.0)) is None
    assert plan.rooms_named_in("I was in storage, then Electrical") == ["Storage", "Electrical"]
    assert spoken("UpperEngine") == "Upper Engine" and spoken("LifeSupp") == "O2"
    assert [c.pos for c in plan.task_consoles("InspectSample", "Storage")] == [(24.0, 10.0)]
    assert [c.pos for c in plan.task_consoles("EmptyGarbage", "Storage")] == [(16.0, 10.0), (24.0, 2.0)]       # the map does not name the console of this task
    # From the middle room, a little closer to the left end: always going to the nearest walks back over the whole ship; the shortest tour starts with the short side.
    stops = [(38.0, 10.0), (24.0, 10.0), (2.0, 2.0)]
    order = plan.shortest_tour((19.0, 6.0), stops)
    assert order == [2, 1, 0]


# ---------------------------------------------------------------- memory
def test_a_kill_in_sight_is_noted_once_however_long_it_looks():
    s = Scene(spots={0: (17, 5), 1: (21, 5), 2: (22, 5), 3: ELE, 4: ELE})
    s.offers = {"use": False}
    s.step(4)
    s.kill(2, killer=1)
    s.bot.kills = False
    s.step(5)
    assert s.facts() == [("saw_kill", 1)] and s.bot.memory.suspicion(1) == 10.0
    before = s.bot.memory.suspicion(1)
    s.players[0]["pos"] = [17, 5]
    s.step(5)
    assert s.bot.memory.suspicion(1) == before and s.bot.memory.culprits() == [1]


def test_a_body_that_shows_up_a_few_steps_after_the_victim_vanished_is_still_a_kill_and_not_a_vent():
    s = Scene(spots={0: (31, 5), 1: (31, 8), 2: (31, 9), 3: CAF, 4: CAF})        # right on a vent
    s.step(4)
    s.players[0]["pos"] = [31, 5]
    s.players[2]["alive"] = False
    s.players[1]["pos"] = [31.0, 9.0]
    s.step(2)
    s.state["body_positions"].append([31.0, 9.0])
    s.step(8)
    assert s.facts() == [("saw_kill", 1)]


def test_someone_who_vanishes_at_a_vent_in_plain_sight_used_it():
    s = Scene(spots={0: (33, 5), 1: (31, 9), 2: CAF, 3: CAF, 4: CAF})
    s.step(3)
    s.players[1]["in_vent"] = True
    s.players[0]["pos"] = [33, 5]
    s.step(12)
    assert s.facts() == [("saw_vent", 1)]
    assert Scene(engineers=True).bot.memory.engineers                      # with Engineers in the room it proves nothing:
    s = Scene(spots={0: (33, 5), 1: (31, 9), 2: CAF, 3: CAF, 4: CAF}, engineers=True)
    s.step(3)
    s.players[1]["in_vent"] = True
    s.step(12)
    assert s.facts() == [("vent_hint", 1)] and s.bot.memory.culprits() == []


def test_someone_who_walks_out_of_sight_near_a_vent_did_not_use_it():
    """Player 1 walks past the vent of the Cafeteria, on the edge of what the bot sees, in and out of its light."""
    for x in np.arange(7.2, 8.6, 0.1):
        s = Scene(spots={0: (x, 5.0), 1: (3.6, 5.0), 2: ELE, 3: ELE, 4: ELE}, radius=5.0)
        for k in range(40):
            s.players[0]["pos"] = [x, 5.0]
            s.players[1]["pos"] = [3.0 + 0.8 * math.sin(k / 2), 5.0]
            s.step()
        assert s.facts() == [], x


def test_next_to_a_body_when_it_is_found_is_a_clue_but_not_for_company():
    s = Scene(spots={0: (17, 6), 1: (22, 4), 2: (23, 4), 3: (17, 5), 4: ELE}, radius=3.0)
    s.players[2]["alive"] = False
    s.state["body_positions"].append([23.0, 4.0])
    for x in np.arange(17, 21.5, 0.2):
        s.players[0]["pos"], s.players[3]["pos"] = [x, 5.0], [x, 5.5]       # player 3 comes along with the bot
        s.step()
    assert s.facts() == [("near_body", 1)]


def test_it_forgets_at_the_pace_of_its_level():
    for level, remembers in (("easy", False), ("normal", True), ("hard", True)):
        s = Scene(level, spots={0: (17, 5), 1: (21, 5), 2: CAF, 3: CAF, 4: CAF})
        s.bot.memory.now = 1
        s.bot.memory.add(1, "near_body", 2)
        s.bot.memory.now = 1 + 200                                          # 33 s
        assert (s.bot.memory.suspicion(1) > 0) is remembers, level


def test_ghosts_and_meetings_teach_nothing_about_where_people_were():
    s = Scene(spots={0: (17, 5), 1: (18, 5)})
    s.players[0]["alive"] = False
    s.step(5)
    assert not s.bot.memory.sightings
    s = Scene(spots={0: (17, 5), 1: (18, 5)})
    s.meeting()
    s.step(5)
    assert not s.bot.memory.sightings


# ---------------------------------------------------------------- crewmate
def test_it_reports_a_body_in_reach_and_walks_to_one_in_sight():
    s = Scene(spots={0: (17, 5), 1: CAF, 2: (22, 5), 3: ELE, 4: ELE}, tasks=[("SwipeCard", "Cafeteria", 2, 2)])
    s.kill(2)
    s.offers = {"report": lambda s: math.dist(s.pos(), (22, 5)) <= 2.0}
    s.step(40, until=lambda s: s.presses("report") > 0)
    assert math.dist(s.pos(), (22, 5)) <= 2.5


def test_it_does_its_tasks_one_after_the_other_and_stands_still_while_working():
    s = Scene(spots={0: STO, 1: CAF}, tasks=[("CalibrateDistributor", "Electrical", 38, 10), ("InspectSample", "Storage", 24, 10), ("SwipeCard", "Cafeteria", 2, 2)])
    s.step(500, until=lambda s: all(t["step"] for t in s.tasks))
    assert s.presses("use") == 3, "one press per task"
    working = 0
    for a in s.actions:
        working = 36 if s.pressed("use", a) else max(working - 1, 0)
        assert not (working and a["move"]), "it walked away from the console in the middle of a task"


def test_it_finds_the_console_of_a_task_the_map_does_not_name_by_its_icon():
    s = Scene(spots={0: (16, 9), 1: CAF}, tasks=[("EmptyGarbage", "Storage", 24, 2)])       # the other unnamed console of the room is next to it
    s.step(200, until=lambda s: s.tasks[0]["step"] == 1)
    assert s.presses("use") == 1


def test_it_goes_on_with_the_tasks_it_remembers_while_communications_are_down():
    s = Scene(spots={0: STO, 1: CAF, 2: (20, 9.5)}, tasks=[("SwipeCard", "Cafeteria", 2, 2)])    # player 2 is already at the repair console
    s.step(3)
    s.sabotage("comms")
    assert not s.env._observe("player_0")["tasks"].any()
    s.step(200, until=lambda s: math.dist(s.pos(), (2, 2)) <= 1.0)


def test_the_reactor_makes_it_drop_its_task_and_two_crewmates_take_one_console_each():
    s = Scene(spots={0: (15.5, 6), 1: CAF, 2: (6, 9.5), 3: CAF}, tasks=[("FuelEngines", "Storage", 16, 2)])
    s.step(3)
    assert s.bot.current == "task"
    s.sabotage("reactor")
    s.offers = {"use": lambda s: s.bot.goal.__class__.__name__ == "Repair" and min(math.dist(s.pos(), c) for c in ((6, 10), (34, 10))) <= 1.0}
    s.step(300, until=lambda s: s.presses("use") > 0)
    assert math.dist(s.pos(), (34, 10)) <= 1.3, "player 2 was already at the nearer console"


def test_lights_are_repaired_by_whoever_is_near():
    for start, goes in ((ELE, True), (CAF, False)):
        s = Scene(spots={0: start, 1: STO, 2: STO, 3: STO, 4: STO}, tasks=[("SwipeCard", "Cafeteria", 2, 2), ("CalibrateDistributor", "Electrical", 38, 10)])
        s.sabotage("lights")
        s.step(12)
        assert (s.bot.current == "repair") is goes, start


def test_it_runs_from_a_killer_and_then_calls_a_meeting():
    s = Scene(spots={0: (18, 5), 1: (22, 5), 2: (23, 5), 3: ELE, 4: ELE}, tasks=[("CalibrateDistributor", "Electrical", 38, 10)])
    s.step(4)
    s.players[0]["pos"] = [18, 5]
    s.kill(2, killer=1)
    s.step(1)
    s.state["body_positions"].clear()                                      # out of its reach: nothing to report
    start = math.dist(s.pos(), s.pos(1))
    s.step(12)
    assert s.bot.current == "flee" and math.dist(s.pos(), s.pos(1)) > start
    s.offers = {"use": lambda s: math.dist(s.pos(), (6, 6)) <= 1.75}
    s.step(200, until=lambda s: s.presses("use") > 0)
    assert math.dist(s.pos(), (6, 6)) <= 1.75 and s.bot.current == "button"
    s.step(150)                                                            # nothing happens: the game has the button blocked
    assert s.bot.current != "button", "it stays at a button that does not work"


def test_a_ghost_flies_to_its_tasks_and_neither_reports_nor_repairs():
    s = Scene(spots={0: (5, 10), 1: CAF}, tasks=[("CalibrateDistributor", "Electrical", 38, 10)])
    s.players[0]["alive"] = False
    s.state["body_positions"].append([5.0, 9.0])
    s.sabotage("reactor")
    s.step(120, until=lambda s: s.tasks[0]["step"] == 1)
    assert s.presses("report") == 0 and len(s.actions) < 33 / SPEED + 45      # straight through the walls


# ---------------------------------------------------------------- impostor
def alone(level="normal", **kw):
    """The bot is the impostor (player 1), alone with player 2 in Storage; the others are far away."""
    spots = {0: CAF, 1: (18, 5), 2: (19, 5), 3: CAF, 4: ELE} | kw.pop("spots", {})
    s = Scene(level, me=1, spots=spots, **kw)
    s.offers = {"kill": lambda s: s.players[1]["cooldowns"]["kill"] <= 0 and any(p["alive"] and p["role"] == "crew" and math.dist(p["pos"], s.pos()) <= 1.8 for p in s.players)}
    return s


@pytest.mark.parametrize("level", ["easy", "normal", "hard"])
def test_it_kills_a_victim_that_is_alone_with_it(level):
    s = alone(level)
    s.step(15, until=lambda s: s.presses("kill") > 0)


@pytest.mark.parametrize("level", ["normal", "hard"])
def test_it_never_kills_in_front_of_a_witness(level):
    """The old bot rolled a die at every step, so its patience lasted 0.8 s on average."""
    s = alone(level, spots={3: (21, 6)})
    for _ in range(300):
        s.players[1]["pos"] = [18, 5]
        s.step()
    assert s.presses("kill") == 0


def test_easy_decides_once_about_a_witness_and_not_at_every_step():
    killed = 0
    for seed in range(40):
        s = alone("easy", spots={3: (21, 6)}, seed=seed)
        for _ in range(60):
            s.players[1]["pos"] = [18, 5]
            s.step()
        killed += s.presses("kill") > 0
    assert 5 <= killed <= 24, f"it accepts a witness about a third of the times, not {killed} of 40"


def test_a_kill_that_wins_the_match_needs_no_privacy():
    s = alone("hard", spots={3: (21, 6)})
    s.bot.memory.dead |= {0, 4}
    s.step(10, until=lambda s: s.presses("kill") > 0)


def test_a_peaceful_impostor_only_pretends():
    s = alone("hard", kills=False, sabotages=False)
    s.offers["sabotages"] = ["lights", "comms", "reactor", "oxygen", "door_0"]
    s.step(200)
    assert s.presses("kill") == 0 and not s.sabotages and {name for _, name, _ in s.bot.log} == {"fake task"}


def commit(s):
    """The bot kills player 2 and the game goes on."""
    s.step(15, until=lambda s: s.presses("kill") > 0)
    s.kill(2, killer=1)
    s.players[1]["cooldowns"]["kill"] = 45.0


def test_after_a_kill_it_gets_away_from_the_body_and_does_not_come_back():
    s = alone("normal", spots={0: ELE, 3: ELE})
    commit(s)
    body = s.pos(2)
    s.step(80, until=lambda s: math.dist(s.pos(), body) >= 10.0)
    for _ in range(200):
        s.step()
        assert math.dist(s.pos(), body) >= 5.0
    changes = [name for _, name, _ in s.bot.log]
    assert changes.count("escape") == 1, changes


def test_it_leaves_by_a_vent_only_if_the_level_does_and_nobody_is_looking():
    for level, spots, vents in (("normal", {}, True), ("easy", {}, False)):
        s = alone(level, spots={1: (32, 8), 2: (33, 8), 4: CAF} | spots)
        s.offers["vent"] = lambda s: math.dist(s.pos(), (31, 9)) <= 1.2
        commit(s)
        s.step(40)
        assert (s.presses("vent") > 0) is vents, level


def test_it_pretends_to_do_tasks_for_as_long_as_they_take():
    s = Scene(me=1, spots={1: (17, 5), 0: CAF, 2: CAF, 3: CAF, 4: CAF}, tasks=[("FuelEngines", "Storage", 16, 2), ("InspectSample", "Storage", 24, 10)])
    s.players[1]["cooldowns"]["kill"] = 45.0
    still, longest = 0, []
    for _ in range(400):
        a = s.step()
        if a["move"]:
            longest += [still] if still > 12 else []
            still = 0
        else:
            still += 1
    assert longest and all(60 <= n <= 95 for n in longest), longest             # these are 12 s tasks
    assert s.presses("use") == 0


def test_it_hunts_someone_who_is_alone_and_keeps_its_distance_until_it_can_kill():
    s = alone("normal", spots={1: (16, 5), 2: (23, 5)})
    s.players[1]["cooldowns"]["kill"] = 5.0                                      # almost ready
    s.step(60)
    assert s.bot.current == "hunt" and 2.0 <= math.dist(s.pos(), s.pos(2)) <= 4.0
    s.players[1]["cooldowns"]["kill"] = 0.0
    s.step(30, until=lambda s: s.presses("kill") > 0)


def test_it_leaves_the_partners_prey_to_the_partner():
    s = alone("normal", impostors=(1, 3), spots={1: (16, 5), 2: (23, 5), 3: (22, 5)})
    s.step(12)
    assert s.bot.current != "hunt" and s.bot.memory.teammates == {3}


def test_it_reports_its_own_kill_only_with_a_reason_and_once():
    def run(level, visitor):
        s = alone(level)
        commit(s)
        s.offers["report"] = True
        if visitor:
            s.step(3)
            s.players[0]["pos"] = [18.0, 7.0]                                    # someone walks in on it next to the body
        s.step(6)
        return s

    assert run("normal", True).presses("report") > 0 and run("hard", True).presses("report") > 0
    assert run("normal", False).presses("report") == 0 and run("easy", True).presses("report") == 0
    s = run("normal", True)
    assert s.bot.crime.reported and s.bot.crime.scapegoat == 0
    s.bot.crime.step, before = s.bot.memory.now, s.presses("report")
    s.step(6)
    assert s.presses("report") == before, "once per match"


def test_it_sabotages_for_a_reason_and_not_always_the_lights():
    """The old bot only ever cut the lights."""
    everything = ["lights", "comms", "reactor", "oxygen", "door_0", "door_1"]
    s = alone("normal", spots={2: (23, 5)})
    s.offers["sabotages"] = everything
    s.step(4)
    assert s.sabotages[:1] == ["lights"] and s.bot.sabotage_log[0][2] == "hunt"       # about to kill
    s = alone("normal")
    commit(s)
    s.offers["sabotages"] = everything
    s.step(8)
    assert s.sabotages[:1] == ["reactor"] or s.sabotages[:1] == ["oxygen"]            # pulls the crew away from the body
    assert s.bot.sabotage_log[0][2] == "lure"
    s = alone("hard", spots={1: (17, 5), 2: (23, 5)})
    s.offers["sabotages"] = everything
    s.step(4)
    assert s.sabotages == ["door_0"] and s.bot.sabotage_log[0][2] == "isolate"        # shuts itself in with the victim, and asks for it once
    s.state["sabotage_info"] = {"active": False, "doors_closed": [0]}
    s.step(20)
    assert s.sabotages == ["door_0"]                                                  # nothing else while the doors are shut: the game would ignore it
    s = alone("hard", spots={1: (17, 5), 2: (23, 5)})
    s.offers["sabotages"] = ["door_0", "door_1"]                                      # in the cooldown of the other sabotages the game still shuts doors
    s.step(4)
    assert s.sabotages == ["door_0"]
    kinds = set()
    for seed in range(12):
        s = Scene("normal", me=1, spots={1: (17, 5), 0: CAF, 2: CAF, 3: CAF, 4: CAF}, seed=seed)
        s.players[1]["cooldowns"]["kill"] = 45.0
        s.offers["sabotages"] = everything
        s.step(80)
        kinds |= set(s.sabotages)
    assert kinds == {"comms", "reactor", "oxygen"}                                    # with the kill far off, it slows the crew down


def test_a_dead_impostor_goes_on_sabotaging():
    s = alone("normal")
    s.players[1]["alive"] = False
    s.offers["sabotages"] = ["lights", "reactor"]
    s.step(40)
    assert s.sabotages


# ---------------------------------------------------------------- meeting
def test_it_votes_for_the_killer_it_saw_and_never_suspects_whoever_reported():
    """The old bot added a bit of suspicion on the reporter at every step of the meeting and ended up voting for them."""
    for level in LEVELS:
        s = Scene(level, spots={0: (17, 5), 1: (21, 5), 2: (22, 5), 3: ELE, 4: ELE})
        s.step(4)
        s.players[0]["pos"] = [17, 5]
        s.kill(2, killer=1)
        s.step(2)
        s.meeting(reporter=3)
        s.step(200)
        assert s.bot.memory.suspicion(3) == 0.0 and s.votes == [1], level
        assert any("P1" in t and "kill P2" in t for t in s.said), s.said


def test_it_skips_when_it_knows_nothing():
    for level in LEVELS:
        s = Scene(level, spots={0: CAF, 1: ELE, 2: ELE, 3: ELE, 4: ELE})
        s.step(3)
        s.players[2]["alive"] = False
        s.meeting(reporter=3)
        s.step(200)
        assert s.votes == [None], level


def test_it_listens_before_it_votes():
    s = Scene("normal", spots={0: CAF, 1: ELE, 2: ELE, 3: ELE, 4: ELE})
    s.step(3)
    s.players[2]["alive"] = False
    s.meeting(reporter=3)
    s.step(30)
    assert not s.votes
    s.say(3, "I saw P1 kill P2 in Electrical")
    s.step(60)
    assert s.votes == [1] and s.facts() == [("witness_says", 1)]


def test_what_is_said_twice_counts_once():
    s = Scene("normal", spots={0: CAF, 1: ELE, 2: ELE, 3: ELE, 4: ELE})
    s.meeting()
    for _ in range(20):
        s.say(3, "I think P1 is suspicious")
        s.step()
    assert s.bot.memory.suspicion(1) == 0.5


def test_only_the_heaviest_thing_each_speaker_says_counts_and_a_sighting_weighs_more_than_an_opinion():
    s = Scene("normal", spots={0: CAF, 1: ELE, 2: ELE, 3: ELE, 4: ELE})
    s.players[2]["alive"] = False
    s.meeting()
    said = []
    for speaker, text in ((3, "I think P1 is suspicious"), (3, "I last saw P2 with P1 in Electrical"), (3, "P1 sus"), (4, "I saw P1 near the body"), (4, "I saw P1 kill P2")):
        s.say(speaker, text)
        s.step()
        said.append(s.bot.memory.suspicion(1))
    assert said == [0.5, 1.0, 1.0, 2.0, 7.0]


def test_three_sightings_convince_a_crewmate_but_three_opinions_do_not():
    for text, votes in (("I last saw P2 with P1", [1]), ("I think P1 is suspicious", [None])):
        s = Scene("normal", spots={0: CAF, 1: ELE, 2: ELE, 3: ELE, 4: ELE})
        s.players[2]["alive"] = False
        s.bot.memory.hear(1, "clue" if "saw" in text else "accused", 2)              # what P2 said in an earlier meeting
        s.meeting()
        for speaker in (3, 4):
            s.say(speaker, text)
        s.step(200)
        assert s.votes == votes, text


def test_messages_are_read_back():
    s = Scene()
    s.meeting()
    s.step()
    p = s.bot.perceive(s.env._observe("player_0"), {"names": [f"P{i}" for i in range(5)]}, 1, 0)
    plan = floor_plan(GEO)

    def read(text):
        return read_message(p, plan, 4, text)

    assert read("I saw P1 kill P2 in Storage") == [Heard("witness", 1)]
    assert read("I saw P1 use a vent in Electrical. I was in Electrical") == [Heard("vented", 1), Heard("was_in", 4, "Electrical")]
    assert read("I think P3 is suspicious") == [Heard("accused", 3)] and read("P3 sus") == [Heard("accused", 3)]
    assert read("I saw P1 near the body in Storage") == [Heard("clue", 1)] and read("I last saw P1 with P2 in Storage") == [Heard("clue", 2)]
    assert read("I was in Storage with P3") == [Heard("was_in", 4, "Storage")]
    assert read("P3 was with me, not suspicious") == [] and read("hello everyone") == []


def test_hard_catches_an_alibi_that_does_not_fit_what_it_saw():
    for level, votes in (("hard", [1]), ("normal", [None])):
        s = Scene(level, spots={0: (37, 6), 1: STO, 2: CAF, 3: CAF, 4: CAF})
        s.step(20)
        s.players[1]["pos"] = [37, 5]
        s.step(3)
        s.players[2]["alive"] = False
        s.meeting(reporter=3)
        s.step(2)
        s.say(1, "I was in Cafeteria")                    # it was next to the bot, at the other end of the ship
        s.step(200)
        assert s.facts(1) == [("contradiction", 1)] and s.votes == votes, level


def test_hard_clears_whoever_was_in_sight_all_the_time():
    s = Scene("hard", spots={0: (17, 5), 3: (18, 5), 1: ELE, 2: ELE, 4: ELE})
    for _ in range(40):
        s.players[0]["pos"] = [17, 5]
        s.step()
    s.players[2]["alive"] = False
    s.meeting(reporter=1)
    s.step(2)
    s.say(1, "I saw P3 kill P2")
    s.step(200)
    assert s.bot.meeting.cleared() == {3} and s.votes == [None]


def test_a_crewmate_tells_only_what_it_saw_in_messages_that_fit():
    s = Scene("normal", spots={0: (17, 5), 1: ELE, 2: ELE, 3: (18, 5), 4: ELE})
    for _ in range(10):
        s.players[0]["pos"] = [17, 5]
        s.step()
    s.players[2]["alive"] = False
    s.meeting(reporter=4)
    s.step(100)
    assert s.said == ["I was in Storage with P3"]
    s = Scene("normal", me=1, spots={1: (17, 5)})
    s.step(5)
    s.meeting(reporter=4)
    s.step(100)
    assert s.said and all(len(t) <= protocol.MAX_CHAT for t in s.said)


def test_an_impostor_never_accuses_or_votes_for_its_partner_and_joins_the_crowd_against_the_crew():
    for seed in range(20):
        s = Scene("hard", me=1, impostors=(1, 3), spots={1: (17, 5)}, seed=seed)
        s.step(3)
        s.meeting(reporter=4)
        s.step(8)
        s.say(4, "I saw P3 kill P2")
        s.say(0, "I think P2 is suspicious")
        s.step(200)
        assert not any("P3" in t for t in s.said) and s.votes == [2]


def test_an_impostor_votes_for_whoever_it_accused():
    accused = 0
    for seed in range(20):
        s = Scene("normal", me=1, spots={1: (17, 5)}, seed=seed)
        s.step(3)
        s.meeting(reporter=4)
        s.step(200)
        blamed = [k for k in (0, 2, 3, 4) if any(f"think P{k} is suspicious" in t for t in s.said)]
        assert s.votes == (blamed or [None])
        accused += bool(blamed)
    assert 0 < accused < 20                                                           # with nobody accused, half of the times it says nothing against anyone
    s = Scene("normal", me=1, spots={1: (17, 5)})
    s.step(3)
    s.meeting(reporter=4)
    s.step(36)                                                                        # it has spoken but not voted, and then somebody else is accused
    assert s.said and not s.votes
    first = s.bot.meeting.blamed
    s.say(4, "I think P3 is suspicious" if first != 3 else "I think P2 is suspicious")
    s.step(200)
    assert s.votes == [first if first is not None else 3]


def test_with_three_players_left_only_a_level_with_last_chance_votes_on_little_evidence():
    for last_chance in (False, True):
        s = Scene(dataclasses.replace(LEVELS["hard"], last_chance=last_chance), spots={0: CAF, 1: ELE, 2: ELE, 3: ELE, 4: ELE})
        s.step(3)
        for k in (2, 4):
            s.players[k]["alive"] = False
        s.meeting(reporter=3)
        s.step(8)
        s.say(3, "I think P1 is suspicious")
        s.step(200)
        assert s.votes == [1 if last_chance else None]


def test_it_does_not_clear_someone_it_never_saw_however_short_the_round():
    s = Scene("hard", spots={0: CAF, 1: ELE, 2: ELE, 3: ELE, 4: (7, 4)})
    s.step(3)
    s.players[2]["alive"] = False
    s.meeting(reporter=3)
    s.step(8)
    assert s.bot.meeting.cleared() == {4}


def test_an_impostor_may_blame_someone_with_a_made_up_clue():
    said = set()
    for lies in ("opinion", "clue"):
        for seed in range(12):
            s = Scene(dataclasses.replace(LEVELS["hard"], lies=lies), me=1, spots={1: (17, 5)}, seed=seed)
            s.step(3)
            s.players[2]["alive"] = False
            s.meeting(reporter=4)
            s.step(200)
            clue = [k for k in (0, 3, 4) if any(f"I last saw P2 with P{k}" in t for t in s.said)]
            assert not clue or (lies == "clue" and s.votes == clue)
            said |= {lies} if clue else set()
    assert said == {"clue"}


def test_a_level_that_prowls_goes_round_the_rooms_when_it_can_kill_and_sees_nobody():
    for prowls in (False, True):
        s = Scene(dataclasses.replace(LEVELS["hard"], prowls=prowls), me=1, spots={0: ELE, 1: CAF, 2: ELE, 3: ELE, 4: ELE}, tasks=[("SubmitScan", "Cafeteria", 6, 6)])
        s.players[1]["cooldowns"]["kill"] = 25.0
        s.step(6)
        assert s.bot.goal.goal is None or s.bot.goal._prowling(s.bot.memory._last) is False
        s.players[1]["cooldowns"]["kill"] = 0.0
        s.bot.goal.leave()
        s.step(3)
        assert s.bot.current == "fake task" and (s.bot.goal.goal[1].room != "Cafeteria") is prowls


def test_it_gives_up_on_a_body_it_cannot_get_to():
    s = Scene("normal", spots={0: CAF, 1: ELE, 2: ELE, 3: ELE, 4: ELE})
    s.state["body_positions"].append([8.0, 4.0])                                 # in sight, and the game never lets it report it
    s.step(12)
    assert s.bot.current == "report"
    s.step(120)
    assert s.bot.current != "report"


def test_an_impostor_does_not_go_back_and_forth_in_front_of_a_body():
    """It ran from a body in sight, forgot it as soon as it was out of sight, turned back to its fake task next to it, saw it again, and so on for the rest of the match."""
    for level in LEVELS:
        s = Scene(level, me=1, spots={1: (20, 6), 0: ELE, 2: ELE, 3: ELE, 4: ELE}, tasks=[("SwipeCard", "Cafeteria", 2, 2), ("CalibrateDistributor", "Electrical", 38, 10)], radius=5.0)
        s.players[1]["cooldowns"]["kill"] = 45.0
        s.state["body_positions"].append([9.0, 6.0])
        s.step(1500)
        assert [name for _, name, _ in s.bot.log].count("escape") <= 1, level
        assert s.bot.goal.goal is None or math.dist(s.bot.goal.goal[1].pos, (9.0, 6.0)) >= 8.4


def test_it_does_not_stand_with_the_others_for_ever():
    for level in ("normal", "hard"):
        s = Scene(level, spots={0: (17, 5), 1: (15, 5), 2: (16, 6), 3: (17, 6), 4: (18, 5)}, tasks=[])
        rooms = set()
        for _ in range(900):
            s.step()
            rooms.add(s.bot.memory.room_at(s.pos()))
        assert len(rooms - {None, "Storage"}) >= 1, level


def test_it_walks_against_the_wall_when_the_map_ends_just_out_of_reach_of_a_console():
    """The walkable map keeps a margin from the walls: at a console set deep in one, the path ends a bit too far to use it, and the bot gave the task up again and again."""
    s = Scene("hard", spots={0: (6.0, 5.0), 1: ELE, 2: ELE, 3: ELE, 4: ELE}, tasks=[("SwipeCard", "Cafeteria", 0.02, 5.0)])
    deep = dataclasses.replace(next(c for c in s.bot.plan.consoles if "SwipeCard" in c.types), pos=(0.02, 5.0))
    state = [s.bot.walker.to_console(s.bot.perceive(s.env._observe("player_0"), {}, 1, 0), deep, a := Act(s.bot.spec))]
    s.players[0]["pos"] = [1.05, 5.0]
    for k in range(8):
        a = Act(s.bot.spec)
        state.append(s.bot.walker.to_console(s.bot.perceive(s.env._observe("player_0"), {}, 2 + k, 0), deep, a))
        if state[-1] == "going":
            assert a.build()["move"] == 7                                         # west, at the console
    assert state[-1] == "there" and state.count("there") <= 3, state


def test_a_witness_outweighs_old_clues_against_the_witness():
    s = Scene("hard", spots={0: CAF, 1: ELE, 2: ELE, 3: ELE, 4: ELE})
    for kind, speaker in (("clue", 2), ("clue", 1)):                                # what was said in earlier meetings against player 3
        s.bot.memory.hear(3, kind, speaker)
    s.bot.memory.add(3, "last_with", 2)
    s.players[2]["alive"] = False
    s.meeting()
    s.say(3, "I saw P1 kill P2 in Electrical")
    s.step(200)
    assert s.votes == [1]


def test_after_the_meeting_it_starts_afresh():
    s = Scene("normal", spots={0: (18, 5), 1: (22, 5), 2: (23, 5), 3: ELE, 4: ELE}, tasks=[("SwipeCard", "Cafeteria", 2, 2)])
    s.step(4)
    s.kill(2, killer=1)
    s.step(3)
    s.meeting(reporter=0)
    s.step(150)
    s.resume()
    s.players[0]["pos"] = list(CAF)
    s.step(5)
    assert s.bot.memory.bodies == [] and s.bot.memory.culprits() == [1] and 2 in s.bot.memory.dead
    assert s.bot.current == "task", "it has already told the meeting: no emergency meeting for the same news"


# ---------------------------------------------------------------- the bot as a whole
def test_it_is_registered_in_the_observation_league_with_three_levels():
    assert BOT_REGISTRY["player"].league == "observation" and list(LEVELS) == ["easy", "normal", "hard"]
    env = amongus_v1.parallel_env(num_players=4)
    env.reset(seed=0)
    bot = make_bot("player:hard", env.layout, seed=1, index=2)
    assert isinstance(bot, PlayerBot) and bot.level is LEVELS["hard"] and bot.index == 2 and make_bot("player", env.layout).level is LEVELS["normal"]
    with pytest.raises(ValueError, match="unknown level"):
        make_bot("player:expert", env.layout)
    env.close()


@pytest.mark.parametrize("level", list(LEVELS))
def test_whole_matches_on_the_fake_mod_give_valid_actions(level):
    """The toy world has no map: this checks the plumbing (every action is in the action space and the debug checks pass), not how it plays."""
    env = amongus_v1.parallel_env(num_players=5, max_cycles=200, debug=True)
    for seed in range(2):
        obs, infos = env.reset(seed=seed, options={"toy_meetings": True})
        bots = {a: make_bot(f"player:{level}", env.layout, seed=i, index=i) for i, a in enumerate(env.possible_agents)}
        for b in bots.values():
            b.bind(geometry=MapGeometry.open_field(env.map_size), map_size=env.map_size)
        while env.agents:
            acts = {a: bots[a].act(obs[a], infos.get(a)) for a in env.agents}
            assert all(env.action_space(a).contains(x) for a, x in acts.items())
            obs, _, _, _, infos = env.step(acts)
    assert env.debug_report()["ok"]
    env.close()


def test_the_same_seed_plays_the_same():
    def play():
        s = Scene("normal", me=1, spots={1: (17, 5), 0: CAF, 2: CAF, 3: CAF, 4: CAF}, seed=5)
        s.offers["sabotages"] = ["lights", "comms", "reactor"]
        s.step(150)
        return [(a["move"], a["sabotage"]) for a in s.actions], s.pos()

    assert play() == play()


def test_it_explains_its_decisions():
    s = Scene(spots={0: STO, 1: CAF}, tasks=[("SwipeCard", "Cafeteria", 2, 2)])
    s.step(5)
    assert "task" in s.bot.explain() and s.bot.status() == "task"


def test_with_its_tasks_done_it_stays_with_the_others_except_at_the_lowest_level():
    near = {}
    for level in ("easy", "normal", "hard"):
        s = Scene(level, spots={0: (17, 5), 1: (15, 5), 2: (16, 6), 3: ELE, 4: ELE}, tasks=[])
        together = 0
        for _ in range(300):
            s.step()
            together += min(math.dist(s.pos(), s.pos(k)) for k in (1, 2)) <= 5.0
        near[level] = together / 300
    assert near["normal"] > 0.95 and near["hard"] > 0.95 and near["easy"] < 0.7, near


def test_being_seen_in_a_crowd_with_the_victim_is_no_evidence():
    """At the start of a match everybody is together: only one or two companions mean something."""
    for spots, suspects in (({1: (19, 5), 2: (20, 5), 3: ELE, 4: ELE}, {1}), ({1: (19, 5), 2: (20, 5), 3: (20, 6), 4: (19, 6)}, set())):
        s = Scene("normal", spots={0: (17, 5)} | spots)
        s.step(3)
        s.players[0]["pos"] = [5, 5]
        s.step(3)
        s.kill(2, killer=1)
        s.meeting()
        s.step()
        assert s.bot.meeting.new_dead == [2]
        assert {f.suspect for f in s.bot.memory.facts.values() if f.kind == "last_with"} == suspects


def test_only_the_lowest_level_hunts_the_nearest_player_and_not_the_one_who_is_alone():
    for level, prey in (("easy", 2), ("hard", 4)):
        s = Scene(level, me=1, spots={1: (17, 5), 2: (22, 5), 3: (23, 5), 0: (22, 6), 4: (9, 5)}, radius=12.0)
        s.players[1]["cooldowns"]["kill"] = 4.0
        s.step(12)
        assert s.bot.current == "hunt" and s.bot.goal.prey in ((2, 3, 0) if prey == 2 else (4,)), (level, s.bot.goal.prey)
