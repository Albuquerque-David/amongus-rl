"""Fake mod: implements the protocol with a toy game.

It is NOT Among Us. It serves to develop and test the Python environment (and the CI,
which does not have the game) without the game open. The real rules always come from the
Among Us via mod.
"""

from __future__ import annotations

import base64
import random
import socketserver
import threading
import time
from collections import Counter
from typing import Any

import numpy as np

from . import protocol

MAP_SIZE = 20.0
SPEED = 0.5
TASK_RADIUS = 1.5
KILL_RADIUS = 1.5
VENT_RADIUS = 1.5
CHAT_KEEP = 8  # recent messages kept in the state
SABOTAGE_TICKS = 20
ABILITY_COOLDOWN = 10
SPIRIT_TICKS = 30       # toy: how long a Spirit Guide message stays visible (steps; ~5 s of game time, as in the real game)
SPIRIT_GAP_TICKS = 18   # toy: minimum interval between messages (~3 s of game time)
SPIRIT_POOL = protocol.SPIRIT_POOL   # the real game's set has 56 images

IMPOSTOR_TYPES = set(protocol.IMPOSTOR_ROLE_TYPES)
# Toy: two vents linked to each other (left/right) and roles with abilities. These are not Among Us rules.
VENTS = [{"pos": [2.0, 2.0], "left": 1}, {"pos": [18.0, 18.0], "right": 0}]
VENT_ROLES = {"Impostor", "Shapeshifter", "Phantom", "Viper", "Engineer"}
ABILITY_ROLES = {"Scientist", "Shapeshifter", "Phantom", "Tracker", "Detective", "GuardianAngel", "SpiritGuide", "Judge"}
ABILITY2_ROLES = {"Detective", "SpiritGuide"}
TARGET_ROLES = {"Shapeshifter", "Tracker", "Detective", "GuardianAngel", "SpiritGuide"}
TOY_DOORS = ("door_0", "door_1")
TOY_TASK_STEPS = {"SwipeCard": 1, "FixWiring": 3}   # toy: the tasks there are and their steps
TOY_TASKS = tuple(TOY_TASK_STEPS)
TOY_PETS = ("pet_EmptyPet", "pet_ToyPet")   # toy: the pets the "account" may wear (the real mod lists the game's unlocked pets); the empty pet = no pet
MEETING_TICKS = 12      # toy: a meeting's vote closes after this many steps (or when every living player voted)


STEP_SECONDS = 1.0 / 6.0   # game time of one step (the real mod: 5 physics ticks)
VIPER_DISSOLVE_STEPS = 90  # toy: a Viper's victim's body dissolves after 15 s of game time (the game's default ViperDissolveTime)


class ToyGame:
    """The toy game behind the fake mod: players on an open square, tasks at random points, vents, a few role abilities and sabotages. NOT Among Us's rules.

    `start_in_menu=True` starts in the main menu, so the director's operations (`host_local`, `add_dummies`, `start`...) can be tested."""

    def __init__(self, n_players: int = 4, n_impostors: int = 1, tasks_per_crew: int = 2, start_in_menu: bool = False,
                 drop_players_on_end: bool = False):
        self.drop_players_on_end = drop_players_on_end  # like the real game: at the end, the state comes with no players
        self.n_players = n_players
        self.n_impostors = n_impostors
        self.tasks_per_crew = tasks_per_crew
        # "match" = match in progress (original behaviour); "menu" -> "lobby" -> "match" only with admin ops.
        self.mode = "menu" if start_in_menu else "match"
        self.players: list[dict[str, Any]] = []
        self.pet_of: dict[str, str] = {}   # toy: the pet each player id wears (set_pet)
        self.task_pos: list[list[float]] = []
        self.chat: list[dict[str, Any]] = []
        self.bodies: list[list[float]] = []
        self.body_ids: list[int] = []
        self.winner: str | None = None
        self.tick = 0
        self.rng = random.Random(0)
        # The game's clock, like the real mod's: in the strict mode (pause_between_steps) it only advances with the steps; in the realtime mode the game keeps running
        # while the agent is slow, so the wall-clock time between two steps also counts (times the speed).
        self.game_time = 0.0
        self.time_scale = 1.0
        self.pause = True
        self._last_wall = time.monotonic()
        self.reset(None)

    def reset(self, seed: int | None, config: dict[str, Any] | None = None) -> None:
        config = config or {}
        if "time_scale" in config:
            self.time_scale = float(config["time_scale"])
        if "pause_between_steps" in config:
            self.pause = bool(config["pause_between_steps"])
        if "time_scale" in config and "num_players" not in config and self.mode == "match":
            return  # only a speed adjustment (like the director's): the real mod does not restart the match for that
        self._last_wall = time.monotonic()
        self.last_config = dict(config)  # what the environment asked for at reset (tests check it, e.g. human_ui)
        if self.mode != "match":  # in the menu/lobby a reset does not rebuild the match
            self.tick = 0
            return
        self.n_players = int(config.get("num_players", self.n_players))
        self.n_impostors = int(config.get("num_impostors", self.n_impostors))
        self.tasks_per_crew = int(config.get("tasks_per_crew", self.tasks_per_crew))
        self.rng = random.Random(seed)
        self.tick = 0
        self.winner: str | None = None
        impostors = set(self.rng.sample(range(self.n_players), self.n_impostors))
        self.players = [
            {
                "id": f"player_{i}",
                "pos": [self.rng.uniform(0, MAP_SIZE), self.rng.uniform(0, MAP_SIZE)],
                "alive": True,
                "role": "impostor" if i in impostors else "crew",
                "tasks_done": 0,
                "tasks_total": 0 if i in impostors else self.tasks_per_crew,
                "role_type": "Impostor" if i in impostors else "Crewmate",
                **self._fresh_extras(),
            }
            for i in range(self.n_players)
        ]
        self.sabotage: dict[str, Any] | None = None
        self.task_pos = [
            [self.rng.uniform(0, MAP_SIZE), self.rng.uniform(0, MAP_SIZE)]
            for _ in range(self.tasks_per_crew)
        ]
        self.chat: list[dict[str, Any]] = []
        self.bodies = []
        self.body_ids: list[int] = []   # whose body each one is (parallel to `bodies`)
        self.body_vipers: list[tuple[int, int] | None] = []   # (the Viper, the kill's tick) for a Viper's victim, else None (parallel to `bodies`)
        self.kills: list[dict[str, Any]] = []          # hidden reward facts (as the real mod's): who killed whom
        self.failed_kills: list[dict[str, Any]] = []   # kills a Guardian Angel's protection blocked
        self.interrogations: list[dict[str, Any]] = []   # a Detective's interrogations
        self.spirit_messages: list[dict[str, Any]] = []  # Spirit Guide messages sent
        self.dissolves: list[dict[str, Any]] = []        # a Viper's victims whose bodies dissolved unreported
        self.noisemaker_alerts: list[dict[str, Any]] = []   # a Noisemaker's death alerts
        self.end_reason: str | None = None
        self._ejected_last = False      # the last death was an ejection (decides the toy's end reason)
        self.protected: dict[str, tuple[int, int]] = {}   # player -> (tick until which a Guardian Angel protects it, the Guardian Angel's number)
        # Toy meetings, off by default (the original toy has none): `toy_meetings` in the reset config turns them on. A body report starts one; votes are the `target`
        # part (a player id or "skip", at any assistance level); `anonymous_votes` and `confirm_ejects` mirror the game's room options.
        self.toy_meetings = bool(config.get("toy_meetings", False))
        self.anonymous_votes = bool(config.get("anonymous_votes", False))
        self.confirm_ejects = bool(config.get("confirm_ejects", False))
        self.room_options = {"task_bar_mode": str(config["task_bar_mode"]), "confirm_ejects": self.confirm_ejects} if "task_bar_mode" in config else None
        self.meeting: dict[str, Any] | None = None

    @staticmethod
    def _fresh_extras() -> dict[str, Any]:
        return {"in_vent": False, "vent": None, "ui": None, "cooldown": 0, "shifted_as": None, "vanished": False, "tracking": False,
                "ability_uses": 0, "ability2_uses": 0, "pets": 0, "last_mouse": None, "spirit": [], "petting": False,
                "overruled": False}

    @property
    def in_meeting(self) -> bool:
        return bool(getattr(self, "meeting", None) and self.meeting["active"])

    @property
    def semantic(self) -> bool:
        """Semantic menu choices (target, sabotage, vent) only exist with assistance on."""
        return (getattr(self, "assist", None) or {}).get("level", "human") != "human"

    @property
    def phase(self) -> str:
        if self.mode in ("menu", "lobby"):
            return self.mode
        return "ended" if self.winner else "meeting" if self.in_meeting else "playing"

    # ---- director operations (mirror the real mod's) ----
    def admin(self, msg: dict[str, Any]) -> dict[str, Any]:
        op = msg.get("op")
        if op == "status":
            pass
        elif op == "host_local":
            if self.mode == "menu":
                self.mode = "lobby"
                self.players = [self._lobby_player(0, dummy=False)]
        elif op == "tidy_lobby":
            pass  # the fake mod has no walls in the lobby
        elif op == "add_dummies":
            if self.mode == "lobby":
                for _ in range(int(msg.get("n", 6))):
                    self.players.append(self._lobby_player(len(self.players), dummy=True))
        elif op == "start":
            if self.mode == "lobby":
                self.mode = "match"
                self.n_players = len(self.players)
                self.n_impostors = max(1, min(self.n_impostors, (self.n_players - 1) // 2))
                self.reset(0)
        elif op == "set_roles":
            by_id = {p["id"]: p for p in self.players}
            for pid, role_type in (msg.get("roles") or {}).items():
                if pid in by_id:
                    by_id[pid]["role_type"] = role_type
                    by_id[pid]["role"] = "impostor" if role_type in IMPOSTOR_TYPES else "crew"
        elif op == "teleport":
            p = self._lab_player(msg)
            if p is not None:
                p["pos"] = [min(max(float(v), 0.0), MAP_SIZE) for v in msg["pos"]]
        elif op == "set_tasks":
            p = self._lab_player(msg)
            if p is not None and "types" in msg:
                kinds = [TOY_TASKS[t] if isinstance(t, int) else str(t).partition("#")[0] for t in msg["types"] if not isinstance(t, int) or 0 <= t < len(TOY_TASKS)]
                p.update(task_types=[k for k in kinds if k in TOY_TASKS], tasks_done=0)
                p["tasks_total"] = len(p["task_types"])
        elif op == "play_again":
            if self.mode == "match" and self.winner:
                self.mode = "lobby"
                self.winner = None
                self.players = [self._lobby_player(i, dummy=i > 0) for i in range(len(self.players))]
        elif op == "assist_config":
            self.assist = msg.get("config") or {}
        elif op == "release":
            pass  # the real mod lets game time pass until the next step; the toy game has no time to release
        elif op == "vote":
            pass  # accepted and ignored: the toy game does not apply the lab vote shortcut
        elif op == "set_map":
            self.map_id = msg.get("map", 0)
        elif op == "tasks_report":
            return self.tasks_report()
        elif op == "frame":
            return self.frame(int(msg.get("width", 64)), int(msg.get("height", 36)))
        elif op == "pets":
            return {"type": "pets", "unlocked": list(TOY_PETS), "players": [{"id": p["id"], "pet": self._pet(p), "has_pet": self._pet(p) != TOY_PETS[0]} for p in self.players]}
        elif op == "set_pet":
            pet, who = str(msg.get("pet", "")), str(msg.get("player", "local"))
            pid = "player_0" if who == "local" else who
            if not pid.startswith("player_") or not pid[7:].isdigit() or pet not in TOY_PETS:
                return {"type": "set_pet", "ok": False, "error": f"'{pet}' is not a pet this account can wear" if pet not in TOY_PETS else "player not found", "unlocked": list(TOY_PETS)}
            self.pet_of[pid] = pet   # toy: kept by player id, so it survives the toy's new matches (the real game keeps what a player wears)
            return {"type": "set_pet", "ok": True, "player": pid, "pet": pet, "unlocked": list(TOY_PETS)}
        elif op == "exit_to_menu":
            self.mode = "menu"
            self.players = []
            self.winner = None
        else:
            raise ValueError(f"unknown op: {op}")
        return self.state()

    def _lab_player(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """The player a lab command is about ("local" = player 0)."""
        who = str(msg.get("player", "local"))
        return next((p for p in self.players if p["id"] == ("player_0" if who == "local" else who)), None)

    def frame(self, width: int, height: int) -> dict[str, Any]:
        """Toy screen: a deterministic image that changes every step (only serves to test the `pixels` path; it is not the game)."""
        yy, xx = np.mgrid[0:height, 0:width]
        img = np.stack([(xx * 4 + self.tick) % 256, (yy * 7 + self.tick * 3) % 256, np.full_like(xx, (self.tick * 5) % 256)], axis=-1).astype(np.uint8)
        return {"type": "frame", "width": width, "height": height, "format": "rgb8", "rgb": base64.b64encode(img.tobytes()).decode("ascii")}

    def tasks_report(self) -> dict[str, Any]:
        """The `tasks_report` operation: every player's tasks (the j-th of a crewmate is done when j < tasks_done) and one console."""
        mid = getattr(self, "map_id", 0)
        names = ["Skeld", "MiraHQ", "Polus", "Dleks", "Airship", "Fungle"]
        name = names[mid] if isinstance(mid, int) and 0 <= mid < len(names) else str(mid)
        def kind(p: dict[str, Any], j: int) -> str:
            return p["task_types"][j] if p.get("task_types") else "SwipeCard" if j == 0 else "FixWiring"

        tasks = [
            {"player": p["id"], "id": 10 * i + j, "type_id": TOY_TASKS.index(kind(p, j)), "type": kind(p, j), "room": "Admin", "has_location": True,
             "step": TOY_TASK_STEPS[kind(p, j)] if j < p["tasks_done"] else 0,  # the j-th completed task
             "length": "Short", "max_step": TOY_TASK_STEPS[kind(p, j)], "locations": [list(self.task_pos[j]) if j < len(self.task_pos) else [1.0 * j, 2.0]]}
            for i, p in enumerate(self.players) for j in range(p["tasks_total"])
        ]
        consoles = [{"id": 1, "room": "Admin", "usable_distance": 1.0, "pos": [0.0, 2.0], "task_types": ["SwipeCard", "FixWiring"]}]
        return {"type": "tasks_report", "phase": self.phase, "map": name, "map_id": mid, "common_tasks": 1, "short_tasks": 1, "long_tasks": 0,
                "tasks": tasks, "consoles": consoles}

    def _lobby_player(self, i: int, dummy: bool) -> dict[str, Any]:
        return {
            "id": f"player_{i}", "pos": [MAP_SIZE / 2, MAP_SIZE / 2], "alive": True, "role": "crew",
            "tasks_done": 0, "tasks_total": 0, "role_type": "Crewmate", "local": i == 0, "dummy": dummy,
            **self._fresh_extras(),
        }

    def state(self) -> dict[str, Any]:
        """The state message (`protocol.State`) of the current moment."""
        sab = getattr(self, "sabotage", None)
        extra: dict[str, Any] = {}
        if getattr(self, "toy_meetings", False):
            extra["meeting"] = self._meeting_state()
        if getattr(self, "room_options", None):
            extra["room_options"] = dict(self.room_options)
        return {
            **extra,
            "type": "state",
            "tick": self.tick,
            "game_time": self.game_time,
            "step_seconds": STEP_SECONDS,
            "realtime": not self.pause,
            "time_scale": self.time_scale,
            "phase": self.phase,
            "network_mode": getattr(self, "network_mode", "LocalGame"),
            "winner": self.winner,
            "end_reason": getattr(self, "end_reason", None),
            "players": [] if (self.drop_players_on_end and self.winner) else [self._public(p) for p in self.players],
            "chat": list(self.chat),
            "bodies": len(self.bodies),
            "body_positions": [list(b) for b in self.bodies],
            "sabotage": sab["name"] if sab else None,
            "sabotage_info": {"active": bool(sab), "kind": sab["name"] if sab and sab["name"] in protocol.SABOTAGE_SYSTEMS else None, "countdown": -1.0, "timer": 0.0, "timer_full": 0.0, "doors_closed": [], "doors": [],
                              "by": sab["by"] if sab else -1},
            "kills": [dict(k) for k in getattr(self, "kills", [])],
            "failed_kills": [dict(k) for k in getattr(self, "failed_kills", [])],
            "interrogations": [dict(k) for k in getattr(self, "interrogations", [])],
            "spirit_messages": [dict(k) for k in getattr(self, "spirit_messages", [])],
            "dissolves": [dict(k) for k in getattr(self, "dissolves", [])],
            "noisemaker_alerts": [dict(k) for k in getattr(self, "noisemaker_alerts", [])],
            "sabotage_doors": [{"slot": d, "room": f"Room {i}"} for i, d in enumerate(TOY_DOORS)],
        }

    def _meeting_state(self) -> dict[str, Any] | None:
        """The state's `meeting` (same shape as the real mod's): null with no meeting and no stored result."""
        m = self.meeting
        if not m:
            return None
        players = [{"id": i, "dead": not p["alive"], "voted": i in m["votes"]} for i, p in enumerate(self.players)] if m["active"] else []
        return {"active": m["active"], "state": "NotVoted" if m["active"] else "Proceeding", "reporter": m["reporter"], "body": m.get("body", -1), "anonymous": self.anonymous_votes,
                "players": players, "results": m["results"]}

    # ---- what each player can do now (becomes the environment's action mask) ----
    def _near(self, p: dict[str, Any], points: list[list[float]], radius: float) -> int | None:
        """Index of the first of `points` within `radius` of player `p`, or None."""
        for i, q in enumerate(points):
            if self._dist(p["pos"], q) <= radius:
                return i
        return None

    def _can(self, p: dict[str, Any]) -> dict[str, Any]:
        playing = self.mode == "match" and not self.winner and not self.in_meeting
        meeting = self.mode == "match" and not self.winner and self.in_meeting
        role, rtype, alive = p["role"], p["role_type"], p["alive"]
        near_task = role == "crew" and p["tasks_done"] < p["tasks_total"] and self._near(p, self.task_pos, TASK_RADIUS) is not None
        near_victim = alive and role == "impostor" and any(
            q["alive"] and q["role"] == "crew" and self._dist(p["pos"], q["pos"]) <= KILL_RADIUS for q in self.players
        )
        ghost_only = rtype in ("GuardianAngel", "SpiritGuide", "CrewmateGhost", "ImpostorGhost")
        has_ability = rtype in ABILITY_ROLES and p["cooldown"] <= 0 and (alive != ghost_only)
        vent_near = self._near(p, [v["pos"] for v in VENTS], VENT_RADIUS) is not None
        sab = playing and role == "impostor" and not getattr(self, "sabotage", None)
        ui_open = bool(p["ui"])
        can: dict[str, Any] = {
            "use": bool(playing and not p["in_vent"] and near_task),
            "report": bool(playing and alive and getattr(self, "toy_meetings", False) and self._near(p, self.bodies, KILL_RADIUS) is not None),  # toy meetings only
            "kill": bool(playing and not p["in_vent"] and near_victim),
            "vent": bool(playing and alive and rtype in VENT_ROLES and (p["in_vent"] or vent_near)),
            "sabotage": bool(sab),
            "ability": bool(playing and has_ability),
            "ability2": bool(playing and rtype in ABILITY2_ROLES and (alive != ghost_only)),
            "pet": bool(playing and alive and self._pet(p) != TOY_PETS[0] and not ui_open),   # toy: only with a pet, like the game's pet button
            "map": bool(playing),
            "admin": False,
            "close": bool(playing and ui_open),
            "mouse": bool(playing and ui_open),
            "chat": bool(playing or meeting),
            "targets": [], "skip": False, "sabotages": [], "vent_to": [],
            "spirit": False,
        }
        if self.semantic and playing and rtype == "SpiritGuide" and not alive and p["cooldown"] <= 0 and self._spirit_target(p) is not None:
            can["spirit"] = True  # the Spirit Guide (ghost) can choose the message's images (`images` part)
            can["targets"] = [self._spirit_target(p)["id"]]
        if meeting and alive and rtype == "Judge" and not p.get("overruled"):
            can["ability"] = True   # toy Judge: one overrule per meeting
        if meeting and alive and int(p["id"].split("_")[1]) not in self.meeting["votes"]:   # toy vote: the `target` part, at any assistance level
            can["targets"] = [q["id"] for q in self.players if q["alive"]]
            can["skip"] = True
        if self.semantic and playing:
            if rtype in TARGET_ROLES and can["ability"]:
                can["targets"] = [q["id"] for q in self.players if q["id"] != p["id"] and q["alive"]]
            if sab:
                can["sabotages"] = list(protocol.SABOTAGE_SYSTEMS) + list(TOY_DOORS)
            if p["in_vent"] and p["vent"] is not None:
                can["vent_to"] = [d for d in ("left", "center", "right") if VENTS[p["vent"]].get(d) is not None]
        return can

    def _pet(self, p: dict[str, Any]) -> str:
        """The toy pet player `p` wears (the empty pet = none)."""
        return getattr(self, "pet_of", {}).get(p["id"], TOY_PETS[0])

    def _public(self, p: dict[str, Any]) -> dict[str, Any]:
        """Player `p` as the state sends it: its mask (`can`), cooldowns, open map and visible Spirit Guide messages, without the toy's internal fields."""
        out = dict(p, pos=list(p["pos"]), can=self._can(p), cooldowns={"kill": 0.0, "ability": p["cooldown"] / 6.0, "ability2": 0.0, "sabotage": 0.0},
                   cooldown_full={"kill": 0.0, "ability": ABILITY_COOLDOWN / 6.0, "ability2": 0.0, "sabotage": 0.0},
                   invisible=bool(p["vanished"]))
        until, ga = getattr(self, "protected", {}).get(p["id"], (-1, -1))
        out["protected_by_guardian"] = self.tick < until
        out["protected_by"] = ga if self.tick < until else -1
        # The toy's "game map" while the player has it open: where they are and the icons of their pending tasks (the j-th task is pending for j >= tasks_done).
        out["minimap"] = ({"here": list(p["pos"]), "tasks": [list(self.task_pos[j]) for j in range(p["tasks_done"], min(p["tasks_total"], len(self.task_pos)))]}
                          if p.get("ui") == "map" else None)
        # Toy Scientist: its vitals, while open, list every player's state (the real game's vitals: alive, dead or disconnected).
        out["vitals"] = [{"id": i, "state": "alive" if q["alive"] else "dead"} for i, q in enumerate(self.players)] if p.get("ui") == "vitals" else None
        out["has_pet"] = self._pet(p) != TOY_PETS[0]
        out.pop("ui", None)
        out.pop("vent", None)
        out.pop("task_types", None)
        inbox = out.pop("spirit", None) or []
        shown = [m for m in inbox if 0 <= self.tick - m["tick"] < SPIRIT_TICKS]  # Spirit Guide messages visible now (no sender), newest to oldest
        if shown:
            out["spirit_msg"] = {"messages": [{"id": m["id"], "images": list(m["images"]), "recent": 1.0 - (self.tick - m["tick"]) / SPIRIT_TICKS} for m in reversed(shown)][:3],
                                 "pool": SPIRIT_POOL, "lifetime": SPIRIT_TICKS / 6.0}
        return out

    def step(self, actions: dict[str, dict[str, Any]]) -> None:
        """Advances one step: applies every player's action (in id order), ticks cooldowns and the sabotage, and checks whether the match ended."""
        if self.winner or self.mode != "match":
            return
        now = time.monotonic()
        if not self.pause:  # realtime: the game ran while the agent was thinking
            self.game_time += max(0.0, now - self._last_wall) * self.time_scale
        self.game_time += STEP_SECONDS
        self._last_wall = time.monotonic()
        by_id = {p["id"]: p for p in self.players}
        if self.in_meeting:
            for pid in sorted(actions):
                if pid in by_id:
                    self._apply_meeting(by_id[pid], actions[pid])
            self._tick_meeting()
            self.tick += 1
            self._check_end()
            return
        for pid in sorted(actions):  # fixed order -> deterministic
            p = by_id.get(pid)
            if p is None:
                continue
            if self.in_meeting:   # someone reported in this step: the others' actions wait for the meeting
                self._apply_meeting(p, actions[pid])
                continue
            self._apply(p, actions[pid])
        for p in self.players:
            p["cooldown"] = max(0, p["cooldown"] - 1)
            if p["cooldown"] == 0:
                p["tracking"] = False
        self._dissolve_bodies()
        sab = getattr(self, "sabotage", None)
        if sab:
            sab["ticks"] -= 1
            if sab["ticks"] <= 0:
                self.sabotage = None
        self.tick += 1
        self._check_end()

    def _dissolve_bodies(self) -> None:
        """Toy Viper: a victim's body that nobody reported dissolves after `VIPER_DISSOLVE_STEPS` and can no longer be reported."""
        vipers = getattr(self, "body_vipers", [])
        for i in reversed(range(len(vipers))):
            v = vipers[i]
            if v is not None and self.tick - v[1] >= VIPER_DISSOLVE_STEPS:
                self.dissolves.append({"viper": v[0], "victim": self.body_ids[i], "tick": self.tick, "time": round(self.game_time, 3)})
                del self.bodies[i], self.body_ids[i], vipers[i]

    def _dist(self, a: list[float], b: list[float]) -> float:
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    def _apply(self, p: dict[str, Any], a: dict[str, Any]) -> None:
        """Applies one player's wire action; any part its mask does not allow becomes "nothing"."""
        can = self._can(p)  # what is valid BEFORE the action; what is not becomes "nothing"
        p["petting"] = False
        # 1) movement (keyboard). Inside a vent you do not walk.
        if not p["in_vent"]:
            dx, dy = protocol.MOVE_VECTORS[a.get("move", 0)]
            p["pos"][0] = min(max(p["pos"][0] + dx * SPEED, 0), MAP_SIZE)
            p["pos"][1] = min(max(p["pos"][1] + dy * SPEED, 0), MAP_SIZE)
        # 2) HUD buttons: independent, in a fixed order
        pressed = set(a.get("buttons", ()))
        for name in ("close", "map", "sabotage", "use", "kill", "report", "vent", "ability", "ability2", "pet"):
            if name in pressed and can.get(name):
                self._button(p, name)
        # 3) mouse (only valid with an interface open)
        mouse = a.get("mouse")
        if mouse and can["mouse"]:
            self._mouse(p, mouse)
        # 4) semantic menu choices (only with assistance)
        if self.semantic:
            self._semantic(p, a, can)
        # 5) chat text
        text = a.get("chat")
        if text and can["chat"]:
            self.chat.append({"from": p["id"], "text": str(text)[: protocol.MAX_CHAT], "tick": self.tick, "dead": not p["alive"]})
            del self.chat[:-CHAT_KEEP]

    def _button(self, p: dict[str, Any], name: str) -> None:
        if name == "close":
            p["ui"] = None
        elif name == "map":
            p["ui"] = None if p["ui"] == "map" else "map"
        elif name == "sabotage":
            p["ui"] = "sabotage"  # opens the sabotage map; choosing is with the mouse (or `sabotage`, under assistance)
        elif name == "use":
            p["tasks_done"] += 1
        elif name == "kill":
            for q in self.players:
                if q["alive"] and q["role"] == "crew" and self._dist(p["pos"], q["pos"]) <= KILL_RADIUS:
                    fact = {"killer": int(p["id"].split("_")[1]), "victim": int(q["id"].split("_")[1]), "tick": self.tick, "time": round(self.game_time, 3)}
                    until, ga = self.protected.get(q["id"], (-1, -1))
                    if self.tick < until:   # toy: a Guardian Angel's protection blocks the kill
                        self.failed_kills.append(dict(fact, protected_by=ga))
                        break
                    q["alive"] = False
                    self.bodies.append(list(q["pos"]))
                    self.body_ids.append(int(q["id"].split("_")[1]))
                    self.body_vipers.append((fact["killer"], self.tick) if p["role_type"] == "Viper" else None)
                    self.kills.append(fact)
                    if q["role_type"] == "Noisemaker":   # toy: the alert goes off when a Noisemaker is killed
                        self.noisemaker_alerts.append({"noisemaker": fact["victim"], "tick": self.tick, "time": fact["time"]})
                    self._ejected_last = False
                    break
        elif name == "report":
            i = self._near(p, self.bodies, KILL_RADIUS)
            if i is not None:
                self.meeting = {"active": True, "reporter": int(p["id"].split("_")[1]), "body": self.body_ids[i], "votes": {}, "ticks": 0, "results": None}
                self.bodies = []
                self.body_ids = []
                self.body_vipers = []
                for q in self.players:
                    q["ui"] = None
                    q["overruled"] = False   # the game's "already overruled in this meeting" starts over
        elif name == "vent":
            if p["in_vent"]:
                p["in_vent"], p["vent"] = False, None
            else:
                i = self._near(p, [v["pos"] for v in VENTS], VENT_RADIUS)
                if i is None:  # walked away from the vent in the same step
                    return
                p["in_vent"], p["vent"] = True, i
                p["pos"] = list(VENTS[i]["pos"])
        elif name == "ability":
            p["ability_uses"] += 1
            p["cooldown"] = ABILITY_COOLDOWN
            if p["role_type"] == "Scientist":
                p["ui"] = "vitals"      # toy: the vitals panel (closed with `close`)
            if p["role_type"] == "Phantom":
                p["vanished"] = not p["vanished"]
            if p["role_type"] == "Shapeshifter" and p["shifted_as"]:
                p["shifted_as"] = None  # pressing again undoes the transformation
            if p["role_type"] == "Tracker":
                p["tracking"] = True    # toy: tracks until the cooldown ends
        elif name == "ability2":
            p["ability2_uses"] += 1
            if p["role_type"] == "Detective":   # toy Interrogate: the nearest living player within reach
                near = [q for q in self.players if q["alive"] and q["id"] != p["id"] and self._dist(p["pos"], q["pos"]) <= KILL_RADIUS]
                if near:
                    q = min(near, key=lambda q: self._dist(p["pos"], q["pos"]))
                    self.interrogations.append({"detective": int(p["id"].split("_")[1]), "suspect": int(q["id"].split("_")[1]), "tick": self.tick, "time": round(self.game_time, 3)})
        elif name == "pet":
            p["pets"] += 1
            p["petting"] = True

    def _start_sabotage(self, name: str, by: dict[str, Any]) -> None:
        self.sabotage = {"name": name, "ticks": SABOTAGE_TICKS, "by": int(by["id"].split("_")[1])}

    def _mouse(self, p: dict[str, Any], mouse: dict[str, Any]) -> None:
        p["last_mouse"] = [mouse.get("event"), mouse.get("x"), mouse.get("y")]
        if mouse.get("event") not in ("click", "release"):
            return
        if p["ui"] == "sabotage" and not getattr(self, "sabotage", None):
            n = len(protocol.SABOTAGE_SYSTEMS)  # toy: the sabotage map is a strip; x picks the sabotage
            self._start_sabotage(protocol.SABOTAGE_SYSTEMS[min(int(float(mouse.get("x", 0)) * n), n - 1)], p)
            p["ui"] = None
        elif p["ui"] == "map":
            p["ui"] = None

    def _spirit_target(self, p: dict[str, Any]) -> dict[str, Any] | None:
        """The nearest living player (within range): the target of the Spirit Guide message."""
        near = [q for q in self.players if q["alive"] and q["id"] != p["id"] and self._dist(p["pos"], q["pos"]) <= KILL_RADIUS]
        return min(near, key=lambda q: self._dist(p["pos"], q["pos"])) if near else None

    def _send_spirit(self, p: dict[str, Any], images: list[int]) -> None:
        target = self._spirit_target(p)
        imgs = [int(i) for i in images if 0 <= int(i) < SPIRIT_POOL][:3]
        if target is None or not imgs:
            return
        inbox = target["spirit"]
        at = max(self.tick, (inbox[-1]["tick"] + SPIRIT_GAP_TICKS) if inbox else 0)  # the game's queue: a new message only appears after the minimum interval
        self._spirit_id = getattr(self, "_spirit_id", 0) + 1
        inbox.append({"id": self._spirit_id, "images": imgs, "tick": at})
        del inbox[:-8]
        self.spirit_messages.append({"sender": int(p["id"].split("_")[1]), "target": int(target["id"].split("_")[1]), "tick": self.tick, "time": round(self.game_time, 3)})
        p["cooldown"] = ABILITY_COOLDOWN

    def _semantic(self, p: dict[str, Any], a: dict[str, Any], can: dict[str, Any]) -> None:
        if a.get("images") and can.get("spirit"):
            self._send_spirit(p, list(a["images"]))
        if a.get("sabotage") in can["sabotages"]:
            self._start_sabotage(a["sabotage"], p)
            p["ui"] = None
        target = a.get("target")
        if target in can["targets"] and p["role_type"] == "Shapeshifter" and "ability" in set(a.get("buttons", ())):
            p["shifted_as"] = target
        if target in can["targets"] and p["role_type"] == "GuardianAngel" and "ability" in set(a.get("buttons", ())):
            self.protected[target] = (self.tick + ABILITY_COOLDOWN, int(p["id"].split("_")[1]))   # toy: the protection lasts as long as the cooldown
        if a.get("vent_to") in can["vent_to"]:
            nxt = VENTS[p["vent"]][a["vent_to"]]
            p["vent"], p["pos"] = nxt, list(VENTS[nxt]["pos"])

    def _apply_meeting(self, p: dict[str, Any], a: dict[str, Any]) -> None:
        """A player's action during a toy meeting: only the vote (`target`), a toy Judge's overrule (`ability`) and the chat count."""
        can = self._can(p)
        target = a.get("target")
        if target == "skip" and can["skip"]:
            self.meeting["votes"][int(p["id"].split("_")[1])] = -1
        elif target in can["targets"]:
            self.meeting["votes"][int(p["id"].split("_")[1])] = int(str(target).split("_")[1])
        if can["ability"] and "ability" in set(a.get("buttons", ())):
            p["overruled"] = True   # toy Judge: `ability` in a meeting overrules a vote (the toy's vote count does not change)
        text = a.get("chat")
        if text and can["chat"]:
            self.chat.append({"from": p["id"], "text": str(text)[: protocol.MAX_CHAT], "tick": self.tick, "dead": not p["alive"]})
            del self.chat[:-CHAT_KEEP]

    def _tick_meeting(self) -> None:
        """Closes the vote when every living player voted or the time is up: the most voted is ejected (no one on a tie or when the skips are as many)."""
        m = self.meeting
        m["ticks"] += 1
        alive = [i for i, p in enumerate(self.players) if p["alive"]]
        if m["ticks"] < MEETING_TICKS and any(i not in m["votes"] for i in alive):
            return
        counts = Counter(t for t in m["votes"].values() if t >= 0)
        skips = sum(1 for t in m["votes"].values() if t < 0)
        top = max(counts.values(), default=0)
        leaders = [t for t, n in counts.items() if n == top]
        tie = len(leaders) > 1
        exiled = leaders[0] if (not tie and top > skips) else -1
        if exiled >= 0:
            self.players[exiled]["alive"] = False   # ejected: no body
            self._ejected_last = True
        m["active"] = False
        m["results"] = {
            "votes": [{"target": t, "n": n} for t, n in sorted(counts.items())], "skips": skips,
            "voters": None if self.anonymous_votes else [{"voter": v, "target": t} for v, t in sorted(m["votes"].items())],
            "tie": tie, "exiled": exiled,
            "exiled_was_impostor": (self.players[exiled]["role"] == "impostor") if (self.confirm_ejects and exiled >= 0) else None,
        }

    def _check_end(self) -> None:
        crew = [p for p in self.players if p["role"] == "crew"]  # ghosts also do tasks (they count towards the victory)
        alive_crew = [p for p in crew if p["alive"]]
        alive_imp = [p for p in self.players if p["role"] == "impostor" and p["alive"]]
        if not alive_imp:
            self.winner, self.end_reason = "crew", "CrewmatesByVote"   # the toy's impostors only leave by ejection
        elif len(alive_imp) >= len(alive_crew):
            self.winner, self.end_reason = "impostor", ("ImpostorsByVote" if self._ejected_last else "ImpostorsByKill")
        elif all(p["tasks_done"] >= p["tasks_total"] for p in crew):
            self.winner, self.end_reason = "crew", "CrewmatesByTask"


class _Handler(socketserver.StreamRequestHandler):
    """One client connection: answers every request line with one reply line, as the real mod does."""

    def handle(self) -> None:
        game: ToyGame = self.server.game  # type: ignore[attr-defined]
        for line in self.rfile:
            try:
                msg = protocol.decode(line)
                kind = msg["type"]
                if kind == "hello":
                    reply = {
                        "type": "hello",
                        "protocol": protocol.PROTOCOL_VERSION,
                        "game_version": "toy",
                        "mod_version": "fake",
                        "features": ["body_positions", "spirit_msg", "frame", "light_radius", "meeting", "sabotage_info", "cooldowns", "reward_facts", "judge_overruled", "role_facts", "closed_doors", "cooldown_full"],
                        "map_size": MAP_SIZE,
                    }
                    if self.server.graphics is not None:
                        reply["graphics"] = self.server.graphics
                elif kind == "reset":
                    game.reset(msg.get("seed"), msg.get("config"))
                    reply = game.state()
                elif kind == "step":
                    game.step(msg["actions"])
                    reply = game.state()
                elif kind == "admin":
                    reply = game.admin(msg)
                elif kind == "close":
                    return
                else:
                    reply = {"type": "error", "message": f"unknown type: {kind}"}
            except Exception as exc:  # noqa: BLE001
                reply = {"type": "error", "message": str(exc)}
            self.wfile.write(protocol.encode(reply))


class FakeModServer(socketserver.ThreadingTCPServer):
    """The fake mod on a local TCP port (`port=0`: any free one, see `.port`). `start()` serves in a background thread; the keyword arguments go to `ToyGame`."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, host: str = "127.0.0.1", port: int = 0, graphics: dict | None = None, **game_kwargs: Any):
        super().__init__((host, port), _Handler)
        self.game = ToyGame(**game_kwargs)
        self.graphics = graphics  # what `hello` says about how the game runs (tests of the execution modes); None = as the fake mod has always been (no such field)

    @property
    def port(self) -> int:
        return self.server_address[1]

    def start(self) -> "FakeModServer":
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        self.shutdown()
        self.server_close()


if __name__ == "__main__":
    server = FakeModServer(port=7777)
    print(f"fake mod on 127.0.0.1:{server.port}")
    server.serve_forever()
