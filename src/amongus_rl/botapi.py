"""Public API to write scripted bots, in the style of the StarCraft II APIs.

A bot is a class that receives an organized **perception** (`Percept`: me, the others I see, the meeting, the sabotage, my tasks, what I can do) and returns an **action** built with
a builder (`Act`). It does not need to know the layout of the observation vector.

    class MyBot(BotAI):
        def on_step(self, p: Percept) -> Act:
            a = Act(self.spec)
            if p.can("report"): a.press("report")
            return a.move(3)

Two leagues (`league`): **"observation"** (only uses what the agent's observation brings and the map floor plan, which a player knows; the fair league, valid for the Turing test) and **"privileged"** (reads the
full state; serves as a teacher or baseline). **Difficulty levels** (`Skill`, `LEVELS`) control reaction delay, mistakes, memory, use of evidence when voting, chat and sabotage.
Registry: `register_bot`, `make_bot("player:hard", ...)`. Never use third-party bots against official servers.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from . import protocol
from .actions import ActionSpec
from .bots import Bot
from .layout import COOLDOWN_FIELDS, DEFAULT_MAP_VIEW, MAP_LAYERS, MEETING_PLAYER_FIELDS, MEETING_SCALARS, SABOTAGE_FIELDS, Layout, move_towards, task_row_room, task_row_type


# ---------------------------------------------------------------- perception
@dataclass
class Other:
    """Another player (index `k` = `player_k`), as the agent sees them."""
    index: int
    visible: bool
    dx: float          # relative position, in game units (0 if not visible)
    dy: float
    alive: bool
    teammate: bool
    spoke: bool

    @property
    def dist(self) -> float:
        return (self.dx ** 2 + self.dy ** 2) ** 0.5


@dataclass
class MeetingView:
    """What the meeting screen shows (`obs["meeting"]`)."""
    active: bool
    state: str                      # "discussion" | "voting" | "results" | "none"
    anonymous: bool
    revealed: bool                  # there is a vote result (of this meeting or the last one)
    last: bool                      # the result is from a previous meeting
    tie: bool
    dead: list[bool]
    voted: list[bool]
    reporter: int                   # index of whoever reported, or -1
    votes: list[float]              # votes received per player (count)
    skips: float
    ejected: int                    # index of the ejected player, or -1
    impostor_known: bool            # the game told whether the ejected player was an impostor
    ejected_impostor: bool
    who_voted: np.ndarray           # matrix (voter x target, last column = skipped); zeros with anonymous votes


@dataclass
class TaskView:
    """One line of the player's task list (`obs["tasks"]`)."""
    done: bool
    progress: float
    type: str
    room: str


@dataclass
class Percept:
    """Everything the bot perceives this step, already decoded."""
    obs: dict[str, np.ndarray]
    info: dict[str, Any]
    layout: Layout
    spec: ActionSpec
    map_size: float
    me: dict[str, float]
    others: list[Other]
    meeting: MeetingView | None
    sabotage: dict[str, Any]
    tasks: list[TaskView]
    cooldowns: dict[str, float]
    chat: list[dict[str, Any]]
    step: int
    index: int = 0

    def name_of(self, k: int) -> str:
        """The name of player `k` as the screen shows it (the environment sends the names in `info["names"]`); `player_k` when it does not."""
        names = self.info.get("names") or []
        return str(names[k]) if 0 <= k < len(names) else f"player_{k}"

    def mentioned(self, text: str) -> list[int]:
        """The players a chat message names, by their display name or by `player_N`."""
        found = [int(g) for g in _PLAYER.findall(text)]
        for k, name in enumerate(self.info.get("names") or []):
            if re.search(rf"(?<!\w){re.escape(str(name))}(?!\w)", text, re.I) and k not in found:
                found.append(k)
        return found

    @property
    def pos(self) -> tuple[float, float]:
        return self.me["x"] * self.map_size, self.me["y"] * self.map_size

    @property
    def bodies(self) -> list[tuple[float, float]]:
        """The bodies in sight, as (dx, dy) from the player, read from the local map's `bodies` layer (the cells are `DEFAULT_MAP_VIEW`'s 0.5 units wide, so the position is good to about half a
        unit). Empty when the environment runs without the map. A killed player is never drawn to the living: what shows a death is the body that appears."""
        layer = self.obs.get("map")
        if layer is None:
            return []
        grid = layer[MAP_LAYERS.index("bodies")]
        size, cell = grid.shape[0], DEFAULT_MAP_VIEW[1]
        rows, cols = np.nonzero(grid > 0.5)
        return [((float(c) + 0.5 - size / 2) * cell, (size - 1 - float(r) + 0.5 - size / 2) * cell) for r, c in zip(rows, cols)]   # row 0 = north

    @property
    def phase(self) -> str:
        return next((p[3:] for p in ("ph_lobby", "ph_playing", "ph_meeting", "ph_ended") if self.me.get(p, 0) > 0.5), "none")

    @property
    def is_impostor(self) -> bool:
        return self.me["is_impostor"] > 0.5

    @property
    def alive(self) -> bool:
        return self.me["alive"] > 0.5

    def can(self, button: str) -> bool:
        """The HUD button is valid now (mask)."""
        return bool(self.obs["action_mask"]["buttons"][protocol.BUTTONS.index(button)])

    def can_target(self, index: int | None) -> bool:
        """`player_index` is a valid target (vote, ability); `None` = skip."""
        m = self.obs["action_mask"]["target"]
        return bool(m[-1] if index is None else m[index + 1])

    @property
    def can_chat(self) -> bool:
        return bool(self.obs["action_mask"]["chat"][0])

    def can_sabotage(self, name: str) -> bool:
        return name in protocol.SABOTAGES and bool(self.obs["action_mask"]["sabotage"][protocol.SABOTAGES.index(name)])

    @property
    def pending_tasks(self) -> list[TaskView]:
        return [t for t in self.tasks if not t.done]


class Perceiver:
    """Turns the environment's `(obs, info)` into a `Percept`. Uses the observation's `meeting`, `sabotage`, `tasks` keys and the cooldowns."""

    def __init__(self, layout: Layout, map_size: float):
        self.layout, self.map_size = layout, float(map_size)

    def __call__(self, obs: dict[str, np.ndarray], info: dict[str, Any] | None, step: int, index: int = 0) -> Percept:
        lay, ms = self.layout, self.map_size
        rs = ms * lay.rel_scale  # relative positions come normalized by `rel_scale` x `map_size`
        me = lay.self_view(obs["obs"])
        others = []
        for j, row in enumerate(lay.slots(obs["obs"])):
            idx = j if j < index else j + 1   # the slots skip the player itself
            others.append(Other(idx, row[0] > 0.5, float(row[1]) * rs, float(row[2]) * rs, row[3] > 0.5, row[4] > 0.5, row[5] > 0.5))
        cd = {key: float(me.get(f, 0.0)) for key, f in zip(("kill", "ability", "ability2", "sabotage"), COOLDOWN_FIELDS)}
        return Percept(obs, info or {}, lay, lay.actions, ms, me, others, self._meeting(obs), self._sabotage(obs), self._tasks(obs), cd, list((info or {}).get("chat", [])), step, index)

    def _meeting(self, obs: dict[str, np.ndarray]) -> MeetingView | None:
        v = obs.get("meeting")
        if v is None or not np.asarray(v).any():
            return None
        n = self.layout.num_players
        sc = {k: float(v[i]) for i, k in enumerate(MEETING_SCALARS)}
        base, pf = len(MEETING_SCALARS), len(MEETING_PLAYER_FIELDS)

        def col(name: str) -> list[float]:
            j = MEETING_PLAYER_FIELDS.index(name)
            return [float(v[base + p * pf + j]) for p in range(n)]

        votes = col("votes")
        ej = col("ejected")
        state = "discussion" if sc["discussion"] else "voting" if sc["voting"] else "results" if sc["results"] else "none"
        rep = col("reporter")
        return MeetingView(sc["active"] > 0, state, sc["anonymous"] > 0, sc["revealed"] > 0, sc["last"] > 0, sc["tie"] > 0, [x > 0.5 for x in col("dead")], [x > 0.5 for x in col("voted")],
                           next((i for i, x in enumerate(rep) if x > 0.5), -1), [round(x * n) for x in votes], sc["skips"] * n, next((i for i, x in enumerate(ej) if x > 0.5), -1),
                           sc["impostor_known"] > 0, sc["ejected_impostor"] > 0, np.asarray(v[base + n * pf:]).reshape(n, n + 1))

    def _sabotage(self, obs: dict[str, np.ndarray]) -> dict[str, Any]:
        v = obs.get("sabotage")
        if v is None:
            return {"active": False, "kind": None, "countdown": 0.0, "cooldown": 0.0, "doors_closed": []}
        idx = {k: i for i, k in enumerate(SABOTAGE_FIELDS)}
        kind = next((k for k in protocol.SABOTAGE_SYSTEMS if v[idx[f"kind_{k}"]] > 0.5), None)
        return {"active": v[idx["active"]] > 0.5, "kind": kind, "countdown": float(v[idx["countdown"]]), "cooldown": float(v[idx["cooldown"]]),
                "doors_closed": [i for i in range(protocol.N_DOORS) if v[idx[f"door_{i}"]] > 0.5]}

    def _tasks(self, obs: dict[str, np.ndarray]) -> list[TaskView]:
        t = obs.get("tasks")
        if t is None:
            return []
        out = []
        for row in t:
            if row[0] < 0.5:
                continue
            out.append(TaskView(row[1] > 0.5, float(row[2]), task_row_type(row), task_row_room(row)))
        return out


# ---------------------------------------------------------------- action builder
class Act:
    """Builds the step's action (`Act(spec).move(3).press("use").say("hi").build()`). Every part is independent, as in the action space."""

    def __init__(self, spec: ActionSpec):
        self.spec = spec
        self.a = spec.noop()

    def move(self, direction: int) -> "Act":
        self.a["move"] = int(direction)
        return self

    def move_towards(self, dx: float, dy: float) -> "Act":
        self.a["move"] = move_towards(dx, dy)
        return self

    def press(self, *buttons: str) -> "Act":
        for b in buttons:
            self.a["buttons"][protocol.BUTTONS.index(b)] = 1
        return self

    def click(self, x: float, y: float) -> "Act":
        self.a["mouse"] = {"event": protocol.MOUSE_EVENTS.index("click"), "pos": np.array([x, y], dtype=np.float32)}
        return self

    def say(self, text: str) -> "Act":
        self.a["chat"] = text[: protocol.MAX_CHAT]
        return self

    def vote(self, player: int | None) -> "Act":
        """Semantic vote/target (assistance): `player_k` or `None` = skip."""
        self.a["target"] = self.spec.n_target - 1 if player is None else int(player) + 1
        return self

    def sabotage(self, name: str) -> "Act":
        self.a["sabotage"] = protocol.SABOTAGES.index(name)
        return self

    def vent_to(self, direction: str) -> "Act":
        self.a["vent_to"] = protocol.VENT_TO.index(direction)
        return self

    def images(self, *ids: int) -> "Act":
        """Spirit Guide (assistance): up to 3 images (indices 0..55 of the game's set)."""
        for k, i in enumerate(ids[: protocol.SPIRIT_IMAGES_PER_MESSAGE]):
            self.a["images"][k] = int(i) + 1
        return self

    def build(self) -> dict[str, Any]:
        return self.a


# ---------------------------------------------------------------- difficulty
@dataclass(frozen=True)
class Skill:
    """Difficulty parameters. The higher the level, the faster it reacts, the fewer mistakes, the more it remembers and the more it votes on evidence."""
    name: str
    reaction: int          # decides every `reaction` steps (repeats the movement in between); 1 = every step
    error_rate: float      # probability of swapping the movement for a random one
    memory: int            # steps it remembers where it saw each player
    evidence: float        # probability of voting based on evidence (otherwise skips or guesses)
    talk: float            # probability of speaking in the meeting
    gullible: float        # weight of the others' accusations in the chat
    sabotage: float        # probability, per step, of sabotaging when it can (impostor)
    kill_patience: float   # 1 = the impostor only kills when alone with the victim; 0 = kills as soon as it can
    repair_delay: int = 12  # steps (1 step = 1/6 s) between a sabotage starting and a crewmate heading for its repair console; a slow reaction can lose a reactor or oxygen sabotage


LEVELS: dict[str, Skill] = {
    "beginner": Skill("beginner", 8, 0.35, 30, 0.10, 0.05, 0.9, 0.001, 0.0, repair_delay=60),
    "easy": Skill("easy", 4, 0.20, 90, 0.35, 0.15, 0.7, 0.003, 0.2, repair_delay=36),
    "medium": Skill("medium", 2, 0.08, 300, 0.65, 0.30, 0.4, 0.006, 0.5, repair_delay=18),
    "hard": Skill("hard", 1, 0.02, 900, 0.90, 0.45, 0.2, 0.010, 0.8, repair_delay=8),
    "expert": Skill("expert", 1, 0.0, 3000, 1.00, 0.60, 0.1, 0.015, 1.0, repair_delay=3),
}


# ---------------------------------------------------------------- memory and suspicions
@dataclass
class Memory:
    """What the bot remembers (only what it saw): where each player was last, who died in sight and who was near, and the suspicions."""
    last_seen: dict[int, tuple[float, float, int]] = field(default_factory=dict)   # index -> (x, y, step)
    bodies: list[tuple[float, float]] = field(default_factory=list)   # the bodies it has already noticed (world positions)
    suspicion: dict[int, float] = field(default_factory=dict)
    alive_prev: dict[int, bool] = field(default_factory=dict)
    deaths: list[tuple[int, tuple[float, float], int]] = field(default_factory=list)  # (victim, position, step)
    seen_near: set[int] = field(default_factory=set)    # players this bot itself saw next to someone who died in sight (the only ones it may say it "saw near the body")
    accused: set[int] = field(default_factory=set)      # players someone else accused in the chat (what the bot may repeat, as an opinion)

    def suspect(self, k: int, w: float) -> None:
        self.suspicion[k] = self.suspicion.get(k, 0.0) + w


_ACCUSE = re.compile(r"\b(sus|suspicious|saw|near the body|killed|impostor)", re.I)
_PLAYER = re.compile(r"player_?(\d+)")   # the game's own chat box may drop the underscore ("player4"): read both


# ---------------------------------------------------------------- public base class
class BotAI(Bot):
    """Base for scripted bots. Override `on_step(p) -> Act` (and, if you want, `on_start`, `on_meeting`). `act(obs, info)` already returns the action in the environment's format.

    `bind(geometry=..., map_size=...)` hands over the map floor plan (to walk to a place); `league` says whether the bot only uses what the agent observes."""

    league = "observation"

    def __init__(self, layout: Layout, seed: int | None = None, skill: Skill | str = "medium", index: int = 0):
        super().__init__(layout, seed)
        self.skill = LEVELS[skill] if isinstance(skill, str) else skill
        self.index = index
        self.geometry = None
        self.map_size = 20.0
        self.perceive = Perceiver(layout, self.map_size)
        self.memory = Memory()
        self._step = 0
        self._held: dict[str, Any] | None = None
        self.on_start()

    def bind(self, geometry: Any = None, map_size: float | None = None, **_: Any) -> None:
        self.geometry = geometry
        if map_size is not None:
            self.map_size = float(map_size)
            self.perceive = Perceiver(self.layout, self.map_size)

    def reset(self) -> None:
        super().reset()
        self.memory, self._step, self._held = Memory(), 0, None
        self.on_start()

    # ---- hooks
    def on_start(self) -> None:
        """Start of an episode."""

    def on_step(self, p: Percept) -> Act | dict[str, Any]:
        raise NotImplementedError

    # ---- environment entry point
    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any] | None = None) -> dict[str, Any]:
        self._step += 1
        p = self.perceive(obs, info, self._step, self.index)
        self._observe(p)
        out = self.on_step(p)
        out = out.build() if isinstance(out, Act) else out
        return self._apply_skill(p, out)

    def _observe(self, p: Percept) -> None:
        """Updates the memory with what is seen now (who is where, who died in sight and who was near)."""
        mem = self.memory
        # In a meeting everybody sits around the table, the dead included, and a ghost sees the whole map: neither is something the bot SAW happen in the field, so only a living
        # player in the middle of the match gets to record where others were and who died next to whom.
        watching = p.phase == "playing" and p.alive
        for o in p.others:
            if o.visible and watching:
                mem.last_seen[o.index] = (p.pos[0] + o.dx, p.pos[1] + o.dy, p.step)
            if o.visible:
                mem.alive_prev[o.index] = o.alive
        # A death in sight shows as a body that was not there a moment ago (the victim itself is no longer drawn). The victim is whoever it last saw alive next to that spot and no longer sees;
        # whoever is within 3 units of the body is a suspect (the killer, if in sight, almost certain).
        if watching:
            for dx, dy in p.bodies:
                spot = (p.pos[0] + dx, p.pos[1] + dy)
                if any(math.dist(spot, b) < 1.0 for b in mem.bodies):
                    continue
                mem.bodies.append(spot)
                lost = [o for o in p.others if not o.visible and mem.alive_prev.get(o.index) and o.index in mem.last_seen and math.dist(spot, mem.last_seen[o.index][:2]) < 2.5]
                if not lost:
                    continue      # a body it did not see appear (found, not witnessed)
                victim = min(lost, key=lambda o: math.dist(spot, mem.last_seen[o.index][:2]))
                mem.deaths.append((victim.index, spot, p.step))
                for q in p.others:
                    if q.index != victim.index and q.visible and q.alive and math.hypot(q.dx - dx, q.dy - dy) < 3.0:
                        mem.suspect(q.index, 3.0)
                        mem.seen_near.add(q.index)
        for m in p.chat:  # the others' accusations in the chat weigh according to how much the bot believes them (`gullible`)
            txt = str(m.get("text", ""))
            if _ACCUSE.search(txt) and m.get("from") != f"player_{self.index}":
                for g in p.mentioned(txt):
                    mem.suspect(g, self.skill.gullible)
                    mem.accused.add(g)

    def _apply_skill(self, p: Percept, a: dict[str, Any]) -> dict[str, Any]:
        """Reaction delay (repeats the movement between decisions) and mistakes (random movement). Only touches movement, never the meeting actions."""
        s = self.skill
        if p.phase != "playing":
            return a
        if s.reaction > 1 and self._held is not None and self._step % s.reaction != 0:
            a = dict(a, move=self._held["move"])
        else:
            self._held = {"move": a["move"]}
        if s.error_rate > 0 and self.rng.random() < s.error_rate:
            a = dict(a, move=int(self.rng.integers(0, 9)))
        return a


# ---------------------------------------------------------------- registry
@dataclass
class BotSpec:
    """A registered bot: its factory and league (see `register_bot`)."""
    name: str
    factory: Callable[..., Bot]
    league: str
    description: str


BOT_REGISTRY: dict[str, BotSpec] = {}


def register_bot(name: str, factory: Callable[..., Bot], league: str = "observation", description: str = "") -> None:
    """Registers a bot by name (e.g. `register_bot("mine", MyBot)`), for `make_bot("mine")` and tournaments."""
    if league not in ("observation", "privileged"):
        raise ValueError("league must be 'observation' or 'privileged'")
    BOT_REGISTRY[name] = BotSpec(name, factory, league, description)


def make_bot(spec: str, layout: Layout, seed: int | None = None, index: int = 0, **kw: Any) -> Bot:
    """`spec` = `name` or `name:level` (e.g. `player:hard`). Levels: easy, normal, hard for `player`; beginner, easy, medium, hard, expert (`LEVELS`) for the bots built on `BotAI`."""
    name, _, level = spec.partition(":")
    if name not in BOT_REGISTRY:
        raise KeyError(f"unknown bot {name!r}; registered: {sorted(BOT_REGISTRY)}")
    entry = BOT_REGISTRY[name]
    if level:
        kw["skill"] = level
    try:
        return entry.factory(layout, seed=seed, index=index, **kw)
    except TypeError:
        return entry.factory(layout, seed=seed, **kw)


def _player_bot(*args: Any, **kw: Any) -> Bot:
    from .playerbot import PlayerBot  # imported on use: the package is built on this module

    return PlayerBot(*args, **kw)


def _register_builtin() -> None:
    from .bots import RandomBot, RuleBot

    register_bot("random", RandomBot, "observation", "random valid actions (lowest level)")
    register_bot("rule", RuleBot, "observation", "simple walker: uses what it can, the impostor chases and kills")
    register_bot("player", _player_bot, "observation", "plays the normal game in both roles, with memory, meetings and purposeful sabotage; levels easy, normal, hard")


_register_builtin()
