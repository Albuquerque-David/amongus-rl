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
Registry: `register_bot`, `make_bot("smart:hard", ...)`. Never use third-party bots against official servers.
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

# The task type of the console that repairs each sabotage a crewmate can fix; the map floor plan lists these consoles like any other.
REPAIR_TASKS = {"lights": "FixLights", "comms": "FixComms", "reactor": "ResetReactor", "oxygen": "RestoreOxy"}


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


# What a SmartBot says when it has nothing to report: no sighting, no accusation (the shared `bots.PHRASES` of the random bots include "saw someone in electrical", which would be an invented claim).
NEUTRAL_PHRASES = ("hi", "where?", "who?", "where was everyone?", "vote skip")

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
        if getattr(self, "_working", None) is not None or (getattr(self, "_repair_target", None) is not None and p.can("close")):
            self._held = {"move": 0}                    # busy at a console: neither a late reaction nor a slip makes it wander off in the middle of the task
            return a
        if s.reaction > 1 and self._held is not None and self._step % s.reaction != 0:
            a = dict(a, move=self._held["move"])
        else:
            self._held = {"move": a["move"]}
        if s.error_rate > 0 and self.rng.random() < s.error_rate:
            a = dict(a, move=int(self.rng.integers(0, 9)))
        return a


# ---------------------------------------------------------------- bot with judgement (meeting, chat, sabotage)
class SmartBot(BotAI):
    """Plays both roles using only what the agent observes ("observation" league).

    Crewmate: goes to its tasks (the list comes from the `tasks` observation, the console position from the map floor plan), reports bodies, and in the meeting votes for whoever has the most suspicion (saw die nearby,
    was near the body, was accused in the chat and believed) or skips. Impostor: roams, kills when it pays off (`kill_patience`), sometimes sabotages, never reports (it leaves the body for the crew to find), and in the meeting accuses and votes for a crewmate, never a teammate.
    The level (`Skill`) regulates reaction, mistakes, memory, use of evidence, chat and sabotage.

    `chat="template"` (default): it speaks with its fixed lines. `chat="llm"` with `llm=LLMChat(...)` (see `amongus_rl.llm`): when it decides to speak in a meeting (the level's `talk`), a
    language model writes the message from what this player observed; `llm_options` go to its `LLMSpeaker` (e.g. `wait_for_response=True`). Everything else is unchanged."""

    def __init__(self, layout: Layout, seed: int | None = None, skill: Skill | str = "medium", index: int = 0, chat: str = "template", llm: Any = None,
                 llm_options: dict[str, Any] | None = None):
        if chat not in ("template", "llm"):
            raise ValueError("chat must be 'template' or 'llm'")
        if chat == "llm" and llm is None:
            raise ValueError("chat='llm' needs llm=LLMChat(...) (amongus_rl.llm)")
        super().__init__(layout, seed=seed, skill=skill, index=index)
        self.chat_mode = chat
        self.speaker = None
        if chat == "llm":
            from .llm import LLMSpeaker

            self.speaker = LLMSpeaker(llm, layout, index, **dict(llm_options or {}, auto=False))

    def reset(self) -> None:
        super().reset()
        if getattr(self, "speaker", None) is not None:
            self.speaker.reset()

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.speaker is None:
            return super().act(obs, info)
        self.speaker.observe(obs, info)     # the chat it read and its own memory, for the model
        out = super().act(obs, info)
        return dict(out, chat=self.speaker.take())   # the model owns the chat: its reply when ready, "" otherwise

    def on_start(self) -> None:
        self._task_nav = None
        self._task = None
        self._roam_nav = None
        self._said = False
        self._llm_due = False      # chat="llm": it decided to speak in this meeting and the request has not started yet
        self._voted = False
        self._cool: dict[tuple[str, str], int] = {}
        self._working: dict[str, Any] | None = None   # the task it pressed `use` for and is now doing at the console (it must stay put until it advances)
        self._repair_since: int | None = None       # step at which the sabotage in progress was first seen
        self._repair_target: tuple[tuple[float, float], float] | None = None   # (console position, usable distance) of the repair it is going to
        self._repair_nav = None

    # ---- decision
    def on_step(self, p: Percept) -> Act:
        a = Act(self.spec)
        if p.phase == "meeting" or (p.meeting is not None and p.meeting.active):
            self._working = None                       # a meeting cancels what was being done
            return self._meeting(p, a)
        self._said = self._voted = self._llm_due = False
        if p.phase != "playing":
            return a
        if p.can("close") and self._task is None and self._repair_target is None:
            a.press("close")
        if p.can("report") and not p.is_impostor:   # an impostor never reports (not even its own kill): the crew has to find the body
            a.press("report")
        if p.is_impostor:
            return self._impostor(p, a)
        fixing = self._repair(p, a)
        if fixing is not None:
            return fixing
        return self._crew(p, a)

    # ---- meeting
    def _suspects(self, p: Percept) -> list[tuple[float, int]]:
        m = p.meeting
        out = []
        for k in range(self.layout.num_players):
            if k == self.index or (m is not None and m.dead[k]):
                continue
            if p.is_impostor and self._is_teammate(p, k):
                continue
            out.append((self.memory.suspicion.get(k, 0.0), k))
        return sorted(out, reverse=True)

    @staticmethod
    def _is_teammate(p: Percept, k: int) -> bool:
        return any(o.index == k and o.teammate for o in p.others)

    def _claim(self, p: Percept, suspects: list[tuple[float, int]]) -> str | None:
        """What a crewmate may honestly say about a suspect: "saw X near the body" only for someone IT saw next to a death; otherwise, if someone else accused X, it repeats that as an opinion
        ("I think X is suspicious"); with neither, nothing (it says a neutral phrase). Suspicion alone (for example the small weight given to whoever reported the body) is never worded as a sighting."""
        mem = self.memory
        for score, k in suspects:
            if score > 0 and k in mem.seen_near:
                return f"saw {p.name_of(k)} near the body"
        for score, k in suspects:
            if score > 0 and k in mem.accused:
                return f"I think {p.name_of(k)} is suspicious"
        return None

    def _meeting(self, p: Percept, a: Act) -> Act:
        m = p.meeting
        if m is not None and m.reporter >= 0 and m.reporter != self.index and not p.is_impostor:
            self.memory.suspect(m.reporter, 0.3)   # whoever reports may also be the killer clearing themselves; small weight
        suspects = self._suspects(p)
        s = self.skill
        speaker = getattr(self, "speaker", None)
        if speaker is not None and self._llm_due and speaker.request():
            self._llm_due = False                 # it had decided to speak and the speaker's rules (e.g. `delay_steps`) now allow the request
        if p.can_chat and not self._said and self.rng.random() < s.talk:
            self._said = True
            if speaker is not None:
                self._llm_due = not speaker.request()   # the model writes the message (it arrives in this step or a later one, see `LLMSpeaker`)
            elif p.is_impostor and suspects:
                tgt = suspects[int(self.rng.integers(0, len(suspects)))][1]
                a.say(f"I think {p.name_of(tgt)} is suspicious")
            else:
                a.say(self._claim(p, suspects) or str(self.rng.choice(NEUTRAL_PHRASES)))
        voting = m is None or m.state in ("voting", "discussion", "none")
        if voting and not self._voted and any(p.can_target(k) for k in range(self.layout.num_players)):
            choice: int | None = None
            if p.is_impostor:  # impostor: votes for the most accused crewmate (follows the majority), otherwise draws a non-teammate
                pool = [k for _, k in suspects if p.can_target(k)]
                if pool and self.rng.random() < 0.8:
                    choice = pool[0] if self.memory.suspicion.get(pool[0], 0.0) > 0 else pool[int(self.rng.integers(0, len(pool)))]
            elif suspects and self.rng.random() < s.evidence and suspects[0][0] >= 1.0 and p.can_target(suspects[0][1]):
                choice = suspects[0][1]
            a.vote(choice if (choice is None or p.can_target(choice)) else None)
            self._voted = True
        return a

    # ---- repairing sabotages
    _AT_CONSOLE = 1.6      # a player this close to a console counts as being at it

    def _repair(self, p: Percept, a: Act) -> Act | None:
        """A living crewmate goes and repairs the sabotage in progress (lights, communications, reactor, oxygen) once its reaction time (`Skill.repair_delay`) has passed: it walks to the repair console
        (from the map floor plan, like its tasks), presses `use` and stays there while the repair runs. The reactor and oxygen have two consoles and need both covered: a crewmate heads for the nearer one
        (its own player number breaks ties) and changes to the other as soon as it SEES someone already at its console, the way people sort it out. Returns the action, or None when there is nothing to
        repair (or it is not time yet) and the bot carries on with its tasks."""
        sab = p.sabotage
        if p.is_impostor or not p.alive or self.geometry is None or not sab["active"] or sab["kind"] not in REPAIR_TASKS:
            self._repair_since = self._repair_target = self._repair_nav = None
            return None
        if self._repair_since is None:
            self._repair_since = self._step
        if self._step - self._repair_since < self.skill.repair_delay:
            return None
        consoles = self._repair_consoles(sab["kind"])
        if not consoles:
            return None
        self._working = None                                # a repair takes over from the task
        if self._repair_target is None or self._repair_taken(p, consoles):
            self._pick_repair(p, consoles)
            if self._repair_target is None:
                return None
        (cx, cy), usable = self._repair_target
        if p.can("use") and ((cx - p.pos[0]) ** 2 + (cy - p.pos[1]) ** 2) ** 0.5 <= usable + 0.3:
            return a.press("use")
        if p.can("close"):                                  # the repair minigame is open (or the dummy is busy at the console): stay put until it is over
            return a
        move, arrived = self._repair_nav.step(p.pos)
        if self._repair_nav.failed:
            self._repair_target = self._repair_nav = None
            return None
        return a if arrived else a.move(move)

    def _repair_consoles(self, kind: str) -> list[tuple[float, float]]:
        cs = sorted((c for c in self.geometry.meta.get("consoles", []) if REPAIR_TASKS[kind] in (c.get("task_types") or [])), key=lambda c: (c.get("id", 0), tuple(c["pos"])))
        return [(float(c["pos"][0]), float(c["pos"][1])) for c in cs]

    def _at(self, p: Percept, console: tuple[float, float]) -> list[int]:
        """Players this bot can see standing at the console (it counts itself as at it when it is)."""
        near = [o.index for o in p.others if o.visible and o.alive and not o.teammate
                and ((p.pos[0] + o.dx - console[0]) ** 2 + (p.pos[1] + o.dy - console[1]) ** 2) ** 0.5 <= self._AT_CONSOLE]
        if ((p.pos[0] - console[0]) ** 2 + (p.pos[1] - console[1]) ** 2) ** 0.5 <= self._AT_CONSOLE:
            near.append(self.index)
        return near

    def _is_taken(self, p: Percept, console: tuple[float, float]) -> bool:
        """Someone else is at this console and it is not this bot's to keep (at a console shared by two, the lower player number stays)."""
        at = self._at(p, console)
        others_at = [i for i in at if i != self.index]
        return bool(others_at) and not (self.index in at and self.index < min(others_at))

    def _repair_taken(self, p: Percept, consoles: list[tuple[float, float]]) -> bool:
        """The console this bot is heading for is taken and the other one is free: time to change."""
        if len(consoles) < 2 or self._repair_target is None:
            return False
        mine = self._repair_target[0]
        return self._is_taken(p, mine) and any(not self._at_others(p, c) for c in consoles if c != mine)

    def _at_others(self, p: Percept, console: tuple[float, float]) -> list[int]:
        """The other players this bot can see standing at the console."""
        return [i for i in self._at(p, console) if i != self.index]

    def _pick_repair(self, p: Percept, consoles: list[tuple[float, float]]) -> None:
        """Chooses the repair console to head for (the nearer one, its own player number breaking ties, avoiding a taken one) and plans the path to it."""
        from .mapgeo import Navigator

        def cost(c: tuple[float, float], k: int) -> float:
            d = ((c[0] - p.pos[0]) ** 2 + (c[1] - p.pos[1]) ** 2) ** 0.5
            return d * (1.0 if k == self.index % len(consoles) else 1.25) + (1000.0 if len(consoles) > 1 and self._is_taken(p, c) else 0.0)

        previous = self._repair_target[0] if self._repair_target else None
        order = sorted(range(len(consoles)), key=lambda k: cost(consoles[k], k))
        if previous is not None and len(order) > 1 and consoles[order[0]] == previous:    # it was told to change: take the other one
            order = order[1:] + order[:1]
        for k in order:
            loc = consoles[k]
            path, radius, rules = self.geometry.path_to_console(p.pos, loc)
            if path is None:
                continue
            nav = Navigator(self.geometry)
            nav.set_goal(loc, radius, need_los=rules["check_walls"], y_below=rules["pos"][1] - 0.1 if rules["only_from_below"] else None)
            self._repair_target, self._repair_nav = (loc, rules["usable_distance"]), nav
            return

    # ---- crewmate
    WORK_TIMEOUT = 180     # steps (30 s of game time) it waits for a task to advance before giving up on it; the longest assisted task takes 12 s

    def _crew(self, p: Percept, a: Act) -> Act:
        working = self._working_on_task(p, a)
        if working is not None:
            return working
        pending = p.pending_tasks
        if self._task is not None and not any(t.type == self._task[0] and t.room == self._task[1] and not t.done for t in p.tasks):
            self._task = self._task_nav = None            # the task was completed (or changed step)
        if self._task is None and pending and self.geometry is not None:
            self._pick(p, pending)
        if self._task is not None and self._task_nav is not None:
            goal = self._task[2]
            dist = ((goal[0] - p.pos[0]) ** 2 + (goal[1] - p.pos[1]) ** 2) ** 0.5
            if p.can("use") and dist <= self._task[3] + 0.3:
                view = next((t for t in p.tasks if t.type == self._task[0] and t.room == self._task[1]), None)
                self._working = {"type": self._task[0], "room": self._task[1], "since": self._step, "progress": view.progress if view else 0.0, "tries": 0}
                return a.press("use")
            move, arrived = self._task_nav.step(p.pos)
            if self._task_nav.failed or (arrived and not p.can("use")):
                self._cool[(self._task[0], self._task[1])] = self._step + 300
                self._task = self._task_nav = None
                return a
            return a.move(move)
        return a.move(self._roam(p))

    def _working_on_task(self, p: Percept, a: Act) -> Act | None:
        """After pressing `use` the minigame opens (or the dummy starts working) and `use` stops being offered: that is NOT "arrived but cannot use". The bot stays at the console until the task
        advances, retries the press if it did not take, and gives up after `WORK_TIMEOUT` steps. Returns the action, or None when it is not working on anything."""
        w = self._working
        if w is None:
            return None
        view = next((t for t in p.tasks if t.type == w["type"] and t.room == w["room"]), None)
        if view is None or view.done or view.progress > w["progress"] + 1e-6:   # done, or moved on to its next step
            self._working = self._task = self._task_nav = None
            return None
        waited = self._step - w["since"]
        if waited > self.WORK_TIMEOUT:
            self._cool[(w["type"], w["room"])] = self._step + 300
            self._working = self._task = self._task_nav = None
            return None
        if p.can("use") and not p.can("close") and waited >= 3 and waited % 6 == 3 and w["tries"] < 3:   # the press did not take: again
            w["tries"] += 1
            return a.press("use")
        return a                                              # stands still while the task runs

    def _pick(self, p: Percept, pending: list[TaskView]) -> None:
        """Picks the pending task whose console (from the map floor plan) is nearest in a straight line and plans the path to it."""
        from .mapgeo import Navigator

        best = None
        for t in pending:
            if self._cool.get((t.type, t.room), -1) > self._step:
                continue
            for c in self.geometry.meta.get("consoles", []):
                if t.type in (c.get("task_types") or []) and c.get("room") == t.room:
                    d = (c["pos"][0] - p.pos[0]) ** 2 + (c["pos"][1] - p.pos[1]) ** 2
                    if best is None or d < best[0]:
                        best = (d, t, tuple(c["pos"]))
        if best is None:
            return
        _, t, loc = best
        path, radius, rules = self.geometry.path_to_console(p.pos, loc)
        if path is None:
            self._cool[(t.type, t.room)] = self._step + 300
            return
        nav = Navigator(self.geometry)
        nav.set_goal(loc, radius, need_los=rules["check_walls"], y_below=rules["pos"][1] - 0.1 if rules["only_from_below"] else None)
        self._task, self._task_nav = (t.type, t.room, loc, rules["usable_distance"]), nav

    def _roam(self, p: Percept) -> int:
        """Walks to random reachable points of the map (with no map: random moves now and then)."""
        if self.geometry is None:
            return int(self.rng.integers(0, 9)) if self.rng.random() < 0.2 else (self._held or {"move": 0})["move"]
        from .mapgeo import Navigator

        nav = getattr(self, "_roam_nav", None)
        if nav is not None:
            move, arrived = nav.step(p.pos)
            if not arrived and not nav.failed:
                return move
        js, is_ = self.geometry.reach_cells()
        k = int(self.rng.integers(0, len(js)))
        nav = Navigator(self.geometry)
        nav.set_goal(self.geometry.world(int(js[k]), int(is_[k])), 0.5)
        self._roam_nav = nav
        return nav.step(p.pos)[0]

    # ---- impostor
    def _impostor(self, p: Percept, a: Act) -> Act:
        """Kills when it pays off (`kill_patience`), sabotages now and then, closes in on a visible crewmate it cannot kill yet, otherwise roams."""
        s = self.skill
        targets = [o for o in p.others if o.visible and o.alive and not o.teammate]
        if p.can("kill") and targets:
            alone = len(targets) == 1
            if alone or self.rng.random() > s.kill_patience:
                a.press("kill")
        if self.rng.random() < s.sabotage:
            for name in ("lights", "comms", "reactor", "oxygen"):
                if p.can_sabotage(name):
                    a.sabotage(name)
                    break
        if targets and not p.can("kill"):
            near = min(targets, key=lambda o: o.dist)
            if near.dist > 1.0:
                return a.move_towards(near.dx, near.dy)
        return a.move(self._roam(p))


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
    """`spec` = `name` or `name:level` (e.g. `smart:hard`). Levels: easy, normal, hard for `player`; beginner, easy, medium, hard, expert for `smart`."""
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
    from .bots import RandomBot, RuleBot, TaskBot

    register_bot("random", RandomBot, "observation", "random valid actions (lowest level)")
    register_bot("rule", RuleBot, "observation", "simple walker: uses what it can, the impostor chases and kills")
    register_bot("player", _player_bot, "observation", "plays the normal game in both roles, with memory, meetings and purposeful sabotage; levels easy, normal, hard")
    register_bot("task", TaskBot, "privileged", "crewmate that walks to the tasks and does them (reads the environment's task list); the impostor kills")
    register_bot("smart", SmartBot, "observation", "plays both roles from the observation, with meeting, chat and sabotage; levels beginner..expert")


_register_builtin()
