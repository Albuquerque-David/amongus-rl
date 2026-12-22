"""Interface assistance mode: configuration of assisted tasks.

In `assisted` mode, using a task console opens the minigame normally and, after X seconds **of game time**, the mod completes the step by itself.
X comes from a YAML: global value, per category, per task type and per map. The default level is `human` (the agent handles the interface; nothing is assisted).

Order of resolution of the time (most specific to most general):
    maps.<Map>.tasks.<Type>  >  tasks.<Type>  >  by_length.<Category>  >  default_seconds

The time is **per minigame opening**. In multi-console tasks (UploadData, FuelEngines, DivertPower...) every step is a visit and the time repeats.
In **single-session** tasks (`single_session`: 6 leaves, 20 asteroids, 5 reactor rounds), the game's steps are items of the same opening: the time covers the
whole session and, when it ends, the mod completes all remaining steps at once, like a player who does everything without leaving the minigame.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

LEVELS = ("human", "assisted", "instant")
LENGTHS = ("Common", "Short", "Long")
REPAIR_KINDS = ("lights", "comms", "reactor", "oxygen")   # the sabotages a crewmate repairs at a console


@dataclass
class AssistConfig:
    """The assistance level and its times (game seconds). See this module's docstring for how a time is chosen."""

    level: str = "human"
    default_seconds: float = 8.0
    emergency_seconds: float = 3.0   # emergency button: time (game seconds) until the meeting is called
    meeting: bool = True             # assisted meeting: the agent votes through a semantic action; "Proceed" is automatic
    by_length: dict[str, float] = field(default_factory=dict)
    tasks: dict[str, float] = field(default_factory=dict)
    maps: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)
    single_session: tuple[str, ...] = ()   # types whose minigame does all steps in one opening (the time covers the whole session)
    repairs: dict[str, float] = field(default_factory=dict)   # game seconds a sabotage repair takes at its console, per kind (`REPAIR_KINDS`); a kind that is not listed takes `default_seconds`

    def __post_init__(self) -> None:
        if self.level not in LEVELS:
            raise ValueError(f"invalid assistance level: {self.level!r}; valid: {LEVELS}")
        if self.default_seconds < 0 or self.emergency_seconds < 0:
            raise ValueError("default_seconds and emergency_seconds must be >= 0")
        self.single_session = tuple(sorted(set(self.single_session)))
        for length in self.by_length:
            if length not in LENGTHS:
                raise ValueError(f"unknown category in by_length: {length!r}; valid: {LENGTHS}")
        for kind in self.repairs:
            if kind not in REPAIR_KINDS:
                raise ValueError(f"unknown sabotage repair in repairs: {kind!r}; valid: {REPAIR_KINDS}")
        for table in [self.by_length, self.tasks, self.repairs, *(m.get("tasks", {}) for m in self.maps.values())]:
            for key, value in table.items():
                if float(value) < 0:
                    raise ValueError(f"negative time for {key!r}")

    @property
    def active(self) -> bool:
        """Some assistance is on (any level but `human`)."""
        return self.level != "human"

    def seconds(self, map_name: str | None, task_type: str, length: str | None = None) -> float:
        """Game seconds per minigame opening (the whole session, for `single_session`). At level `instant` it is always 0."""
        if self.level == "instant":
            return 0.0
        if map_name and task_type in self.maps.get(map_name, {}).get("tasks", {}):
            return float(self.maps[map_name]["tasks"][task_type])
        if task_type in self.tasks:
            return float(self.tasks[task_type])
        if length and length in self.by_length:
            return float(self.by_length[length])
        return float(self.default_seconds)

    def repair_seconds(self, kind: str) -> float:
        """Game seconds a sabotage repair takes at its console. At level `instant` it is always 0."""
        if self.level == "instant":
            return 0.0
        return float(self.repairs.get(kind, self.default_seconds))

    def to_payload(self) -> dict[str, Any]:
        """What the mod receives (it resolves the map and category at run time)."""
        return {
            "level": self.level,
            "default_seconds": self.default_seconds,
            "emergency_seconds": self.emergency_seconds,
            "meeting": self.meeting,
            "by_length": dict(self.by_length),
            "tasks": dict(self.tasks),
            "maps": {m: {"tasks": dict(v.get("tasks", {}))} for m, v in self.maps.items()},
            "single_session": list(self.single_session),
            "repairs": dict(self.repairs),
        }

    def signature(self) -> str:
        """Short identifier of the configuration, to record in results and match files."""
        blob = json.dumps(self.to_payload(), sort_keys=True).encode()
        return f"{self.level}:{hashlib.sha1(blob).hexdigest()[:8]}"

    @classmethod
    def from_yaml(cls, path: str | Path, level: str | None = None) -> "AssistConfig":
        """Reads a configuration YAML (`config/assist_tasks.yaml` shows every key); `level` overrides the file's level (default `assisted`)."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(
            level=level or data.get("level", "assisted"),
            default_seconds=float(data.get("default_seconds", 8.0)),
            emergency_seconds=float(data.get("emergency_seconds", 3.0)),
            meeting=bool(data.get("meeting", True)),
            by_length={k: float(v) for k, v in (data.get("by_length") or {}).items()},
            tasks={k: float(v) for k, v in (data.get("tasks") or {}).items()},
            maps={m: {"tasks": {k: float(v) for k, v in ((cfg or {}).get("tasks") or {}).items()}} for m, cfg in (data.get("maps") or {}).items()},
            single_session=tuple(data.get("single_session") or ()),
            repairs={k: float(v) for k, v in (data.get("repairs") or {}).items()},
        )

    @classmethod
    def coerce(cls, value: "AssistConfig | dict | str | Path | None") -> "AssistConfig":
        """Accepts None (human), an AssistConfig, a dict, or the path of a YAML."""
        if value is None:
            return cls()
        if isinstance(value, AssistConfig):
            return value
        if isinstance(value, (str, Path)):
            return cls.from_yaml(value)
        return cls(**value)
