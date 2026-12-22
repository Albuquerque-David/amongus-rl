"""Layout of the observation vector (shared by env, bots and viz). The action space lives in `actions.py`.

Observation: `obs` vector (the player and the others), `ui`, mask, and the keys `spirit`, `meeting`, `sabotage`, `tasks`, `map` and (optional) `pixels`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import protocol
from .actions import ActionSpec

PHASES = ("lobby", "playing", "meeting", "ended")

# `ui` observation: clickable elements of the open interface (minigame, meeting), so the agent knows where to click with the mouse.
# Each row: x, y, width, height (normalized on screen, origin at the top-left corner) and kind/9 (UI_KINDS). Empty rows = zeros.
UI_SLOTS = 32
UI_FIELDS = ("x", "y", "w", "h", "kind")
UI_KINDS = {"button": 1, "area": 2, "portrait": 3, "confirm": 4, "skip": 5, "proceed": 6, "cancel": 7, "meeting_ability": 8, "overrule": 9}

# `map` observation: 2D layers seen from above, centred on the player (north up), like the PySC2 *feature layers*. Values in [0, 1].
#   walkable: walkable fraction of each cell (the floor plan, which a player knows)       visible: the cell is in the field of view now (radius and walls)
#   others:   other players the agent SEES now (alive)                                    bodies:  bodies the agent sees now
#   tasks:    consoles of the agent's PENDING tasks (the HUD task list)                   vents:   vents (drawn on the map for every player)
MAP_LAYERS = ("walkable", "visible", "others", "bodies", "tasks", "vents")
DEFAULT_MAP_VIEW = (32, 0.5)  # (cells per side, cell side in game units): 16 x 16 units around the player

# `minimap` observation: the game's own map (the map button), WHOLE ship, north up, only while the player has it open (all zeros when closed). Values in [0, 1].
#   floor: the ship's floor plan (the map's drawing)      you: the "you are here" point      tasks: the task icons the game draws on its map
MINIMAP_LAYERS = ("floor", "you", "tasks")
MINIMAP_SIDE = 64  # cells per side; the ship's bounding square is fitted into it
SHIP_LAYERS = ("floor", "you", "tasks")
SHIP_SIDE = 64     # cells per side of the optional `ship` observation
SHIP_MODES = ("centered", "fixed")

# Spirit Guide ("Influencer"): messages ghosts sent to the agent. Measured in the game (v19s): the set has 56 images, a message has up to 3 images
# (ordered), the game shows a new message every 3 s at the earliest and up to 3 can be visible at once (each lasts 5 s and vanishes in ~7 s).
SPIRIT_POOL = protocol.SPIRIT_POOL
SPIRIT_IMAGES_PER_MESSAGE = protocol.SPIRIT_IMAGES_PER_MESSAGE
SPIRIT_MESSAGES = 3

# Optional observation keys (`extra_obs`), off by default:
#   `vitals` (N, 3): what the player's own vitals panel shows while it is open (a Scientist's ability; for the local player also a map's vitals console), one row per
#                    player (index = player number), one-hot over VITALS_STATES; all zeros while closed and while communications are sabotaged (the game hides the panels).
#   `pet` (2,):      the player's own pet: it wears one, and it is petting it now.
EXTRA_OBS = ("vitals", "pet")
VITALS_STATES = ("alive", "dead", "disconnected")
PET_FIELDS = ("has_pet", "petting")

# Cooldowns: remaining fraction of each cooldown (0 = ready), normalized by the largest value seen in the episode.
COOLDOWN_FIELDS = ("cd_kill", "cd_ability", "cd_ability2", "cd_sabotage")

# `meeting` observation: vector of the meeting in progress or, after it, of the last result (until the next one). Everything the game shows on the meeting screen:
# state, who has already voted (the vote sticker is public), who reported, and AFTER the count the number of votes per player, the skips, the tie and who was ejected.
# Who voted for whom (the matrix) only appears with the anonymous-votes option OFF; when on, only the count.
MEETING_SCALARS = ("active", "discussion", "voting", "results", "anonymous", "revealed", "last", "tie", "skips", "nobody_ejected", "impostor_known", "ejected_impostor")
MEETING_PLAYER_FIELDS = ("dead", "voted", "reporter", "votes", "ejected")

# `sabotage` observation: which one is active (one-hot), alert active, countdown and system cooldown (fractions), and the doors closed per slot `door_N`.
SABOTAGE_FIELDS = (*(f"kind_{k}" for k in protocol.SABOTAGE_SYSTEMS), "active", "countdown", "cooldown", *(f"door_{i}" for i in range(protocol.N_DOORS)))

# `tasks` observation: the player's own task list, as in the HUD (up to MAX_TASKS; the impostor sees their fake ones).
MAX_TASKS = 16
# Each row: present, done, progress, then the task type and the room as one-hot blocks (one column per entry of protocol.TASK_TYPES / ROOM_TYPES).
# One-hot rather than a normalized index: neighbouring indices are unrelated places, and a network reads "room 7 vs room 6" far better as two columns than as 0.121 vs 0.103.
TASK_TYPE_COL = 3
TASK_ROOM_COL = TASK_TYPE_COL + len(protocol.TASK_TYPES)
TASK_FIELDS = ("present", "done", "progress", *(f"type_{t}" for t in protocol.TASK_TYPES), *(f"room_{r}" for r in protocol.ROOM_TYPES))


# Fields per player slot (the other players) in the observation. `spoke` = spoke in the chat recently.
SLOT_FIELDS = ("visible", "rel_x", "rel_y", "alive", "teammate", "spoke")
# The player's own fields: position, life, team, tasks, time, phase, vent, open interface and the role (one-hot).
_SELF_BASE = (
    "x", "y", "alive", "is_crew", "is_impostor", "tasks_left", "time",
    "ph_lobby", "ph_playing", "ph_meeting", "ph_ended",
    "in_vent", "ui_open",
    *(f"role_{r}" for r in protocol.ROLE_TYPES),
)
# v2: how recent each visible Spirit Guide message still is (1 = just appeared, 0 = gone; position 0 = the newest). The images are under the `spirit` key.
# There is no sender: the receiving player does not know who sent it either.
SELF_FIELDS = (*_SELF_BASE, *(f"spirit_recent_{i}" for i in range(SPIRIT_MESSAGES)), *COOLDOWN_FIELDS)


@dataclass(frozen=True)
class Layout:
    """Sizes and offsets of the observation for `num_players` players, and helpers to read the `obs` vector back by field name."""

    num_players: int

    @property
    def rel_scale(self) -> float:
        """Other players' relative positions = distance / (`rel_scale` x `map_size`). It is 2 because ghosts and meetings show far-away players and the relative can exceed `map_size`."""
        return 2.0

    @property
    def self_fields(self) -> tuple[str, ...]:
        """Names of the player's own fields, in vector order (`SELF_FIELDS`)."""
        return SELF_FIELDS

    @property
    def meeting_size(self) -> int:
        """Length of the `meeting` vector: the scalars, the per-player fields and the who-voted-for-whom matrix (n x (n + 1), the last column = skip)."""
        n = self.num_players
        return len(MEETING_SCALARS) + n * len(MEETING_PLAYER_FIELDS) + n * (n + 1)

    @property
    def n_slots(self) -> int:
        """Slots for the other players (everyone but the player itself)."""
        return self.num_players - 1

    @property
    def self_size(self) -> int:
        return len(self.self_fields)

    @property
    def obs_size(self) -> int:
        """Length of the `obs` vector: the player's own fields, then one block of `SLOT_FIELDS` per other player."""
        return self.self_size + self.n_slots * len(SLOT_FIELDS)

    @property
    def state_size(self) -> int:
        """Length of `env.state()`: 5 fields per player, the time and the phase one-hot."""
        return self.num_players * 5 + 1 + len(PHASES)

    @property
    def actions(self) -> ActionSpec:
        """The action space helper for this number of players."""
        return ActionSpec(self.num_players)

    # --- observation ---
    def self_view(self, obs: np.ndarray) -> dict[str, float]:
        """The player's own fields of an `obs` vector, by name."""
        return dict(zip(self.self_fields, obs[: self.self_size].tolist()))

    def slots(self, obs: np.ndarray) -> np.ndarray:
        """Matrix (n_slots, len(SLOT_FIELDS)) with the other players."""
        return obs[self.self_size :].reshape(self.n_slots, len(SLOT_FIELDS))


def move_towards(dx: float, dy: float) -> int:
    """Movement index (1..8) closest to the direction (dx, dy); 0 if it is null."""
    if dx == 0 and dy == 0:
        return 0
    angle = np.arctan2(dx, dy)  # 0 = +y, grows clockwise
    return int(np.round(angle / (np.pi / 4))) % 8 + 1


def task_row_type(row: np.ndarray) -> str:
    """The task type of one row of `obs["tasks"]` (the game's enum name)."""
    return protocol.TASK_TYPES[int(np.argmax(row[TASK_TYPE_COL:TASK_ROOM_COL]))]


def task_row_room(row: np.ndarray) -> str:
    """The room of one row of `obs["tasks"]` (the game's enum name)."""
    return protocol.ROOM_TYPES[int(np.argmax(row[TASK_ROOM_COL:TASK_ROOM_COL + len(protocol.ROOM_TYPES)]))]
