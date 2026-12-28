"""Generates the spaces reference: the current state of the **observation**, the **full state** and the **action space**, taken from the code itself.

Since it comes from the code it never goes stale: `scripts/gen_spaces_doc.py` rewrites the file and `tests/test_spaces_doc.py` fails if it differs from what the code generates.
The field descriptions live here (and in `protocol.py`); the generator fails if a field shows up without a description.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces

from . import amongus_v1, protocol
from .actions import ActionSpec
from .env import AmongUsParallelEnv
from .layout import (
    COOLDOWN_FIELDS,
    DEFAULT_MAP_VIEW,
    MAP_LAYERS,
    MAX_TASKS,
    MEETING_PLAYER_FIELDS,
    MEETING_SCALARS,
    MINIMAP_LAYERS,
    MINIMAP_SIDE,
    PET_FIELDS,
    PHASES,
    SABOTAGE_FIELDS,
    SHIP_LAYERS,
    SHIP_SIDE,
    SLOT_FIELDS,
    SPIRIT_IMAGES_PER_MESSAGE,
    SPIRIT_MESSAGES,
    SPIRIT_POOL,
    TASK_FIELDS,
    TASK_ROOM_COL,
    TASK_TYPE_COL,
    UI_FIELDS,
    UI_KINDS,
    UI_SLOTS,
    VITALS_STATES,
    Layout,
)

N_EXAMPLE = 7
PIXELS_EXAMPLE = (72, 128)

SELF_DESC = {
    "x": "normalized x position (x / `map_size`)", "y": "normalized y position (y / `map_size`)", "alive": "1 if alive (0 = ghost)",
    "is_crew": "1 if crew", "is_impostor": "1 if impostor (includes Shapeshifter, Phantom, Viper and ImpostorGhost)",
    "tasks_left": "fraction of tasks left (0 if it has no tasks)", "time": "`tick / max_cycles`, capped at 1",
    "ph_lobby": "phase: lobby", "ph_playing": "phase: playing", "ph_meeting": "phase: meeting", "ph_ended": "phase: ended",
    "in_vent": "1 if inside a vent", "ui_open": "1 if an interface is open (minigame, map, chat...; comes from `can.close`)",
}
for _r in protocol.ROLE_TYPES:
    SELF_DESC[f"role_{_r}"] = f"1 if the exact role is `{_r}` (one-hot)"
for _i in range(SPIRIT_MESSAGES):
    SELF_DESC[f"spirit_recent_{_i}"] = (f"how recent the Spirit Guide message {_i} you see is (0 = the newest): 1 = just appeared, falls to 0 when it vanishes (0 = none); the images are in `spirit`")

for _k, _d in zip(COOLDOWN_FIELDS, ("kill", "ability", "ability 2", "sabotage")):
    SELF_DESC[_k] = f"remaining fraction of the {_d} cooldown (0 = ready), of its full duration in the room's options (the largest value seen in the episode when the game does not report it); for the local player it is the HUD button's number"

MEETING_SCALAR_DESC = {
    "active": "a meeting is in progress", "discussion": "state: discussion", "voting": "state: voting (the who-voted sticker is public)", "results": "state: results (vote count on screen)",
    "anonymous": "the anonymous-votes option is on", "revealed": "the vote results are available (of this meeting or the last one)", "last": "the results are from the previous meeting (there is no meeting now)",
    "tie": "tie", "skips": "skip votes / players", "nobody_ejected": "nobody was ejected", "impostor_known": "the game told whether the ejected player was an impostor (Confirm Impostor option)",
    "ejected_impostor": "the ejected player was an impostor (only meaningful with `impostor_known`)",
}
MEETING_PLAYER_DESC = {"dead": "the player is dead", "voted": "already voted in this meeting", "reporter": "reported the body / called the meeting", "votes": "votes received / players (only after the count)",
                       "ejected": "was ejected"}
TASK_DESC = {"present": "there is a task in this place of the list", "done": "completed", "progress": "current step / the task's steps", "type_*": "task type, one-hot: one column per entry of `protocol.TASK_TYPES` (`type_FixWiring`...)",
             "room_*": "room, one-hot: one column per entry of `protocol.ROOM_TYPES` (`room_Electrical`...)"}
SABOTAGE_DESC_FIELDS = {"active": "a sabotage is active", "countdown": "countdown remaining (reactor, oxygen, helicopter), fraction of the largest value seen", "cooldown": "sabotage system cooldown remaining, fraction of its full duration; impostors only (0 for a crewmate)"}

SLOT_DESC = {
    "visible": "1 if the other player is in the field of view (the game's light radius and shadows for the living; ghosts and meetings: everyone)",
    "rel_x": "x position relative to you / (2 x `map_size`) (0 if not visible); the 2 is because whoever sees far (ghost, meeting) can see someone more than `map_size` away", "rel_y": "relative y position, same as `rel_x` (0 if not visible)",
    "alive": "1 if alive (0 if not visible)", "teammate": "1 if it is an impostor and so are you (impostors know each other)",
    "spoke": "1 if it spoke in the chat recently (even out of sight)",
}

LAYER_DESC = {
    "walkable": "walkable fraction of each cell: the floor plan (a player knows the map). Ghost: the whole map rectangle (crosses walls and furniture)",
    "visible": "the cell is in your field of view now (the game's light radius and shadows). Ghost: unlimited vision, sees the whole map",
    "others": "other living players you see now",
    "bodies": "bodies you see now",
    "tasks": "consoles of your own pending tasks (the HUD list)",
    "vents": "vents: all of them for impostors, the Engineer and ghosts; for a crewmate only those in its field of view",
}

SHIP_DESC = {
    "floor": "walkable fraction of each cell (the ship's floor plan)",
    "you": "the player's own cell (a single 1)",
    "tasks": "the consoles where your pending tasks are done now (one 1 per console)",
}
MINIMAP_DESC = {
    "floor": "the ship's floor plan: walkable fraction of each cell (the map's drawing)",
    "you": "the \"you are here\" point the game draws on its map",
    "tasks": "the task icons the game draws on its map (your pending tasks' current step; sabotage repairs too, when active)",
}

UI_KIND_DESC = {"button": "button", "area": "clickable area", "portrait": "player portrait (meeting, target menu)", "confirm": "confirm (vote, send)", "skip": "skip vote",
                "proceed": "Proceed (end of the meeting)", "cancel": "cancel", "meeting_ability": "ability used in the meeting (Judge...)",
                "overrule": "overrule the chosen portrait's vote (Judge; appears next to the portrait when the game allows it)"}

BUTTON_DESC = {
    "use": "use: task, door, emergency button, signal...", "report": "report a body", "kill": "kill (living impostors; not as an ImpostorGhost)",
    "vent": "enter/leave a vent", "sabotage": "open the sabotage map", "ability": "role ability (Scientist, Shapeshifter, Phantom, Tracker, Detective, Guardian Angel, Spirit Guide, Judge)",
    "ability2": "secondary ability (Detective: Interrogate; Spirit Guide: send)", "pet": "pet your pet (the game shows the button only while you wear one; the `pets` option can equip one the account may wear)", "map": "open/close the map",
    "admin": "HUD admin map (only exists in Hide and Seek, unsupported: always false)", "close": "close minigame, map or chat (Esc)",
}
SABOTAGE_DESC = {"none": "nothing", "lights": "lights", "comms": "communications", "reactor": "reactor", "oxygen": "oxygen", "heli": "helicopter (Airship)",
                 "seismic": "seismic (Polus)", "mushroom": "mushrooms (Fungle)"}
MOVE_NAMES = ("still", "up (+y)", "up-right", "right (+x)", "down-right", "down (-y)", "down-left", "left (-x)", "up-left")

PLAYER_STATE_FIELDS = ("x", "y", "alive", "is_impostor", "tasks_done / tasks_total")


def _box(space: spaces.Box) -> str:
    """A Box space as the doc writes it: `Box(low, high, shape=..., dtype)`."""
    low, high = float(np.min(space.low)), float(np.max(space.high))
    return f"`Box({low:g}, {high:g}, shape={tuple(space.shape)}, {np.dtype(space.dtype).name})`"


def _table(rows: list[list[str]], header: list[str]) -> str:
    """A Markdown table."""
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _need(desc: dict[str, str], names: tuple[str, ...], what: str) -> None:
    """Fails if any of `names` has no entry in `desc` (a new field must come with its description)."""
    missing = [n for n in names if n not in desc]
    if missing:
        raise KeyError(f"{what} has no description in spec_doc.py: {missing}")


def render(n: int = N_EXAMPLE) -> str:
    """The whole reference page (Markdown) for an example with `n` players. Fails if a field has no description here."""
    env = amongus_v1.parallel_env(num_players=n, pixels=PIXELS_EXAMPLE)
    lay = Layout(n)
    spec = ActionSpec(n)
    _need(SELF_DESC, lay.self_fields, "the player's own field")
    _need(SLOT_DESC, SLOT_FIELDS, "slot player field")
    _need(LAYER_DESC, MAP_LAYERS, "map layer")
    _need(MINIMAP_DESC, MINIMAP_LAYERS, "minimap layer")
    _need(SHIP_DESC, SHIP_LAYERS, "ship layer")
    _need(UI_KIND_DESC, tuple(UI_KINDS), "interface element kind")
    _need(BUTTON_DESC, protocol.BUTTONS, "button")
    _need(SABOTAGE_DESC, protocol.SABOTAGE_SYSTEMS + ("none",), "sabotage")

    o: list[str] = []
    o.append(f"""# Environment spaces: observation, state and actions (generated reference)

> **Generated by `scripts/gen_spaces_doc.py` from the code. Do not edit by hand.** To update: `uv run python scripts/gen_spaces_doc.py`. A test (`tests/test_spaces_doc.py`) fails if this
> file differs from what the code generates, so it always shows the current state.

The numbers below are for **{n} players** (`num_players={n}`); what depends on N is indicated. Version: `amongus_v1`, the first production version (a change in observation, actions or reward becomes `amongus_v2`).
""")

    o += _observation_section(env, lay)
    o += _state_section(lay)
    o += _action_section(spec)
    env.close()
    return "\n".join(o).rstrip() + "\n"


def _observation_section(env: AmongUsParallelEnv, lay: Layout) -> list[str]:
    """Section 1: each agent's observation, key by key."""
    n = lay.num_players
    a = env.possible_agents[0]
    sp = env.observation_space(a)
    o: list[str] = []
    o.append("## 1. Each agent's observation\n")
    keys = []
    optional = {
        "ship": spaces.Box(0.0, 1.0, shape=(len(SHIP_LAYERS), SHIP_SIDE, SHIP_SIDE), dtype=np.float32),
        "vitals": spaces.Box(0.0, 1.0, shape=(n, len(VITALS_STATES)), dtype=np.float32),
        "pet": spaces.Box(0.0, 1.0, shape=(len(PET_FIELDS),), dtype=np.float32),
    }
    for k in ("obs", "ui", "action_mask", "spirit", "meeting", "sabotage", "tasks", "map", "minimap", "ship", "vitals", "pet", "pixels"):
        shp = sp[k] if k in sp.spaces else optional[k]
        desc = {
            "obs": f"vector of the player itself and the others ({lay.obs_size} entries)",
            "ui": "clickable elements of the open interface (only the local player has a screen; the others get zeros)",
            "action_mask": "mask of the actions valid now (one part per action field, section 3)",
            "meeting": (f"meeting in progress or the last one's result: vector of {lay.meeting_size} entries (section 1.4); the who-voted-for-whom matrix only exists with non-anonymous votes"),
            "sabotage": f"active sabotage (which, countdown, cooldown) and the closed doors the player knows of: vector of {len(SABOTAGE_FIELDS)} entries (section 1.5)",
            "tasks": f"the player's own task list as in the HUD: {MAX_TASKS} x {len(TASK_FIELDS)} (section 1.6)",
            "spirit": (f"Spirit Guide messages you see now: {SPIRIT_MESSAGES} messages (0 = the newest) x {SPIRIT_IMAGES_PER_MESSAGE} images (ordered) x {SPIRIT_POOL} images of the "
                       "game, one-hot; all zero = none. No sender"),
            "map": f"map layers around the agent, centred on it, north up (`map_view={DEFAULT_MAP_VIEW}`; `map_view=False` turns it off)",
            "minimap": "the game's own map of the whole ship (the map button), only while the player has it open; all zeros when closed (section 1.3b)",
            "ship": "optional (`ship_view=\"centered\"` or `\"fixed\"`): the whole ship, always on, with your pending task consoles (section 1.3c)",
            "vitals": "optional (`extra_obs` with `\"vitals\"`): what your own vitals show while they are open (the Scientist), one row per player (section 1.7b)",
            "pet": "optional (`extra_obs` with `\"pet\"`): your own pet: you wear one, you are petting it (section 1.7c)",
            "pixels": f"optional: the game screen, reduced, 8-bit RGB (`pixels=(height, width)`, here {PIXELS_EXAMPLE}); only the real mod's local player has a screen",
        }[k]
        if isinstance(shp, spaces.Box):
            form = _box(shp)
        else:
            form = "`Dict` (section 3)"
        keys.append([f"`{k}`", form, desc])
    o.append(_table(keys, ["Key", "Space", "What it is"]))

    o.append(f"\n### 1.1 `obs`: vector of {lay.obs_size} entries\n")
    o.append(f"The player itself (indices 0 to {lay.self_size - 1}), then a block of {len(SLOT_FIELDS)} fields for each of the other {n - 1} players, "
             f"in agent order not counting itself. Range [-1, 1].\n")
    rows = []
    for i, f in enumerate(lay.self_fields):
        rows.append([str(i), f"`{f}`", SELF_DESC[f]])
    o.append(_table(rows, ["Index", "Field", "What it is"]))
    o.append(f"\nBlock of the other player `k` (k = 0 to {n - 2}): indices `self_size + {len(SLOT_FIELDS)}*k + j`, with `self_size` = {lay.self_size}.\n")
    o.append(_table([[str(j), f"`{f}`", SLOT_DESC[f]] for j, f in enumerate(SLOT_FIELDS)], ["j", "Field", "What it is"]))

    o.append(f"\n### 1.2 `ui`: {UI_SLOTS} elements x {len(UI_FIELDS)} fields\n")
    o.append(f"Each row is a clickable element of the open interface; empty rows are zeros. Fields: {', '.join(f'`{f}`' for f in UI_FIELDS)}. Position and size normalized on screen "
             "(origin at the top-left corner); `kind` = type / 9. The element names come in `infos[agent][\"ui\"]`.\n")
    o.append(_table([[str(v), f"`{k}`", f"{v}/{max(UI_KINDS.values())}", UI_KIND_DESC[k]] for k, v in UI_KINDS.items()], ["kind", "Type", "Value in `ui`", "What it is"]))

    cells, cell = DEFAULT_MAP_VIEW
    o.append(f"\n### 1.3 `map` : {len(MAP_LAYERS)} layers of {cells} x {cells} cells of {cell:g} unit\n")
    o.append(f"A window of {cells * cell:g} x {cells * cell:g} units centred on the agent; row 0 = north, column 0 = west; values in [0, 1]. Vision radius `vision_radius` = {env.vision_radius:g}.\n")
    o.append(_table([[str(i), f"`{k}`", LAYER_DESC[k]] for i, k in enumerate(MAP_LAYERS)], ["Layer", "Name", "What it is"]))

    o.append(f"\n### 1.3b `minimap` : {len(MINIMAP_LAYERS)} layers of {MINIMAP_SIDE} x {MINIMAP_SIDE} cells\n")
    o.append("What the player sees after pressing the map button (`map`): the WHOLE ship, north up (row 0 = north, column 0 = west), the ship's bounding square fitted into the image. "
             "The positions are read from the game's map objects (the \"you are here\" point and the task icons), in world coordinates. Only a player with a HUD map has it "
             "(the real mod's local player); with the map closed every layer is zero. `close` closes the map.\n")
    o.append(_table([[str(i), f"`{k}`", MINIMAP_DESC[k]] for i, k in enumerate(MINIMAP_LAYERS)], ["Layer", "Name", "What it is"]))

    o.append(f"\n### 1.3c `ship` (optional): {len(SHIP_LAYERS)} layers of {SHIP_SIDE} x {SHIP_SIDE} cells\n")
    o.append("Off by default; `ship_view=\"centered\"` or `ship_view=\"fixed\"` turns it on (it needs the `map` observation). The WHOLE ship, always on: no map button, no need to remember what the map showed. "
             f"`fixed`: the same picture as `minimap` (north up, the ship fitted into the image, about 0.66 units per cell). `centered`: 1 unit per cell, centred on the player (the player's cell is row {SHIP_SIDE // 2 - 1}, "
             f"column {SHIP_SIDE // 2}), north up, so the direction to a task is where its dot is relative to the centre. Shape `Box(0, 1, shape=({len(SHIP_LAYERS)}, {SHIP_SIDE}, {SHIP_SIDE}), float32)`; the same layers in both versions.\n")
    o.append(_table([[str(i), f"`{k}`", SHIP_DESC[k]] for i, k in enumerate(SHIP_LAYERS)], ["Layer", "Name", "What it is"]))

    o.append(f"\n### 1.4 `meeting` : vector of {lay.meeting_size} entries\n")
    o.append(f"Everything the game shows on the meeting screen, during it and (as a result) until the next one. Order: {len(MEETING_SCALARS)} scalars, then {len(MEETING_PLAYER_FIELDS)} fields for each of the {n} players (index = the "
             f"player's number), then the {n} x {n + 1} matrix of **who voted for whom** (row = voter, columns = players and, last, skip), which is only filled with the anonymous-votes option **off**; when on, "
             "only the vote count per player (`votes`).\n")
    o.append(_table([[str(i), f"`{k}`", MEETING_SCALAR_DESC[k]] for i, k in enumerate(MEETING_SCALARS)], ["Index", "Scalar", "What it is"]))
    o.append("\nPer player (index `%d + %d*player + field`):\n" % (len(MEETING_SCALARS), len(MEETING_PLAYER_FIELDS)))
    o.append(_table([[str(i), f"`{k}`", MEETING_PLAYER_DESC[k]] for i, k in enumerate(MEETING_PLAYER_FIELDS)], ["Field", "Name", "What it is"]))
    o.append(f"\nVote matrix: index `{len(MEETING_SCALARS) + n * len(MEETING_PLAYER_FIELDS)} + {n + 1}*voter + target` (target `{n}` = skipped).\n")

    o.append(f"\n### 1.5 `sabotage` : vector of {len(SABOTAGE_FIELDS)} entries\n")
    o.append("Which sabotage is active (one-hot, the on-screen alert), its countdown (fraction of the largest value seen in the episode), the system cooldown (impostors only) and the closed doors the player knows of, per `door_N` slot: an impostor knows them all, a crewmate only those in its field of view (each slot's room comes in `state.sabotage_doors`).\n")
    rows = []
    for i, k in enumerate(SABOTAGE_FIELDS):
        d = SABOTAGE_DESC_FIELDS.get(k) or (f"the active sabotage is `{k[5:]}`" if k.startswith("kind_") else f"a door of slot `{k}` is closed, as far as the player knows")
        rows.append([str(i), f"`{k}`", d])
    o.append(_table(rows, ["Index", "Field", "What it is"]))

    o.append(f"\n### 1.6 `tasks` : {MAX_TASKS} x {len(TASK_FIELDS)}\n")
    o.append("The player's own task list, as in the HUD, ordered by task id (the impostor sees their fake ones). Empty rows = zeros.\n")
    task_rows = [[str(i), f"`{k}`", TASK_DESC[k]] for i, k in enumerate(TASK_FIELDS[:TASK_TYPE_COL])]
    task_rows += [[f"{TASK_TYPE_COL}-{TASK_ROOM_COL - 1}", "`type_*`", TASK_DESC["type_*"]], [f"{TASK_ROOM_COL}-{len(TASK_FIELDS) - 1}", "`room_*`", TASK_DESC["room_*"]]]
    o.append(_table(task_rows, ["Column", "Field", "What it is"]))

    o.append("\n### 1.7 `pixels` (optional)\n")
    o.append(f"`uint8` `({PIXELS_EXAMPLE[0]}, {PIXELS_EXAMPLE[1]}, 3)` in this example; row 0 = top. Use the game window's aspect ratio. Only the real mod's local player has a screen; the other agents get zeros.\n")

    o.append(f"\n### 1.7b `vitals` (optional): {n} x {len(VITALS_STATES)}\n")
    o.append("Off by default; `extra_obs=(\"vitals\",)` turns it on. Row `i` = `player_i`, one-hot over the states the game's vitals panel shows. Filled only while the player's own vitals panel is open "
             "(a Scientist after `ability`, closed by `close` or `ability`, by an empty battery or a meeting; or the local player at a map's vitals console); all zeros otherwise "
             "and while communications are sabotaged (the game hides the panels).\n")
    o.append(_table([[str(j), f"`{k}`"] for j, k in enumerate(VITALS_STATES)], ["Column", "State"]))
    o.append(f"\n### 1.7c `pet` (optional): {len(PET_FIELDS)} entries\n")
    o.append("Off by default; `extra_obs=(\"pet\",)` turns it on. Only about the player itself.\n")
    o.append(_table([["0", "`has_pet`", "you wear a pet (a cosmetic; the environment's `pets` option can choose one the account may wear)"], ["1", "`petting`", "you are petting it now (the `pet` button)"]], ["Index", "Field", "What it is"]))
    assert tuple(PET_FIELDS) == ("has_pet", "petting")

    o.append("\n### 1.8 `action_mask`\n")
    o.append(_table([[f"`{k}`", _box(s)] for k, s in env.observation_space(a)["action_mask"].spaces.items()], ["Part", "Space (1 = valid now, 0 = not)"]))

    o.append("\n### 1.9 `infos[agent]`\n")
    o.append(_table([
        ["`winner`", "on the last step: `crew` or `impostor`"],
        ["`chat`", "new chat messages in this step: `{from, text, tick}` (the vector only says who spoke: `spoke`)"],
        ["`names`", "every player's display name, in agent order (at `reset` and every step)"],
        ["`game_time`", "how much game time the step took: `elapsed`, `nominal` and `skipped` (skipped stays 0 in strict mode)"],
        ["`episode`", "on the last step: the episode statistics in the Gymnasium / Stable-Baselines3 format (`r`, `l`, `t`, plus the Among Us fields)"],
        ["`debug`", "only with `debug=True`: the reward split into named terms, the terms held back by the no-leak rule (deferred, released, pending) and the problems found in this step"],
        ["`ui`", "names and geometry of the open interface's elements (local player only)"],
        ["`assist`", "signature of the assistance level (at `reset`)"],
        ["`spirit_images`", "Spirit Guide messages that appeared in this step (list of lists of image indices, in order of arrival); no sender"],
    ], ["Key", "What it is"]))
    return o


def _state_section(lay: Layout) -> list[str]:
    """Section 2: the central `env.state()` vector and the mod's raw state."""
    n = lay.num_players
    o: list[str] = []
    o.append("\n## 2. Full state\n")
    o.append("### 2.1 `env.state()`: central vector (centralized training, e.g. QMIX; debugging)\n")
    o.append(f"`Box(-1, 1, shape=({lay.state_size},), float32)` for {n} players = `{n} * 5 + 1 + {len(PHASES)}`. Sees every player, no vision filter.\n")
    rows = [[f"`5*i + {j}`", f"`{f}`"] for j, f in enumerate(PLAYER_STATE_FIELDS)]
    o.append(_table(rows, ["Index (player `i`, 0 to {})".format(n - 1), "Field"]))
    o.append(f"\nAfter the players: index `{n * 5}` = `tick / max_cycles` (capped at 1) and `{n * 5 + 1}` to `{n * 5 + len(PHASES)}` = phase (one-hot of {', '.join(f'`{p}`' for p in PHASES)}).\n")

    o.append("### 2.2 The mod's raw state (`protocol.State`)\n")
    o.append("It is what the mod returns on every step; the environment turns it into the observation and the state above. Optional fields may be missing (fake mod).\n")
    o.append(_table([[f"`{k}`", d] for k, d in protocol.STATE_FIELDS.items()], ["State field", "What it is"]))
    o.append("\nEach player in `players`:\n")
    o.append(_table([[f"`{k}`", d] for k, d in protocol.PLAYER_FIELDS.items()], ["Player field", "What it is"]))
    o.append("\n`can` (what is valid now, becomes the mask): " + ", ".join(f"`{b}`" for b in protocol.BUTTONS) + ", `mouse`, `chat`, `targets`, `skip`, `sabotages`, `vent_to`, `spirit`.\n")
    return o


def _action_section(spec: ActionSpec) -> list[str]:
    """Section 3: the action space, part by part, and its mask."""
    n = spec.num_players
    asp = spec.space()
    o: list[str] = []
    o.append("\n## 3. Action space\n")
    o.append("An action is a `Dict` with one part per kind of input; the parts **do not compete** (in one step it is valid to walk, press buttons, click and type). "
             "The `[assistance]` parts are menu choices a human would make with the mouse and only apply with assistance on (at the `human` level their mask is all zero).\n")
    rows = []
    for name, s in asp.spaces.items():
        if name == "mouse":
            form = "`Dict(event: Discrete(%d), pos: Box(0, 1, (2,), float32))`" % len(protocol.MOUSE_EVENTS)
        elif isinstance(s, spaces.Discrete):
            form = f"`Discrete({int(s.n)})`"
        elif isinstance(s, spaces.MultiBinary):
            form = f"`MultiBinary({int(s.n)})`"
        elif isinstance(s, spaces.MultiDiscrete):
            form = f"`MultiDiscrete({len(s.nvec)} x {int(s.nvec[0])})`"
        elif isinstance(s, spaces.Text):
            form = f"`Text(max {s.max_length}, charset of {len(s.character_set)} characters)`"
        else:
            form = f"`{s}`"
        level = "assistance" if name in ("target", "sabotage", "vent_to", "images") else "human and assisted"
        rows.append([f"`{name}`", form, level])
    o.append(_table(rows, ["Part", "Space", "Valid at"]))

    o.append("\n### 3.1 `move`: `Discrete(9)`\n")
    o.append(_table([[str(i), MOVE_NAMES[i], f"({dx}, {dy})"] for i, (dx, dy) in enumerate(protocol.MOVE_VECTORS)], ["Value", "Direction", "Vector"]))
    o.append("\nThe `move` mask is always all 1 (ghosts walk without collision; the game decides the rest).\n")

    o.append(f"\n### 3.2 `buttons`: `MultiBinary({len(protocol.BUTTONS)})`, independent of each other\n")
    o.append(_table([[str(i), f"`{b}`", BUTTON_DESC[b]] for i, b in enumerate(protocol.BUTTONS)], ["Index", "HUD button", "What it does"]))

    o.append("\n### 3.3 `mouse`\n")
    o.append(_table([[str(i), f"`{e}`"] for i, e in enumerate(protocol.MOUSE_EVENTS)], ["`event`", "Event"]))
    o.append("\n`pos` = normalized (x, y) of the screen, origin at the top-left corner. `click` = press and release in the same step. The mask only allows events with an interface open (`can.mouse`).\n")

    o.append(f"\n### 3.4 `chat`: `Text({protocol.MAX_CHAT})`\n")
    o.append(f"Text typed and sent to the game chat (empty = nothing). Valid characters: `{protocol.CHAT_CHARSET}`. Valid when the game shows the chat (`can.chat`).\n")

    o.append(f"\n### 3.5 `target` [assistance]: `Discrete(num_players + 2)` = `Discrete({spec.n_target})`\n")
    o.append(f"0 = nothing, `1..{n}` = `player_{{k-1}}` (vote, ability target), `{spec.n_target - 1}` = skip. The mask marks only the targets valid now.\n")

    o.append(f"\n### 3.6 `sabotage` [assistance]: `Discrete({len(protocol.SABOTAGES)})`\n")
    rows = [[str(i), f"`{s}`", SABOTAGE_DESC.get(s, "door by room (the state gives the room in `sabotage_doors`)")] for i, s in enumerate(protocol.SABOTAGES)]
    o.append(_table(rows, ["Value", "Sabotage", "What it is"]))

    o.append(f"\n### 3.7 `vent_to` [assistance]: `Discrete({len(protocol.VENT_TO)})`\n")
    o.append("Inside a vent: " + ", ".join(f"{i} = `{v}`" for i, v in enumerate(protocol.VENT_TO)) + ".\n")

    o.append(f"\n### 3.8 `images` [assistance]: `MultiDiscrete({protocol.SPIRIT_IMAGES_PER_MESSAGE} x {protocol.SPIRIT_POOL + 1})`\n")
    o.append(f"Spirit Guide (ghost): the message's up to {protocol.SPIRIT_IMAGES_PER_MESSAGE} images, in order. Each position: 0 = empty, `1..{protocol.SPIRIT_POOL}` = image `0..{protocol.SPIRIT_POOL - 1}` of the game's set. "
             "Sending `images` sends the message to the nearest living player (the game's target), without opening the panel; it is the menu choice a human makes with the mouse on the panel. "
             "The mask only allows images when the game allows sending now (`can.spirit`: cooldown ready and someone alive nearby).\n")

    o.append("\n### 3.9 Action mask (`obs[\"action_mask\"]`)\n")
    o.append("Same shape, a 0/1 vector per part: `move`, `buttons`, `mouse_event`, `chat` (1 entry), `target`, `sabotage`, `vent_to`, `images` (3 x 57). It comes from each player's `can`. "
             "`action_space.sample(mask=obs[a][\"action_mask\"])` samples only valid actions. An invalid action becomes \"nothing\" in the mod.\n")

    o.append("\n### 3.10 Roles (`role_type`, in one-hot order)\n")
    o.append(", ".join(f"{i} `{r}`" for i, r in enumerate(protocol.ROLE_TYPES)) + ". Impostors: " + ", ".join(f"`{r}`" for r in sorted(protocol.IMPOSTOR_ROLE_TYPES)) + ".\n")
    return o
