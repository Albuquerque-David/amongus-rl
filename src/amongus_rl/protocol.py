"""Protocol between the mod (server) and Python (client).

Transport: local TCP socket, one JSON message per line (JSON Lines).
Python always starts the request and the mod always answers with one line.

Requests (Python -> mod):
    {"type": "hello"}
    {"type": "reset", "seed": int | null, "config": {...}}
    {"type": "step", "actions": {"<player_id>": Action, ...}}   # real mod: "local" = the local player
    {"type": "admin", "op": "status" | "host_local" | "add_dummies" | "start" | "set_roles" | "exit_to_menu", ...}
    {"type": "close"}

    admin (match director; the mod answers at once with the state and Python waits for the phase):
      host_local              creates a Local-mode room (from the main menu)
      add_dummies {"n": int}  creates fake players in the lobby
      start                   starts the match (like pressing "Start")
      set_roles {"roles": {"player_1": "Engineer", ...}}   forces each player's role (after the start)
      exit_to_menu            leaves the room and returns to the main menu
      pets                    the pet ids the game lists as unlocked for this account, and what each player wears: {"unlocked": [str], "players": [{id, pet, has_pet}]}
      set_pet {"player": str, "pet": str}   equips an unlocked pet through the game's RPC (the environment's `pets` option): {"ok": bool, "error"?: str, "unlocked": [str]}
      frame {"width": int, "height": int}   (`pixels`) the game screen, reduced: {"type": "frame", "width", "height", "format": "rgb8", "rgb": base64 (row 0 = top)}

Responses (mod -> Python):
    {"type": "hello", "protocol": int, "game_version": str, "mod_version": str, "features": [str, ...]}   # features: observation features the mod offers
                                    # ("body_positions", "spirit_msg", "frame")
    {"type": "state", ...State}
    {"type": "error", "message": str}

Action (amongus_v1; every field is optional, absent = do nothing):
    {"move": int,                  # 0 = still, 1..8 = 8 directions (keyboard)
     "buttons": [str, ...],        # HUD buttons pressed at the same time (names from BUTTONS; several can apply together)
     "mouse": {"event": str, "x": float, "y": float},   # MOUSE event (MOUSE_EVENTS) at the normalized screen position [0, 1]
     "chat": str,                  # text typed and sent to the game chat (empty = nothing)
     # SEMANTIC menu choices (only exist when assistance is on; at the "human" level they are mouse clicks):
     "target": str,                # "player_k" or "skip": vote in the meeting, ability target (shapeshift, track...)
     "sabotage": str,              # name from SABOTAGES (e.g. "lights", "door_3"): sabotage chosen directly
     "vent_to": str,               # "left" | "center" | "right": which neighbouring vent to go to, when inside one
     "images": [int, ...]}         # Spirit Guide (assistance): up to 3 indices (0..55) of images from the game's set; sends the message to the nearest player

State:
    {"tick": int, "phase": "lobby" | "playing" | "meeting" | "ended" (the real mod may also send "menu",
     outside a room or between the lobby and the match; the environment treats it as no phase),
     "winner": null | "crew" | "impostor",
     "players": [Player, ...], "chat": [{"from": id, "text": str, "tick": int, "dead": bool}, ...],
     "sabotage_doors": [{"slot": "door_0", "room": "Cafeteria"}, ...],   # optional: which doors each slot represents on this map
     "sabotage_active": bool,        # optional: a sabotage is active (lights, communications, reactor...)
     "doors_closed": int,            # optional: how many doors are closed
     "ui": [{"name": str, "kind": int, "x": float, "y": float, "w": float, "h": float}, ...],   # optional: clickable elements of the local player's open interface
     "bodies": int,                  # optional: how many bodies there are (unreported)
     "body_positions": [[x, y], ...]}   # optional: where the bodies are

Player:
    {"id": str, "pos": [x, y], "alive": bool, "role": "crew" | "impostor", "role_type": str (the game's RoleTypes),
     "tasks_done": int, "tasks_total": int, "in_vent": bool,
     "shifted_as": null | str,       # optional: id of the player the Shapeshifter is shifted into
     "can": Can,                     # what is valid now (becomes the action mask)
     "local": bool,                  # optional: it is this game client's player (real mod)
     "spirit_msg": {"messages": [{"id": int, "images": [int, ...], "recent": float}, ...], "pool": int, "lifetime": float},
                                     # optional: Spirit Guide messages the player SEES now (up to 3, newest first; each with up to 3 indices of the game's image
                                     # set; `recent` 1 = just appeared, 0 = gone). Local: what the HUD feed shows; fakes: the mod keeps it at send time and replays the game's queue and lifetime
     "minimap": null | {"here": null | [x, y], "tasks": [[x, y], ...]}}
                                     # optional: the game's map while the player has it open (only a player with a HUD map): the "you are here" point and the task
                                     # icons the game draws, read from the map's objects and given in world coordinates. null = the map is closed

Can:
    {<BUTTONS name>: bool, ...,      # HUD buttons enabled now
     "mouse": bool,                  # an interface that accepts clicks is open (and the virtual mouse is available)
     "chat": bool,                   # the game accepts a chat message now
     "targets": [id, ...], "skip": bool,    # valid `target` targets (empty if assistance does not offer the choice)
     "sabotages": [str, ...],        # SABOTAGES names valid now (same)
     "vent_to": [str, ...],          # valid neighbours (same)
     "spirit": bool}                 # the Spirit Guide can send a message now (assistance; cooldown ready and a living player nearby)
"""

from __future__ import annotations

import json
from typing import Any

PROTOCOL_VERSION = 2  # 2 = amongus_v1 actions (buttons, mouse, text, menu choices)

# ---- Action space of amongus_v1 (names; the order defines the indices of the environment's spaces) ----
# HUD buttons / keys. Independent: several can apply in the same step (e.g. report + vent).
BUTTONS = ("use", "report", "kill", "vent", "sabotage", "ability", "ability2", "pet", "map", "admin", "close")
# Mouse events. "click" = press and release in the same step.
MOUSE_EVENTS = ("none", "move", "press", "release", "click")
# Sabotages. Doors are per-map slots: the state's `sabotage_doors` gives the room of each slot.
SABOTAGE_SYSTEMS = ("lights", "comms", "reactor", "oxygen", "heli", "seismic", "mushroom")
N_DOORS = 16
SABOTAGES = ("none",) + SABOTAGE_SYSTEMS + tuple(f"door_{i}" for i in range(N_DOORS))
VENT_TO = ("none", "left", "center", "right")
# The game's roles (v19s RoleTypes) in the order used by the observation (one-hot).
ROLE_TYPES = (
    "Crewmate", "Impostor", "Scientist", "Engineer", "GuardianAngel", "Shapeshifter", "CrewmateGhost", "ImpostorGhost",
    "Noisemaker", "Phantom", "Tracker", "Detective", "Viper", "Judge", "SpiritGuide",
)
# While a sabotage is active the game lists its repair among the player's task lines (the HUD shows it); it is not one of the player's tasks and the per-player counters do not count it.
SABOTAGE_TASK_TYPES = frozenset({"ResetReactor", "FixLights", "FixComms", "RestoreOxy", "ResetSeismic"})
IMPOSTOR_ROLE_TYPES = frozenset({"Impostor", "Shapeshifter", "Phantom", "Viper", "ImpostorGhost"})
# Task types and rooms in the order of the game's enums (`TaskTypes`, `SystemTypes`, v19s): stable index for the `tasks` observation.
TASK_TYPES = (
    "SubmitScan", "PrimeShields", "FuelEngines", "ChartCourse", "StartReactor", "SwipeCard", "ClearAsteroids", "UploadData", "InspectSample", "EmptyChute", "EmptyGarbage", "AlignEngineOutput",
    "FixWiring", "CalibrateDistributor", "DivertPower", "UnlockManifolds", "ResetReactor", "FixLights", "CleanO2Filter", "FixComms", "RestoreOxy", "StabilizeSteering", "AssembleArtifact",
    "SortSamples", "MeasureWeather", "EnterIdCode", "BuyBeverage", "ProcessData", "RunDiagnostics", "WaterPlants", "MonitorOxygen", "StoreArtifacts", "FillCanisters", "FixWeatherNode",
    "InsertKeys", "ResetSeismic", "ScanBoardingPass", "OpenWaterways", "ReplaceWaterJug", "RepairDrill", "AlignTelescope", "RecordTemperature", "RebootWifi", "PolishRuby", "ResetBreakers",
    "Decontaminate", "MakeBurger", "UnlockSafe", "SortRecords", "PutAwayPistols", "FixShower", "CleanToilet", "DressMannequin", "PickUpTowels", "RewindTapes", "StartFans", "DevelopPhotos",
    "GetBiggolSword", "PutAwayRifles", "StopCharles", "VentCleaning", "None", "BuildSandcastle", "CatchFish", "CollectShells", "LiftWeights", "RoastMarshmallow", "TestFrisbee", "CollectSamples",
    "CollectVegetables", "HoistSupplies", "MineOres", "PolishGem", "ReplaceParts", "HelpCritter", "CrankGenerator", "FixAntenna", "TuneRadio", "MushroomMixupSabotage", "ExtractFuel",
    "MonitorMushroom", "PlayVideogame",
)
ROOM_TYPES = (
    "Hallway", "Storage", "Cafeteria", "Reactor", "UpperEngine", "Nav", "Admin", "Electrical", "LifeSupp", "Shields", "MedBay", "Security", "Weapons", "LowerEngine", "Comms", "ShipTasks", "Doors",
    "Sabotage", "Decontamination", "Launchpad", "LockerRoom", "Laboratory", "Balcony", "Office", "Greenhouse", "Dropship", "Decontamination2", "Outside", "Specimens", "BoilerRoom", "VaultRoom",
    "Cockpit", "Armory", "Kitchen", "ViewingDeck", "HallOfPortraits", "CargoBay", "Ventilation", "Showers", "Engine", "Brig", "MeetingRoom", "Records", "Lounge", "GapRoom", "MainHall", "Medical",
    "Decontamination3", "Zipline", "MiningPit", "FishingDock", "RecRoom", "Lookout", "Beach", "Highlands", "Jungle", "SleepingQuarters", "MushroomMixupSabotage", "HeliSabotage",
)

# Spirit Guide ("Influencer"), measured in the game (v19s): the set has 56 images and a message has up to 3.
SPIRIT_POOL = 56
SPIRIT_IMAGES_PER_MESSAGE = 3
# The game's free chat: at most 100 characters per message.
MAX_CHAT = 100
CHAT_CHARSET = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?:;-_'\"()/"
    "áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ"
)


# State fields the mod sends (single source for the generated spaces reference, `spec_doc`; a test checks that the fake mod does not emit an undocumented field).
STATE_FIELDS = {
    "type": "always \"state\"",
    "tick": "environment steps since `reset` (the environment compares it with `max_cycles`)",
    "game_time": "the game's physics clock, in seconds (the environment subtracts two of them to know how much game time a step took: `infos[agent][\"game_time\"]`)",
    "step_seconds": "game time one step is meant to take (physics ticks per step x the tick length)",
    "time_scale": "game speed (1 = normal); the environment uses it to tell the game's own rounding to whole frames from time that really passed without a step",
    "realtime": "`true` when the game does not wait for the agent between steps (`realtime=True`); `false` in the strict mode, where the game stays frozen between steps",
    "phase": "`lobby`, `playing`, `meeting`, `ended` (the real mod may send `menu` outside a room)",
    "winner": "`null`, `crew` or `impostor`",
    "end_reason": "reason the match ended, from the game (real mod)",
    "players": "list of players (fields below)",
    "chat": "recent chat messages: `{from, text, tick, dead}` (`dead`: the sender was a ghost; the game shows such a message only to ghosts, and the environment hides it from the living)",
    "sabotage_doors": "which room each `door_N` slot of the `sabotage` action corresponds to on this map",
    "sabotage_active": "a sabotage is active (lights, communications, reactor...)",
    "sabotage": "name of the active sabotage (fake mod)",
    "doors_closed": "how many doors are closed",
    "bodies": "how many bodies there are (not yet reported)",
    "meeting": "meeting: `{active, state, reporter, body, anonymous, players: [{id, dead, voted}], results}`; `body` (hidden: rewards and debug only) = the player number of the body the meeting was called for, -1 for the emergency button; `results` (after the count, until the next meeting) = `{votes: [{target, n}], skips, voters (null with anonymous votes), tie, exiled, exiled_was_impostor (only with the Confirm Impostor option)}`",
    "sabotage_info": "sabotage: `{active, kind, countdown (reactor, oxygen, helicopter; -1 none), timer (system cooldown), timer_full (its full duration; 0 unknown), doors_closed: [slots], doors: [{slot, pos, shadow}] (every closed door, where it is and the box `[x0, y0, x1, y1]` that blocks the light), by}`; `by` (hidden: rewards and debug only) = the player number who started the active sabotage, -1 none or unknown",
    "kills": "hidden (rewards and debug only): the episode's kills, `{killer, victim, tick, time}` (player numbers; read from the game's own kill, `PlayerControl.MurderPlayer`); the step's are the ones not in the previous state",
    "failed_kills": "hidden (rewards and debug only): kills a Guardian Angel's protection blocked, `{killer, victim, protected_by, tick, time}`",
    "interrogations": "hidden (rewards and debug only): the episode's Detective interrogations, `{detective, suspect, tick, time}` (read from the game's own `DetectiveRole.Interrogate`)",
    "spirit_messages": "hidden (rewards and debug only): the episode's Spirit Guide messages, `{sender, target, tick, time}` (the game's panel or the mod's delivery to a dummy)",
    "dissolves": "hidden (rewards and debug only): the Viper's victims whose bodies dissolved before anyone reported them, `{viper, victim, tick, time}` (read from the game's own `ViperDeadBody`)",
    "noisemaker_alerts": "hidden (rewards and debug only): the Noisemaker's death alerts, `{noisemaker, tick, time}` (read from the game's own `NoisemakerRole.NotifyOfDeath`)",
    "body_positions": "`[x, y]` position of each body (observation: only those the agent sees go in)",
    "ui": "clickable elements of the local player's open interface: `{name, kind, x, y, w, h}`",
    "network_mode": "the game's network mode (mod)",
    "assist": "active assistance level (mod)",
    "meeting_state": "the meeting state, from the game (real mod)",
    "room_options": "room options that decide what the players are told, read from the options the game uses in the match: `{task_bar_mode (the game's TaskBarMode: Normal = updates always, MeetingOnly, Invisible), confirm_ejects}`; without it the rewards treat that information as hidden",
}
PLAYER_FIELDS = {
    "id": "`player_N`",
    "pos": "`[x, y]` in game units (`GetTruePosition()` in the real mod)",
    "alive": "alive (false = ghost)",
    "role": "`crew` or `impostor` (team)",
    "role_type": "exact role (`ROLE_TYPES`)",
    "tasks_done": "tasks completed",
    "tasks_total": "the player's tasks",
    "in_vent": "inside a vent",
    "cooldowns": "seconds left to kill, use the ability, ability 2 and sabotage: `{kill, ability, ability2, sabotage}` (local player: the HUD button's number; fakes: the game's kill timer and the room's cooldown)",
    "cooldown_full": "full duration in seconds of each of those cooldowns, from the room's options: `{kill, ability, ability2, sabotage}` (0 = unknown). `ability` is the longer of the role's cooldown and effect duration, since the button counts both",
    "light_radius": "the player's vision radius in game units, computed by the game (`ShipStatus.CalculateLightRadius`: role, lights off, room options); used for the field of view",
    "shifted_as": "id of the player the Shapeshifter is shifted into, or `null`",
    "can": "what is valid now (becomes the action mask; see `Can` in `protocol.py`)",
    "local": "it is this game client's player (real mod; the only one with a screen and interface)",
    "dummy": "fake player added by the mod (no game client, no screen)",
    "spirit_msg": "Spirit Guide message(s) received (observation)",
    "minimap": "the game's map while the player has it open: \"you are here\" and the task icons (observation)",
    "owned": "this client owns the object (real mod)",
    "can_move": "the game lets the player walk now (real mod)",
    "net_id": "network id of the object (real mod)",
    "tracking": "tracking someone (Tracker, real mod)",
    "visible": "visible to the others (real mod)",
    "invisible": "invisible (impostor Phantom, real mod)",
    "protected_by_guardian": "protected by a Guardian Angel",
    "protected_by": "hidden (rewards and debug only): the player number of the Guardian Angel protecting this player, -1 none",
    "overruled": "hidden (rewards and debug only): this player is a Judge that overruled a vote in the current meeting (the game's `JudgeRole.HasAlreadyOverruledThisMeeting`)",
    "vanished": "vanished (fake-mod toy)",
    "ability_uses": "ability uses (fake-mod toy)",
    "ability2_uses": "ability 2 uses (fake-mod toy)",
    "vitals": "what the player's own vitals panel shows while it is open (a Scientist, or the local player at a map's vitals console): `[{id, state}]` with `state` `alive`, `dead` or `disconnected`; `null` while closed, `[]` while communications are sabotaged. Local player: the game's vitals panels; dummies: the same player data, with the battery counted on the dummy's role (observation, `extra_obs`)",
    "has_pet": "the player wears a pet (cosmetic; observation, `extra_obs`)",
    "petting": "the player is petting its pet now (observation, `extra_obs`)",
    "pets": "pettings of the pet (fake-mod toy)",
    "last_mouse": "last mouse event (fake-mod toy)",
    "cooldown": "ability cooldown in steps (fake-mod toy)",
}


def make_action(move: int = 0, buttons: tuple[str, ...] | list[str] = (), **extra: Any) -> dict[str, Any]:
    """Builds an action in the wire format (e.g. make_action(3, ["use", "vent"], chat="hi"))."""
    unknown = set(buttons) - set(BUTTONS)
    if unknown:
        raise ValueError(f"unknown buttons: {sorted(unknown)}; valid: {BUTTONS}")
    action: dict[str, Any] = {"move": move, "buttons": list(buttons)}
    action.update(extra)
    return action


# 0 = still; 1..8 = directions clockwise from "up".
MOVE_VECTORS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
)


def encode(message: dict[str, Any]) -> bytes:
    """One message as a compact JSON line (UTF-8, ending in a newline)."""
    return (json.dumps(message, separators=(",", ":")) + "\n").encode("utf-8")


def decode(line: bytes | str) -> dict[str, Any]:
    """Parses one JSON line; raises ValueError unless it is an object with a `type`."""
    if isinstance(line, bytes):
        line = line.decode("utf-8")
    message = json.loads(line)
    if not isinstance(message, dict) or "type" not in message:
        raise ValueError(f"invalid message: {line!r}")
    return message
