"""Action space of `amongus_v1`: everything a (human) player can do in Among Us.

An action is a `Dict` with one part per kind of input. The parts do not compete with each other: in one step it is valid to
walk + press several buttons + click + type.

    move      Discrete(9)         keyboard: still + 8 directions
    buttons   MultiBinary(11)     HUD buttons (BUTTONS), independent of each other
    mouse     Dict(event, pos)    event (MOUSE_EVENTS) and normalized screen position (x, y)
    chat      Text(100)           text typed and sent to the game chat ("" = nothing)
    target    Discrete(n + 2)     [assistance] 0 = nothing, 1..n = player_{k-1}, n+1 = skip (vote/ability)
    sabotage  Discrete(24)        [assistance] sabotage chosen directly (SABOTAGES)
    vent_to   Discrete(4)         [assistance] neighbouring vent (VENT_TO)
    images    MultiDiscrete(3x57) [assistance] Spirit Guide: up to 3 images of the message (0 = empty, 1..56 = image 0..55 of the game's set)

The parts marked [assistance] are MENU choices a human would make by clicking; they only apply with assistance on.
At level "human" their mask is all zeros and the same effect is obtained with the mouse.

The action mask has the same shape (a 0/1 vector per part). The space leaves nothing out; the mask says what is valid now.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces

from . import protocol

N_MOVE = len(protocol.MOVE_VECTORS)
N_BUTTONS = len(protocol.BUTTONS)
N_MOUSE_EVENTS = len(protocol.MOUSE_EVENTS)
N_SABOTAGE = len(protocol.SABOTAGES)
N_VENT_TO = len(protocol.VENT_TO)
N_IMAGES = protocol.SPIRIT_POOL + 1                  # 0 = empty slot
N_IMAGE_SLOTS = protocol.SPIRIT_IMAGES_PER_MESSAGE


class ActionSpace(spaces.Dict):
    """`Dict` of actions whose `sample(mask=...)` understands the environment's mask (0/1 per part, see `ActionSpec.mask`).

    Gymnasium/PettingZoo sample with `space.sample(mask=obs["action_mask"])`; each subspace expects the mask in its
    own format (MultiBinary: 0/1/2, Text: (size, character mask), nested Dict...). This class converts.
    """

    def sample(self, mask: Any = None, probability: Any = None) -> dict[str, Any]:
        if isinstance(mask, dict) and "mouse_event" in mask:
            charset = len(protocol.CHAT_CHARSET)
            mask = {
                "move": mask["move"],
                "buttons": np.where(np.asarray(mask["buttons"]) > 0, 2, 0).astype(np.int8),  # 2 = free, 0 = forbidden
                "mouse": {"event": mask["mouse_event"], "pos": None},
                "chat": (None, np.full(charset, 1 if mask["chat"][0] else 0, dtype=np.int8)),
                "target": mask["target"],
                "sabotage": mask["sabotage"],
                "vent_to": mask["vent_to"],
                "images": tuple(np.asarray(mask["images"], dtype=np.int8)),  # MultiDiscrete: one mask per slot
            }
        return super().sample(mask=mask, probability=probability)


class ActionSpec:
    """Action and mask spaces for `num_players` players; conversion between the gym action and the protocol action."""

    def __init__(self, num_players: int):
        self.num_players = num_players
        self.n_target = num_players + 2  # 0 nothing, 1..n players, n+1 skip

    # ------------------------------------------------------------------ spaces
    def space(self) -> ActionSpace:
        """The action space (the layout is in this module's docstring)."""
        return ActionSpace(
            {
                "move": spaces.Discrete(N_MOVE),
                "buttons": spaces.MultiBinary(N_BUTTONS),
                "mouse": spaces.Dict(
                    {
                        "event": spaces.Discrete(N_MOUSE_EVENTS),
                        "pos": spaces.Box(0.0, 1.0, shape=(2,), dtype=np.float32),
                    }
                ),
                "chat": spaces.Text(min_length=0, max_length=protocol.MAX_CHAT, charset=protocol.CHAT_CHARSET),
                "target": spaces.Discrete(self.n_target),
                "sabotage": spaces.Discrete(N_SABOTAGE),
                "vent_to": spaces.Discrete(N_VENT_TO),
                "images": spaces.MultiDiscrete([N_IMAGES] * N_IMAGE_SLOTS),
            }
        )

    def mask_space(self) -> spaces.Dict:
        """The space of `obs["action_mask"]`: one 0/1 vector per action part (`mouse_event` for the mouse, one entry for `chat`, one row per slot for `images`)."""

        def m(n: int) -> spaces.Box:
            return spaces.Box(0, 1, shape=(n,), dtype=np.int8)

        return spaces.Dict(
            {
                "move": m(N_MOVE),
                "buttons": m(N_BUTTONS),
                "mouse_event": m(N_MOUSE_EVENTS),
                "chat": m(1),
                "target": m(self.n_target),
                "sabotage": m(N_SABOTAGE),
                "vent_to": m(N_VENT_TO),
                "images": spaces.Box(0, 1, shape=(N_IMAGE_SLOTS, N_IMAGES), dtype=np.int8),
            }
        )

    def noop(self) -> dict[str, Any]:
        """The do-nothing action (valid in any state)."""
        return {
            "move": 0,
            "buttons": np.zeros(N_BUTTONS, dtype=np.int8),
            "mouse": {"event": 0, "pos": np.full(2, 0.5, dtype=np.float32)},
            "chat": "",
            "target": 0,
            "sabotage": 0,
            "vent_to": 0,
            "images": np.zeros(N_IMAGE_SLOTS, dtype=np.int64),
        }

    # ------------------------------------------------------------------ gym -> protocol
    def to_wire(self, action: dict[str, Any], agents: list[str]) -> dict[str, Any]:
        """Converts the gym action into the protocol action (only the fields that do something)."""
        wire: dict[str, Any] = {"move": int(action.get("move", 0))}
        pressed = np.asarray(action.get("buttons", ()), dtype=np.int8).reshape(-1)
        wire["buttons"] = [name for name, v in zip(protocol.BUTTONS, pressed) if v]
        mouse = action.get("mouse") or {}
        event = int(mouse.get("event", 0))
        if event:
            x, y = (float(v) for v in np.clip(np.asarray(mouse.get("pos", (0.5, 0.5)), dtype=np.float32), 0.0, 1.0))
            wire["mouse"] = {"event": protocol.MOUSE_EVENTS[event], "x": x, "y": y}
        text = str(action.get("chat", "") or "")
        if text:
            wire["chat"] = text[: protocol.MAX_CHAT]
        target = int(action.get("target", 0))
        if target == self.n_target - 1:
            wire["target"] = "skip"
        elif target > 0:
            wire["target"] = agents[target - 1]
        if int(action.get("sabotage", 0)):
            wire["sabotage"] = protocol.SABOTAGES[int(action["sabotage"])]
        if int(action.get("vent_to", 0)):
            wire["vent_to"] = protocol.VENT_TO[int(action["vent_to"])]
        images = [int(v) - 1 for v in np.asarray(action.get("images", ()), dtype=np.int64).reshape(-1)[:N_IMAGE_SLOTS] if int(v) > 0]
        if images:
            wire["images"] = images
        return wire

    # ------------------------------------------------------------------ state -> mask
    def mask(self, can: dict[str, Any], agents: list[str]) -> dict[str, np.ndarray]:
        """0/1 mask per action part, from the protocol's `can` (what the game allows now)."""
        buttons = np.array([1 if can.get(name) else 0 for name in protocol.BUTTONS], dtype=np.int8)

        mouse_event = np.zeros(N_MOUSE_EVENTS, dtype=np.int8)
        mouse_event[0] = 1
        if can.get("mouse"):
            mouse_event[:] = 1

        target = np.zeros(self.n_target, dtype=np.int8)
        target[0] = 1
        valid = set(can.get("targets") or ())
        for i, agent in enumerate(agents):
            if agent in valid:
                target[i + 1] = 1
        if can.get("skip"):
            target[-1] = 1

        sabotage = np.zeros(N_SABOTAGE, dtype=np.int8)
        sabotage[0] = 1
        for name in can.get("sabotages") or ():
            if name in protocol.SABOTAGES:
                sabotage[protocol.SABOTAGES.index(name)] = 1

        vent_to = np.zeros(N_VENT_TO, dtype=np.int8)
        vent_to[0] = 1
        for name in can.get("vent_to") or ():
            if name in protocol.VENT_TO:
                vent_to[protocol.VENT_TO.index(name)] = 1

        move = np.ones(N_MOVE, dtype=np.int8)
        images = np.zeros((N_IMAGE_SLOTS, N_IMAGES), dtype=np.int8)
        images[:, 0] = 1                              # the empty slot is always valid
        if can.get("spirit"):
            images[:, 1:] = 1                         # the Spirit Guide may send any image of the set
        return {
            "move": move,
            "buttons": buttons,
            "mouse_event": mouse_event,
            "chat": np.array([1 if can.get("chat") else 0], dtype=np.int8),
            "target": target,
            "sabotage": sabotage,
            "vent_to": vent_to,
            "images": images,
        }

    def violations(self, action: dict[str, Any], mask: dict[str, np.ndarray]) -> list[str]:
        """Parts of the action the mask does not allow (empty list = valid action). Useful in tests and bots."""
        bad: list[str] = []
        if not mask["move"][int(action.get("move", 0))]:
            bad.append("move")
        pressed = np.asarray(action.get("buttons", ()), dtype=np.int8).reshape(-1)
        if np.any(pressed.astype(bool) & ~mask["buttons"].astype(bool)):
            bad.append("buttons")
        if not mask["mouse_event"][int((action.get("mouse") or {}).get("event", 0))]:
            bad.append("mouse")
        if action.get("chat") and not mask["chat"][0]:
            bad.append("chat")
        for key in ("target", "sabotage", "vent_to"):
            if not mask[key][int(action.get(key, 0))]:
                bad.append(key)
        imgs = np.asarray(action.get("images", np.zeros(N_IMAGE_SLOTS)), dtype=np.int64).reshape(-1)
        if any(not mask["images"][k][int(v)] for k, v in enumerate(imgs[:N_IMAGE_SLOTS])):
            bad.append("images")
        return bad
