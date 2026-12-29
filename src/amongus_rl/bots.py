"""Simple fixed bots (baselines and opponents for single-agent training).

Each bot receives the environment observation ({"obs", "action_mask"}) and returns an `amongus_v1` action (a dict of the action space).
"""

from __future__ import annotations

import numpy as np

from . import protocol
from .actions import N_MOVE, ActionSpec
from .layout import Layout, move_towards

# Short phrases the bots write in the chat from time to time.
PHRASES = ("hi", "where?", "who?", "sus", "saw someone in electrical", "vote skip")


class Bot:
    """Base of the fixed bots: `act(obs, info)` returns an action of the space (`info`: the player's step info, with the new chat messages); `reset()` is called at the start of every episode."""

    def __init__(self, layout: Layout, seed: int | None = None):
        self.layout = layout
        self.spec: ActionSpec = layout.actions
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def act(self, obs: dict, info: dict | None = None) -> dict:
        raise NotImplementedError

    def _valid(self, mask: np.ndarray) -> np.ndarray:
        """Indices the mask allows."""
        return np.flatnonzero(mask)


class RandomBot(Bot):
    """Picks, for every part of the action, a valid option through the mask (buttons with low probability; chat rarely)."""

    def __init__(self, layout: Layout, seed: int | None = None, button_prob: float = 0.3, chat_prob: float = 0.02):
        super().__init__(layout, seed)
        self.button_prob = button_prob
        self.chat_prob = chat_prob

    def act(self, obs, info=None):
        mask = obs["action_mask"]
        act = self.spec.noop()
        act["move"] = int(self.rng.choice(self._valid(mask["move"])))
        for i in self._valid(mask["buttons"]):
            if self.rng.random() < self.button_prob:
                act["buttons"][i] = 1
        events = self._valid(mask["mouse_event"])
        if len(events) > 1 and self.rng.random() < 0.5:  # an interface is open: sometimes clicks
            act["mouse"] = {"event": int(self.rng.choice(events)), "pos": self.rng.random(2).astype(np.float32)}
        if mask["chat"][0] and self.rng.random() < self.chat_prob:
            act["chat"] = str(self.rng.choice(PHRASES))
        for key in ("target", "sabotage", "vent_to"):
            options = self._valid(mask[key])
            if len(options) > 1 and self.rng.random() < 0.5:
                act[key] = int(self.rng.choice(options))
        if mask["images"][0].sum() > 1 and self.rng.random() < 0.3:  # the Spirit Guide may send images
            for k in range(len(act["images"])):
                act["images"][k] = int(self.rng.choice(self._valid(mask["images"][k]))) if self.rng.random() < 0.7 else 0
        return act


class RuleBot(Bot):
    """Persistent walker. Crewmate: uses whatever it can. Impostor: chases and kills."""

    def __init__(self, layout: Layout, seed: int | None = None, turn_prob: float = 0.1):
        super().__init__(layout, seed)
        self.turn_prob = turn_prob
        self._dir = 0

    def reset(self) -> None:
        self._dir = 0

    def act(self, obs, info=None):
        mask = obs["action_mask"]
        me = self.layout.self_view(obs["obs"])
        act = self.spec.noop()
        move = None

        for name in ("kill", "report", "use"):  # kill > report > use (independent buttons: presses whatever is valid)
            if name == "report" and me["is_impostor"] > 0.5:
                continue  # an impostor does not report: it leaves its bodies for the crew to find
            if mask["buttons"][protocol.BUTTONS.index(name)]:
                act["buttons"][protocol.BUTTONS.index(name)] = 1
        if mask["buttons"][protocol.BUTTONS.index("close")]:
            act["buttons"][protocol.BUTTONS.index("close")] = 1  # an open interface gets in the way: close it

        if me["is_impostor"] > 0.5:
            slots = self.layout.slots(obs["obs"])
            targets = [s for s in slots if s[0] > 0.5 and s[3] > 0.5 and s[4] < 0.5]  # visible, alive, not an ally
            if targets:
                nearest = min(targets, key=lambda s: s[1] ** 2 + s[2] ** 2)
                move = move_towards(float(nearest[1]), float(nearest[2]))

        if move is None:
            if self._dir == 0 or self.rng.random() < self.turn_prob:
                self._dir = int(self.rng.integers(1, N_MOVE))
            move = self._dir
        act["move"] = move
        return act
