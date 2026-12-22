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
    """Base of the fixed bots: `act(obs)` returns an action of the space; `reset()` is called at the start of every episode."""

    def __init__(self, layout: Layout, seed: int | None = None):
        self.layout = layout
        self.spec: ActionSpec = layout.actions
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def act(self, obs: dict) -> dict:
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

    def act(self, obs):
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

    def act(self, obs):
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


class TaskBot(RuleBot):
    """Really walks the map (geometry: `amongus_rl.mapgeo`) and does tasks.

    Crewmate: picks the nearest pending task, walks to the console by the game's use rules (range, from below only, no wall), presses `use` and stays still until the task
    advances (the mod keeps the fake player busy for the task time). With no pending tasks: roams. Crewmates report the bodies they find. Impostor: roams, chases whoever it sees and
    kills, and never reports (it leaves the bodies for the crew to find).
    **Ghost:** crosses walls and furniture (only the map's outer limit stops it), so it flies straight to the console (or roams in a straight line); the console use rules
    (range, from below only) are still the game's.
    Without geometry or without a task list (`bind`), it behaves like `RuleBot`. The task list and the geometry are scripted-bot information, not the trained agent's."""

    WORK_TIMEOUT = 1500      # steps waiting for a task to advance before giving up on it
    kill_enabled = True      # peaceful impostor (False): roams like a fake crewmate, without killing (tests of victory by tasks)
    COOLDOWN = 400           # steps before retrying a task that failed
    REFRESH = 6              # how many steps between re-reads of the task state while working

    def __init__(self, layout: Layout, seed: int | None = None, turn_prob: float = 0.1):
        super().__init__(layout, seed, turn_prob)
        self.geometry = None
        self.map_size = 20.0
        self.tasks_fn = None
        self._reset_state()

    def _reset_state(self) -> None:
        self._steps = 0
        self._task: dict | None = None
        self._rules: dict | None = None
        self._nav = None
        self._working: dict | None = None
        self._cool: dict[int, int] = {}
        self._roam_wait = 0
        self._roam_nav = None
        self._chase_nav = None
        self._chase_at = -100
        self._ghost_goal: tuple[float, float] | None = None
        self._ghost_wait = 0
        self._ghost_mode = False

    def reset(self) -> None:
        super().reset()
        self._reset_state()

    def bind(self, geometry, map_size: float, tasks_fn) -> None:
        """`geometry`: MapGeometry; `map_size`: the environment's (normalized position x `map_size` = world); `tasks_fn()`: this player's pending tasks."""
        from .mapgeo import Navigator  # late import: only those who use navigation load it

        self.geometry, self.map_size, self.tasks_fn = geometry, float(map_size), tasks_fn
        self._navigator_cls = Navigator
        self._reset_state()

    # ---- behaviour ----------------------------------------------------------------------------------------------------------------
    def act(self, obs):
        if self.geometry is None:
            return super().act(obs)
        self._steps += 1
        mask = obs["action_mask"]
        me = self.layout.self_view(obs["obs"])
        act = self.spec.noop()
        if me["ph_meeting"] > 0.5:
            # A meeting interrupts what was being done (the game cancels the work on a task and takes everyone to the table): afterwards, choose again.
            self._working, self._task, self._nav, self._roam_nav, self._chase_nav, self._ghost_goal = None, None, None, None, None, None
            # Meeting: votes to skip (the semantic `target` choice applies in assisted mode; at the human level the mask blocks it and the bot stays still).
            if mask["target"][-1]:
                act["target"] = len(mask["target"]) - 1
            return act
        if me["ph_playing"] < 0.5:
            return act
        pos = (me["x"] * self.map_size, me["y"] * self.map_size)
        press = lambda name: act["buttons"].__setitem__(protocol.BUTTONS.index(name), 1)  # noqa: E731
        can = lambda name: bool(mask["buttons"][protocol.BUTTONS.index(name)])  # noqa: E731
        if can("close") and self._working is None:
            press("close")  # an open interface gets in the way: close it (except while working on a task: the assisted local player stays in the minigame until the time is up)
        if can("report") and me["is_impostor"] < 0.5:  # an impostor never reports (not even its own kill): the crew has to find the body
            press("report")
        ghost = me["alive"] < 0.5
        if ghost != self._ghost_mode:  # died (or lives again in a new match): the task chosen on foot does not suit one who flies (and vice versa)
            self._ghost_mode = ghost
            if self._working is None:
                self._task, self._nav = None, None
        if ghost:
            return self._ghost_act(act, pos, can, press, impostor=me["is_impostor"] > 0.5)
        if me["is_impostor"] > 0.5:
            if can("kill") and self.kill_enabled:
                press("kill")
            act["move"] = self._chase_or_roam(obs, pos) if self.kill_enabled else self._roam(pos)
            return act
        if self._working is not None:
            return self._work(act, pos, can("use"))
        if self._task is None:
            self._pick(pos)
        if self._task is None:
            act["move"] = self._roam(pos)
            return act
        goal, rules = self._task["pos"], self._rules
        if can("use") and ((goal[0] - pos[0]) ** 2 + (goal[1] - pos[1]) ** 2) ** 0.5 <= rules["usable_distance"] + 0.3:  # the game decides; slack for the grid
            press("use")
            self._working = {"id": self._task["id"], "step": self._task["step"], "since": self._steps}
            return act
        move, arrived = self._nav.step(pos)
        if self._nav.failed:  # no path from here: try another task and come back later
            self._cool[self._task["id"]] = self._steps + 120
            self._task = None
            return act
        if arrived and not can("use"):  # reached the radius and the game still does not offer `use` (some console rule): try another task and come back later
            self._cool[self._task["id"]] = self._steps + self.COOLDOWN
            self._task = None
        act["move"] = move
        return act

    # ---- ghost: flies in a straight line ------------------------------------------------------------------------------------------------
    def _ghost_act(self, act, pos, can, press, impostor: bool):
        """A ghost crewmate flies straight to its nearest task; a ghost impostor (or one with nothing to do) roams in straight lines."""
        if self._working is not None:
            return self._work(act, pos, can("use"))
        if not impostor and self._task is None:
            pending = sorted(self._pending(), key=lambda t: (t["locations"][0][0] - pos[0]) ** 2 + (t["locations"][0][1] - pos[1]) ** 2)
            if pending:
                t = pending[0]
                loc = (float(t["locations"][0][0]), float(t["locations"][0][1]))
                rules = self.geometry.console_rules(loc)
                # "from below only" consoles: the game only lets you use them with the player below the console
                goal = (loc[0], loc[1] - 0.5 * rules["usable_distance"]) if rules["only_from_below"] else loc
                self._task = {"id": t["id"], "step": t.get("step") or 0, "pos": loc, "goal": goal}
                self._rules = rules
        if self._task is not None:
            loc, rules = self._task["pos"], self._rules
            if can("use") and ((loc[0] - pos[0]) ** 2 + (loc[1] - pos[1]) ** 2) ** 0.5 <= rules["usable_distance"] + 0.3:
                press("use")
                self._working = {"id": self._task["id"], "step": self._task["step"], "since": self._steps}
                return act
            goal = self._task["goal"]
            dx, dy = goal[0] - pos[0], goal[1] - pos[1]
            if (dx * dx + dy * dy) ** 0.5 < 0.3:  # arrived and the game does not offer `use`: try another task and come back later
                self._cool[self._task["id"]] = self._steps + self.COOLDOWN
                self._task = None
                return act
            act["move"] = move_towards(dx, dy)
            return act
        # no task (or ghost impostor): roams in a straight line between points of the map
        if self._ghost_goal is not None:
            dx, dy = self._ghost_goal[0] - pos[0], self._ghost_goal[1] - pos[1]
            if (dx * dx + dy * dy) ** 0.5 >= 0.4:
                act["move"] = move_towards(dx, dy)
                return act
            self._ghost_goal, self._ghost_wait = None, int(self.rng.integers(6, 40))
        if self._ghost_wait > 0:
            self._ghost_wait -= 1
            return act
        js, is_ = self.geometry.reach_cells()
        k = int(self.rng.integers(0, len(js)))
        self._ghost_goal = self.geometry.world(int(js[k]), int(is_[k]))
        return act

    def status(self) -> str:
        """Short label of what the bot is doing (diagnostics)."""
        if self.geometry is None:
            return "no geometry"
        if self._working is not None:
            return f"working#{self._working['id']}"
        if self._task is not None:
            return f"going#{self._task['id']}" + ("(no path)" if self._nav is not None and self._nav.failed else "")
        return "roaming"

    def _pending(self) -> list[dict]:
        """Pending tasks that are not cooling down after a failed try."""
        try:
            return [t for t in (self.tasks_fn() or []) if self._cool.get(t["id"], -1) < self._steps]
        except Exception:  # noqa: BLE001 - without the real mod the list does not exist
            return []

    def _pick(self, pos) -> None:
        """Chooses the next task: among the 4 nearest in a straight line, the one with the shortest walk, and plans the path to its console."""
        geo = self.geometry
        pending = sorted(self._pending(), key=lambda t: (t["locations"][0][0] - pos[0]) ** 2 + (t["locations"][0][1] - pos[1]) ** 2)
        best, best_len = None, float("inf")
        for t in pending[:4]:  # among the 4 nearest in a straight line, the one with the shortest path
            loc = (float(t["locations"][0][0]), float(t["locations"][0][1]))
            path, radius, rules = geo.path_to_console(pos, loc)
            if path is None:
                continue
            length = sum(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 for a, b in zip(path, path[1:]))
            if length < best_len:
                best, best_len, best_rules, best_loc, best_radius = t, length, rules, loc, radius
        if best is None:
            self._task = None
            for t in pending:  # none has a path now: do not re-evaluate every step (A* is expensive)
                self._cool[t["id"]] = self._steps + 60
            return
        self._task = {"id": best["id"], "step": best.get("step") or 0, "pos": best_loc}
        self._rules = best_rules
        self._nav = self._navigator_cls(geo)
        self._nav.set_goal(best_loc, best_radius, need_los=best_rules["check_walls"],
                           y_below=best_rules["pos"][1] - 0.1 if best_rules["only_from_below"] else None)

    def _work(self, act, pos, use_ok: bool):
        """Stands at the console until the task advances; gives up (and cools the task down) if `use` did not take or after `WORK_TIMEOUT` steps."""
        w = self._working
        waited = self._steps - w["since"]
        if waited % self.REFRESH == 0:
            now = next((t for t in self._pending_all() if t["id"] == w["id"]), None)
            if now is None or (now.get("step") or 0) > w["step"]:  # completed or moved to the next step: carry on
                self._working, self._task = None, None
                return act
        if waited >= 3 and use_ok and waited % self.REFRESH != 0:  # `use` did not take (still offered and nothing advanced): give up on this one for a while
            self._cool[w["id"]] = self._steps + self.COOLDOWN
            self._working, self._task = None, None
        elif waited > self.WORK_TIMEOUT:
            self._cool[w["id"]] = self._steps + self.COOLDOWN
            self._working, self._task = None, None
        return act  # stays still (move 0)

    def _pending_all(self) -> list[dict]:
        """Every pending task, cooling down or not (to see whether the task being worked on advanced)."""
        try:
            return list(self.tasks_fn() or [])
        except Exception:  # noqa: BLE001
            return []

    def _roam(self, pos) -> int:
        """Roams: goes to any walkable point, stays a while and draws another."""
        if self._roam_nav is not None:
            move, arrived = self._roam_nav.step(pos)
            if not arrived and not self._roam_nav.failed and (move != 0 or self._roam_nav.path is not None):
                return move
            self._roam_nav = None
            self._roam_wait = int(self.rng.integers(6, 40))
        if self._roam_wait > 0:
            self._roam_wait -= 1
            return 0
        js, is_ = self.geometry.reach_cells()
        k = int(self.rng.integers(0, len(js)))
        nav = self._navigator_cls(self.geometry)
        nav.set_goal(self.geometry.world(int(js[k]), int(is_[k])), 0.5)
        self._roam_nav = nav
        return nav.step(pos)[0]

    def _chase_or_roam(self, obs, pos) -> int:
        """Impostor: walks after the nearest visible crewmate (replanning every 6 steps), or roams when it sees nobody."""
        slots = self.layout.slots(obs["obs"])
        targets = [s for s in slots if s[0] > 0.5 and s[3] > 0.5 and s[4] < 0.5]
        if targets:
            nearest = min(targets, key=lambda s: s[1] ** 2 + s[2] ** 2)
            goal = (pos[0] + float(nearest[1]) * self.map_size * self.layout.rel_scale, pos[1] + float(nearest[2]) * self.map_size * self.layout.rel_scale)
            if self._steps - self._chase_at >= 6 or self._chase_nav is None:
                self._chase_at = self._steps
                nav = self._navigator_cls(self.geometry)
                nav.set_goal(goal, 0.7)
                self._chase_nav = nav
            return self._chase_nav.step(pos)[0]
        self._chase_nav = None
        return self._roam(pos)


BOTS = {"random": RandomBot, "rule": RuleBot, "task": TaskBot}
