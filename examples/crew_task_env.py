"""The learning problem of the PPO example as a Gymnasium environment: ONE crewmate doing tasks in the real game, with the aids and the reward used by `train_ppo.py`.

Everything here lives in the examples: the environment (`amongus_v1`) keeps the full action space and has no reward shaping or shortcuts.
The observation is ALWAYS the environment's full default observation (every key, every layer), flattened: [all the other keys | map | minimap | ship, if asked for | hint, if any].
Nothing is left out. The actions are `Discrete`: a movement (9: stand still or 8 directions) x {nothing, `use`, `close`}, and the last action is always the map button
(the game's map fills the `minimap` observation while it is open).
The reward (`step`): +1 per task the agent completes, `step_reward` per unit of task progress, the approach term below, minus STEP_COST per step.
The aids are opt-in:
  hint      none | path (the next move along a planned route to the nearest pending console: a GPS, a lab aid a human does not have)
  no_close  20 actions instead of 28 (`close` is ONE action without movement; with 28 a third of the actions close the minigame an assisted task needs open for 6-12 s)
  shaping   none | undiscounted (phi' - phi, phi = -distance to the nearest pending console / 30: it adds up to zero over any cycle, so walking in circles pays nothing) | discounted
            (gamma * phi' - phi, the textbook form); see `shaping_term`
  task_use_only  `use` only counts next to a pending task console (otherwise the first `use` at the start calls an emergency meeting, which freezes the player for the rest of the episode)
  curriculum (`spawn_radius`, `mix_normal`): starts the episode near a pending console with the `teleport` lab shortcut; the evaluation never uses it
  shaping_distance  straight | walk: the distance the approach reward measures (without the `path` hint). `straight` goes through walls, so on about 1 route in 10 the right way first moves
            away from the console and is punished; `walk` is the walking distance around the walls (the map's distance field). Either way it is a TRAINING signal only: the agent does not see it
"""

import copy
import json
import math
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import gymnasium as gym
import numpy as np

from amongus_rl import amongus_v1, protocol
from amongus_rl.actions import ActionSpec
from amongus_rl.assist import AssistConfig
from amongus_rl.mapgeo import MapGeometry, Navigator
from amongus_rl.playerbot import PlayerBot

AGENT = "player_0"
EVAL_TASKS = Path(__file__).with_name("eval_tasks.json")   # the task lists of the evaluations (see `load_eval_tasks`)
N_MOVES = 9                # stand still + the 8 directions
N_ACTIONS = 27             # N_MOVES x {nothing, use, close}; action k is movement k % 9 with button k // 9 (0 nothing, 1 `use`, 2 `close`)
IMAGE_KEYS = ("map", "minimap", "ship")   # the observation's images (`ship` only when asked for): a CNN reads each one (they are not mixed into the flat vector)
GAMMA = 0.99
SHAPING_SCALE = 30.0       # game units of distance worth 1 of approach reward
SHAPING_MODES = ("none", "undiscounted", "discounted")
REACH_BONUS = 0.3          # extra potential for standing within 1 unit of the console (closer is better, and within reach is better still)
STEP_COST = 0.0005         # reward subtracted at every step
HINT_SIZE = {"none": 0, "path": 11}   # values the hint adds to the observation (`path`: the next move one-hot, the distance, arrived?)


def _flat_keys(space, prefix=()) -> list:
    """(path, space) of every leaf of the observation space except the images (`IMAGE_KEYS`, and `pixels`), sorted by name so the layout never changes."""
    out = []
    for k in sorted(space.spaces):
        sp = space.spaces[k]
        if k in IMAGE_KEYS + ("pixels",) and not prefix:
            continue
        if isinstance(sp, gym.spaces.Dict):
            out += _flat_keys(sp, prefix + (k,))
        else:
            out.append((prefix + (k,), sp))
    return out


def _get(o: dict, path: tuple):
    for k in path:
        o = o[k]
    return o


def shaping_term(mode: str, prev_phi: float, phi: float) -> float:
    """The approach reward of one step, from the potential before and after it.

    `undiscounted` (phi' - phi): what it pays between two task advances adds up to the potential's change, so a cycle pays nothing and standing still pays nothing. With a discounted return
    (gamma < 1) it is NOT neutral: getting near a console early is worth a little more than it costs to leave it later.
    `discounted` (gamma * phi' - phi) is the form of the theorem (Ng, Harada and Russell, 1999), which leaves the best policy as it was. Step by step it also pays (1 - gamma) * (-phi), more the
    farther the console is; the value of being near cancels that, provided that the learner bootstraps where the episode is cut (Stable-Baselines3 does, see `TimeLimit.truncated`).
    In both, `CrewTaskEnv.step` pays nothing on the step in which a task advances, so the theorem holds between two advances and not across them."""
    if mode == "none":
        return 0.0
    return (GAMMA if mode == "discounted" else 1.0) * phi - prev_phi


def to_discrete(a: dict) -> int:
    """A scripted bot's action dict as one of this example's actions: its movement with `use`, `close` or nothing (0..26; the map button is never pressed)."""
    buttons = np.asarray(a["buttons"])
    k = 1 if buttons[protocol.BUTTONS.index("use")] else 2 if buttons[protocol.BUTTONS.index("close")] else 0
    return int(a["move"]) + N_MOVES * k


def presses_use(action: int) -> bool:
    """Whether one of this example's actions presses `use` (a movement with `use`: 9..17)."""
    return N_MOVES <= action < 2 * N_MOVES


class CrewTaskEnv(gym.Env):
    """One crewmate doing tasks: the flat observation, the Discrete(28) action (20 compact) and the shaped reward described in the module docstring."""

    def __init__(self, port: int = 7777, max_cycles: int = 600, time_scale: float = 8.0, ticks: int = 5, hint: str = "none", settle: float = 3.0, skip_countdown: bool = False,
                 no_close: bool = False, step_reward: float = 0.0, shaping: str = "undiscounted", mix_normal: float = 0.0, task_use_only: bool = False, render_mode: str | None = None,
                 shaping_distance: str = "straight", ship_view: str | None = None, part_reward: bool = False):
        super().__init__()
        self._base_cycles = max_cycles           # steps of the agent per episode
        if hint not in ("none", "path"):
            raise ValueError("hint must be none or path")
        self.hint = hint                         # none | path (the next move along a planned route to the nearest console: a GPS)
        if shaping not in SHAPING_MODES:
            raise ValueError(f"shaping must be one of {SHAPING_MODES}")
        self.shaping = shaping
        if shaping_distance not in ("straight", "walk"):
            raise ValueError("shaping_distance must be straight or walk")
        self.shaping_distance = shaping_distance
        self.mix_normal = mix_normal             # with the curriculum on: this fraction of the episodes uses the normal start anyway (so the agent does not forget it)
        self.task_use_only = task_use_only       # `use` does nothing unless a pending task console is within reach (at the start the player stands next to the emergency button: pressing `use` there calls a meeting)
        self.unfiltered = False                  # True while the scripted PlayerBot plays: the use filter is for the learner, not for the reference
        self.used_radius: float | None = None    # the start distance of the current episode (None = normal start)
        self.diag: dict[str, float] = {}
        self.part_reward = part_reward           # True: every step (console) of a task pays the same as a whole one-console task, 1 + step_reward, and finishing pays nothing extra
        self.step_reward = step_reward           # reward per unit of task progress (the fraction of a task's steps done; 0 = only the whole task pays)
        self._nav = None                         # the `path` hint's navigator, and the console it is planned to
        self._nav_goal: tuple[float, float] | None = None
        self._last_gps: tuple[int, bool, float] = (0, False, 0.0)
        self._progress_start = self._progress_seen = 0   # task progress (see `_progress`) at the start of the episode and at the last step
        self._parts = self._parts_seen = 0               # task steps (consoles) done, now and at the last step
        self.spawn_radius: float | None = None   # curriculum: start within this walking distance of a pending console (None = the game's normal start)
        self.timers: dict[str, float] = defaultdict(float)
        self.counts: dict[str, int] = defaultdict(int)
        self.inner = amongus_v1.single_agent_env(
            agent=AGENT, bot="player", bot_options={"kills": False, "sabotages": False}, num_players=7, mod_address=("127.0.0.1", port), auto_start=True, map_name="Skeld", max_cycles=max_cycles,
            assist=AssistConfig.from_yaml("config/assist_tasks.yaml", "assisted"), mod_config={"time_scale": time_scale, "mute_audio": True, "uncap_frame_rate": True, "disable_game_end": True, "fixed_updates_per_step": ticks,
                        "auto_close_minigames": True},   # a lab aid (off in the mod): closes a minigame the agent opened and does not operate (e.g. the emergency button), so it cannot trap the agent; an assisted task's minigame stays open
            start_settle=settle, skip_countdown=skip_countdown, render_mode=render_mode, ship_view=ship_view)
        for bot in self.inner.bots.values():   # time spent by the scripted bots
            self._time(bot, "act", "bots")
        self.geometry = MapGeometry.load("Skeld")
        self._raw = None
        self.map_action = 19 if no_close else N_ACTIONS   # the last action: the map button (opens/closes the game's map, which fills the `minimap` observation)
        self.action_space = gym.spaces.Discrete(self.map_action + 1)   # compact: 9 movements x {nothing, use}, ONE `close` without movement, the map button
        sample = self.inner.observation_space
        self._keys = _flat_keys(sample)   # every part of the default observation except the map image, in a fixed order
        self.n_before_map = sum(int(np.prod(sp.shape)) for _, sp in self._keys)
        self.image_keys = [k for k in IMAGE_KEYS if k in sample.spaces]   # the images this observation has, in the order they are flattened
        self.images = [tuple(int(d) for d in sample[k].shape) for k in self.image_keys]   # (layers, side, side) of each image, in the order they are flattened
        self.n_map = sum(int(np.prod(shp)) for shp in self.images)
        n = self.n_before_map + self.n_map + HINT_SIZE[hint]
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float32)
        self._phi = 0.0          # the approach potential at the last step
        self._done = 0           # tasks done at the last step
        self._pending: tuple = ()   # the pending consoles at the last step (see `_pending_key`)

    # ---- helpers
    def _time(self, owner, name: str, key: str) -> None:
        """Wraps the method `owner.name` so that the time spent in it adds up in `timers[key]` (and its calls in `counts[key]`)."""
        fn = getattr(owner, name)

        def wrapper(*a, **k):
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                self.timers[key] += time.perf_counter() - t0
                self.counts[key] += 1

        setattr(owner, name, wrapper)

    def _spots(self) -> list[tuple[float, float]]:
        return [tuple(loc) for t in self.inner.env.pending_tasks(AGENT) for loc in t["locations"]]

    def _nearest(self) -> tuple[float, float, float] | None:
        """(dx, dy, distance) from the player to the nearest pending task console (straight line), None if there is none."""
        px, py = self._my_pos()
        spots = self._spots()
        if not spots:
            return None
        x, y = min(spots, key=lambda p: math.hypot(px - p[0], py - p[1]))
        return x - px, y - py, math.hypot(px - x, py - y)

    def _gps(self) -> tuple[int, bool, float]:
        """(the next move along the planned route to the nearest pending console, arrived?, distance): what the game's own navigator would do. A lab aid: it needs the map geometry and the task list."""
        near = self._nearest()
        if near is None:
            self._nav = self._nav_goal = None
            return 0, False, 0.0
        pos = self._my_pos()
        goal = (pos[0] + near[0], pos[1] + near[1])
        if self._nav is None or self._nav_goal is None or math.dist(self._nav_goal, goal) > 0.05:
            path, radius, rules = self.geometry.path_to_console(pos, goal)
            self._nav = Navigator(self.geometry)
            self._nav_goal = goal
            self._nav.set_goal(goal, radius if radius is not None else 0.85, need_los=rules["check_walls"], y_below=rules["pos"][1] - 0.1 if rules["only_from_below"] else None)
        move, arrived = self._nav.step(pos)
        return int(move), bool(arrived), near[2]

    def _flat(self, o: dict) -> np.ndarray:
        """The observation as one flat vector: [all the other keys | images | hint]."""
        parts = [np.asarray(_get(o, path), np.float32).ravel() for path, _ in self._keys]   # the whole default observation (the action mask too: `use` lights up next to a console)
        parts += [np.asarray(o[k], np.float32).ravel() for k in self.image_keys]   # the local map, the game's own map (zeros while it is closed) and, if asked for, the whole-ship view
        if self.hint == "path":
            move, arrived, d = self._last_gps
            onehot = np.zeros(N_MOVES, np.float32)
            onehot[move] = 1.0
            parts.append(np.concatenate([onehot, [min(d / 30.0, 1.0), float(arrived)]]).astype(np.float32))
        return np.concatenate(parts).astype(np.float32)

    def _progress(self) -> float:
        """Task progress so far: the sum over the agent's tasks of the fraction of their steps done (a whole task counts 1, however many steps or consoles it has)."""
        mine = [t for t in self.inner.env.lab.tasks(AGENT, max_age=3)]
        self._parts = sum(min(int(t.get("step") or 0), max(int(t.get("max_step") or 1), 1)) for t in mine)   # steps (consoles) done, whole numbers
        return sum(min(int(t.get("step") or 0) / max(int(t.get("max_step") or 1), 1), 1.0) for t in mine)

    def _me(self) -> dict:
        """The agent's entry in the game state."""
        return self.inner.env.lab.player(AGENT)

    def _my_pos(self) -> tuple[float, float]:
        me = self._me()
        return me["pos"][0], me["pos"][1]

    def _pending_key(self) -> tuple:
        """The agent's pending task consoles (which ones are left, and for a task with several consoles, which one is next)."""
        return tuple(sorted((round(x, 2), round(y, 2)) for x, y in self._spots()))

    def _potential(self) -> float:
        """phi, the approach potential: minus the distance to the nearest pending console / SHAPING_SCALE, plus REACH_BONUS within reach of it; 0 with no pending console.
        The distance is the rest of the planned route with the `path` hint, the walking distance with `shaping_distance="walk"`, the straight line otherwise."""
        near = self._nearest()
        if near is None:
            return 0.0
        bonus = REACH_BONUS if near[2] <= 1.0 else 0.0   # closer is better, and being within reach of the console is better still
        if self.hint == "path" and self._nav is not None and self._nav.path:
            pos = self._my_pos()
            path = self._nav.path
            k = min(range(len(path)), key=lambda i: math.dist(pos, path[i]))   # the remaining length of the planned route, not the straight line (the route goes around walls)
            left = math.dist(pos, path[k]) + sum(math.dist(a, b) for a, b in zip(path[k:], path[k + 1:]))
            return -left / SHAPING_SCALE + bonus
        if self.shaping_distance == "walk":
            pos = self._my_pos()
            walks = [self.geometry.walk_distance_to_console(pos, s) for s in self._spots()]
            walks = [w for w in walks if w is not None]
            if walks:
                return -min(walks) / SHAPING_SCALE + bonus
        return -near[2] / SHAPING_SCALE + bonus

    def _spawn_near_console(self) -> None:
        """Curriculum: puts the player within `spawn_radius` of walking from a random pending console (the `teleport` lab shortcut, only when asked for)."""
        spots = self._spots()
        rng, geo = self.np_random, self.geometry
        self.used_radius = self.spawn_radius if self.spawn_radius is not None and rng.random() >= self.mix_normal else None
        if not spots or self.used_radius is None:
            return
        rows, cols = geo.reach_cells()
        xs, ys = geo.origin[0] + (cols + 0.5) * geo.res, geo.origin[1] + (rows + 0.5) * geo.res
        for console in (spots[int(k)] for k in rng.permutation(len(spots))[:6]):
            near = np.nonzero(np.hypot(xs - console[0], ys - console[1]) <= self.used_radius)[0]
            for k in rng.permutation(near)[:25]:
                x, y = float(xs[k]), float(ys[k])
                if not geo.is_walkable(x, y, margin=2):
                    continue
                path, _, _ = geo.path_to_console((x, y), console)
                if path is not None and sum(math.dist(a, b) for a, b in zip(path, path[1:])) <= self.used_radius * 1.5 + 1.0:
                    self.inner.env.lab.teleport(AGENT, (x, y))
                    self._idle()
                    return

    def _force_crew(self) -> None:
        """The lab shortcut `set_roles`: the agent is always a crewmate."""
        if self._me()["role"] == "crew":
            return
        self.inner.env.lab.set_roles({AGENT: "Crewmate"}, attempts=3)
        self._idle()

    def _give_tasks(self, tasks: list[dict], attempts: int = 3) -> None:
        """The lab shortcut `set_tasks`: exactly these tasks (`type_id` and `type` of each one, as `env.lab.tasks` reports them) instead of the ones the game drew."""
        lab, want = self.inner.env.lab, sorted(t["type"] for t in tasks)
        for _ in range(attempts):
            lab.set_tasks(AGENT, [t["type_id"] for t in tasks])
            self._idle()
            have = sorted(t["type"] for t in lab.tasks(AGENT, max_age=0) if t.get("type_id", -1) >= 0)
            if have == want:
                return
        raise RuntimeError(f"the game did not take the task list: asked for {want}, got {have}. The numbers belong to one version of the game: draw the lists again (examples/draw_eval_tasks.py)")

    def _idle(self, steps: int = 6) -> None:
        """Steps doing nothing, so that the game applies an admin change (it does on its next ticks), and keeps the agent's last raw observation."""
        for _ in range(steps):
            self.inner.step(self._action(0))
        self._raw = self.inner._obs[AGENT]

    def _action(self, index: int) -> dict:
        """One of this example's actions as the environment's action dict."""
        if index == self.map_action:   # the map button, without movement
            a = _noop_with(0, 0)
            a["buttons"][protocol.BUTTONS.index("map")] = 1
            return a
        # movement index % 9 with button index // 9; 18 is `close` without movement, the compact action set's only `close`
        return _noop_with(index % N_MOVES, index // N_MOVES)

    # ---- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        t0 = time.perf_counter()
        self.inner.env.max_cycles = self._base_cycles
        self._raw, info = self.inner.reset(seed=seed)
        self._force_crew()
        if options and options.get("tasks"):
            self._give_tasks(options["tasks"])
        self._spawn_near_console()
        # The set-up steps above (forcing the role, the curriculum's teleport) also count as game ticks: give the episode that many more so it lasts `max_cycles` steps of the AGENT, always
        # the same. Otherwise episodes with a teleport are shorter, several copies of the game fall out of step and one copy's reset makes the others wait for it.
        self.inner.env.max_cycles = self._base_cycles + int(self.inner.env.lab.state.get("tick", 0))
        self._nav = self._nav_goal = None
        if self.hint == "path":
            self._last_gps = self._gps()
        self._progress_start = self._progress_seen = self._progress()   # (refreshes the task report first)
        self._parts_seen = self._parts
        self._phi, self._done = self._potential(), int(self._me()["tasks_done"])
        self._pending = self._pending_key()
        self.diag = {"steps": 0, "near": 0, "use": 0, "use_ignored": 0, "dist": 0.0, "first_task": -1}
        out = self._flat(self._raw), dict(info, spawn_radius=self.used_radius or 0.0)
        self.timers["reset"] += time.perf_counter() - t0
        self.counts["reset"] += 1
        return out

    def step(self, action: int):
        t0 = time.perf_counter()
        action = int(action)
        ignored = False
        if self.task_use_only and not self.unfiltered and presses_use(action):
            near0 = self._nearest()
            if near0 is None or near0[2] > 1.5:
                action, ignored = action % N_MOVES, True   # the same movement, without pressing `use`
        raw, env_reward, term, trunc, info = self.inner.step(self._action(action))
        self.timers["inner_step"] += time.perf_counter() - t0   # game + bots + observation, as the environment does it
        self.counts["inner_step"] += 1
        self._raw = raw
        if self.hint == "path":
            self._last_gps = self._gps()
        progress = self._progress()   # refreshes the task report: what follows sees a task that has just advanced or finished
        phi, done = self._potential(), int(self._me()["tasks_done"])
        gained = done - self._done
        pending = self._pending_key()
        # When a task advances or finishes, the nearest pending console becomes another one and the potential jumps (about -0.8 with a far next console), which would eat most of the task's reward:
        # on that step the approach term is skipped and the potential starts over from the new console. So the sum is the potential's change over each stretch between two advances, not over the episode.
        shaping = 0.0 if pending != self._pending else shaping_term(self.shaping, self._phi, phi)
        self._pending = pending
        near = self._nearest()
        d = self.diag
        d["steps"] += 1
        d["near"] += int(near is not None and near[2] <= 1.0)
        d["use"] += int(presses_use(action))
        d["use_ignored"] += int(ignored)
        d["dist"] += near[2] if near is not None else 0.0
        if gained > 0 and d["first_task"] < 0:
            d["first_task"] = d["steps"]
        visits = progress - self._progress_seen   # task progress made in this step
        self._progress_seen = progress
        if self.part_reward:
            reward = float(env_reward) + (1.0 + self.step_reward) * (self._parts - self._parts_seen) + shaping - STEP_COST
        else:
            reward = float(env_reward) + 1.0 * gained + self.step_reward * visits + shaping - STEP_COST
        self._parts_seen = self._parts
        self._phi, self._done = phi, done
        info = dict(info, used_radius=self.used_radius, tasks_done=done, tasks_gained=gained, shaping=shaping, progress=round(progress - self._progress_start, 3),
                    diag={"near_frac": d["near"] / d["steps"], "use_presses": d["use"], "use_ignored": d["use_ignored"], "first_task_step": d["first_task"], "mean_dist": d["dist"] / d["steps"]})
        info["TimeLimit.truncated"] = bool(trunc and not term)   # Stable-Baselines3 then bootstraps the value at the cut instead of treating it as the end of the game
        flat = self._flat(raw)
        self.timers["step"] += time.perf_counter() - t0
        self.counts["step"] += 1
        return flat, reward, bool(term), bool(trunc), info

    def render(self):
        """The simplified pygame monitor of the match (needs `render_mode="rgb_array"`)."""
        return self.inner.render()

    def scripted(self) -> PlayerBot:
        """The scripted PlayerBot (level `hard`) playing as the agent: the reference. It sees what the agent sees, and knows the map's floor plan."""
        bot = PlayerBot(self.inner.env.layout, seed=0, skill="hard", index=self.inner.env.possible_agents.index(AGENT))
        bot.bind(geometry=self.geometry, map_size=self.inner.env.map_size)
        return bot

    def close(self) -> None:
        self.inner.close()


def _noop_with(move: int, kind: int) -> dict:
    """The environment's action dict for a movement with button `kind` (0 nothing, 1 `use`, 2 `close`)."""
    a = ActionSpec(7).noop()
    a["move"] = move
    if kind == 1:
        a["buttons"][protocol.BUTTONS.index("use")] = 1
    elif kind == 2:
        a["buttons"][protocol.BUTTONS.index("close")] = 1
    return a


def load_model(path, **kwargs):
    """Loads a file saved by `train_ppo.py`: PPO, or RecurrentPPO (`--lstm`, from sb3-contrib) when the file holds a recurrent policy."""
    p = Path(str(path) if str(path).endswith(".zip") else f"{path}.zip")
    with zipfile.ZipFile(p) as z:
        recurrent = b"sb3_contrib" in z.read("data")
    if recurrent:
        from sb3_contrib import RecurrentPPO as Algo
    else:
        from stable_baselines3 import PPO as Algo
    return Algo.load(str(path), **kwargs)


class ModelPolicy:
    """A `run_episodes` policy from a Stable-Baselines3 model. A recurrent model keeps its memory (the LSTM state) between the steps of an episode and starts every episode with it cleared;
    for a plain PPO the memory is simply ignored. `get_model` is called at every step, so a training loop can swap the model (for example after going back to a checkpoint)."""

    def __init__(self, get_model, deterministic: bool):
        self.get_model, self.deterministic = get_model, deterministic
        self.reset()

    def reset(self) -> None:
        self.state, self.start = None, np.ones((1,), dtype=bool)

    def __call__(self, env, obs) -> int:
        action, self.state = self.get_model().predict(obs, state=self.state, episode_start=self.start, deterministic=self.deterministic)
        self.start = np.zeros((1,), dtype=bool)
        return int(action)


class EpisodePlayer:
    """Plays whole episodes on one environment, one step per call, so that several copies of the game can play at the same time. Always at the game's normal start: the curriculum is for training."""

    def __init__(self, env: CrewTaskEnv):
        self.env = env

    def start(self, job: dict) -> np.ndarray:
        """Starts the episode `job`: its `seed`, its `tasks` (None = the game's own draw) and whether the reference bot plays it (`scripted`). Returns the first observation."""
        env, self.job = self.env, job
        radius, env.spawn_radius = env.spawn_radius, None
        try:
            obs, _ = env.reset(seed=job["seed"], options={"tasks": job.get("tasks")})
        finally:
            env.spawn_radius = radius
        self.bot = env.scripted() if job.get("scripted") else None
        self.total, self.steps, self.uses = 0.0, 0, 0
        return obs

    def step(self, action: int | None) -> tuple[np.ndarray, dict | None]:
        """One step (the bot chooses its own action). Returns the observation and, at the end of the episode, its record."""
        env = self.env
        env.unfiltered = self.bot is not None
        try:
            a = to_discrete(self.bot.act(env._raw)) if self.bot is not None else int(action)
            obs, r, term, trunc, info = env.step(a)
        finally:
            env.unfiltered = False   # the training that follows on this environment is the learner's again
        self.uses += int(presses_use(a))
        self.total, self.steps = self.total + r, self.steps + 1
        if not (term or trunc):
            return obs, None
        return obs, {"episode": self.job["episode"], "task_list": self.job.get("task_list"), "tasks_done": int(info["tasks_done"]), "progress": float(info["progress"]), "shaped_return": round(self.total, 3),
                     "steps": self.steps, "use_presses": self.uses, **{k: round(float(v), 3) for k, v in info.get("diag", {}).items() if k != "use_presses"}}


class LocalCopies:
    """The copies of the game `run_episodes` plays on, when their environments live in this process."""

    def __init__(self, envs: list[CrewTaskEnv]):
        self.players = [EpisodePlayer(e) for e in envs]
        self.n, self.action_space = len(envs), envs[0].action_space

    def start(self, jobs: list[dict | None]) -> list:
        return [None if j is None else p.start(j) for p, j in zip(self.players, jobs)]

    def step(self, actions: list, playing: list[bool]) -> list:
        return [p.step(a) if on else (None, None) for p, a, on in zip(self.players, actions, playing)]


def load_eval_tasks(path: Path = EVAL_TASKS) -> list[list[dict]]:
    """The fixed task lists of the evaluations: drawn once by the game itself (`draw_eval_tasks.py`), then given to every policy."""
    if not Path(path).exists():
        raise SystemExit(f"{Path(path).name} does not exist yet: draw the lists with examples/draw_eval_tasks.py")
    return json.loads(Path(path).read_text(encoding="utf-8"))["lists"]


def run_episodes(where, policy, n: int, label: str, log, tasks: list[list[dict]] | None = None) -> list[dict]:
    """Plays `n` episodes at the normal start of the game and returns one record per episode. `where`: a `CrewTaskEnv`, or copies of the game that play at the same time (`LocalCopies`, or
    `WorkerCopies` of train_ppo.py). `policy(where, flat_obs) -> int`, with a `reset()` method if it keeps a memory; None = the scripted bot.
    `tasks`: fixed task lists, episode k gets list k (then around again), so that every policy faces the same tasks (lab shortcut `set_tasks`); None = whatever the game draws."""
    copies = where if hasattr(where, "start") else LocalCopies([where])
    copies.action_space.seed(1000)   # the random policy: the same sequence of actions in every evaluation
    records: list[dict] = []
    for first in range(0, n, copies.n):
        jobs: list[dict | None] = [{"episode": ep, "seed": 1000 + ep, "scripted": policy is None, "task_list": ep % len(tasks) if tasks else None, "tasks": tasks[ep % len(tasks)] if tasks else None}
                                   for ep in range(first, min(first + copies.n, n))]
        jobs += [None] * (copies.n - len(jobs))
        obs = copies.start(jobs)
        minds = [copy.copy(policy) for _ in jobs]   # one memory per copy
        for m in minds:
            if hasattr(m, "reset"):
                m.reset()
        playing = [j is not None for j in jobs]
        done: list[dict | None] = [None] * copies.n
        while any(playing):
            actions = [m(copies, o) if on and policy is not None else None for m, o, on in zip(minds, obs, playing)]
            for k, (o, rec) in enumerate(copies.step(actions, playing)):
                if playing[k]:
                    obs[k] = o
                    if rec is not None:
                        done[k], playing[k] = dict(rec, label=label), False
        for rec in done:
            if rec is not None:
                records.append(rec)
                log(f"[{label}] episode {rec['episode'] + 1}/{n}: tasks {rec['tasks_done']}, task progress {rec['progress']:.2f}, shaped return {rec['shaped_return']:+.2f}, use pressed {rec['use_presses']} times")
    return records
