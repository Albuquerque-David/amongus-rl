"""AmongUsParallelEnv: a PettingZoo Parallel environment on top of Among Us (through the mod).

Design decisions:
  - All players act at the same time (Parallel API).
  - Partial observation by default: only what that player would see; `state()` gives the full state.
  - Action in independent parts (see `actions.py`): move, HUD buttons (several at once), mouse (event + x, y),
    chat text and semantic menu choices (only with assistance). The mask has the same shape, one part per field.
    Invalid actions become "do nothing" in the mod.
  - Default reward: team victory (+1) or defeat (-1), only at the end.
    Intermediate rewards only apply if asked for by name in `intermediate_rewards` (`rewards.py`). No reward tells an agent what its player cannot know yet:
    such a term is deferred to the episode's last step (the no-leak rule).
  - Dead players stay in the environment (fixed agents, good for QMIX) and **play as ghosts**: the mask comes from the mod
    (walk, tasks, chat, ghost abilities...). Everyone ends together at the end of the match; going past `max_cycles` is truncation.
  - Observation (what a human player would see or know): `obs` vector, `ui` (clickable elements), action mask, `spirit` (Spirit Guide messages),
    `meeting`, `sabotage`, `tasks` (task list), `map` (local map layers; `map_view=False` turns it off), `minimap` (the game's own map while the player has it open; off with `map`), optionally `ship` (`ship_view="centered"` or `"fixed"`: the whole ship, always on, with your pending task consoles; off by default),
    the optional `extra_obs` keys (`vitals`: what a Scientist's open vitals show; `pet`: the player's own pet) and, if asked for, `pixels` (the game screen).
"""

from __future__ import annotations

import base64
import functools
import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding
from pettingzoo import ParallelEnv

from . import protocol
from .actions import ActionSpec
from .assist import AssistConfig
from .client import ModClient
from .fake_mod import FakeModServer
from .layout import (
    COOLDOWN_FIELDS,
    DEFAULT_MAP_VIEW,
    EXTRA_OBS,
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
    SHIP_MODES,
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
from .metrics import EpisodeMetrics, episode_info
from .names import resolve_names
from .recorder import MatchRecorder
from .rewards import FACT_TERMS, FEATURE_TERMS, RewardTracker, check_names

if TYPE_CHECKING:
    from .lab import Lab


class AmongUsParallelEnv(ParallelEnv):
    """The `amongus_v1` PettingZoo Parallel environment: one agent per player (`player_0`...), all acting at once. See the module docstring for the design."""

    metadata = {
        "name": "amongus_v1",
        "render_modes": ["human", "rgb_array"],  # the pygame monitor; how the GAME runs (window, small, headless...) belongs to the launcher: amongus_rl.launcher
        "render_fps": 30,
        "is_parallelizable": True,
    }

    def __init__(
        self,
        num_players: int = 4,
        num_impostors: int | None = None,
        tasks_per_crew: int | None = None,
        vision_radius: float = 8.0,
        max_cycles: int = 500,
        intermediate_rewards: dict[str, float] | None = None,
        mod_address: tuple[str, int] | None = None,
        render_mode: str | None = None,
        view_agent: str | None = None,
        record_dir: str | Path | None = None,
        auto_start: bool = False,
        assist: "AssistConfig | dict | str | Path | None" = None,
        start_settle: float = 3.0,
        skip_countdown: bool = False,
        mod_config: dict[str, Any] | None = None,
        map_name: str | None = None,
        map_view: "tuple[int, float] | bool | None" = None,
        ship_view: str | None = None,
        pixels: "tuple[int, int] | None" = None,
        metrics_sink: "Any | None" = None,
        realtime: bool = False,
        debug: "bool | str" = False,
        player_names: "str | Sequence[str] | None" = "generic",
        extra_obs: Sequence[str] = (),
        pets: "str | Mapping[str, str] | None" = None,
    ):
        """Creates the environment; nothing connects until the first `reset()`. With `mod_address=None` it starts the in-process fake mod (a toy game, for tests and CI);
        with `(host, port)` it talks to the mod inside the real game (`auto_start=True` lets it create the room and start the match itself).

        `realtime` (default False = strict): in the strict mode the game stays frozen between steps for as long as the agent takes, so the world only advances when the agent acts
        (what an RL/MARL environment is expected to do). `realtime=True` is the opt-in "skip waiting" mode: the game never waits, it keeps running at `time_scale` while the agent
        is slow, and a late movement keeps going for 1 s and then stops, like a released key. It is not a strict MDP: use it to play against humans, to evaluate in real time
        or when losing steps is preferable to waiting. `infos[agent]["game_time"]` tells how much game time each step took and how much of it was skipped (always ~0 in strict mode).

        `player_names` (default "generic"): readable names for the players in the game and in the bots' chat (see `amongus_rl.names`): a preset ("generic", "colors", "nostromo"), your own list, or None to
        keep the game's names. They come back in `infos[agent]["names"]`.

        `extra_obs` (default empty): optional observation keys, see `layout.EXTRA_OBS`: "vitals" (what the player's own vitals show while open: the Scientist) and "pet"
        (whether the player wears a pet and is petting it). Without them the observation space is the default one.

        `pets` (default None = every player keeps the pet it already wears): a pet id for every player, or `{agent: pet_id}` for some of them. With the real game only a pet the
        game lists as unlocked for the account (the free ones and those the account owns: `env.available_pets()`) is accepted; it is equipped through the game's own RPC, for
        the match only. Applied at every `reset()`.

        `debug` (default False): validation mode (see `amongus_rl.debug`). Every reset and step cross-checks the observation, the game's state and the reward and puts the result in
        `infos[agent]["debug"]` (`reward_terms`, the deferred terms of the no-leak rule, `issues`); `env.debug_report()` summarises the run. `debug="strict"` raises `DebugViolation` at the first problem. Off: no extra work.
        """
        if num_players < 3:
            raise ValueError("num_players must be >= 3")
        asked_impostors, asked_tasks = num_impostors, tasks_per_crew   # None = not asked: the fake mod uses 1 and 2, the real game's room keeps its own options
        num_impostors = 1 if num_impostors is None else num_impostors
        tasks_per_crew = 2 if tasks_per_crew is None else tasks_per_crew
        if not 1 <= num_impostors < num_players / 2:
            raise ValueError("num_impostors must be >= 1 and less than half the players")
        intermediate_rewards = dict(intermediate_rewards or {})
        check_names(intermediate_rewards)
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"invalid render_mode: {render_mode!r}")
        if map_view is True or map_view is None:
            map_view = DEFAULT_MAP_VIEW
        if not map_view:
            map_view = None
        if pixels is not None and (len(pixels) != 2 or min(pixels) < 8):
            raise ValueError("pixels must be (height, width) with at least 8 each")

        self.num_players = num_players
        self.num_impostors = num_impostors
        self.tasks_per_crew = tasks_per_crew
        self._asked_room_options = {"num_impostors": asked_impostors, "tasks_per_crew": asked_tasks}
        self._warned_room_options = False
        self.vision_radius = vision_radius
        self.max_cycles = max_cycles
        self.intermediate_rewards = intermediate_rewards
        self.mod_address = mod_address
        self.render_mode = render_mode
        self.view_agent = view_agent
        self.layout = Layout(num_players)
        if ship_view not in (None, *SHIP_MODES):
            raise ValueError(f"ship_view must be None or one of {SHIP_MODES}")
        if ship_view and not map_view:
            raise ValueError("`ship_view` needs the map geometry: do not turn `map_view` off")
        self.ship_view = ship_view
        unknown_extra = set(extra_obs) - set(EXTRA_OBS)
        if isinstance(extra_obs, str) or unknown_extra:
            raise ValueError(f"extra_obs must be a sequence of {EXTRA_OBS}; got {extra_obs!r}")
        self.extra_obs: tuple[str, ...] = tuple(k for k in EXTRA_OBS if k in extra_obs)
        if pets is not None and not isinstance(pets, (str, Mapping)):
            raise ValueError("pets must be None, a pet id or a {agent: pet_id} mapping")
        self.pets = pets
        self.map_view: tuple[int, float] | None = tuple(map_view) if map_view else None  # type: ignore[assignment]
        self.pixels: tuple[int, int] | None = tuple(pixels) if pixels else None  # (height, width)
        self.actions = ActionSpec(num_players)
        self.start_settle = start_settle  # pause (s) between the steps of the automatic start
        self.skip_countdown = skip_countdown  # LAB SHORTCUT, off by default: cuts the lobby countdown before a match starts (no gameplay in it)
        self.player_names: list[str] = resolve_names(player_names, num_players) or [f"player_{i}" for i in range(num_players)]
        self._set_names = player_names is not None
        if debug not in (False, True, "strict"):
            raise ValueError("debug must be False, True or 'strict'")
        # Interface assistance level. Default: human (nothing is assisted). Shows up in `infos` and in the match records.
        self.assist = AssistConfig.coerce(assist)
        self.auto_start = auto_start  # real mod: the director creates the room/fakes and starts the match by itself on reset()
        self.mod_config = dict(mod_config or {})  # passed on to the mod at reset (e.g. time_scale, disable_game_end)
        if "pause_between_steps" in self.mod_config and bool(self.mod_config["pause_between_steps"]) == bool(realtime):
            raise ValueError("`realtime` and mod_config['pause_between_steps'] contradict each other: use only `realtime=True` (or leave the default, strict)")
        self.realtime = bool(realtime)
        self.mod_config["pause_between_steps"] = not self.realtime  # always explicit: the game's config file must not decide how the environment behaves
        self.skipped_seconds = 0.0  # game time that passed WITHOUT a step during the current episode (always ~0 in strict mode)
        self.map_name = map_name  # e.g. "Skeld": the view draws the map geometry if the file exists (scripts/extract_map_geometry.py)
        if self.map_view and map_name:
            # With the real game the local map uses the generated geometry (scripts/extract_map_geometry.py). Fail right here, not in the middle of the first reset.
            from .mapgeo import MapGeometry, MapGeometryError

            if not MapGeometry.available(map_name):
                raise MapGeometryError(f"no geometry for {map_name!r} for the `map` observation: generate it with `uv run python scripts/extract_map_geometry.py --map {map_name}` (game open)")

        self.possible_agents = [f"player_{i}" for i in range(num_players)]
        self.agents: list[str] = []
        self.map_size = 20.0

        self._rng, _ = seeding.np_random(None)
        self._server: FakeModServer | None = None
        self._client: ModClient | None = None
        self._mod_info: dict[str, Any] = {}
        self._state: dict[str, Any] | None = None
        self._renderer = None
        self._tasks_cache: tuple[int, tuple[int, ...], list[dict[str, Any]]] | None = None
        self._lab: Lab | None = None   # see `lab`
        self._episode_running = False  # there were steps and the episode did not finish (truncated or reset midway): the game's match is still running
        self._metrics = EpisodeMetrics(self.possible_agents, self.actions)  # per-episode metrics
        self.metrics_sink = metrics_sink  # callable that receives each episode's record (e.g. metrics.MetricsLogger)
        self.last_episode: dict[str, Any] | None = None
        self._masks: dict[str, dict[str, np.ndarray]] = {}
        self._localmap = None  # LocalMap, created at reset with the map geometry
        self._ship = None      # ShipView (the optional whole-ship picture)
        self._minimap = None   # MiniMap (the game's own map, whole ship), created with the local map
        self._frame: np.ndarray | None = None  # pixels of the local player's screen (with `pixels`), re-read every step
        self._spirit_seen: dict[str, set[int]] = {}  # ids of the Spirit Guide messages already announced in `infos`, per player
        self._cd_max: dict[tuple[str, str], float] = {}   # largest cooldown seen per player and button (the scale when the game does not report the full duration)
        self._sab_max: dict[str, float] = {}               # largest countdown seen per sabotage
        self._sab_cd_max = 0.0                             # largest sabotage-system cooldown seen
        self._recorder = MatchRecorder(record_dir) if record_dir else None
        self._last_rewards: dict[str, float] = {}
        self._last_reward_terms: dict[str, dict[str, float]] = {}  # the named parts of the last step's reward (`outcome` and the intermediate terms)
        self._reward_tracker = RewardTracker(self)                # the intermediate terms and the deferred ones (no-leak rule)
        self._last_reward_detail: dict[str, dict[str, dict[str, float]]] = {}  # per agent: `now`, `deferred` and `released` parts of the last step
        self._validator = None
        if debug:
            from .debug import Validator

            self._validator = Validator(self, strict=debug == "strict")
        # Time spent (s) per step() stage, for performance diagnostics.
        self.perf = {"steps": 0, "client": 0.0, "observe": 0.0, "rewards": 0.0}

    # ------------------------------------------------------------------ spaces
    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent: str) -> spaces.Space:
        space: dict[str, spaces.Space] = {
            "obs": spaces.Box(-1.0, 1.0, shape=(self.layout.obs_size,), dtype=np.float32),
            "ui": spaces.Box(0.0, 1.0, shape=(UI_SLOTS, len(UI_FIELDS)), dtype=np.float32),
            "action_mask": self.actions.mask_space(),
        }
        space["spirit"] = spaces.Box(0.0, 1.0, shape=(SPIRIT_MESSAGES, SPIRIT_IMAGES_PER_MESSAGE, SPIRIT_POOL), dtype=np.float32)
        space["meeting"] = spaces.Box(0.0, 1.0, shape=(self.layout.meeting_size,), dtype=np.float32)
        space["sabotage"] = spaces.Box(0.0, 1.0, shape=(len(SABOTAGE_FIELDS),), dtype=np.float32)
        space["tasks"] = spaces.Box(0.0, 1.0, shape=(MAX_TASKS, len(TASK_FIELDS)), dtype=np.float32)
        if self.map_view:
            space["map"] = spaces.Box(0.0, 1.0, shape=(len(MAP_LAYERS), self.map_view[0], self.map_view[0]), dtype=np.float32)
            space["minimap"] = spaces.Box(0.0, 1.0, shape=(len(MINIMAP_LAYERS), MINIMAP_SIDE, MINIMAP_SIDE), dtype=np.float32)
            if self.ship_view:
                space["ship"] = spaces.Box(0.0, 1.0, shape=(len(SHIP_LAYERS), SHIP_SIDE, SHIP_SIDE), dtype=np.float32)
        if "vitals" in self.extra_obs:
            space["vitals"] = spaces.Box(0.0, 1.0, shape=(self.num_players, len(VITALS_STATES)), dtype=np.float32)
        if "pet" in self.extra_obs:
            space["pet"] = spaces.Box(0.0, 1.0, shape=(len(PET_FIELDS),), dtype=np.float32)
        if self.pixels:
            space["pixels"] = spaces.Box(0, 255, shape=(self.pixels[0], self.pixels[1], 3), dtype=np.uint8)
        return spaces.Dict(space)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent: str) -> spaces.Space:
        return self.actions.space()

    @functools.cached_property
    def state_space(self) -> spaces.Space:  # type: ignore[override]
        return spaces.Box(-1.0, 1.0, shape=(self.layout.state_size,), dtype=np.float32)

    # ------------------------------------------------------------------ connection
    def _connect(self) -> None:
        """Connects to the mod (starting the fake one when there is no `mod_address`), checks the handshake and the features the observation needs."""
        if self._client is not None:
            return
        if self.mod_address is None:
            self._server = FakeModServer().start()
            address = ("127.0.0.1", self._server.port)
        else:
            address = self.mod_address
        self._client = ModClient(*address)
        self._mod_info = self._client.hello()
        self.map_size = float(self._mod_info.get("map_size", self.map_size))
        self._check_mod_features()

    def _task_report(self, max_age: int = 6) -> list[dict[str, Any]]:
        """The mod's `tasks_report` (all tasks of all players), re-read every `max_age` steps or when someone completes a task; empty list if the mod lacks the operation."""
        if self._client is None or self._state is None:
            return []
        tick = int(self._state["tick"])
        done = tuple(int(p["tasks_done"]) for p in self._state["players"])
        c = self._tasks_cache
        if c is None or tick - c[0] >= max_age or tick < c[0] or done != c[1]:
            try:
                tasks = self._client.admin("tasks_report").get("tasks", [])
            except Exception:  # noqa: BLE001 - fake/old mod
                tasks = []
            self._tasks_cache = c = (tick, done, tasks)
        return c[2]

    def pending_tasks(self, agent: str, max_age: int = 6) -> list[dict[str, Any]]:
        """A player's pending tasks, with the console position (`locations`). For scripted bots and tests; the `map` observation only includes the agent's own.
        Comes from the mod's `tasks_report`, re-read every `max_age` steps or when someone completes a task; with a mod lacking the operation it returns an empty list."""
        out = []
        for t in self._task_report(max_age):
            if t.get("player") != agent or (t.get("step") or 0) >= (t.get("max_step") or 1):
                continue
            # The consoles the game associates with the task now (`console_positions`) matter more than `locations`, which may point at another console of the room.
            where = t.get("console_positions") or t.get("locations")
            if where:
                out.append(dict(t, locations=where, task_locations=t.get("locations")))
        return out

    def _measure_map_size(self) -> None:
        """Real mod: the hello's `map_size` is provisional (20) and the Skeld coordinates range from -32 to +24, which took the normalized position out of [-1, 1].
        With the match running, the mod reports the map limits (`map_geometry`) and `map_size` becomes the largest coordinate in absolute value.
        Fake mod or one without that operation: keeps the hello's value."""
        assert self._client is not None
        try:
            meta = self._client.admin("map_geometry", what="meta")
        except Exception:  # noqa: BLE001 - fake/old mod: no such operation
            return
        bounds = meta.get("bounds") if isinstance(meta, dict) else None
        if not bounds or meta.get("error"):
            return
        self.map_size = float(max(abs(v) for v in (*bounds["min"], *bounds["max"])))

    # ------------------------------------------------------------------ observation
    def _check_mod_features(self) -> None:
        """The observation needs mod features (bodies, Spirit Guide message, meeting, sabotage, cooldowns and `frame` if `pixels`). An old mod would fail silently."""
        have = set(self._mod_info.get("features", []))
        need = {"body_positions", "spirit_msg", "meeting", "sabotage_info", "cooldowns"} | ({"frame"} if self.pixels else set())
        need |= {"light_radius", "closed_doors", "cooldown_full"} if self.mod_address is not None else set()
        if need - have:
            raise RuntimeError(f"the mod does not offer {sorted(need - have)} (observation features): rebuild and install the mod (scripts/install_mod.sh) and restart the game")
        facts = sorted(FACT_TERMS & set(self.intermediate_rewards))
        if facts and "reward_facts" not in have:
            raise RuntimeError(f"the reward terms {facts} need the mod's `reward_facts` (who killed, the reported body): rebuild and install the mod (scripts/install_mod.sh) and restart the game")
        missing = sorted(t for t in set(self.intermediate_rewards) & set(FEATURE_TERMS) if FEATURE_TERMS[t] not in have)
        if missing:
            raise RuntimeError(f"the reward terms {missing} need mod features {sorted({FEATURE_TERMS[t] for t in missing})}: rebuild and install the mod (scripts/install_mod.sh) and restart the game")
        g = self.graphics
        if self.pixels and g.get("device") == "Null":
            raise RuntimeError("the `pixels` observation does not exist with the game without graphics (`-batchmode -nographics`: there is no image to read). Use `pixels=None` (`ui`, `map` and the virtual mouse work) "
                               "or open the game in `window`, `small` or `offscreen` mode (scripts/launch_game.py)")

    @property
    def lab(self) -> "Lab":
        """Lab shortcuts for tests, demos and training helpers (`teleport`, `set_roles`, `set_tasks`...) and the raw game state: things a player can neither do nor see. The environment
        itself never uses them. See `lab.Lab`."""
        if self._lab is None:
            from .lab import Lab

            self._lab = Lab(self)
        return self._lab

    def progress(self) -> dict[str, int]:
        """Live objectives of the current match, for dashboards: tasks done/total over all players and how many are alive. Read-only."""
        players = (self._state or {}).get("players", [])
        return {"tasks_done": sum(int(p.get("tasks_done", 0)) for p in players), "tasks_total": sum(int(p.get("tasks_total", 0)) for p in players),
                "alive": sum(1 for p in players if p.get("alive")), "players": len(players)}

    def versions(self) -> dict[str, str]:
        """The versions of the game and of the mod, as the mod reports them (connecting to it if needed)."""
        self._connect()
        return {k: str(self._mod_info[k]) for k in ("game_version", "mod_version") if k in self._mod_info}

    @property
    def graphics(self) -> dict:
        """How the GAME is running, as it says itself (`hello.graphics`: batch_mode, device, width, height...); empty on the fake mod and on old mods."""
        return dict(self._mod_info.get("graphics") or {})

    @property
    def game_mode(self) -> str:
        """`headless` (no graphics), `offscreen` (no window, with GPU), `window` or `small` (window) or `fake` (fake mod)."""
        g = self.graphics
        if not g:
            return "fake"
        if g.get("device") == "Null":
            return "headless"      # draws nothing (`-batchmode -nographics`): no `pixels`
        if g.get("batch_mode"):
            return "offscreen"     # no window but with the GPU (`-batchmode`): draws to textures, `pixels` exists
        return "small" if int(g.get("width") or 0) <= 800 else "window"

    def _setup_observation(self) -> None:
        """Creates the local map (once, with the geometry: the file's with the real game, an open grid with the fake mod) and checks that the mod delivers `pixels`."""
        if self.map_view and self._localmap is None:
            from .localmap import LocalMap, MiniMap, ShipView
            from .mapgeo import MapGeometry

            if self.mod_address is None or self._mod_info.get("mod_version") == "fake":
                geo = MapGeometry.open_field(self.map_size, res=self.map_view[1])  # the fake mod's world is a square [0, map_size]²
            else:
                if not self.map_name:
                    raise ValueError("the `map` observation with the real game needs map_name (e.g. map_name='Skeld', with the geometry generated by scripts/extract_map_geometry.py); or pass map_view=False")
                geo = MapGeometry.load(self.map_name)
            self._localmap = LocalMap(geo, self.map_view, self.vision_radius)
            self._minimap = MiniMap(geo)
            self._ship = ShipView(geo, self.ship_view) if self.ship_view else None
        self._frame = None
        if self.pixels:
            try:
                self._frame = self._read_frame()
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"`pixels` asks for the game screen, but the mod did not answer the `frame` operation: {exc}. See the documentation (Running > Execution modes: `pixels` needs the `offscreen` or a window mode)") from exc

    def _screen_agent(self) -> str:
        """Who has a screen: the real mod's local player (the only one with an interface); on the fake mod, `player_0`."""
        if self._state is not None:
            for p in self._state["players"]:
                if p.get("local"):
                    return p["id"]
        return self.possible_agents[0]

    def _read_frame(self) -> np.ndarray:
        """The local player's screen, reduced to `pixels` (the mod's `frame` operation), as an `(height, width, 3)` uint8 array."""
        assert self._client is not None and self.pixels is not None
        h, w = self.pixels
        reply = self._client.admin("frame", width=w, height=h)
        if reply.get("error"):
            raise RuntimeError(str(reply["error"]))
        raw = np.frombuffer(base64.b64decode(reply["rgb"]), dtype=np.uint8)
        if raw.size != h * w * 3 or (reply.get("width"), reply.get("height")) != (w, h):
            raise RuntimeError(f"`frame` returned {reply.get('width')}x{reply.get('height')} ({raw.size} bytes), expected {w}x{h}")
        return raw.reshape(h, w, 3)

    def _warn_ignored_room_options(self, state: dict[str, Any]) -> None:
        """With the real game the ROOM decides the number of impostors and of tasks (the mod never changes a room's rules): say so, once, when what was asked is not what the match has."""
        if self._warned_room_options or self.game_mode == "fake":
            return
        self._warned_room_options = True
        players = state["players"]
        got = {"num_impostors": sum(p["role"] == "impostor" for p in players), "tasks_per_crew": max((p["tasks_total"] for p in players if p["role"] == "crew"), default=0)}
        for key, asked in self._asked_room_options.items():
            if asked is not None and asked != got[key]:
                warnings.warn(f"{key}={asked} was asked, but the real game's room has {got[key]}: the room's own options decide, and the environment does not change them (set them in the game's lobby)", stacklevel=3)

    # ------------------------------------------------------------------ API
    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        """Starts a new episode (connecting to the mod the first time) and returns `(observations, infos)` for every agent. `options` is accepted for the API and unused."""
        self._connect()
        assert self._client is not None
        if seed is not None:
            self._rng, _ = seeding.np_random(seed)
        mod_seed = int(self._rng.integers(0, 2**31 - 1))
        config = {
            "num_players": self.num_players,
            "num_impostors": self.num_impostors,
            "tasks_per_crew": self.tasks_per_crew,
            # Human level: the agent operates the interface (minigames, vote, "Proceed") with the mouse; the mod's test aids stay off.
            "human_ui": self.assist.level == "human",
            **self.mod_config,
        }
        if self.auto_start:
            from .director import MatchDirector

            director = MatchDirector(self._client, settle=self.start_settle, intro_speed=self.mod_config.get("time_scale"), skip_countdown=self.skip_countdown)   # the intro runs at the training speed
            if self._episode_running:
                # The previous episode was cut (truncation by `max_cycles` or a reset midway) and the game's match is still running: `ensure_match` would reuse it (it is idempotent),
                # and the "new" episode would inherit roles and tasks. Leaves the room to start a new match. An episode that ENDED uses the game's "play again".
                director.fresh()
            director.ensure_match(self.num_players, map_id=self.map_name)   # the room's map is a host option, set in the lobby when the match is created
        self._apply_player_names()   # before the reset op: setting a name lets the game run for a moment, and the reset is what freezes it again
        self._apply_pets()
        self._client.admin("assist_config", config=self.assist.to_payload())  # human clears any previous assistance
        state = self._client.reset(seed=mod_seed, config=config)
        if len(state["players"]) != self.num_players:
            raise RuntimeError(
                f"the mod has {len(state['players'])} players, but the environment expects {self.num_players}"
            )
        self._measure_map_size()
        self._warn_ignored_room_options(state)
        self._tasks_cache = None
        self._spirit_seen = {}
        self._cd_max, self._sab_max, self._sab_cd_max = {}, {}, 0.0
        self.skipped_seconds = 0.0
        self._state = state
        self._setup_observation()
        self.agents = list(self.possible_agents)
        self._last_rewards = {a: 0.0 for a in self.agents}
        if self._recorder:
            self._recorder.start(mod_seed, dict(config, max_cycles=self.max_cycles, assist=self.assist.signature()), self._mod_info, state)
        self._episode_running = False
        self._metrics.start(state)
        observations = {a: self._observe(a) for a in self.agents}
        self._masks = {a: observations[a]["action_mask"] for a in self.agents}
        self._reward_tracker.start()
        self._last_reward_detail = {}
        infos = {a: {"assist": self.assist.signature(), "names": list(self.player_names)} for a in self.agents}
        if self._validator is not None:
            self._validator.start_episode()
            found = self._validator.check_observations(state, observations)
            for a in self.agents:
                infos[a]["debug"] = {"reward_terms": {}, "reward_deferred": {}, "reward_released": {}, "reward_pending": {}, "issues": found.get(a, [])}
            self._validator.finish_step([i for v in found.values() for i in v])
        return observations, infos

    def step(self, actions: dict[str, dict[str, Any]]):
        """Applies one action per agent (a missing one = do nothing) and returns `(observations, rewards, terminations, truncations, infos)`."""
        if not self.agents or self._state is None or self._client is None:
            raise RuntimeError("call reset() before step()")
        prev = self._state
        mod_actions = {}
        for agent in self.agents:  # ghosts act too; whoever sent no action does nothing
            mod_actions[agent] = self.actions.to_wire(actions.get(agent) or self.actions.noop(), self.possible_agents)
        t0 = time.perf_counter()
        reply = self._client.step(mod_actions)
        self.perf["client"] += time.perf_counter() - t0
        state = self._carry_over(prev, reply)
        self._state = state
        if self._recorder:
            self._recorder.step(mod_actions, state)

        ended = state["phase"] == "ended"
        truncated = (not ended) and state["tick"] >= self.max_cycles
        if self.pixels:
            self._frame = self._read_frame()
        t1 = time.perf_counter()
        rewards = self._rewards(prev, state)
        self._last_rewards = rewards
        t2 = time.perf_counter()
        observations = {a: self._observe(a) for a in self.agents}
        self.perf["rewards"] += t2 - t1
        self.perf["observe"] += time.perf_counter() - t2
        self.perf["steps"] += 1
        self._episode_running = not ended
        self._metrics.update({a: actions.get(a) or self.actions.noop() for a in self.agents}, self._masks, state, rewards)
        self._masks = {a: observations[a]["action_mask"] for a in self.agents}
        terminations = {a: ended for a in self.agents}
        truncations = {a: truncated for a in self.agents}
        infos = self._step_infos(prev, state, ended)
        if self._validator is not None:
            shared = self._validator.check_transition(prev, state) + self._validator.check_rewards(prev, state, rewards, self._last_reward_terms, self._last_reward_detail)
            found = self._validator.check_observations(state, observations)
            for a in observations:
                part = self._last_reward_detail.get(a, {})
                infos[a]["debug"] = {"reward_terms": dict(self._last_reward_terms.get(a, {})), "reward_deferred": dict(part.get("deferred", {})),
                                     "reward_released": dict(part.get("released", {})), "reward_pending": dict(self._reward_tracker.pending.get(a, {})),
                                     "issues": shared + found.get(a, [])}
            self._validator.finish_step(shared + [i for v in found.values() for i in v])
        if ended or truncated:
            self.last_episode = self._metrics.finish(state, truncated, self.assist.signature())
            for a in self.possible_agents:  # standard Gymnasium/SB3 format: {"r", "l", "t"} + the Among Us fields (the full record stays in `last_episode`)
                infos.setdefault(a, {})["episode"] = episode_info(self.last_episode, a)
            if self.metrics_sink is not None:
                self.metrics_sink(self.last_episode)
            self.agents = []
            if self._recorder:
                self._recorder.finish()
        return observations, rewards, terminations, truncations, infos

    def _step_infos(self, prev: dict[str, Any], state: dict[str, Any], ended: bool) -> dict[str, dict[str, Any]]:
        """Each agent's `infos` for the step that led from `prev` to `state`: the winner (last step), the new chat messages it can read, the names, the step's game time, the Spirit
        Guide images that just appeared and, for the local player, the names of the open interface's elements."""
        new_chat = [m for m in state.get("chat", []) if m not in prev.get("chat", [])]  # new messages, with the text
        alive = {p["id"]: p["alive"] for p in state["players"]}
        infos = {a: dict({"winner": state["winner"]} if ended else {}, chat=[m for m in new_chat if self._can_read(alive.get(a, True), m)], names=list(self.player_names)) for a in self.agents}
        clock = self._step_clock(prev, state)
        if clock is not None:
            for info in infos.values():
                info["game_time"] = clock
        for p in state["players"]:  # Spirit Guide messages that appeared in THIS step (no sender: the player does not know it either)
            msgs = (p.get("spirit_msg") or {}).get("messages", [])
            seen = self._spirit_seen.setdefault(p["id"], set())
            new = [m for m in msgs if m["id"] not in seen]
            if new and p["id"] in infos:
                infos[p["id"]]["spirit_images"] = [[int(i) for i in m["images"]] for m in reversed(new)]  # in order of arrival
            seen.update(m["id"] for m in msgs)
        if state.get("ui"):  # names of the interface elements (the `ui` observation only has the geometry)
            local = next((p["id"] for p in state["players"] if p.get("local")), None)
            if local in infos:
                infos[local]["ui"] = state["ui"]
        return infos

    def _apply_player_names(self) -> None:
        """Gives every player its display name in the game (above the character, in the chat) through the game's own `RpcSetName`. The toy mod has no names to change."""
        if not self._set_names or self._client is None or self._server is not None:
            return
        for i, name in enumerate(self.player_names):
            try:
                self._client.admin("set_name", player=f"player_{i}" if i else "local", name=name)
            except Exception:  # noqa: BLE001 - an old mod without the operation just keeps the game's names
                return

    def available_pets(self) -> list[str]:
        """The pet ids the `pets` option accepts: what the game lists as unlocked for this account (the free ones, including the empty pet, and those the account owns)."""
        self._connect()
        assert self._client is not None
        return list(self._client.admin("pets").get("unlocked", []))

    def _apply_pets(self) -> None:
        """Equips the pets asked for in `pets` through the mod's `set_pet` (the game's own RPC; only a pet the game lists as unlocked for the account). Raises ValueError if the game refuses one."""
        if self.pets is None or self._client is None:
            return
        wanted = {a: self.pets for a in self.possible_agents} if isinstance(self.pets, str) else dict(self.pets)
        unknown = set(wanted) - set(self.possible_agents)
        if unknown:
            raise ValueError(f"pets: unknown agents {sorted(unknown)}")
        state = self._client.admin("status")
        local = next((p["id"] for p in state.get("players", []) if p.get("local")), None)
        for agent, pet in wanted.items():
            reply = self._client.admin("set_pet", player="local" if agent == local else agent, pet=str(pet))
            if not reply.get("ok"):
                raise ValueError(f"pets: the game refused {pet!r} for {agent}: {reply.get('error')} (pets this account can wear: {reply.get('unlocked')})")

    def debug_report(self) -> dict[str, Any] | None:
        """Summary of the validation mode (`debug=True`): steps checked, every kind of problem found with its first example. None when debug is off."""
        return None if self._validator is None else self._validator.report()

    def _step_clock(self, prev: dict[str, Any], state: dict[str, Any]) -> dict[str, float] | None:
        """Game time of the step that just ended: `elapsed` (s), `nominal` (what a step is meant to take) and `skipped` (the excess: game time that passed while the agent was
        not stepping). Strict mode: ~0 whatever the agent's delay. Realtime: grows with the delay times the speed. None if the mod does not report its clock."""
        if "game_time" not in state or "game_time" not in prev or "step_seconds" not in state:
            return None
        elapsed = round(float(state["game_time"]) - float(prev["game_time"]), 3)
        nominal = round(float(state["step_seconds"]), 3)
        # The mod keeps the strict-mode steps exact at every speed (it uncaps the frame rate above 1x and never lets a frame hold more than one physics tick), so this only absorbs
        # float/scheduling noise: up to two frames of game time (2 x speed / 60 s, at least 50 ms) are not counted as time without a step.
        noise = max(0.05, 2.0 * float(state.get("time_scale", 1.0)) / 60.0)
        skipped = round(elapsed - nominal, 3)
        skipped = skipped if skipped > noise else 0.0
        self.skipped_seconds += skipped
        return {"elapsed": elapsed, "nominal": nominal, "skipped": skipped}

    @staticmethod
    def _carry_over(prev: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
        """After the match ends the game destroys the characters and the state may come with no players (or fewer):
        keeps the previous step's, so the final reward and observation stay defined."""
        if state["phase"] != "ended":
            return state
        have = {p["id"] for p in state["players"]}
        missing = [p for p in prev["players"] if p["id"] not in have]
        return dict(state, players=list(state["players"]) + missing) if missing else state

    def state(self) -> np.ndarray:
        """Full state (for centralized training, e.g. QMIX, and debugging)."""
        if self._state is None:
            raise RuntimeError("call reset() before state()")
        s = self._state
        out: list[float] = []
        for p in s["players"]:
            total = max(p["tasks_total"], 1)
            out += [
                p["pos"][0] / self.map_size,
                p["pos"][1] / self.map_size,
                float(p["alive"]),
                float(p["role"] == "impostor"),
                p["tasks_done"] / total,
            ]
        out.append(min(s["tick"] / self.max_cycles, 1.0))
        out += [float(s["phase"] == ph) for ph in PHASES]
        return np.asarray(out, dtype=np.float32)

    def render(self):
        """Draws the match monitor (`render_mode="human"`: a pygame window; `"rgb_array"`: returns the image). It is a simplified view drawn from the state, not the game's screen."""
        if self.render_mode is None or self._state is None:
            return None
        if self._renderer is None:
            from .mapgeo import MapGeometry
            from .viz import Renderer

            geometry = MapGeometry.load(self.map_name) if self.map_name and MapGeometry.available(self.map_name) else None
            self._renderer = Renderer(self.map_size, self.vision_radius, mode=self.render_mode, geometry=geometry)
        total = "  ".join(f"{a[-1]}:{r:+.2f}" for a, r in self._last_rewards.items())
        return self._renderer.draw(self._state, self.view_agent, f"rewards {total}", self._render_extras())

    def _render_extras(self) -> dict[str, Any]:
        """What the monitor draws besides the players: pending tasks (of the viewed agent, or of all), closed doors. Read-only, and only with the real mod."""
        extras: dict[str, Any] = {}
        if self.mod_address is None or self._state is None:
            return extras
        try:
            agents = [self.view_agent] if self.view_agent else list(self.possible_agents)
            pts = {(round(float(loc[0]), 1), round(float(loc[1]), 1)) for a in agents for t in self.pending_tasks(a) for loc in t["locations"][:1]}
            extras["tasks"] = list(pts)
            slots = {d["slot"]: d["room"] for d in self._state.get("sabotage_doors", [])}
            extras["closed_rooms"] = {slots[s] for s in (self._state.get("sabotage_info") or {}).get("doors_closed", []) if s in slots}
        except Exception:  # noqa: BLE001 - drawing never brings the training down
            pass
        return extras

    def close(self) -> None:
        """Closes the match file, the monitor, the connection and (if started) the fake mod. The game itself keeps running."""
        if self._recorder:
            self._recorder.finish()
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._client is not None:
            self._client.close()
            self._client = None
        if self._server is not None:
            self._server.stop()
            self._server = None

    # ------------------------------------------------------------------ internals
    def _reward_terms(self, prev: dict[str, Any], state: dict[str, Any]) -> dict[str, dict[str, float]]:
        """Each agent's reward split into its named parts: `outcome` (+1 the winning team, -1 the other, only when the match ends) and the intermediate terms that are
        paid on this step (`rewards.py`): those the player can know now, plus, on the episode's last step, everything that was deferred. The split into paid now /
        deferred / released is kept in `_last_reward_detail`."""
        roles = {p["id"]: p["role"] for p in state["players"]}
        terms: dict[str, dict[str, float]] = {a: {} for a in self.agents}
        if state["phase"] == "ended" and state["winner"] in ("crew", "impostor"):
            for a in self.agents:
                terms[a]["outcome"] = 1.0 if roles[a] == state["winner"] else -1.0
        final = state["phase"] == "ended" or state["tick"] >= self.max_cycles   # termination or truncation: the episode's last step
        detail = self._reward_tracker.step(prev, state, final)
        for a, part in detail.items():
            for bucket in (part["now"], part["released"]):
                for k, v in bucket.items():
                    terms[a][k] = terms[a].get(k, 0.0) + v
        self._last_reward_detail = detail
        return terms

    def _rewards(self, prev: dict[str, Any], state: dict[str, Any]) -> dict[str, float]:
        """Each agent's reward: the sum of its named terms (kept in `_last_reward_terms` for the debug mode)."""
        self._last_reward_terms = self._reward_terms(prev, state)
        return {a: float(sum(t.values())) for a, t in self._last_reward_terms.items()}

    def _observe(self, agent: str) -> dict[str, np.ndarray]:
        """`agent`'s observation of the current state: only what that player would see or know (the keys are listed in the module docstring and in `spec_doc`)."""
        assert self._state is not None
        s = self._state
        players = s["players"]
        me = next(p for p in players if p["id"] == agent)
        if me.get("local") and s.get("ui"):
            me = dict(me, ui=s["ui"])  # the list of interface elements belongs to the local player (the only one with a screen)
        ms = self.map_size
        is_imp = me["role"] == "impostor"

        total = me["tasks_total"]
        tasks_left = (total - me["tasks_done"]) / total if total else 0.0
        phase = [float(s["phase"] == ph) for ph in PHASES]
        role_onehot = [float(me.get("role_type") == r) for r in protocol.ROLE_TYPES]
        own = [
            me["pos"][0] / ms,
            me["pos"][1] / ms,
            float(me["alive"]),
            float(not is_imp),
            float(is_imp),
            tasks_left,
            min(s["tick"] / self.max_cycles, 1.0),
            *phase,
            float(bool(me.get("in_vent"))),
            float(bool(me.get("can", {}).get("close"))),  # an interface is open (minigame, map, chat...)
            *role_onehot,
        ]

        own += [float(self._spirit(me)[1].get(i, 0.0)) for i in range(SPIRIT_MESSAGES)]
        own += self._cooldowns(agent, me)

        spoke = {m["from"] for m in self._chat_for(me, s.get("chat", []))}  # who spoke in the chat recently, among the messages this player can read

        slots: list[float] = []
        for p in players:
            if p["id"] == agent:
                continue
            dx, dy = p["pos"][0] - me["pos"][0], p["pos"][1] - me["pos"][1]
            visible = self._sees_player(me, p)
            teammate = is_imp and p["role"] == "impostor"
            chat = float(p["id"] in spoke)
            if visible:
                rs = ms * self.layout.rel_scale
                slots += [1.0, dx / rs, dy / rs, float(p["alive"]), float(teammate), chat]
            else:
                slots += [0.0, 0.0, 0.0, 0.0, float(teammate), chat]
        assert len(slots) == self.layout.n_slots * len(SLOT_FIELDS)

        obs = np.asarray(own + slots, dtype=np.float32)
        out = {"obs": obs, "ui": self._ui(me), "action_mask": self._mask(me)}
        out["spirit"] = self._spirit(me)[0]
        out["meeting"] = self._meeting(s)
        out["sabotage"] = self._sabotage(s, me)
        out["tasks"] = self._tasks_list(agent)
        if self.map_view:
            out["map"] = self._map_layers(agent, me)
            out["minimap"] = self._minimap.render(me.get("minimap"))   # the game's map, only while this player has it open (zeros otherwise)
            if self._ship is not None:
                out["ship"] = self._ship.render((me["pos"][0], me["pos"][1]), self._pending_spots(agent))   # optional: the whole ship, always on
        if "vitals" in self.extra_obs:
            out["vitals"] = self._vitals(me)
        if "pet" in self.extra_obs:
            out["pet"] = np.asarray([float(bool(me.get(k))) for k in PET_FIELDS], dtype=np.float32)
        if self.pixels:  # only the local player has a screen; the others get zeros (like `ui`)
            out["pixels"] = self._frame if (self._frame is not None and agent == self._screen_agent()) else np.zeros((*self.pixels, 3), np.uint8)
        return out

    def _vitals(self, me: dict[str, Any]) -> np.ndarray:
        """What the player's own vitals show now (the Scientist's panel): one row per player, one-hot over `VITALS_STATES`; zeros while closed or with communications sabotaged."""
        out = np.zeros((self.num_players, len(VITALS_STATES)), np.float32)
        for e in me.get("vitals") or []:
            pid = int(str(e.get("id")).rsplit("_", 1)[-1])
            if 0 <= pid < self.num_players and e.get("state") in VITALS_STATES:
                out[pid, VITALS_STATES.index(e["state"])] = 1.0
        return out

    @staticmethod
    def _can_read(reader_alive: bool, message: dict[str, Any]) -> bool:
        """The game shows a message written by a ghost only to ghosts (`dead` is whether the sender was dead when writing)."""
        return not message.get("dead") or not reader_alive

    def _chat_for(self, me: dict[str, Any], messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The messages player `me` can read."""
        return [m for m in messages if self._can_read(me["alive"], m)]

    def _sees_player(self, me: dict[str, Any], p: dict[str, Any]) -> bool:
        """`me` sees player `p` now: `p` is in the field of view AND the game draws it for `me`. The game does not draw a ghost to the living, nor a player inside a vent, nor an invisible Phantom;
        a ghost sees everyone, and in a meeting everyone is at the table."""
        if not self._in_view(me, p["pos"]):
            return False
        if not me["alive"] or (self._state or {}).get("phase") == "meeting":
            return True
        return bool(p["alive"]) and not p.get("in_vent") and not p.get("invisible")

    def _door_shadows(self, but: Any = None) -> list[tuple[float, float, float, float]]:
        """The boxes with which the closed doors block the light (`sabotage_info.doors[].shadow`), without the door `but`."""
        doors = ((self._state or {}).get("sabotage_info") or {}).get("doors") or []
        return [tuple(d["shadow"]) for d in doors if d is not but and d.get("shadow")]

    def _in_view(self, me: dict[str, Any], pos: list[float], door: Any = None) -> bool:
        """`pos` is in `me`'s field of view: the game's light radius and the shadow (walls and closed doors; `door` = the door being looked at, which does not hide itself); a ghost has unlimited vision and in a meeting everyone is at the table."""
        if not me["alive"] or (self._state or {}).get("phase") == "meeting":  # ghost: unlimited vision; in a meeting everyone is at the table
            return True
        r = self._light_radius(me)
        d = ((pos[0] - me["pos"][0]) ** 2 + (pos[1] - me["pos"][1]) ** 2) ** 0.5
        if d > r:
            return False
        if self._localmap is not None and me["alive"]:
            return self._localmap.sees((me["pos"][0], me["pos"][1]), (pos[0], pos[1]), r, self._door_shadows(door))
        return True

    def _light_radius(self, me: dict[str, Any]) -> float:
        """The player's vision radius: what the GAME computes (`light_radius`: role, lights off, room options); without that datum (fake mod) the `vision_radius` parameter applies."""
        r = float(me.get("light_radius") or 0.0)
        return r if r > 0 else self.vision_radius

    @staticmethod
    def _spirit(me: dict[str, Any]) -> tuple[np.ndarray, dict[int, float]]:
        """Spirit Guide messages the player sees now: `(SPIRIT_MESSAGES, SPIRIT_IMAGES_PER_MESSAGE, SPIRIT_POOL)` with a one-hot per image position (the newest first)
        and how recent each message still is. No message: zeros."""
        images = np.zeros((SPIRIT_MESSAGES, SPIRIT_IMAGES_PER_MESSAGE, SPIRIT_POOL), np.float32)
        recent: dict[int, float] = {}
        for k, m in enumerate(((me.get("spirit_msg") or {}).get("messages") or [])[:SPIRIT_MESSAGES]):
            for j, i in enumerate(m.get("images", [])[:SPIRIT_IMAGES_PER_MESSAGE]):
                if 0 <= int(i) < SPIRIT_POOL:
                    images[k, j, int(i)] = 1.0
            recent[k] = min(max(float(m.get("recent", 0.0)), 0.0), 1.0)
        return images, recent

    def _cooldowns(self, agent: str, me: dict[str, Any]) -> list[float]:
        """Remaining fraction of each cooldown (kill, ability, ability 2, sabotage); 0 = ready. The whole is the full duration the game reports (`cooldown_full`: the room's options);
        without it (0), the largest value seen in this episode."""
        cd = me.get("cooldowns") or {}
        full = me.get("cooldown_full") or {}
        out = []
        for _field, key in zip(COOLDOWN_FIELDS, ("kill", "ability", "ability2", "sabotage")):
            rem = max(float(cd.get(key, 0.0) or 0.0), 0.0)
            seen = self._cd_max[(agent, key)] = max(self._cd_max.get((agent, key), 0.0), rem)
            mx = float(full.get(key, 0.0) or 0.0) or seen
            out.append(min(rem / mx, 1.0) if mx > 0 else 0.0)
        return out

    def _meeting(self, s: dict[str, Any]) -> np.ndarray:
        """Meeting (or the last one's result): what the game shows on the meeting screen. The who-voted-for-whom matrix only exists with NON-anonymous votes."""
        n = self.num_players
        out = np.zeros(self.layout.meeting_size, np.float32)
        m = s.get("meeting")
        if not m:
            return out
        sc = {k: i for i, k in enumerate(MEETING_SCALARS)}
        state = m.get("state", "none")
        res = m.get("results")
        active = bool(m.get("active"))
        out[sc["active"]] = active
        out[sc["discussion"]] = active and state in ("Animating", "Discussion")
        out[sc["voting"]] = active and state in ("NotVoted", "Voted")
        out[sc["results"]] = active and state in ("Results", "Proceeding")
        out[sc["anonymous"]] = bool(m.get("anonymous"))
        out[sc["revealed"]] = res is not None
        out[sc["last"]] = res is not None and not active
        pf = {k: i for i, k in enumerate(MEETING_PLAYER_FIELDS)}
        base = len(MEETING_SCALARS)

        def put(pid: int, field: str, value: float) -> None:
            if 0 <= pid < n:
                out[base + pid * len(MEETING_PLAYER_FIELDS) + pf[field]] = value

        for p in m.get("players", []):
            put(int(p["id"]), "dead", float(bool(p.get("dead"))))
            put(int(p["id"]), "voted", float(bool(p.get("voted"))))
        if int(m.get("reporter", -1)) >= 0:
            put(int(m["reporter"]), "reporter", 1.0)
        if res is not None:
            out[sc["tie"]] = bool(res.get("tie"))
            out[sc["skips"]] = min(float(res.get("skips", 0)) / n, 1.0)
            ex = int(res.get("exiled", -1))
            out[sc["nobody_ejected"]] = ex < 0
            put(ex, "ejected", 1.0)
            if res.get("exiled_was_impostor") is not None:
                out[sc["impostor_known"]] = 1.0
                out[sc["ejected_impostor"]] = float(bool(res["exiled_was_impostor"]))
            for v in res.get("votes", []):
                put(int(v["target"]), "votes", min(float(v["n"]) / n, 1.0))
            mat = base + n * len(MEETING_PLAYER_FIELDS)
            for v in res.get("voters") or []:  # null with anonymous votes
                voter, target = int(v["voter"]), int(v["target"])
                col = n if target < 0 else target
                if 0 <= voter < n and 0 <= col <= n:
                    out[mat + voter * (n + 1) + col] = 1.0
        return out

    def _closed_doors_for(self, me: dict[str, Any], info: dict[str, Any]) -> set[int]:
        """The door slots `me` knows are closed. An impostor knows them all (its sabotage map); a crewmate only those with a closed door in its field of view, and none in a meeting."""
        if me["role"] == "impostor":
            return {int(k) for k in info.get("doors_closed", [])}
        if (self._state or {}).get("phase") == "meeting":
            return set()
        return {int(d["slot"]) for d in info.get("doors", []) if self._in_view(me, d["pos"], door=d)}

    def _sabotage(self, s: dict[str, Any], me: dict[str, Any]) -> np.ndarray:
        """The sabotage as player `me` knows it: which one is active and its countdown (the alert everyone gets), the system's cooldown (impostors only: only they have the sabotage button) and the
        closed doors it knows of, per slot."""
        out = np.zeros(len(SABOTAGE_FIELDS), np.float32)
        info = s.get("sabotage_info")
        if not info:
            return out
        idx = {k: i for i, k in enumerate(SABOTAGE_FIELDS)}
        kind = info.get("kind")
        if info.get("active") and kind in protocol.SABOTAGE_SYSTEMS:
            out[idx[f"kind_{kind}"]] = 1.0
            out[idx["active"]] = 1.0
            cd = float(info.get("countdown", -1.0))
            if cd >= 0:
                self._sab_max[kind] = max(self._sab_max.get(kind, 0.0), cd)
                out[idx["countdown"]] = min(cd / self._sab_max[kind], 1.0) if self._sab_max[kind] > 0 else 0.0
        if me["role"] == "impostor":
            timer = max(float(info.get("timer", 0.0)), 0.0)
            self._sab_cd_max = max(self._sab_cd_max, timer)
            full = float(info.get("timer_full", 0.0) or 0.0) or self._sab_cd_max
            out[idx["cooldown"]] = min(timer / full, 1.0) if full > 0 else 0.0
        for slot in self._closed_doors_for(me, info):
            if 0 <= slot < protocol.N_DOORS:
                out[idx[f"door_{slot}"]] = 1.0
        return out

    @staticmethod
    def _is_task_line(t: dict[str, Any]) -> bool:
        """The game's own task list (`myTasks`) also holds lines that are not tasks: text the HUD shows, such as a role's hint (no steps; the game reports its type as the enum's default, `SubmitScan`).
        A real task has steps; the repair of an active sabotage has none but is a task line the HUD shows too, and it keeps its own type."""
        return t.get("max_step") is not None or t.get("type") in protocol.SABOTAGE_TASK_TYPES

    def _tasks_list(self, agent: str) -> np.ndarray:
        """The player's own task list, as in the HUD: present, done, progress, then the type and the room one-hot (columns of the game's enums)."""
        out = np.zeros((MAX_TASKS, len(TASK_FIELDS)), np.float32)
        mine = sorted((t for t in self._task_report(12) if t.get("player") == agent and self._is_task_line(t)), key=lambda t: t.get("id", 0))
        if self._comms_down() and not any(p["id"] == agent and p["role"] == "impostor" for p in self._state["players"]):
            mine = [t for t in mine if t.get("type") in protocol.SABOTAGE_TASK_TYPES]   # the HUD replaces a crewmate's list with "Comms Sabotaged"; an impostor keeps its own
        for k, t in enumerate(mine[:MAX_TASKS]):
            mx = max(int(t.get("max_step") or 1), 1)
            step = int(t.get("step") or 0)
            ty = protocol.TASK_TYPES.index(t["type"]) if t.get("type") in protocol.TASK_TYPES else 0
            rm = protocol.ROOM_TYPES.index(t["room"]) if t.get("room") in protocol.ROOM_TYPES else 0
            out[k, :TASK_TYPE_COL] = [1.0, float(step >= mx), min(step / mx, 1.0)]
            out[k, TASK_TYPE_COL + ty] = 1.0
            out[k, TASK_ROOM_COL + rm] = 1.0
        return out

    def _comms_down(self) -> bool:
        """Communications are sabotaged now."""
        info = (self._state or {}).get("sabotage_info") or {}
        return bool(info.get("active")) and info.get("kind") == "comms"

    def _pending_spots(self, agent: str) -> list[tuple[float, float]]:
        """The consoles where the agent's pending tasks are done now (what the game's map shows as task icons). With communications sabotaged the game's map shows no task icon to anyone, impostors
        included: only the repair's console is left (the HUD's arrow points at it)."""
        down = self._comms_down()
        return [(loc[0], loc[1]) for t in self.pending_tasks(agent, max_age=12) if not down or t.get("type") in protocol.SABOTAGE_TASK_TYPES for loc in t["locations"]]

    def _map_layers(self, agent: str, me: dict[str, Any]) -> np.ndarray:
        """Local map layers around the agent (`localmap.py`): only what it would see, plus the floor plan and its own pending tasks."""
        assert self._state is not None and self._localmap is not None
        pos = (me["pos"][0], me["pos"][1])
        others = [(p["pos"][0], p["pos"][1]) for p in self._state["players"] if p["id"] != agent and p["alive"] and self._sees_player(me, p)]
        bodies = [(b[0], b[1]) for b in self._state.get("body_positions", []) if self._in_view(me, b)]
        tasks = self._pending_spots(agent)
        return self._localmap.render(pos, others, bodies, tasks, ghost=not me["alive"], radius=self._light_radius(me), vents=self._vents_for(me), doors=self._door_shadows())

    def _vents_for(self, me: dict[str, Any]) -> list[tuple[float, float]] | None:
        """The vents to draw for `me`: all of them for whoever uses vents (impostors, the Engineer) or sees the whole ship (a ghost); for a crewmate only the ones in its field of view,
        like any object on the floor."""
        if me["role"] == "impostor" or me.get("role_type") == "Engineer" or not me["alive"]:
            return None
        return [v for v in self._localmap.vents if self._in_view(me, list(v))]

    @staticmethod
    def _ui(me: dict[str, Any]) -> np.ndarray:
        """Clickable elements of the open interface (only the local player has a screen; the others get zeros)."""
        ui = np.zeros((UI_SLOTS, len(UI_FIELDS)), dtype=np.float32)
        for i, e in enumerate((me.get("ui") or [])[:UI_SLOTS]):
            ui[i] = np.clip([e["x"], e["y"], e["w"], e["h"], e["kind"] / float(max(UI_KINDS.values()))], 0.0, 1.0)
        return ui

    def _mask(self, me: dict[str, Any]) -> dict[str, np.ndarray]:
        """The action mask of player `me`, from the mod's `can`."""
        return self.actions.mask(me.get("can", {}), self.possible_agents)


def parallel_env(**kwargs: Any) -> AmongUsParallelEnv:
    """Same as `amongus_v1.parallel_env`."""
    return AmongUsParallelEnv(**kwargs)
