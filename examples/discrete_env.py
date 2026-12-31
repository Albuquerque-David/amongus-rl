"""A plain view of the environment shared by the algorithm examples (`cleanrl_ppo.py`, `cleanrl_dqn.py`, `sb3_algorithms.py`, `ippo_marl.py`).

- Observation: the environment's full default observation, every key, flattened into one float32 vector (keys sorted by name). Nothing is left out: the images are in it too.
- Action: `Discrete(99)`, a movement (9: stand still or 8 directions) with one HUD button or none. Action k is movement k % 9 with button k // 9 (0 = none, then `BUTTONS`).
- Mask: `mask(obs)` allows every movement, with the buttons the environment's own mask allows now.
- Reward: the environment's (+1 for a win, -1 for a loss, at the end) plus `REWARDS`: +1 per task the agent completes (crewmate), +1 per kill (impostor). Change it for your own.

This simple action set leaves out the mouse, the chat and the assistance menus (target, sabotage, vent, images). The environment has all of them: its action is a `Dict`.

`game="fake"` uses the toy mod (no game needed, nothing to open). Any other mode (`headless`, `offscreen`, `small`, `window`) is the real game: open it with `open_game` first.
"""

import argparse
import contextlib

import gymnasium as gym
import numpy as np

from amongus_rl import amongus_v1, protocol
from amongus_rl.actions import ActionSpec
from amongus_rl.assist import AssistConfig
from amongus_rl.launcher import GameLauncher

GAMES = ("fake", "headless", "offscreen", "small", "window")
NUM_PLAYERS = 7
N_MOVES = 9
BUTTONS = tuple(b for b in protocol.BUTTONS if b != "admin")   # `admin` only exists in Hide and Seek (always off)
N_ACTIONS = N_MOVES * (1 + len(BUTTONS))
REWARDS = {"own_task_done": 1.0, "own_kill": 1.0}
IMPOSTOR = 4   # index of `is_impostor` in the `obs` vector (see the reference "Observation, state and actions")


def add_common_args(ap: argparse.ArgumentParser, steps: int) -> None:
    """The options every algorithm example shares."""
    ap.add_argument("--game", choices=GAMES, default="fake", help="fake = the toy mod (no game needed); the others open the real game in that mode")
    ap.add_argument("--port", type=int, default=7777)
    ap.add_argument("--steps", type=int, default=steps, help="environment steps to train for")
    ap.add_argument("--max-cycles", type=int, default=300, help="episode length (steps)")
    ap.add_argument("--time-scale", type=float, default=8.0, help="game speed (real game only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None, help="folder for the trained model (default: measurements/examples/<example>/)")


def env_kwargs(game: str, port: int = 7777, max_cycles: int = 300, time_scale: float = 8.0) -> dict:
    """The environment's arguments: the toy mod, or the real game on The Skeld with assisted tasks."""
    kw = {"num_players": NUM_PLAYERS, "max_cycles": max_cycles, "intermediate_rewards": dict(REWARDS)}
    if game != "fake":
        kw.update(mod_address=("127.0.0.1", port), auto_start=True, map_name="Skeld", assist=AssistConfig.from_yaml("config/assist_tasks.yaml", "assisted"),
                  mod_config={"time_scale": time_scale, "uncap_frame_rate": True, "mute_audio": True})
    return kw


@contextlib.contextmanager
def open_game(game: str, port: int = 7777):
    """Opens the real game in mode `game` for the length of the `with` block and closes it at the end. Does nothing for `fake`."""
    if game == "fake":
        yield None
        return
    launcher = GameLauncher(game, port=port)
    launcher.start()
    try:
        yield launcher
    finally:
        print("game closed:", launcher.stop())


def _leaves(space: gym.spaces.Dict, prefix: tuple = ()) -> list:
    out = []
    for k in sorted(space.spaces):
        sp = space.spaces[k]
        out += _leaves(sp, prefix + (k,)) if isinstance(sp, gym.spaces.Dict) else [(prefix + (k,), int(np.prod(sp.shape)))]
    return out


class Flattener:
    """Turns an observation `Dict` into one float32 vector, always in the same order."""

    def __init__(self, space: gym.spaces.Dict):
        self.leaves = _leaves(space)
        self.size = sum(n for _, n in self.leaves)

    def __call__(self, obs: dict) -> np.ndarray:
        parts = []
        for path, _ in self.leaves:
            v = obs
            for k in path:
                v = v[k]
            parts.append(np.asarray(v, np.float32).ravel())
        return np.concatenate(parts)


_SPEC = ActionSpec(NUM_PLAYERS)


def to_action(k: int) -> dict:
    """Action `k` of `Discrete(N_ACTIONS)` as the environment's action `Dict`."""
    a = _SPEC.noop()
    a["move"] = int(k) % N_MOVES
    button = int(k) // N_MOVES
    if button:
        a["buttons"][protocol.BUTTONS.index(BUTTONS[button - 1])] = 1
    return a


def mask(obs: dict) -> np.ndarray:
    """Which of the `N_ACTIONS` actions are valid now, from the environment's own action mask."""
    move = np.asarray(obs["action_mask"]["move"], bool)
    buttons = np.asarray(obs["action_mask"]["buttons"], bool)
    m = np.zeros(N_ACTIONS, bool)
    m[:N_MOVES] = move
    for j, b in enumerate(BUTTONS, start=1):
        if buttons[protocol.BUTTONS.index(b)]:
            m[N_MOVES * j: N_MOVES * (j + 1)] = move
    m[0] = True   # standing still without pressing anything is always possible
    return m


def is_impostor(obs: dict) -> bool:
    return bool(obs["obs"][IMPOSTOR] > 0.5)


class DiscreteEnv(gym.Env):
    """Gymnasium: you control `player_0`, scripted bots play the others. Flat observation, `Discrete(99)` action; the mask is in `info["action_mask"]` and `action_masks()`."""

    def __init__(self, game: str = "fake", port: int = 7777, max_cycles: int = 300, time_scale: float = 8.0):
        super().__init__()
        self.inner = amongus_v1.single_agent_env(agent="player_0", bot="rule" if game == "fake" else "player", **env_kwargs(game, port, max_cycles, time_scale))
        self.flat = Flattener(self.inner.observation_space)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (self.flat.size,), np.float32)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self._mask = np.ones(N_ACTIONS, bool)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs, info = self.inner.reset(seed=seed)
        self._mask = mask(obs)
        return self.flat(obs), dict(info, action_mask=self._mask)

    def step(self, action):
        obs, reward, term, trunc, info = self.inner.step(to_action(int(action)))
        self._mask = mask(obs)
        return self.flat(obs), reward, term, trunc, dict(info, action_mask=self._mask)

    def action_masks(self) -> np.ndarray:
        """The mask of the last observation (the name sb3-contrib's MaskablePPO looks for)."""
        return self._mask

    def close(self) -> None:
        self.inner.close()


def make_parallel(game: str = "fake", port: int = 7777, max_cycles: int = 300, time_scale: float = 8.0):
    """PettingZoo Parallel: every player is an agent (use `Flattener`, `mask` and `to_action` on each one)."""
    return amongus_v1.parallel_env(**env_kwargs(game, port, max_cycles, time_scale))
