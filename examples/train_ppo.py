"""A first RL training example: ONE crewmate learns to do its tasks with PPO (Stable-Baselines3) against scripted bots, on the real game.

  uv run --extra train --extra viz --extra tb python examples/train_ppo.py --preset poc --envs 4 --hours 4   # opens 4 headless copies of the game, trains, evaluates, writes a report, closes the games
  uv run --extra train --extra viz --extra tb python examples/train_ppo.py --hours 0.05 --episodes-baseline 1 --episodes-eval 1   # a short smoke run

What it does, in order (everything goes to `--out`, default `measurements/training/ppo/`):
  1. baselines: a random policy and the scripted `PlayerBot` (level `hard`: it sees what the agent sees, and knows the map) play a few episodes as the agent;
  2. training for `--hours` (or `--total-steps`), with verified checkpoints (`--resume` continues after a crash or a power cut) and TensorBoard curves (`uv run --extra tb tensorboard --logdir <out>/tb`), recovering by itself if a game dies;
  3. evaluation of the trained policy at the normal start of the game, played like the baselines (`--eval-tasks fixed`: on the same task lists), on every copy of the game at once;
  4. `REPORT.md`, `learning_curve.html` / `.png` and `episodes.jsonl`.
`run_config.json` keeps the options and versions of the run; `eval_ppo.py` reads it, so the policy is always evaluated on the problem it was trained on.

The learning problem (a deliberately small first version):
  * the agent is `player_0`, forced to be a crewmate (lab shortcut `set_roles`); the other six players are peaceful `player` bots (`kills=False, sabotages=False`), and the end of the match is
    turned off, so an episode is `--max-cycles` steps of "do as many tasks as you can". The assisted level completes a task after a few seconds at its console (no minigame solving);
  * observation: the environment's full default observation, every key, flattened, plus the action mask; its two images (the local map around the player and the game's own map, filled
    while the agent has it open) are read by a small CNN each (`map_extractor.py`);
  * actions: `Discrete(28)` = a movement (9) x {nothing, `use`, `close`}, plus the map button (`--no-close`: 20);
  * reward: +1 per task the agent completes, plus a potential-based approach term (phi' - phi, phi = -distance to the nearest pending task console / 30), minus 0.0005 per step. This
    undiscounted form is a learning aid, not strictly neutral (`--shaping discounted` is the textbook form, see `shaping_term`); it is computed here, in the training code, and the agent never sees it. Only the agent is rewarded: the bots learn nothing;
  * policy: a feed-forward network by default; `--lstm` gives it a memory (RecurrentPPO from sb3-contrib), so it can remember, for instance, what the game's map showed after closing it.

Options that make the problem easier to learn (all of them live in THIS example only; the environment and the mod stay as they are, with the full action space and no reward shaping):
  * `--hint path`: adds the next move along a planned route to the nearest pending console (a GPS: it needs the map geometry, so it is a learning helper, not something a human has);
  * `--step-reward R`: R per unit of task progress (the fraction of a task's steps done), on top of the +1 for the whole task;
  * `--no-close`: a compact action set (9 movements x {nothing, `use`}, ONE `close` that does not move, the map button). With 28 a third of all actions are `close`, which shuts the minigame an
    assisted task needs open for 6-12 game seconds, so a random policy never finishes a task and cannot discover the reward;
  * `--task-use-only`: `use` counts only next to a pending task console (at the normal start a `use` calls an emergency meeting);
  * `--curriculum`: starts every episode close to a pending console (lab shortcut `teleport`, listed in the rules document) and moves the start farther away as the agent succeeds, until the normal
    start of the game. The evaluation always uses the normal start;
  * `--settle` / `--skip-countdown`: faster automatic match starts.
`--preset poc` sets the options of the proof of concept (with the GPS hint); `--preset nohint` those for learning the tasks with no hint (both are described in the documentation).

"""

import argparse
import faulthandler
import json
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import run_config
from crew_task_env import AGENT, GAMMA, SHAPING_MODES, CrewTaskEnv, EpisodePlayer, LocalCopies, ModelPolicy, load_eval_tasks, run_episodes, to_discrete  # noqa: F401
from eval_stats import evaluation_table

from amongus_rl.launcher import GameLauncher, kill_game, port_open, running

# The settings of the proof of concept: a GPS hint, the compact 20-action set, `use` only next to a task console, undiscounted approach reward, a curriculum that keeps 40% of the episodes at the normal start.
# `nohint`: learn the tasks with no GPS. The learner settings are the ones that train stably on this problem (small steps, a limit on how far one update may move the policy, large rollouts); the start is always the game's
# normal one and the approach reward follows the walking distance.
NOHINT_PRESET: dict = dict(skip_countdown=True, settle=0.1, hint="none", no_close=True, task_use_only=True, step_reward=0.5, curriculum=False, shaping="undiscounted", shaping_distance="walk", ent_coef=0.01, lr=2.5e-4, n_steps=2048, batch=256, epochs=4, target_kl=0.03, chunk=8192, eval_every=0, episodes_baseline=6, episodes_eval=10)

POC_PRESET: dict = dict(skip_countdown=True, settle=0.1, hint="path", no_close=True, task_use_only=True, step_reward=0.5, curriculum=True, mix_normal=0.4, level_metric="tasks", shaping="undiscounted", ent_coef=0.01, lr=5e-4, n_steps=512, batch=64, epochs=10, chunk=5120, eval_every=20480, eval_small=6, episodes_baseline=6, episodes_eval=6)

PRESETS = {"poc": POC_PRESET, "nohint": NOHINT_PRESET}   # `--preset` -> the defaults it sets (a flag given explicitly still wins)

# How the code is organised: `main()` runs the four stages above; `Games` owns the copies of the game and the environments on them (opening them, the curriculum level, the
# timers, the recovery when a game dies), `train()` is the training loop (checkpoints, periodic evaluation, recovery), `Curriculum` decides when the start moves away and
# `write_report()` writes the report. Stable-Baselines3 (the `train` extra) is imported only where it is needed, so `--help` and the presets (which other scripts import)
# work without it: that is why its subclasses are defined inside small factory functions.

WORKER_TIMEOUT = 300.0        # s: with --envs > 1, a worker (one copy of the game) that does not answer for this long counts as dead
RECOVERY_ATTEMPTS = 5         # tries to start the games again after a failure, waiting 20 s, 40 s, ... between them
MAX_RELOADS = 5               # times in a row the network may break (non-finite weights) and go back to the last good checkpoint
MAX_RECOVERIES_PER_HOUR = 8   # more than this means a game that keeps dying, not the occasional crash of a long run: the training stops


# ---------------------------------------------------------------- the command line

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=6.0, help="training time budget")
    ap.add_argument("--total-steps", type=int, default=0, help="train until the model has done this many environment steps, however long it takes (`--hours` is then ignored): what comparisons between runs need. "
                    "Rounded up to a whole PPO update; with `--resume` it counts the steps already done. 0 = train for `--hours`")
    ap.add_argument("--max-cycles", type=int, default=600, help="steps per episode")
    ap.add_argument("--time-scale", type=float, default=8.0)
    ap.add_argument("--ticks", type=int, default=5, help="physics ticks per step (5 = 1/6 s of game time, 8 = 0.27 s): more ticks cover more game time for the same cost per step")
    ap.add_argument("--hint", choices=["none", "path"], default="none", help="`path` adds to the observation the next move along a planned route to the nearest pending console (a GPS, which needs the map "
                    "geometry: a learning helper a human does not have)")
    ap.add_argument("--step-reward", type=float, default=0.0, help="extra reward per unit of task progress (the fraction of a task's steps done: a task with several steps or consoles pays as they complete); 0 = only whole tasks pay")
    ap.add_argument("--part-reward", action="store_true", help="every step (console) of a task pays like a whole one-console task, 1 + --step-reward, and finishing pays nothing extra (default: a part pays only a fraction)")
    ap.add_argument("--no-close", action="store_true", help="compact action set: 20 actions instead of 28 (`close` becomes one action without movement). An assisted task completes only if its minigame stays open for 6-12 game "
                    "seconds, and `close` shuts it: with 1 action in 3 being `close` a random policy never finishes one, so it cannot even discover the reward")
    ap.add_argument("--curriculum", action="store_true", help="start the episodes near a pending console and move the start away as the agent succeeds (lab shortcut `teleport`)")
    ap.add_argument("--curriculum-start", type=float, default=2.0, help="initial walking distance (game units) from the start to a pending console")
    ap.add_argument("--curriculum-step", type=float, default=2.5, help="how much the distance grows each time the agent passes the level")
    ap.add_argument("--curriculum-max", type=float, default=35.0, help="beyond this distance the normal start of the game is used")
    ap.add_argument("--curriculum-window", type=int, default=10, help="episodes to look at for passing a level (the agent must make some task progress, >= 0.2 of a task, in 60%% of them)")
    ap.add_argument("--shaping-distance", choices=["straight", "walk"], default="straight", help="what the approach reward measures without the `path` hint: the straight line (through walls) or the walking "
                    "distance around them. A training signal only: the agent does not see it")
    ap.add_argument("--no-curriculum", action="store_true", help="turn the curriculum off when a preset turned it on (every episode at the game's normal start)")
    ap.add_argument("--task-use-only", action="store_true", help="`use` does nothing unless a pending task console is within reach. At the normal start the player stands next to the emergency button: a `use` there calls a "
                    "meeting that freezes the player (no vote action in this example), and a random policy presses `use` hundreds of times per episode")
    ap.add_argument("--mix-normal", type=float, default=0.0, help="with the curriculum: the fraction of the episodes that uses the normal start anyway (so the agent does not forget it)")
    ap.add_argument("--level-metric", choices=["progress", "tasks"], default="progress", help="what passes a curriculum level: some task progress (>= 0.2) or a whole task, in 60%% of the window")
    ap.add_argument("--shaping", choices=SHAPING_MODES, default="undiscounted", help="the approach reward (potential-based): see crew_task_env.shaping_term")
    ap.add_argument("--eval-every", type=int, default=0, help="every so many training steps, play a few episodes at the NORMAL start (sampling from the policy) and log them: the training curve alone cannot tell if "
                    "the normal start is learned. 0 = off")
    ap.add_argument("--eval-small", type=int, default=4, help="episodes of each periodic evaluation")
    ap.add_argument("--seed", type=int, default=0, help="PPO seed")
    ap.add_argument("--ship-view", choices=["centered", "fixed"], default=None, help="adds the environment's optional `ship` observation (the whole ship, always on, with your pending task consoles): `centered` on the player or `fixed` (north up, like the game's map)")
    ap.add_argument("--lstm", action="store_true", help="a policy with memory: RecurrentPPO (sb3-contrib) with an LSTM. Without it the agent decides each step from that step's observation only, so it forgets "
                    "what the game's map showed as soon as the map closes")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run from the last checkpoint in `--out` (model, curriculum level and training time already spent); "
                    "starts from scratch if there is no checkpoint yet, so the same command works for the first start and after a crash or a power cut")
    ap.add_argument("--preset", choices=["none", "poc", "nohint"], default="none", help="`poc` = the proof of concept with the GPS hint; `nohint` = learning the tasks with no hint (see the documentation)")
    ap.add_argument("--target-kl", type=float, default=None, help="PPO: stop a round of epochs early when the policy has moved this far (approximate KL); None = never")
    ap.add_argument("--skip-countdown", action="store_true", help="LAB SHORTCUT (off by default): cut the lobby countdown before each match (no gameplay in it): a new match takes ~5 s less")
    ap.add_argument("--settle", type=float, default=1.0, help="pause (s) between the steps of the automatic start of the match; the environment's default is 3 (safer), 1 makes resets faster")
    ap.add_argument("--ent-coef", type=float, default=0.02)
    ap.add_argument("--lr", type=float, default=3e-4, help="PPO learning rate")
    ap.add_argument("--n-steps", type=int, default=1200, help="PPO: steps collected between updates")
    ap.add_argument("--batch", type=int, default=300, help="PPO: minibatch size (a smaller one means more gradient steps per sample, which matters when samples are slow to get)")
    ap.add_argument("--epochs", type=int, default=6, help="PPO: passes over each batch of steps")
    ap.add_argument("--episodes-baseline", type=int, default=4)
    ap.add_argument("--episodes-eval", type=int, default=6)
    ap.add_argument("--eval-tasks", choices=["game", "fixed"], default="game", help="the tasks of the evaluation episodes, the baselines' included: `game` = the game's own draw, different in every match; `fixed` = the "
                    "lists of examples/eval_tasks.json, the same for every policy (lab shortcut `set_tasks`)")
    ap.add_argument("--chunk", type=int, default=6000, help="training steps between checkpoints (and recovery points)")
    ap.add_argument("--out", default="measurements/training/ppo")
    ap.add_argument("--port", type=int, default=7777)
    ap.add_argument("--envs", type=int, default=1, help="train on this many copies of the game at once (each in its own process, on ports `--port`, `--port`+1, ...; every copy hosts its own room). "
                    "`--n-steps` is the TOTAL per update, split between the copies, so an update sees as many steps as with one copy. The evaluations are split between the copies too. The per-part timing is off with more than one copy")
    return ap


def parse_args() -> argparse.Namespace:
    """The command line, with the defaults of `--preset` applied first, so a flag given explicitly still wins over the preset."""
    ap = build_parser()
    pre, _ = ap.parse_known_args()
    if pre.preset in PRESETS:
        ap.set_defaults(**PRESETS[pre.preset])
    args = ap.parse_args()
    args.load = ""   # set by `read_resume_point` when resuming: the checkpoint to continue from
    if args.no_curriculum:
        args.curriculum = False
    return args


def read_resume_point(args: argparse.Namespace, out: Path) -> dict | None:
    """With `--resume` and a checkpoint in `out`: what the interrupted run left (timesteps, curriculum level, training hours, TensorBoard run name), and `args` now continue
    from it (the model to load, no baselines, only the hours that are left). None when there is nothing to resume: the run starts from scratch."""
    if not (args.resume and (out / "ppo_good.zip").exists() and (out / "checkpoint.json").exists()):
        return None
    resumed = json.loads((out / "checkpoint.json").read_text(encoding="utf-8"))
    args.load = str(out / "ppo_good")   # the last checkpoint that passed the check (readable file, finite weights)
    args.episodes_baseline = 0
    args.hours = max(args.hours - resumed["train_hours"], 0.0)
    return resumed


def make_log(path: Path):
    """`log(msg)`: prints the message with a timestamp and appends the same line to `path` (the run's `log.txt`, which keeps the lines of every run in `--out`)."""
    logf = open(path, "a", encoding="utf-8")   # open for the whole run

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    return log


# ---------------------------------------------------------------- the games and the environments on them

class GuardedPipe:
    """The parent's end of a worker's pipe that fails instead of waiting forever when the worker dies (a game or the worker itself crashed) or stops answering."""

    def __init__(self, conn, process, timeout: float):
        self.conn, self.process, self.timeout = conn, process, timeout

    def recv(self):
        deadline = time.monotonic() + self.timeout
        while not self.conn.poll(1.0):
            if not self.process.is_alive():
                raise RuntimeError(f"game worker {self.process.pid} died (exit code {self.process.exitcode})")
            if time.monotonic() > deadline:
                raise RuntimeError(f"game worker {self.process.pid} did not answer for {self.timeout:.0f} s")
        return self.conn.recv()

    def __getattr__(self, name):
        return getattr(self.conn, name)


def guarded_subproc_vec_env(env_fns: list, timeout: float = WORKER_TIMEOUT):
    """Stable-Baselines3's SubprocVecEnv (one worker process per copy of the game) whose waits have a limit: a dead or stuck worker raises an error, so the training loop
    restarts the games instead of hanging."""
    from stable_baselines3.common.vec_env import SubprocVecEnv

    class GuardedSubprocVecEnv(SubprocVecEnv):
        def __init__(self, env_fns, timeout: float):
            super().__init__(env_fns, start_method="fork")
            self.remotes = [GuardedPipe(r, p, timeout) for r, p in zip(self.remotes, self.processes)]

        def close(self) -> None:
            if self.closed:
                return
            for remote in self.remotes:
                try:
                    remote.send(("close", None))
                except Exception:  # noqa: BLE001 - the worker may already be gone
                    pass
            for process in self.processes:
                process.join(timeout=15)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)
            for remote in self.remotes:
                try:
                    remote.close()
                except Exception:  # noqa: BLE001
                    pass
            self.closed = True

    return GuardedSubprocVecEnv(env_fns, timeout)


def worker_monitor(env: CrewTaskEnv, index: int = 0):
    """Stable-Baselines3's Monitor around a worker's environment, plus what the parent calls through `env_method`: `set_spawn_radius` (the curriculum level lives in every copy) and the
    evaluation episodes. `env_method` sends every worker the same arguments, so each one takes its own item, the one at `index`."""
    from stable_baselines3.common.monitor import Monitor

    class WorkerMonitor(Monitor):
        player = EpisodePlayer(env)

        def set_spawn_radius(self, radius):
            self.env.spawn_radius = radius

        def eval_start(self, jobs):
            return None if jobs[index] is None else self.player.start(jobs[index])

        def eval_step(self, actions, playing):
            return self.player.step(actions[index]) if playing[index] else (None, None)

    return WorkerMonitor(env)


class WorkerCopies:
    """The copies of the game `run_episodes` plays on, when each one lives in a worker process of the training. The workers play at the same time; the policy runs in the parent."""

    def __init__(self, venv):
        self.venv, self.n, self.action_space = venv, venv.num_envs, venv.action_space

    def start(self, jobs: list) -> list:
        return self.venv.env_method("eval_start", jobs)

    def step(self, actions: list, playing: list) -> list:
        return self.venv.env_method("eval_step", actions, playing)


def clear_timers(env: CrewTaskEnv) -> None:
    """Zeroes an environment's timers and counters (the example's and the environment's own `perf`)."""
    env.timers.clear()
    env.counts.clear()
    for k in env.inner.env.perf:
        env.inner.env.perf[k] = 0


class Games:
    """The copies of the game the run plays on and the environments on them: opening them, the curriculum level, the timers and the recovery when a game dies.

    With one copy the parent process plays on it directly (`env`). With `--envs N` (N > 1) every copy has its own worker process (`venv`), for the training and
    the evaluations; the parent's `env` on copy 0 only tells the shape of the observation and the versions."""

    def __init__(self, args: argparse.Namespace, log):
        self.args, self.log = args, log
        self.parallel = args.envs > 1
        self.launcher = GameLauncher("headless", port=args.port)
        self.launchers: list[GameLauncher] = []   # with --envs > 1: one per copy (copy 0 uses the game's own prefix, the others a private copy of it)
        self.env: CrewTaskEnv | None = None       # the environment the parent plays on
        self.venv = None                          # with --envs > 1: the worker processes, one per copy
        self.radius: float | None = None          # the curriculum level: start within this walking distance of a pending console (None = the game's normal start)
        self.recoveries = 0
        self.recovery_times: list[float] = []
        self.timers: dict[str, float] = defaultdict(float)   # the environments' timers, summed over game restarts (one copy only)
        self.counts: dict[str, int] = defaultdict(int)

    def start_games(self) -> None:
        """With --envs > 1: opens every copy that is not answering yet (they share the screen of copy 0)."""
        args, launchers = self.args, self.launchers
        for i in range(args.envs):
            if i >= len(launchers):
                launchers.append(GameLauncher("headless", port=args.port + i, instance=i, exclusive=False, display=launchers[0].display if launchers else None))
            if not port_open(args.port + i):
                launchers[i].start()

    def new_env(self, port: int) -> CrewTaskEnv:
        args = self.args
        return CrewTaskEnv(port, args.max_cycles, args.time_scale, args.ticks, hint=args.hint, settle=args.settle, skip_countdown=args.skip_countdown, no_close=args.no_close,
                           step_reward=args.step_reward, part_reward=args.part_reward, shaping=args.shaping, mix_normal=args.mix_normal, task_use_only=args.task_use_only,
                           shaping_distance=args.shaping_distance, ship_view=args.ship_view)

    def open_env(self) -> CrewTaskEnv:
        """Opens the game(s) if needed and the parent's environment on the first copy."""
        if self.parallel:
            self.start_games()
        elif not port_open(self.args.port):
            self.launcher.start()
        env = self.new_env(self.args.port)
        env.spawn_radius = self.radius
        self.env = env
        return env

    def make_venv(self, env: CrewTaskEnv):
        """The vectorized environment PPO trains on: the one environment, or (--envs > 1) one worker process per copy of the game."""
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv

        if not self.parallel:
            return DummyVecEnv([lambda: Monitor(env)])
        env.close()   # the parent lets go of copy 0: its worker takes it over
        self.env = None
        self.venv = guarded_subproc_vec_env([self._worker_env_fn(self.args.port + i, i) for i in range(self.args.envs)])
        return self.venv

    def copies(self):
        """The copies of the game as `run_episodes` wants them. Asked again for every evaluation: a recovery replaces the environments."""
        return WorkerCopies(self.venv) if self.parallel else LocalCopies([self.env])

    def _worker_env_fn(self, port: int, index: int):
        """What a worker process runs to build its environment, on the copy of the game at `port`."""
        def build():
            faulthandler.enable()   # a crash inside a worker prints the Python stack (where it happened) instead of dying silently
            env = self.new_env(port)
            env.spawn_radius = self.radius
            return worker_monitor(env, index)
        return build

    def set_radius(self, radius: float | None) -> None:
        """Moves the curriculum to a new start distance, in every copy."""
        self.radius = radius
        if self.parallel:
            self.venv.env_method("set_spawn_radius", radius)
        elif self.env is not None:
            self.env.spawn_radius = radius

    def bank_timers(self, env: CrewTaskEnv) -> None:
        """Adds an environment's timers to the totals (kept across game restarts), the environment's own `perf` included, and zeroes them in the environment."""
        for k, v in env.timers.items():
            self.timers[k] += v
        for k, v in env.counts.items():
            self.counts[k] += v
        for k, v in env.inner.env.perf.items():
            self.timers["env." + k] += v
        clear_timers(env)

    def restart(self) -> CrewTaskEnv:
        """After a failure: closes the game(s), opens them again and returns the parent's new environment.

        With --envs > 1 every copy is closed together with everything the games left behind (their Wine, the shared Xvfb screen), and the copies are opened by new
        launchers, as a new run would open them: nothing of the failed games (a screen that was closed, a Wine server still running in a copy's prefix) is reused."""
        self.recoveries += 1
        self.recovery_times.append(time.time())
        self.log(f"recovering: restarting the game (recovery #{self.recoveries})")
        if self.parallel:
            try:
                self.venv.close()
            except Exception:  # noqa: BLE001
                pass
            for launcher in self.launchers:
                launcher.stop()
            kill_game()               # what is left of every copy, and the shared screen
            self.launchers.clear()    # new launchers: copy 0 opens a new screen and the others share it
            return self.open_env()
        self.bank_timers(self.env)
        try:
            self.env.close()
        except Exception:  # noqa: BLE001
            pass
        self.launcher.stop()
        return self.open_env()

    def recoveries_in_the_last_hour(self) -> int:
        return sum(t > time.time() - 3600 for t in self.recovery_times)

    def close(self) -> None:
        """At the end of the run: closes every environment and game, and logs whether they are really gone (no game process, ports free)."""
        try:
            self.env.close()
        except Exception:  # noqa: BLE001
            pass
        if self.parallel:
            try:
                self.venv.close()
            except Exception:  # noqa: BLE001
                pass
            for launcher in self.launchers:
                launcher.stop()
            ok = kill_game()
            self.log("games closed and confirmed: " + str(ok and not running() and not any(port_open(self.args.port + i) for i in range(self.args.envs))))
        else:
            self.log("game closed and confirmed: " + str(self.launcher.stop() and not running() and not port_open(self.args.port)))


def restart_games(games: Games, log):
    """Starts the games again after a failed training chunk. Starting them can fail too (a copy that does not open): then everything is closed and it tries again, waiting
    longer each time. Returns the new vectorized environment, or None if every attempt failed."""
    for attempt in range(1, RECOVERY_ATTEMPTS + 1):
        try:
            return games.make_venv(games.restart())
        except Exception as exc:  # noqa: BLE001
            log(f"recovery attempt {attempt} failed: {type(exc).__name__}: {str(exc)[:200]}")
            kill_game()
            time.sleep(20 * attempt)
    return None


# ---------------------------------------------------------------- the curriculum and the training episodes

class Curriculum:
    """`--curriculum`: the training episodes start within `games.radius` of a pending console. When, among the last `--curriculum-window` episodes that started at the
    current distance, 60% pass (some task progress, >= 0.2 of a task; a whole task with `--level-metric tasks`), the distance grows by `--curriculum-step`; beyond
    `--curriculum-max` the game's normal start is used (radius None)."""

    def __init__(self, args: argparse.Namespace, games: Games):
        self.args, self.games = args, games
        self.recent: list[bool] = []   # passed or not, for the latest episodes that started at the current level

    def episode_done(self, used_radius: float | None, tasks_done: int, progress: float) -> str:
        """Records a finished training episode that started within `used_radius` (None = the normal start). Returns what to add to its log line: a level up, or ''."""
        args, radius = self.args, self.games.radius
        if used_radius is not None and radius is not None and abs(used_radius - radius) < 1e-6:   # only the episodes that started at the CURRENT level say whether it is passed
            self.recent.append(tasks_done >= 1 if args.level_metric == "tasks" else progress >= 0.2)
        if args.curriculum and radius is not None and used_radius is not None:
            window = self.recent[-args.curriculum_window:]
            if len(window) >= args.curriculum_window and np.mean(window) >= 0.6:
                level = radius + args.curriculum_step
                self.recent.clear()
                msg = f" -> curriculum level up: start within {level:.1f}" if level <= args.curriculum_max else " -> curriculum done: normal start"
                self.games.set_radius(level if level <= args.curriculum_max else None)
                return msg
        return ""


def episode_record(info: dict, timesteps: int, wall_s: float) -> dict:
    """The `episodes.jsonl` line of a training episode that has just ended (`info` is its last step's, with the Monitor's `episode`)."""
    rec = {"timesteps": timesteps, "wall_s": round(wall_s, 1), "return": round(float(info["episode"]["r"]), 3), "length": int(info["episode"]["l"]),
           "tasks_done": int(info["tasks_done"]), "progress": float(info["progress"])}
    rec["spawn_radius"] = float(info.get("used_radius") or 0.0)   # the start distance of this episode (0 = the normal start)
    rec.update({k: round(float(v), 3) for k, v in info.get("diag", {}).items()})
    return rec


def episode_log_callback(out: Path, log, curriculum: Curriculum):
    """The Stable-Baselines3 callback class that, for every training episode that ends, writes its line in `episodes.jsonl`, its TensorBoard values (`amongus/*`) and its log
    line, and lets the curriculum see it. A new instance is made for every chunk of training (so `wall_s` counts from the start of the chunk)."""
    from stable_baselines3.common.callbacks import BaseCallback

    class EpisodeLog(BaseCallback):
        def __init__(self):
            super().__init__()
            self.t0 = time.time()

        def _on_step(self) -> bool:
            for info in self.locals["infos"]:
                if "episode" not in info:
                    continue
                rec = episode_record(info, int(self.num_timesteps), time.time() - self.t0)
                self.logger.record("amongus/tasks_done", rec["tasks_done"])
                self.logger.record("amongus/task_progress", rec["progress"])
                self.logger.record("amongus/spawn_radius", rec["spawn_radius"])
                level_up = curriculum.episode_done(info.get("used_radius"), rec["tasks_done"], rec["progress"])
                with open(out / "episodes.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                log(f"episode done: tasks {rec['tasks_done']}, shaped return {rec['return']:+.2f}, progress {rec['progress']:.2f}, start within {rec['spawn_radius']:g}, timesteps {rec['timesteps']}{level_up}")
            return True

    return EpisodeLog


# ---------------------------------------------------------------- the policy, its checkpoints and the training loop

def random_policy(env, obs) -> int:
    """The random baseline: any action of the action space (`run_episodes` seeds it)."""
    return int(env.action_space.sample())


def make_model(algo, args: argparse.Namespace, venv, env: CrewTaskEnv, out: Path):
    """A new PPO (RecurrentPPO with `--lstm`) model, or the checkpoint `args.load` when resuming (which keeps the PPO settings it was saved with)."""
    from map_extractor import MapExtractor  # the observation always has images (the local map and the game's map): a small CNN reads each, a linear layer the rest

    policy_kwargs = {"features_extractor_class": MapExtractor, "features_extractor_kwargs": {"n_before": env.n_before_map, "images": env.images}, "net_arch": [128]}
    if args.lstm:
        policy_kwargs["lstm_hidden_size"] = 128
    if args.load:
        return algo.load(args.load, env=venv, device="cpu", tensorboard_log=str(out / "tb"))
    return algo("MlpLstmPolicy" if args.lstm else "MlpPolicy", venv, n_steps=max(args.n_steps // args.envs, 1), batch_size=args.batch, n_epochs=args.epochs, gamma=GAMMA, gae_lambda=0.95,
                learning_rate=args.lr, ent_coef=args.ent_coef, clip_range=0.2, target_kl=args.target_kl, policy_kwargs=policy_kwargs, tensorboard_log=str(out / "tb"), verbose=0,
                device="cpu", seed=args.seed)


def weights_finite(model) -> bool:
    import torch

    return all(bool(torch.isfinite(p).all()) for p in model.policy.parameters())


def checkpoint_ok(path: Path, model) -> bool:
    """The saved file can be read back and the model's weights are finite."""
    try:
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None:
                return False
        return weights_finite(model)
    except (OSError, zipfile.BadZipFile):
        return False


def save_checked(model, out: Path) -> bool:
    """Saves the model as `ppo_latest.zip`, reads it back and, if it passes the check, promotes it to `ppo_good.zip` (the checkpoint `--resume` continues from).
    Every file is written under another name and then renamed: a power cut in the middle of a save never leaves a broken checkpoint."""
    model.save(out / "ppo_latest_tmp")
    (out / "ppo_latest_tmp.zip").replace(out / "ppo_latest.zip")
    if not checkpoint_ok(out / "ppo_latest.zip", model):
        return False
    (out / "ppo_latest.zip").replace(out / "ppo_good.zip")
    return True


def write_json_atomic(path: Path, data: dict) -> None:
    """Writes `<name>_tmp.json` and renames it to `path`."""
    tmp = path.with_name(f"{path.stem}_tmp{path.suffix}")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(path)


def reload_good(algo, model, out: Path, log):
    """Goes back to the last good checkpoint (the network broke: non-finite weights), on the same environments."""
    if not (out / "ppo_good.zip").exists():
        raise RuntimeError("the network has non-finite weights and there is no good checkpoint to go back to")
    log("reloading the last good checkpoint")
    new = algo.load(out / "ppo_good", env=model.get_env(), device="cpu", tensorboard_log=str(out / "tb"))
    new._last_obs = None
    return new


def periodic_evaluation(model, games: Games, args: argparse.Namespace, out: Path, log, policy, timesteps: int, tasks: list | None) -> None:
    """`--eval-every`: plays `--eval-small` episodes at the NORMAL start, sampling from the policy, and logs them (`evals.jsonl`, the log, TensorBoard `eval/*`).
    The training curve alone cannot tell if the normal start is learned. Its time is not training time, and the next chunk starts from a fresh episode."""
    if not games.parallel:
        games.bank_timers(games.env)   # the training timers so far; the evaluation is not training time
    rs = run_episodes(games.copies(), policy, args.eval_small, f"eval@{timesteps}", log, tasks)
    ev = {"timesteps": timesteps, **{k: round(float(np.mean([r[k] for r in rs])), 3) for k in ("tasks_done", "progress", "shaped_return", "near_frac", "mean_dist", "use_presses") if rs and k in rs[0]}}
    ev["tasks_list"] = [int(r["tasks_done"]) for r in rs]
    ev["tasks_max"] = max(ev["tasks_list"]) if rs else 0
    with open(out / "evals.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(ev) + "\n")
    log(f"evaluation at the normal start after {timesteps} steps: tasks {ev.get('tasks_done')} (max {ev['tasks_max']}, per episode {ev['tasks_list']}), progress {ev.get('progress')}")
    model.logger.record("eval/tasks_done", ev.get("tasks_done", 0.0))
    model.logger.record("eval/task_progress", ev.get("progress", 0.0))
    model.logger.dump(timesteps)
    if not games.parallel:
        clear_timers(games.env)
    model._last_obs = None      # the next `learn` starts from a fresh episode (the evaluation moved the game on)


def train(algo, model, venv, games: Games, curriculum: Curriculum, args: argparse.Namespace, out: Path, log, resumed: dict | None, tasks: list | None = None):
    """Trains for `--hours`, or until `--total-steps`, in chunks of `--chunk` steps. After every chunk the model is saved and checked (and, with `--eval-every`, evaluated at the normal start).
    A failed chunk goes back to the last good checkpoint if the network broke, or restarts the games if a game died.
    Returns the model (it may have been reloaded), the vectorized environment it trained on last (None if the games could not be started again) and the training time in seconds."""
    EpisodeLog = episode_log_callback(out, log, curriculum)
    deadline = float("inf") if args.total_steps else time.time() + args.hours * 3600
    t_train = time.time()
    last_eval = int(model.num_timesteps)
    broken = 0   # chunks in a row that ended with non-finite weights
    sampled_policy = ModelPolicy(lambda: model, deterministic=False)
    hours_before = resumed["train_hours"] if resumed else 0.0
    # the run's name in TensorBoard: what was trained, the seed and when it started; a resumed run keeps its name, so its curve stays in one piece
    run_name = (resumed or {}).get("run_name") or f"{args.preset}{'_lstm' if args.lstm else ''}_s{args.seed}_{time.strftime('%Y%m%d-%H%M')}"
    if resumed:
        log(f"resuming from the checkpoint at {resumed['timesteps']} timesteps ({hours_before:.2f} h already trained, curriculum start {games.radius})")
    log(f"training PPO {f'until {args.total_steps:,} steps' if args.total_steps else f'for {args.hours:g} h'} (chunks of {args.chunk} steps)")
    while time.time() < deadline and not (args.total_steps and model.num_timesteps >= args.total_steps):
        if broken > MAX_RELOADS:
            log(f"the network broke {broken} times in a row: stopping the training")
            break
        chunk = min(args.chunk, args.total_steps - int(model.num_timesteps)) if args.total_steps else args.chunk
        try:
            model.learn(total_timesteps=chunk, reset_num_timesteps=False, callback=EpisodeLog(), tb_log_name=run_name, progress_bar=False)
            if save_checked(model, out):
                broken = 0
                write_json_atomic(out / "checkpoint.json", {"timesteps": int(model.num_timesteps), "radius": games.radius, "train_hours": round(hours_before + (time.time() - t_train) / 3600, 4), "run_name": run_name})
                log(f"checkpoint at {model.num_timesteps} timesteps ({(time.time() - t_train) / 60:.0f} min of training)")
            else:
                log(f"checkpoint at {model.num_timesteps} timesteps FAILED the check (unreadable file or non-finite weights): back to the last good one")
                broken += 1
                model = reload_good(algo, model, out, log)
            if args.eval_every and model.num_timesteps - last_eval >= args.eval_every:
                last_eval, t_eval = int(model.num_timesteps), time.time()
                periodic_evaluation(model, games, args, out, log, sampled_policy, last_eval, tasks)
                spent = time.time() - t_eval
                t_train += spent
                deadline += spent
        except Exception as exc:  # noqa: BLE001 - the game may die in the middle of a night
            log(f"training chunk failed: {type(exc).__name__}: {str(exc)[:200]}")
            if not weights_finite(model):   # the network itself broke (NaN): the games are fine, the model goes back to the last good checkpoint
                broken += 1
                model = reload_good(algo, model, out, log)
                continue
            venv = restart_games(games, log)
            if venv is None:
                log("the games could not be started again: stopping the training")
                break
            model.set_env(venv)
            if games.recoveries_in_the_last_hour() > MAX_RECOVERIES_PER_HOUR:
                log(f"too many recoveries (more than {MAX_RECOVERIES_PER_HOUR} in the last hour): stopping the training")
                break
    return model, venv, time.time() - t_train


def final_evaluation(model, copies, args: argparse.Namespace, out: Path, log, tasks: list | None, results: dict[str, list[dict]]) -> None:
    """The trained policy (deterministic, then sampling from it) and the random policy again, at the normal start, like the baselines. Fills `results`; a game that dies here does not lose
    the run: the model is saved, the report is written with what there is and `eval_ppo.py` plays the evaluation again."""
    log("evaluation of the trained policy (deterministic, then sampling from the policy)")
    try:
        for label, policy in (("trained", ModelPolicy(lambda: model, deterministic=True)), ("trained_sampled", ModelPolicy(lambda: model, deterministic=False)), ("random_after", random_policy)):
            results[label] = run_episodes(copies, policy, args.episodes_eval, label, log, tasks)
    except Exception as exc:  # noqa: BLE001
        log(f"the final evaluation failed ({type(exc).__name__}: {str(exc)[:200]}); run it again with: examples/eval_ppo.py --model {out / 'ppo_final'}")


# ---------------------------------------------------------------- the run

def main() -> None:
    faulthandler.enable()   # a native crash prints the Python stack
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = make_log(out / "log.txt")
    tasks = load_eval_tasks() if args.eval_tasks == "fixed" else None
    asked = argparse.Namespace(**vars(args))   # the options as given, for `run_config.json` (a resumed run changes the hours and the baselines below)
    resumed = read_resume_point(args, out)   # with --resume and a checkpoint: what the interrupted run left (timesteps, curriculum level, training hours)
    asked.load = args.load
    run_config.check_resume(out, args)

    from stable_baselines3 import PPO as algo
    if args.lstm:
        from sb3_contrib import RecurrentPPO as algo  # same interface: the policy gets an LSTM between the feature extractor and the heads

    games = Games(args, log)
    curriculum = Curriculum(args, games)
    t_start = time.time()
    results: dict[str, list[dict]] = {}
    try:
        env = games.open_env()
        run_config.save(out, asked, env)
        games.radius = args.curriculum_start if args.curriculum else None   # for the training; the baselines and the evaluations always play at the normal start
        if resumed is not None and args.curriculum:
            games.radius = resumed["radius"]   # None = the curriculum had already reached the normal start
        env.spawn_radius = games.radius
        venv = games.make_venv(env)

        if resumed is None:
            log("baseline 1/2: random policy")
            results["random"] = run_episodes(games.copies(), random_policy, args.episodes_baseline, "random", log, tasks)
            log("baseline 2/2: scripted PlayerBot (hard)")
            results["scripted"] = run_episodes(games.copies(), None, args.episodes_baseline, "scripted", log, tasks)
            write_json_atomic(out / "baselines.json", results)   # for the report of a run that is interrupted and resumed
        elif (out / "baselines.json").exists():
            results.update(json.loads((out / "baselines.json").read_text(encoding="utf-8")))
        if not games.parallel:
            clear_timers(env)   # what the baselines cost is not part of the training throughput

        model = make_model(algo, args, venv, env, out)
        start_steps = int(model.num_timesteps)   # non-zero when continuing a saved model: the throughput counts only the steps of this run

        model, venv, train_seconds = train(algo, model, venv, games, curriculum, args, out, log, resumed, tasks)
        if venv is not None and not games.parallel:
            games.bank_timers(games.env)
        throughput = {"train_seconds": train_seconds, "timers": dict(games.timers), "counts": dict(games.counts)}
        model.save(out / "ppo_final")
        timesteps = int(model.num_timesteps) - start_steps

        if venv is None:   # every attempt to start the games again failed: there is nothing to evaluate on, but the model and the report are still written
            log("no final evaluation: the games could not be started again (the report has the baselines and the training)")
        else:
            final_evaluation(model, games.copies(), args, out, log, tasks, results)
    finally:
        games.close()

    args.start_steps = start_steps
    write_report(out, results, args, timesteps, train_seconds, games.recoveries, time.time() - t_start, throughput, games.radius)
    log(f"report written to {out / 'REPORT.md'}")


# ---------------------------------------------------------------- the report

def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


REPORT_NAMES = (("random", "random policy (before)"), ("scripted", "scripted PlayerBot (hard)"), ("trained", "**PPO, trained (deterministic)**"),
                ("trained_sampled", "**PPO, trained (sampling from the policy)**"), ("random_after", "random policy (after)"))


def evaluation_section(results: dict, args: argparse.Namespace) -> list[str]:
    where = "every policy got the same task lists (`set_tasks`)" if args.eval_tasks == "fixed" else "the game drew the tasks of each episode"
    return ["## Evaluation (tasks done by the agent in one episode)", "", *evaluation_table({name: results[label] for label, name in REPORT_NAMES if results.get(label)}), "",
            f"Normal start of the game; {where}. The interval is a bootstrap over the episodes: it measures this policy, not what another training seed would give."]


def periodic_evaluation_table(evals: list[dict]) -> list[str]:
    if not evals:
        return []
    lines = ["", "## Evaluations during the training (normal start, sampling from the policy)", "", "| steps | tasks done (mean) | max | tasks per episode | task progress | near a console | mean distance | `use` presses |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {e['timesteps']:,} | {e.get('tasks_done', 0):.2f} | {e.get('tasks_max', '-')} | {e.get('tasks_list', '-')} | {e.get('progress', 0):.2f} | {e.get('near_frac', 0):.0%} | {e.get('mean_dist', 0):.1f} | {e.get('use_presses', 0):.0f} |" for e in evals]
    return lines


def throughput_section(args: argparse.Namespace, timesteps: int, throughput: dict) -> list[str]:
    """Steps per second and, with one copy of the game, where the training time went."""
    tm, ct, tr = throughput["timers"], throughput["counts"], max(throughput["train_seconds"], 1e-9)
    steps_n = max(ct.get("step", 0), 1)
    learner = tr - tm.get("reset", 0.0) - tm.get("step", 0.0)
    rows = [("resets (new match)", tm.get("reset", 0.0), f"{ct.get('reset', 0)} resets, {tm.get('reset', 0.0) / max(ct.get('reset', 1), 1):.1f} s each"),
            ("game step (the mod answers)", tm.get("env.client", 0.0), f"{1000 * tm.get('env.client', 0.0) / steps_n:.1f} ms per step"),
            ("scripted bots", tm.get("bots", 0.0), f"{1000 * tm.get('bots', 0.0) / steps_n:.1f} ms per step (6 bots)"),
            ("observations and rewards (all players)", tm.get("env.observe", 0.0) + tm.get("env.rewards", 0.0), f"{1000 * (tm.get('env.observe', 0.0) + tm.get('env.rewards', 0.0)) / steps_n:.1f} ms per step"),
            ("learner (policy forward + PPO update)", learner, f"{1000 * learner / steps_n:.1f} ms per step")]
    other = tr - sum(r[1] for r in rows)
    lines = ["", "## Throughput (training only)", "", f"{timesteps:,} steps in {tr / 3600:.2f} h = **{timesteps / tr:.1f} steps/s** (settle {args.settle:g} s, {args.ticks} ticks per step, game speed {args.time_scale:g}x"
             + (f", **{args.envs} copies of the game at once**" if getattr(args, "envs", 1) > 1 else "") + ")", ""]
    if tm:
        lines += ["| where the time went | seconds | share | detail |", "|---|---|---|---|"]
        lines += [f"| {name} | {sec:,.0f} | {100 * sec / tr:.0f}% | {detail} |" for name, sec, detail in rows]
        lines += [f"| the rest (wrapper, hint, potential, task report) | {other:,.0f} | {100 * other / tr:.0f}% | |"]
    else:
        lines += ["(the per-part timing is only collected with one copy of the game)"]
    return lines


def learning_curve(out: Path, episodes: list[dict]) -> list[str]:
    """The report's learning-curve section; draws `learning_curve.html` and `.png` (tasks done and shaped return per training episode, with moving averages)."""
    import plotly.graph_objects as go

    k = max(1, min(20, len(episodes) // 3))
    first, last = episodes[:k], episodes[-k:]
    lines = ["", "## Learning curve", "", f"- first {k} training episodes: tasks {np.mean([e['tasks_done'] for e in first]):.2f}, shaped return {np.mean([e['return'] for e in first]):+.2f}",
             f"- last {k} training episodes: tasks {np.mean([e['tasks_done'] for e in last]):.2f}, shaped return {np.mean([e['return'] for e in last]):+.2f}",
             "", "![learning curve](learning_curve.png)", "", "TensorBoard: `uv run --extra tb tensorboard --logdir " + str(out / "tb") + "`"]
    fig = go.Figure()
    xs = [e["timesteps"] for e in episodes]
    for key, name, color in (("tasks_done", "tasks done per episode", "#16b3a6"), ("return", "shaped return", "#4f7cff")):
        ys = np.array([e[key] for e in episodes], float)
        w = max(1, len(ys) // 10)
        sm = np.convolve(ys, np.ones(w) / w, mode="valid") if len(ys) >= w else ys
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", marker={"color": color, "opacity": 0.25, "size": 6}, name=f"{name} (episode)", showlegend=False))
        fig.add_trace(go.Scatter(x=xs[w - 1:], y=sm, mode="lines", line={"color": color, "width": 3, "shape": "spline"}, name=f"{name} (moving average)"))
    fig.update_layout(title="PPO: one crewmate doing tasks", xaxis_title="environment steps", template="simple_white", width=1100, height=560)
    fig.write_html(str(out / "learning_curve.html"), include_plotlyjs="directory")
    try:
        fig.write_image(str(out / "learning_curve.png"), scale=1.5)
    except Exception as exc:  # noqa: BLE001
        lines.append(f"(the PNG could not be written: {exc})")
    return lines


def write_report(out: Path, results: dict, args, timesteps: int, train_seconds: float, recoveries: int, total_seconds: float, throughput: dict, radius: float | None) -> None:
    """Writes `REPORT.md` (the evaluation table, the periodic evaluations, the throughput, the curriculum's last level, the learning curve), `learning_curve.html` / `.png` and
    `results.json` (every evaluation episode) in `out`."""
    episodes = read_jsonl(out / "episodes.jsonl")
    continued = f" (this run; it continued a model that already had {args.start_steps:,})" if getattr(args, "start_steps", 0) else ""
    lines = ["# PPO training report: one crewmate doing tasks", "",
             f"- training: **{timesteps:,} environment steps**{continued} in {train_seconds / 3600:.2f} h ({timesteps / max(train_seconds, 1):.1f} steps/s), {len(episodes)} training episodes of {args.max_cycles} steps,"
             f" game recoveries: {recoveries}; whole run {total_seconds / 3600:.2f} h",
             f"- an episode is {args.max_cycles} steps of {args.ticks} physics ticks (1 tick = 1/30 s of game time); 1 task = reaching its console and pressing `use` (assisted level)", ""]
    lines += evaluation_section(results, args)
    lines += periodic_evaluation_table(read_jsonl(out / "evals.jsonl"))
    lines += throughput_section(args, timesteps, throughput)
    if args.curriculum:
        lines += ["", f"Curriculum: levels of {args.curriculum_step:g} game units from {args.curriculum_start:g}; at the end the start was " + ("the normal start of the game" if radius is None else f"within {radius:g} of a console")]
    if episodes:
        lines += learning_curve(out, episodes)
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
