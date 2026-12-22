"""Reference training loops (RL and MARL) and a learner that learns NOTHING, to exercise the whole training flow before a real algorithm is plugged in.

    learner = NullLearner()
    run_single_agent(single_agent_env(...), learner, seconds=60, plot=LivePlot("RL", RL_CHARTS))
    run_parallel(parallel_env(...), learner, seconds=60, plot=LivePlot("MARL", MARL_CHARTS))

What the flow covers: episodes and resets, per-step and per-episode metrics (SB3/TensorBoard tags), a learner interface (`act` / `observe` / `update`), a live plot
and the sinks of `metrics.py` (JSON Lines, CSV, TensorBoard...). The `NullLearner` acts with random VALID actions (or no-ops), never changes, and reports a constant
learning rate and zero loss; the rewards are the environment's own (0 during the match, +1/-1 at the end). The environment is plain PettingZoo / Gymnasium, so any
library (Stable-Baselines3, CleanRL, RLlib, TorchRL...) can replace this loop.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Callable, Protocol

import numpy as np


class Learner(Protocol):
    """What the reference loops need from a learner: pick an action, see each reward, and update now and then (returning the metrics to log)."""

    def act(self, agent: str, observation: dict[str, Any], action_space: Any) -> dict[str, Any]: ...
    def observe(self, agent: str, reward: float, done: bool) -> None: ...
    def update(self) -> dict[str, float]: ...


class NullLearner:
    """Learns nothing. `policy="random"`: random valid actions (sampled with the action mask); `policy="random_nomouse"`: the same, but never touches the mouse (see below); `policy="noop"`: does nothing.

    Why `random_nomouse`: without the assisted meeting (the `human` level, or `meeting: false`), once the agent has used the virtual mouse in a match the mod stops pressing "Proceed" after a vote
    (the agent is then expected to click it), so a random agent that clicked once leaves the first meeting stuck on its results screen. Without the mouse the meeting flow keeps going. With the
    assisted meeting on, "Proceed" stays automatic either way."""

    def __init__(self, learning_rate: float = 3e-4, schedule: str = "constant", total_updates: int = 1000, policy: str = "random", seed: int = 0):
        if schedule not in ("constant", "linear"):
            raise ValueError("schedule must be 'constant' or 'linear'")
        if policy not in ("random", "random_nomouse", "noop"):
            raise ValueError("policy must be 'random', 'random_nomouse' or 'noop'")
        self.base_lr, self.schedule, self.total_updates, self.policy = learning_rate, schedule, max(total_updates, 1), policy
        self.updates = 0
        self.rewards = 0.0
        self._seeded: set[int] = set()
        self.seed = seed
        self._noop: Callable[[], dict[str, Any]] | None = None

    def bind(self, spec: Any) -> None:
        """Gives the learner the environment's `ActionSpec` (needed by the `noop` policy)."""
        self._noop = spec.noop

    @property
    def learning_rate(self) -> float:
        if self.schedule == "linear":
            return self.base_lr * max(1.0 - self.updates / self.total_updates, 0.0)
        return self.base_lr

    def act(self, agent: str, observation: dict[str, Any], action_space: Any) -> dict[str, Any]:
        if self.policy == "noop" and self._noop is not None:
            return self._noop()
        if id(action_space) not in self._seeded:
            action_space.seed(self.seed + len(self._seeded))
            self._seeded.add(id(action_space))
        action = action_space.sample(mask=observation["action_mask"])
        if self.policy == "random_nomouse" and self._noop is not None:
            action["mouse"] = self._noop()["mouse"]
        return action

    def observe(self, agent: str, reward: float, done: bool) -> None:
        self.rewards += float(reward)  # seen, never used

    def update(self) -> dict[str, float]:
        """Counts an update and reports the SB3-style training metrics (nothing is learned)."""
        self.updates += 1
        return {"train/learning_rate": self.learning_rate, "train/loss": 0.0, "train/updates": float(self.updates)}


class StatsTracker:
    """Rolling statistics over the last `window` finished episodes (the tags follow Stable-Baselines3 / TensorBoard)."""

    def __init__(self, window: int = 20):
        self.ret: deque = deque(maxlen=window)
        self.crew_ret: deque = deque(maxlen=window)
        self.length: deque = deque(maxlen=window)
        self.tasks: deque = deque(maxlen=window)
        self.crew_win: deque = deque(maxlen=window)
        self.episodes = 0
        self.total_steps = 0
        self.t0 = time.perf_counter()

    def add_episode(self, record: dict[str, Any], agents: list[str] | None = None) -> None:
        """`record`: the environment's full episode record (`env.last_episode`); `agents`: only count these agents' returns (single agent: just the controlled one)."""
        rows = [a for a in record["agents"] if agents is None or a["agent"] in agents]
        self.episodes += 1
        self.ret.append(float(np.mean([a["return"] for a in rows])) if rows else 0.0)
        crew = [a["return"] for a in rows if a.get("role") == "crew"]
        self.crew_ret.append(float(np.mean(crew)) if crew else 0.0)
        self.length.append(record["steps"])
        done = sum(a["tasks_done"] for a in record["agents"])
        total = sum(a["tasks_total"] for a in record["agents"])
        self.tasks.append(done / total if total else 0.0)
        self.crew_win.append(1.0 if record.get("winner") == "crew" else 0.0)

    def values(self, live_tasks_frac: float | None = None) -> dict[str, float]:
        """The current metrics by tag; before the first episode ends, `live_tasks_frac` (the match in progress) stands in for the task fraction."""
        secs = max(time.perf_counter() - self.t0, 1e-9)
        out = {"time/steps_per_second": self.total_steps / secs, "time/total_steps": float(self.total_steps), "game/episodes": float(self.episodes)}
        if self.ret:
            out.update({"rollout/ep_rew_mean": float(np.mean(self.ret)), "rollout/crew_rew_mean": float(np.mean(self.crew_ret)), "rollout/ep_len_mean": float(np.mean(self.length)),
                        "game/tasks_done_frac": float(np.mean(self.tasks)), "game/crew_win_rate": float(np.mean(self.crew_win))})
        elif live_tasks_frac is not None:  # no episode finished yet: show the match in progress
            out["game/tasks_done_frac"] = live_tasks_frac
        return out


def _live_frac(env: Any) -> float | None:
    """Fraction of all tasks done in the match in progress (None when unknown)."""
    try:
        p = env.progress()
        return p["tasks_done"] / p["tasks_total"] if p["tasks_total"] else None
    except Exception:  # noqa: BLE001 - plots never break the training
        return None


def _after_step(n: int, env: Any, learner: Learner, stats: StatsTracker, *, plot: Any, on_log: Callable[[int, dict[str, float]], None] | None, show_monitor: bool,
                update_every: int, log_every: int, draw_every: int) -> bool:
    """What both loops do after environment step `n`: learner update, logging (plot and `on_log`), the match monitor and the live plot. False = the plot window was closed (stop)."""
    values: dict[str, float] = {}
    if n % update_every == 0:
        values.update(learner.update())
    if n % log_every == 0:
        values.update(stats.values(_live_frac(env)))
        if plot is not None:
            plot.log(n, values)
        if on_log:
            on_log(n, values)
    if show_monitor and n % draw_every == 0:
        env.render()                    # the match monitor is its own (pygame) window: the env must have been created with render_mode="human"
    if plot is not None and n % draw_every == 0:
        plot.draw()
        if getattr(plot, "closed", False):
            return False
    return True


def _print_progress(label: str, n: int, t_start: float, stats: StatsTracker, env: Any, learner: Any) -> None:
    """One console line with the run's progress, prefixed with `label` (the loop's name)."""
    v = stats.values(_live_frac(env))
    print(f"  [{label} {time.time() - t_start:4.0f}s] steps {n:6d} | {v['time/steps_per_second']:5.1f} steps/s | episodes {stats.episodes} | reward {v.get('rollout/ep_rew_mean', 0):+.3f}"
          f" | tasks {v.get('game/tasks_done_frac', 0):.0%} | lr {getattr(learner, 'learning_rate', 0):.1e}", flush=True)


def run_single_agent(env: Any, learner: Learner, *, seconds: float | None = None, steps: int | None = None, update_every: int = 64, log_every: int = 20, draw_every: int = 3,
                     plot: Any = None, show_monitor: bool = False, print_every: float = 5.0, on_log: Callable[[int, dict[str, float]], None] | None = None,
                     window: int = 20, seed: int = 0) -> dict[str, float]:
    """RL: one controlled agent (a Gymnasium `single_agent_env`), the rest are the environment's bots. Stops after `seconds` or `steps`."""
    if seconds is None and steps is None:
        raise ValueError("pass seconds= or steps=")
    agent = env.agent
    if hasattr(learner, "bind"):
        learner.bind(env.env.actions)
    stats, t_start, last_print = StatsTracker(window), time.time(), time.time()
    obs, _ = env.reset(seed=seed)
    n = 0
    while (steps is None or n < steps) and (seconds is None or time.time() - t_start < seconds):
        action = learner.act(agent, obs, env.action_space)
        obs, reward, terminated, truncated, info = env.step(action)
        learner.observe(agent, reward, terminated or truncated)
        n += 1
        stats.total_steps = n
        if terminated or truncated:
            stats.add_episode(env.env.last_episode, [agent])
            obs, _ = env.reset()
        if not _after_step(n, env, learner, stats, plot=plot, on_log=on_log, show_monitor=show_monitor, update_every=update_every, log_every=log_every, draw_every=draw_every):
            break
        if print_every and time.time() - last_print >= print_every:
            last_print = time.time()
            _print_progress("RL ", n, t_start, stats, env, learner)
    return {**stats.values(), "train/learning_rate": getattr(learner, "learning_rate", 0.0)}


def run_parallel(env: Any, learner: Learner, *, seconds: float | None = None, steps: int | None = None, update_every: int = 64, log_every: int = 20, draw_every: int = 3,
                 plot: Any = None, show_monitor: bool = False, print_every: float = 5.0, on_log: Callable[[int, dict[str, float]], None] | None = None,
                 window: int = 20, seed: int = 0) -> dict[str, float]:
    """MARL: every agent of the PettingZoo `parallel_env` is controlled by the learner (parameter sharing). Stops after `seconds` or `steps` (environment steps)."""
    if seconds is None and steps is None:
        raise ValueError("pass seconds= or steps=")
    if hasattr(learner, "bind"):
        learner.bind(env.actions)
    stats, t_start, last_print = StatsTracker(window), time.time(), time.time()
    obs, _ = env.reset(seed=seed)
    n = 0
    while (steps is None or n < steps) and (seconds is None or time.time() - t_start < seconds):
        actions = {a: learner.act(a, obs[a], env.action_space(a)) for a in env.agents}
        obs, rewards, terms, truncs, infos = env.step(actions)
        for a, r in rewards.items():
            learner.observe(a, r, terms.get(a, False) or truncs.get(a, False))
        n += 1
        stats.total_steps = n
        if not env.agents:  # the episode ended for everyone
            stats.add_episode(env.last_episode)
            obs, _ = env.reset()
        if not _after_step(n, env, learner, stats, plot=plot, on_log=on_log, show_monitor=show_monitor, update_every=update_every, log_every=log_every, draw_every=draw_every):
            break
        if print_every and time.time() - last_print >= print_every:
            last_print = time.time()
            _print_progress("MARL", n, t_start, stats, env, learner)
    return {**stats.values(), "train/learning_rate": getattr(learner, "learning_rate", 0.0)}
