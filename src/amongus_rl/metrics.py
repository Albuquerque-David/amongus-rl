"""Per-episode metrics to follow and analyse training.

The environment collects, every episode, per-player and per-match numbers. On the last step it delivers, in `infos[agent]["episode"]`, the **standard Gymnasium / Stable-Baselines3** dictionary
(`{"r": return, "l": steps, "t": seconds}`, which `RecordEpisodeStatistics`, `Monitor`, CleanRL and SB3's `rollout/ep_rew_mean` log read) with the Among Us fields added (`winner`, `tasks_frac`, `kills`...).
The full match record (all players) stays in `env.last_episode` and goes to whoever passes a *sink* in `parallel_env(metrics_sink=...)`:

    MetricsLogger / CsvMetricsLogger   JSON Lines and CSV, no dependencies
    Sb3MonitorSink                     one `<agent>.monitor.csv` per player, in SB3's `Monitor` format (`load_results`, `results_plotter` read it)
    TensorBoardSink                    TensorBoard events with SB3's tags (`rollout/ep_rew_mean`, `rollout/ep_len_mean`...) and the cumulative step as the axis
    WandbSink                          Weights & Biases
    CompositeSink(a, b, ...)           several at once

TensorBoard and Weights & Biases stay out of the core: they only import the library if used. The schema is versioned (`METRICS_VERSION`); changing a field changes the version.

The ground-truth numbers (roles, who voted for whom) come from the environment's full state and serve analysis only: they never enter the agent's observation.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import protocol

METRICS_VERSION = 1

AGENT_FIELDS = (
    "agent", "role", "role_type", "team_won", "return", "tasks_done", "tasks_total", "tasks_frac", "alive_at_end", "died_at_step", "kills", "reports", "votes_correct", "votes_wrong",
    "votes_skip", "distance", "stuck_steps", "invalid_actions", "ghost_steps",
)


class EpisodeMetrics:
    """Accumulates, step by step, the metrics of one episode. One instance per environment; `start` resets it."""

    def __init__(self, agents: list[str], spec: Any):
        self.agents = list(agents)
        self.spec = spec
        self.episode = -1

    def start(self, state: dict[str, Any]) -> None:
        self.episode += 1
        self.t0 = time.perf_counter()
        self.steps = 0
        self.prev = state
        self.roles = {p["id"]: p["role"] for p in state["players"]}
        self.role_types = {p["id"]: p.get("role_type", "") for p in state["players"]}
        self.ret = {a: 0.0 for a in self.agents}
        self.died_at: dict[str, int | None] = {a: None for a in self.agents}
        self.counts = {a: {"kills": 0, "reports": 0, "votes_correct": 0, "votes_wrong": 0, "votes_skip": 0, "stuck_steps": 0, "invalid_actions": 0, "ghost_steps": 0} for a in self.agents}
        self.distance = {a: 0.0 for a in self.agents}
        self._counted_meetings: set[int] = set()
        self._meeting_no = 0
        self._was_meeting = False

    def update(self, actions: dict[str, dict[str, Any]], masks: dict[str, dict[str, np.ndarray]], state: dict[str, Any], rewards: dict[str, float]) -> None:
        """Counts one step: the actions taken, the masks they were taken under (the previous observation's), the state that followed and the rewards."""
        prev, self.steps = self.prev, self.steps + 1
        by_prev = {p["id"]: p for p in prev["players"]}
        by_new = {p["id"]: p for p in state["players"]}
        deaths = sum(1 for a in by_prev if by_prev[a]["alive"] and a in by_new and not by_new[a]["alive"])
        pressed_kill = []
        meeting_now = state.get("phase") == "meeting"
        for a in self.agents:
            act = actions.get(a) or self.spec.noop()
            mask = masks.get(a)
            self.ret[a] += float(rewards.get(a, 0.0))
            p0, p1 = by_prev.get(a), by_new.get(a)
            if mask is not None and self.spec.violations(act, mask):
                self.counts[a]["invalid_actions"] += 1
            if p0 is None or p1 is None:
                continue
            d = math.dist(p0["pos"], p1["pos"])
            self.distance[a] += d
            if int(act.get("move", 0)) and p0["alive"] and p0.get("can_move", True) and d < 0.02:
                self.counts[a]["stuck_steps"] += 1
            if not p1["alive"]:
                self.counts[a]["ghost_steps"] += 1
                if self.died_at[a] is None:
                    self.died_at[a] = self.steps
            buttons = np.asarray(act.get("buttons", ()), dtype=np.int8).reshape(-1)
            if mask is not None and len(buttons) == len(protocol.BUTTONS):
                if buttons[protocol.BUTTONS.index("kill")] and mask["buttons"][protocol.BUTTONS.index("kill")] and p0["role"] == "impostor":
                    pressed_kill.append(a)
                if buttons[protocol.BUTTONS.index("report")] and mask["buttons"][protocol.BUTTONS.index("report")] and meeting_now and not self._was_meeting:
                    self.counts[a]["reports"] += 1
        if deaths and pressed_kill:  # each kill goes to the impostor who pressed `kill` with the mask open (approximation: if two pressed in the same step, both count)
            for a in pressed_kill:
                self.counts[a]["kills"] += 1
        if meeting_now and not self._was_meeting:
            self._meeting_no += 1
        self._was_meeting = meeting_now
        res = (state.get("meeting") or {}).get("results")
        if res is not None and self._meeting_no not in self._counted_meetings and res.get("voters") is not None:
            self._counted_meetings.add(self._meeting_no)  # counted once per meeting (public votes; with anonymous votes they cannot be attributed)
            for v in res["voters"]:
                voter, target = f"player_{v['voter']}", int(v["target"])
                if voter not in self.counts:
                    continue
                if target < 0:
                    self.counts[voter]["votes_skip"] += 1
                elif self.roles.get(f"player_{target}") == "impostor":
                    self.counts[voter]["votes_correct"] += 1
                else:
                    self.counts[voter]["votes_wrong"] += 1
        self.prev = state

    def finish(self, state: dict[str, Any], truncated: bool, assist: Any = None) -> dict[str, Any]:
        """The episode's full record (`env.last_episode`): the match fields and one entry per agent (`AGENT_FIELDS`)."""
        by = {p["id"]: p for p in state["players"]}
        winner = state.get("winner")
        agents = []
        for a in self.agents:
            p = by.get(a, {})
            total = max(int(p.get("tasks_total", 0)), 0)
            rec = {"agent": a, "role": self.roles.get(a), "role_type": self.role_types.get(a), "team_won": winner is not None and winner == self.roles.get(a), "return": round(self.ret[a], 6),
                   "tasks_done": int(p.get("tasks_done", 0)), "tasks_total": total, "tasks_frac": (int(p.get("tasks_done", 0)) / total) if total else None,
                   "alive_at_end": bool(p.get("alive", False)), "died_at_step": self.died_at[a], "distance": round(self.distance[a], 3), **self.counts[a]}
            agents.append(rec)
        secs = time.perf_counter() - self.t0
        return {"metrics_version": METRICS_VERSION, "episode": self.episode, "steps": self.steps, "seconds": round(secs, 3), "steps_per_second": round(self.steps / secs, 2) if secs > 0 else None,
                "winner": winner, "end_reason": state.get("end_reason"), "truncated": bool(truncated), "meetings": self._meeting_no, "assist": assist, "agents": agents}


def episode_info(record: dict[str, Any], agent: str) -> dict[str, Any]:
    """`infos[agent]["episode"]` in the standard format (`r`, `l`, `t`) plus the game fields: return, steps and time of THIS player and episode, like Gymnasium's `RecordEpisodeStatistics`."""
    mine = next(a for a in record["agents"] if a["agent"] == agent)
    extra = {k: v for k, v in mine.items() if k not in ("agent", "return")}
    return {"r": mine["return"], "l": record["steps"], "t": record["seconds"], "agent": agent, "episode": record["episode"], "winner": record["winner"], "end_reason": record["end_reason"],
            "truncated": record["truncated"], "meetings": record["meetings"], **extra}


# ---------------------------------------------------------------- sinks: `sink(record: dict)`, called with each finished episode's record
Sink = Callable[[dict[str, Any]], None]


class MetricsLogger:
    """Writes one episode per line in JSON Lines (no dependencies). Opens the file every episode, so it can be read while training runs."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


class CsvMetricsLogger:
    """One row per player per episode ("wide" format, good for spreadsheets and pandas)."""

    COLUMNS = ("metrics_version", "episode", "steps", "seconds", "winner", "end_reason", "truncated", "meetings", *AGENT_FIELDS)

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, record: dict[str, Any]) -> None:
        new = not self.path.exists()
        with self.path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.COLUMNS, extrasaction="ignore")
            if new:
                w.writeheader()
            for a in record["agents"]:
                w.writerow({**{k: record.get(k) for k in self.COLUMNS}, **a})


class Sb3MonitorSink:
    """Writes in Stable-Baselines3's `Monitor` format: one `<agent>.monitor.csv` file per player, first line `#{"t_start": ..., "env_id": ...}`, then the columns `r,l,t` (return, steps,
    seconds since the recording started) and the extra requested columns. `stable_baselines3.common.monitor.load_results(folder)` and `results_plotter` read these files."""

    EXT = "monitor.csv"

    def __init__(self, directory: str | Path, env_id: str = "amongus_v1", extra_keys: tuple[str, ...] = ("winner", "team_won", "tasks_frac", "kills", "invalid_actions")):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.env_id, self.extra_keys, self.t_start = env_id, tuple(extra_keys), time.time()
        self._files: dict[str, Any] = {}

    def _writer(self, agent: str):
        """`(file, csv writer)` of `agent`'s monitor file, created with its header on first use."""
        if agent not in self._files:
            f = open(self.dir / f"{agent}.{self.EXT}", "w", newline="\n", encoding="utf-8")  # noqa: SIM115 - closed in close()
            f.write("#" + json.dumps({"t_start": self.t_start, "env_id": self.env_id}) + "\n")
            w = csv.DictWriter(f, fieldnames=("r", "l", "t", *self.extra_keys))
            w.writeheader()
            self._files[agent] = (f, w)
        return self._files[agent]

    def __call__(self, record: dict[str, Any]) -> None:
        for a in record["agents"]:
            info = episode_info(record, a["agent"])
            f, w = self._writer(a["agent"])
            w.writerow({"r": round(float(info["r"]), 6), "l": int(info["l"]), "t": round(time.time() - self.t_start, 6), **{k: info.get(k) for k in self.extra_keys}})
            f.flush()

    def close(self) -> None:
        """Closes every player's file."""
        for f, _ in self._files.values():
            f.close()
        self._files.clear()


class TensorBoardSink:
    """TensorBoard events with Stable-Baselines3's tags: `rollout/ep_rew_mean` and `rollout/ep_len_mean` (moving average of the last `window` player-episodes), plus `amongus/...` (win by role,
    task fraction, invalid actions). The x axis is the **cumulative number of steps** (like SB3's `num_timesteps`), so the curves are comparable. Uses `torch.utils.tensorboard` or `tensorboardX`
    (install one: `uv add tensorboardX`); pass `writer=` to use your own."""

    def __init__(self, logdir: str | Path, window: int = 100, writer: Any | None = None):
        if writer is None:
            try:
                from torch.utils.tensorboard import SummaryWriter  # type: ignore[import-not-found]  # noqa: PLC0415
            except ImportError:
                try:
                    from tensorboardX import SummaryWriter  # type: ignore[import-not-found]  # noqa: PLC0415
                except ImportError as e:
                    raise ImportError("TensorBoardSink needs `torch` or `tensorboardX` (e.g. `uv add tensorboardX`)") from e
            writer = SummaryWriter(str(logdir))
        self.w = writer
        self.rew: deque[float] = deque(maxlen=window)
        self.len: deque[float] = deque(maxlen=window)
        self.role_win: dict[str, deque[float]] = {}
        self.tasks: deque[float] = deque(maxlen=window)
        self.invalid: deque[float] = deque(maxlen=window)
        self.timesteps = 0

    def __call__(self, record: dict[str, Any]) -> None:
        self.timesteps += int(record["steps"])
        for a in record["agents"]:
            self.rew.append(float(a["return"]))
            self.len.append(float(record["steps"]))
            self.role_win.setdefault(str(a["role"]), deque(maxlen=self.rew.maxlen)).append(float(a["team_won"]))
            if a["tasks_frac"] is not None:
                self.tasks.append(float(a["tasks_frac"]))
            self.invalid.append(float(a["invalid_actions"]))
        s = self.timesteps
        self.w.add_scalar("rollout/ep_rew_mean", float(np.mean(self.rew)), s)
        self.w.add_scalar("rollout/ep_len_mean", float(np.mean(self.len)), s)
        for role, d in self.role_win.items():
            self.w.add_scalar(f"amongus/win_rate/{role}", float(np.mean(d)), s)
        if self.tasks:
            self.w.add_scalar("amongus/tasks_frac_mean", float(np.mean(self.tasks)), s)
        self.w.add_scalar("amongus/invalid_actions_mean", float(np.mean(self.invalid)), s)
        self.w.add_scalar("time/episodes", record["episode"] + 1, s)
        if hasattr(self.w, "flush"):
            self.w.flush()

    def close(self) -> None:
        if hasattr(self.w, "close"):
            self.w.close()


class WandbSink:
    """Optional (outside the core): sends the metrics to Weights & Biases, with the same tags as TensorBoardSink. Needs `wandb`; pass `run=` to use a run of yours."""

    def __init__(self, run: Any | None = None, **init_kwargs: Any):
        if run is None:
            import wandb  # type: ignore[import-not-found]  # noqa: PLC0415

            run = wandb.init(**init_kwargs)
        self.run = run
        self.tb = TensorBoardSink("", writer=_WandbScalarWriter(run))

    def __call__(self, record: dict[str, Any]) -> None:
        self.tb(record)


class _WandbScalarWriter:
    """The one `SummaryWriter` method `TensorBoardSink` uses, sent to a Weights & Biases run."""

    def __init__(self, run: Any):
        self.run = run

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        self.run.log({tag: value}, step=step)


class CompositeSink:
    """Sends each episode to several destinations: `parallel_env(metrics_sink=CompositeSink(MetricsLogger(...), TensorBoardSink(...)))`."""

    def __init__(self, *sinks: Sink):
        self.sinks = sinks

    def __call__(self, record: dict[str, Any]) -> None:
        for s in self.sinks:
            s(record)

    def close(self) -> None:
        for s in self.sinks:
            if hasattr(s, "close"):
                s.close()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """The episode records of a `MetricsLogger` file, in order."""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summary of a list of episodes: wins by team, duration, and per role the win rate, mean return, task fraction, invalid and stuck actions."""
    n = len(records)
    if not n:
        return {"episodes": 0}
    out: dict[str, Any] = {"episodes": n, "steps_mean": float(np.mean([r["steps"] for r in records])), "truncated": sum(1 for r in records if r["truncated"]),
                           "winners": {w: sum(1 for r in records if str(r["winner"]) == w) for w in sorted({str(r["winner"]) for r in records})}, "by_role": {}}
    roles = sorted({a["role"] for r in records for a in r["agents"] if a["role"]})
    for role in roles:
        rows = [a for r in records for a in r["agents"] if a["role"] == role]
        tf = [a["tasks_frac"] for a in rows if a["tasks_frac"] is not None]
        out["by_role"][role] = {"samples": len(rows), "win_rate": float(np.mean([a["team_won"] for a in rows])), "return_mean": float(np.mean([a["return"] for a in rows])),
                                "tasks_frac_mean": float(np.mean(tf)) if tf else None, "invalid_actions_mean": float(np.mean([a["invalid_actions"] for a in rows])),
                                "stuck_steps_mean": float(np.mean([a["stuck_steps"] for a in rows])), "kills_mean": float(np.mean([a["kills"] for a in rows]))}
    return out
