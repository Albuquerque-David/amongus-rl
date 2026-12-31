"""The numbers of an evaluation, computed in one place for every report: mean with a 95% interval, maximum, median and how many episodes had 0, 1, 2, 3 and 4 or more tasks.

The interval is a percentile bootstrap over the EPISODES of one policy. It says how precisely these episodes measure this policy, not how much the result would change if the
training were repeated: for that, train with several seeds and treat each trained policy as one sample.
"""

from __future__ import annotations

import numpy as np


def bootstrap_interval(values, level: float = 0.95, resamples: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """The interval that holds the mean of `level` of the resamples (drawn with replacement, always with the same generator, so the same episodes give the same interval)."""
    v = np.asarray(values, float)
    if len(v) < 2:
        return (float("nan"), float("nan"))
    means = v[np.random.default_rng(seed).integers(0, len(v), (resamples, len(v)))].mean(axis=1)
    low, high = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def mean_interval(records: list[dict], key: str) -> str:
    """`1.40 [1.05, 1.75]`, or `-` with no episode (a single one has no interval)."""
    v = [float(r[key]) for r in records if key in r]
    if not v:
        return "-"
    low, high = bootstrap_interval(v)
    return f"{np.mean(v):.2f}" + (f" [{low:.2f}, {high:.2f}]" if len(v) > 1 else "")


def task_counts(records: list[dict]) -> list[int]:
    """How many episodes had 0, 1, 2, 3 and 4 or more tasks done."""
    t = [int(r["tasks_done"]) for r in records]
    return [sum(1 for x in t if (x == k if k < 4 else x >= 4)) for k in range(5)]


def evaluation_table(results: dict[str, list[dict]]) -> list[str]:
    """The Markdown table of an evaluation, one row per policy: `{name: episode records of crew_task_env.run_episodes}`."""
    lines = ["| policy | episodes | tasks done: mean [95% interval] | max | median | episodes with 0 / 1 / 2 / 3 / 4+ tasks | task progress | first task (median step) | shaped return | `use` presses |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, rs in results.items():
        t = [int(r["tasks_done"]) for r in rs]
        first = [r["first_task_step"] for r in rs if r.get("first_task_step", -1) >= 0]
        cells = [name, str(len(rs)), mean_interval(rs, "tasks_done"), str(max(t)) if t else "-", f"{float(np.median(t)):g}" if t else "-", " / ".join(map(str, task_counts(rs))) if t else "-",
                 mean_interval(rs, "progress"), str(int(np.median(first))) if first else "-", mean_interval(rs, "shaped_return"), mean_interval(rs, "use_presses")]
        lines.append("| " + " | ".join(cells) + " |")
    return lines
