"""Live learning curves in a desktop window (seaborn / matplotlib, optional `viz` extra), for watching a training run. Only data: the match monitor is a separate (pygame) window.

    plot = LivePlot("RL demo", RL_CHARTS)
    plot.log(step, {"rollout/ep_rew_mean": 0.2, "train/learning_rate": 3e-4})
    plot.draw()                      # call it as often as you like: it redraws at most every `min_interval` seconds (and keeps the window responsive)

The first `draw()` opens the window (`show=False` draws nothing on screen: use it on a machine without a display; `save_png()` still works). Closing the window sets `plot.closed`, which the training
loops use to stop. `save_png()` writes a static image. The tags follow the Stable-Baselines3 / TensorBoard convention (`rollout/ep_rew_mean`, `train/learning_rate`...), so the same metrics can also
go to TensorBoard (`metrics.TensorBoardSink`), which is the usual way to follow a long run: this is a quick look that needs only the `viz` extra.
"""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import NamedTuple, Sequence

import numpy as np


class ChartSpec(NamedTuple):
    key: str            # metric tag, e.g. "rollout/ep_rew_mean"
    title: str          # what the chart shows
    fmt: str = "{:.3g}"  # format of the latest value


RL_CHARTS = (
    ChartSpec("rollout/ep_rew_mean", "Episode reward (mean)", "{:+.3f}"),
    ChartSpec("rollout/ep_len_mean", "Episode length (steps)", "{:.0f}"),
    ChartSpec("game/tasks_done_frac", "Tasks done (all players)", "{:.0%}"),
    ChartSpec("game/crew_win_rate", "Crew win rate", "{:.0%}"),
    ChartSpec("train/learning_rate", "Learning rate", "{:.2e}"),
    ChartSpec("time/steps_per_second", "Environment steps / second", "{:.1f}"),
)
MARL_CHARTS = (
    ChartSpec("rollout/ep_rew_mean", "Reward per agent (mean)", "{:+.3f}"),
    ChartSpec("rollout/crew_rew_mean", "Crew reward (mean)", "{:+.3f}"),
    ChartSpec("game/tasks_done_frac", "Tasks done (all players)", "{:.0%}"),
    ChartSpec("game/crew_win_rate", "Crew win rate", "{:.0%}"),
    ChartSpec("train/learning_rate", "Learning rate", "{:.2e}"),
    ChartSpec("time/steps_per_second", "Environment steps / second", "{:.1f}"),
)

INK, MUTED = "#1f2430", "#6b7280"
PALETTE = ("#4f7cff", "#16b3a6", "#f2a03d", "#e5604d", "#8b6cf0", "#3aa0d8")   # one colour per chart
_SMOOTH = 0.15   # weight of the newest point in the smoothed line


def _smooth(ys: np.ndarray) -> np.ndarray:
    """Exponential moving average with bias correction, so the first points are not dragged toward zero."""
    out = np.empty_like(ys, dtype=float)
    acc, norm = 0.0, 0.0
    for i, y in enumerate(ys):
        acc = _SMOOTH * float(y) + (1.0 - _SMOOTH) * acc
        norm = _SMOOTH + (1.0 - _SMOOTH) * norm
        out[i] = acc / norm
    return out


class LivePlot:
    """Live learning curves, one chart per `ChartSpec` (see the module docstring for the usage)."""

    def __init__(self, title: str, charts: Sequence[ChartSpec] = RL_CHARTS, show: bool | None = None, max_points: int = 600,
                 min_interval: float = 1.0, figsize: tuple[float, float] = (14.0, 7.5)):
        """`show`: open the desktop window on the first `draw()` (None = yes; without a usable display it falls back to drawing off-screen). `min_interval`: seconds between full redraws (`draw()` is cheap to call every step: it only pumps the window events in between)."""
        import matplotlib  # noqa: PLC0415  (lazy: matplotlib and seaborn are optional dependencies)
        import seaborn  # noqa: F401, PLC0415

        self.title, self.charts, self.min_interval, self.figsize = title, tuple(charts), min_interval, figsize
        self.show = True if show is None else bool(show)
        self.series: dict[str, deque] = {c.key: deque(maxlen=max_points) for c in self.charts}
        self.extra: dict[str, float] = {}
        self.last_step = 0
        self.t0 = time.time()
        self._last_draw = 0.0
        self._fig = None
        self._window = False         # True when the figure lives in a desktop window
        self._matplotlib = matplotlib

    # ------------------------------------------------------------------ data
    def log(self, step: int, values: dict[str, float]) -> None:
        """Adds one point (x = environment steps) to every chart whose tag is in `values`; other numbers are kept in `extra`."""
        self.last_step = max(self.last_step, int(step))
        for key, v in values.items():
            if key in self.series and v is not None and np.isfinite(v):
                self.series[key].append((int(step), float(v)))
            elif key not in self.series and v is not None:
                self.extra[key] = float(v)

    # ------------------------------------------------------------------ the figure
    def _make_figure(self):
        """The matplotlib figure: a window with pyplot when `show` and a display exist, else an off-screen `Figure`."""
        if self.show:
            try:
                self._matplotlib.use("TkAgg", force=True)
                import matplotlib.pyplot as plt  # noqa: PLC0415

                fig = plt.figure(figsize=self.figsize)
                fig.canvas.manager.set_window_title(f"amongus-rl: {self.title}")
                plt.show(block=False)
                self._window = True
                return fig
            except Exception as exc:  # noqa: BLE001 - no display / no Tk: draw off-screen, the training goes on
                print(f"(live plot window unavailable: {exc}; drawing off-screen, use save_png())")
                self.show = False
        from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: PLC0415
        from matplotlib.figure import Figure  # noqa: PLC0415

        fig = Figure(figsize=self.figsize)
        FigureCanvasAgg(fig)
        return fig

    def figure(self):
        """The matplotlib figure with the current data (created on first use)."""
        import seaborn as sns  # noqa: PLC0415

        if self._fig is None:
            self._fig = self._make_figure()
        fig = self._fig
        fig.clear()
        cols = 3
        rows = -(-len(self.charts) // cols)
        with sns.axes_style("whitegrid", {"grid.color": "#eceff4", "axes.edgecolor": "#d9dde5"}):
            axes = fig.subplots(rows, cols, squeeze=False)
        extra = "  ·  ".join(f"{k.split('/')[-1]} {v:.3g}" for k, v in self.extra.items() if k != "time/total_steps")[:90]
        fig.suptitle(f"{self.title}", x=0.02, ha="left", fontsize=15, fontweight="bold", color=INK)
        fig.text(0.02, 0.925, f"{self.last_step:,} steps  ·  {time.time() - self.t0:,.0f} s" + (f"  ·  {extra}" if extra else ""), fontsize=10, color=MUTED, ha="left")
        for i, spec in enumerate(self.charts):
            ax = axes[i // cols][i % cols]
            color = PALETTE[i % len(PALETTE)]
            pts = self.series[spec.key]
            ax.set_title(spec.title, loc="left", fontsize=10, color=MUTED)
            sns.despine(ax=ax, left=True, bottom=True)
            ax.tick_params(labelsize=8, colors=MUTED, length=0)
            ax.xaxis.set_major_formatter(lambda v, _pos: f"{v:,.0f}")
            if not pts:
                continue
            xs = np.array([p[0] for p in pts], float)
            ys = np.array([p[1] for p in pts], float)
            sm = _smooth(ys) if len(ys) >= 6 else ys
            lo, hi = float(min(ys.min(), sm.min())), float(max(ys.max(), sm.max()))
            pad = abs(lo) * 0.2 if hi - lo < 1e-12 and lo else (1.0 if hi - lo < 1e-12 else (hi - lo) * 0.12)
            ax.set_ylim(lo - pad, hi + pad)
            ax.plot(xs, ys, color=color, alpha=0.28, linewidth=1)
            sns.lineplot(x=xs, y=sm, ax=ax, color=color, linewidth=2.6, marker="o" if len(ys) < 6 else None, markersize=5)
            ax.fill_between(xs, lo - pad, sm, color=color, alpha=0.12, linewidth=0)
            ax.text(1.0, 1.02, spec.fmt.format(ys[-1]), transform=ax.transAxes, ha="right", va="bottom", fontsize=17, fontweight="bold", color=color)
        fig.subplots_adjust(left=0.05, right=0.98, top=0.84, bottom=0.07, hspace=0.45, wspace=0.18)
        return fig

    # ------------------------------------------------------------------ output
    @property
    def closed(self) -> bool:
        """True once the user closed the window (the training loops stop when they see it)."""
        if not self._window or self._fig is None:
            return False
        import matplotlib.pyplot as plt  # noqa: PLC0415

        return not plt.fignum_exists(self._fig.number)

    def draw(self, force: bool = False) -> None:
        """Redraws (at most every `min_interval` s unless `force`); in between it only keeps the window responsive. The first call opens the window."""
        if not self.show:
            return                          # no window: nothing to keep up to date (`save_png()` draws on demand)
        now = time.time()
        if not force and now - self._last_draw < self.min_interval:
            if self._window and not self.closed:
                self._fig.canvas.flush_events()
            return
        self._last_draw = now
        fig = self.figure()
        if self._window:
            if self.closed:
                return
            fig.canvas.draw_idle()
            fig.canvas.flush_events()

    def save_png(self, path: str | Path, width: int = 1500, height: int = 780, scale: float = 1.5) -> None:
        """A static image of the current curves."""
        fig = self.figure()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        old = fig.get_size_inches().copy()
        fig.set_size_inches(width / 100, height / 100)
        fig.savefig(str(path), dpi=100 * scale, facecolor="white")
        fig.set_size_inches(old)

    def close(self) -> None:
        """Closes the window, if one was opened."""
        if self._window and self._fig is not None:
            import matplotlib.pyplot as plt  # noqa: PLC0415

            plt.close(self._fig)
            self._window = False
