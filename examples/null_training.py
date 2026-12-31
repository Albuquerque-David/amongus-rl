"""The whole training flow with a learner that learns NOTHING: episodes, rewards, metrics and a live plot, for RL (one agent) and MARL (all agents).

  uv run --extra viz python examples/null_training.py --mode rl   --game offscreen --seconds 60
  uv run --extra viz python examples/null_training.py --mode marl --game offscreen --seconds 60 --monitor
  uv run python examples/null_training.py --mode marl --game fake --seconds 10 --no-plot     # toy mod: no game needed

Modes: `rl` = Gymnasium, you control `player_0` and scripted bots play the others; `marl` = PettingZoo, every agent is controlled by the (shared, null) policy.
Games: `fake` (toy mod), or a real-game execution mode opened for you: `window`, `small`, `headless`, `offscreen` (see the documentation, "Execution modes").
The metrics go to a live plot window (seaborn), to the terminal and to `--out` (JSON Lines; add `--tensorboard` for TensorBoard events: `tensorboard --logdir <out>/tb`, the usual way to follow a long run).
Swap `NullLearner` for any algorithm: the environment is plain Gymnasium / PettingZoo. For local/private use only (see the documentation, "Responsible use").
"""

import argparse
import os

from amongus_rl import amongus_v1
from amongus_rl.assist import AssistConfig
from amongus_rl.launcher import GameLauncher
from amongus_rl.metrics import CompositeSink, MetricsLogger, TensorBoardSink
from amongus_rl.plots import MARL_CHARTS, RL_CHARTS, LivePlot
from amongus_rl.training import NullLearner, run_parallel, run_single_agent


def run(kind: str, game: str, seconds: float, *, port: int = 7777, monitor: bool = True, plot: bool = True, out: str | None = None, tensorboard: bool = False,
        max_cycles: int = 300, time_scale: float = 8.0, policy: str = "random", learning_rate: float = 3e-4, schedule: str = "constant", launch: bool = True,
        plot_mode: str = "auto") -> dict:
    """Runs one training session for `seconds` and returns the final metrics. Opens (and closes) the game unless `game == "fake"` or `launch=False`."""
    launcher = GameLauncher(game, port=port) if game != "fake" and launch else None
    sinks = []
    on_log = None
    if out:
        os.makedirs(out, exist_ok=True)
        sinks.append(MetricsLogger(os.path.join(out, "episodes.jsonl")))
        if tensorboard:
            tb = TensorBoardSink(os.path.join(out, "tb"))
            sinks.append(tb)

            def on_log(step: int, values: dict[str, float]) -> None:   # the curves the live plot draws, over environment steps (the sink writes the per-episode ones: `rollout/*`, `amongus/*`)
                for tag, v in values.items():
                    if not tag.startswith(("rollout/", "amongus/")):
                        tb.w.add_scalar(tag, float(v), step)
    env = live = None
    try:
        if launcher is not None:
            launcher.start()
        kwargs: dict = {"max_cycles": max_cycles, "render_mode": "human" if monitor else None, "metrics_sink": CompositeSink(*sinks) if sinks else None}
        if game == "fake":
            kwargs.update(num_players=5)
        else:
            kwargs.update(num_players=7, mod_address=("127.0.0.1", port), auto_start=True, map_name="Skeld", assist=AssistConfig.from_yaml("config/assist_tasks.yaml", "assisted"),
                          mod_config={"time_scale": time_scale, "uncap_frame_rate": True, "disable_game_end": False})
        env = amongus_v1.single_agent_env(agent="player_0", bot="player" if game != "fake" else "rule", **kwargs) if kind == "rl" else amongus_v1.parallel_env(**kwargs)
        if plot:
            show = {"window": True, "image": False}.get(plot_mode)   # None (auto): open the plot window when there is a display
            live = LivePlot("RL (single agent), null learner" if kind == "rl" else "MARL (all agents), null learner", RL_CHARTS if kind == "rl" else MARL_CHARTS, show=show)
        learner = NullLearner(learning_rate=learning_rate, schedule=schedule, total_updates=max(int(seconds * 4), 1), policy=policy)
        runner = run_single_agent if kind == "rl" else run_parallel
        result = runner(env, learner, seconds=seconds, plot=live, show_monitor=monitor, on_log=on_log)
        if live is not None and out:
            live.draw(force=True)
            live.save_png(os.path.join(out, "plot.png"))
        return result
    finally:
        if live is not None:
            live.close()
        if env is not None:
            env.close()
        for s in sinks:
            getattr(s, "close", lambda: None)()
        if launcher is not None:
            print("game closed and confirmed:", launcher.stop())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["rl", "marl"], default="rl")
    ap.add_argument("--game", choices=["fake", "window", "small", "headless", "offscreen"], default="offscreen")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--port", type=int, default=7777)
    ap.add_argument("--no-plot", action="store_true", help="terminal output only (no plot)")
    ap.add_argument("--plot-mode", choices=["auto", "window", "image"], default="auto", help="window = open the live plot as a desktop window; image = open nothing (plot.png is still saved with --out); auto = open it")
    ap.add_argument("--monitor", action="store_true", help="open the simplified match monitor (pygame) in its own window, next to the plot")
    ap.add_argument("--max-cycles", type=int, default=300, help="episode length (steps); longer episodes mean fewer, longer matches")
    ap.add_argument("--policy", choices=["random", "random_nomouse", "noop"], default="random")
    ap.add_argument("--learning-rate", type=float, default=3e-4)
    ap.add_argument("--lr-schedule", choices=["constant", "linear"], default="constant")
    ap.add_argument("--out", default=None, help="directory for episodes.jsonl (+ TensorBoard events with --tensorboard)")
    ap.add_argument("--tensorboard", action="store_true")
    ap.add_argument("--no-launch", action="store_true", help="use the game that is already open")
    args = ap.parse_args()
    result = run(args.mode, args.game, args.seconds, port=args.port, monitor=args.monitor, plot=not args.no_plot, out=args.out, tensorboard=args.tensorboard,
                 max_cycles=args.max_cycles, policy=args.policy, learning_rate=args.learning_rate, schedule=args.lr_schedule, launch=not args.no_launch, plot_mode=args.plot_mode)
    print("final metrics:", {k: round(v, 4) for k, v in result.items()})


if __name__ == "__main__":
    main()
