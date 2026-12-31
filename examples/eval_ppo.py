"""Evaluates a saved PPO policy on the NORMAL start of the game, next to a random policy and the scripted PlayerBot, with the same starting seeds for everyone.

  uv run --extra train python examples/eval_ppo.py --model measurements/training/ppo/ppo_final --preset poc --episodes 20

The environment options must be the ones the policy was trained with (`--preset poc` is the proof of concept's). Writes `<model>_eval.json` and a small Markdown table
(`<model>_eval.md`, also printed), and closes the game. The policies play at game speed 8 with 5 physics ticks per step.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # the example's other modules (crew_task_env, train_ppo), wherever it is run from

ENV_OPTIONS = {"hint", "no_close", "task_use_only", "step_reward"}   # what `--preset` sets here: the environment options of the training preset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a file saved by train_ppo.py (PPO or, with `--lstm`, RecurrentPPO; without .zip)")
    ap.add_argument("--episodes", type=int, default=20, help="episodes per policy")
    ap.add_argument("--max-cycles", type=int, default=600, help="steps per episode")
    ap.add_argument("--preset", choices=["none", "poc", "nohint"], default="none", help="the environment options of train_ppo.py's preset (hint, compact actions, task-use-only, step reward)")
    ap.add_argument("--hint", choices=["none", "path"], default="none", help="must match the training (`--preset poc` sets `path`)")
    ap.add_argument("--no-close", action="store_true")
    ap.add_argument("--ship-view", choices=["centered", "fixed"], default=None, help="must match the training (`--ship-view` of train_ppo.py)")
    ap.add_argument("--task-use-only", action="store_true")
    ap.add_argument("--step-reward", type=float, default=0.0)
    ap.add_argument("--part-reward", action="store_true")
    ap.add_argument("--skip-baselines", action="store_true", help="only the trained policy (the baselines are the slow part)")
    ap.add_argument("--port", type=int, default=7777)
    pre, _ = ap.parse_known_args()
    if pre.preset in ("poc", "nohint"):
        from train_ppo import PRESETS

        ap.set_defaults(**{k: v for k, v in PRESETS[pre.preset].items() if k in ENV_OPTIONS})
    args = ap.parse_args()

    from crew_task_env import CrewTaskEnv, ModelPolicy, load_model, run_episodes

    from amongus_rl.launcher import GameLauncher, port_open, running

    launcher = GameLauncher("headless", port=args.port)
    launcher.start()
    env = CrewTaskEnv(args.port, args.max_cycles, time_scale=8.0, ticks=5, hint=args.hint, settle=1.0, no_close=args.no_close, step_reward=args.step_reward, part_reward=args.part_reward,
                      task_use_only=args.task_use_only, ship_view=args.ship_view)
    env.spawn_radius = None   # the normal start of the game

    def log(msg: str) -> None:
        print(time.strftime("%H:%M:%S"), msg, flush=True)

    results = {}
    try:
        model = load_model(args.model, device="cpu")   # PPO or RecurrentPPO (`--lstm`)
        results["ppo_sampled"] = run_episodes(env, ModelPolicy(lambda: model, deterministic=False), args.episodes, "ppo_sampled", log)
        results["ppo_deterministic"] = run_episodes(env, ModelPolicy(lambda: model, deterministic=True), args.episodes, "ppo_det", log)
        if not args.skip_baselines:
            results["random"] = run_episodes(env, lambda e, o: int(e.action_space.sample()), args.episodes, "random", log)
            results["scripted_playerbot"] = run_episodes(env, None, args.episodes, "scripted", log)
    finally:
        env.close()
        log("game closed and confirmed: " + str(bool(launcher.stop() and not running() and not port_open(args.port))))

    out = Path(str(args.model) + "_eval.json")
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    write_table(results, out.with_suffix(".md"))


def write_table(results: dict[str, list[dict]], path: Path) -> None:
    """Prints the Markdown table of the evaluation (one row per policy) and writes it to `path`."""
    lines = ["| policy | episodes | tasks done (mean ± s.e.) | max | median | episodes with 0 / 1 / 2 / 3 / 4+ tasks | task progress | first task (median step) |", "|---|---|---|---|---|---|---|---|"]
    for name, rs in results.items():
        t = np.array([r["tasks_done"] for r in rs], float)
        p = np.array([r["progress"] for r in rs], float)
        first = [r["first_task_step"] for r in rs if r.get("first_task_step", -1) >= 0]
        dist = " / ".join(str(int((t == k).sum()) if k < 4 else int((t >= 4).sum())) for k in range(5))
        lines.append(f"| {name} | {len(rs)} | {t.mean():.2f} ± {t.std(ddof=1) / np.sqrt(len(t)):.2f} | {int(t.max())} | {float(np.median(t)):g} | {dist} | {p.mean():.2f} | {int(np.median(first)) if first else '-'} |")
    print("\n".join(lines))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
