"""Evaluates a saved PPO policy at the NORMAL start of the game, next to a random policy and the scripted PlayerBot, all under the same conditions.

  uv run --extra train python examples/eval_ppo.py --model measurements/training/ppo/ppo_final --episodes 20 --envs 4

The environment options come from the `run_config.json` that `train_ppo.py` leaves next to the model; a flag that contradicts it is refused. A model with no such file needs the
options of its training (`--preset`, or the single flags). The real game has no seed: two episodes are never the same match. With `--eval-tasks fixed` every policy at least gets the
same task lists. Writes `<model>_eval.json` (options, versions and every episode) and `<model>_eval.md` (the table, also printed), and closes the games.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # the example's other modules (crew_task_env, train_ppo), wherever it is run from

import run_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a file saved by train_ppo.py (PPO or, with `--lstm`, RecurrentPPO; without .zip)")
    ap.add_argument("--episodes", type=int, default=20, help="episodes per policy")
    ap.add_argument("--envs", type=int, default=1, help="copies of the game to play on at once")
    ap.add_argument("--eval-tasks", choices=["game", "fixed"], default="game", help="`game` = the game's own draw; `fixed` = the lists of examples/eval_tasks.json, the same for every policy (lab shortcut `set_tasks`)")
    ap.add_argument("--skip-baselines", action="store_true", help="only the trained policy (the baselines take as long as it does)")
    ap.add_argument("--port", type=int, default=7777)
    run_config.add_env_flags(ap)
    args = ap.parse_args()
    options, config = run_config.resolve(args.model, args)

    from crew_task_env import ModelPolicy, load_eval_tasks, load_model, run_episodes
    from eval_stats import evaluation_table
    from train_ppo import Games, random_policy

    def log(msg: str) -> None:
        print(time.strftime("%H:%M:%S"), msg, flush=True)

    tasks = load_eval_tasks() if args.eval_tasks == "fixed" else None
    model = load_model(args.model, device="cpu")   # PPO or RecurrentPPO (`--lstm`)
    policies = {"trained": ModelPolicy(lambda: model, deterministic=True), "trained_sampled": ModelPolicy(lambda: model, deterministic=False)}
    if not args.skip_baselines:
        policies.update(random=random_policy, scripted=None)
    results: dict[str, list[dict]] = {}
    games = Games(argparse.Namespace(**options, envs=args.envs, port=args.port), log)
    try:
        env = games.open_env()
        if env.observation_space != model.observation_space or env.action_space != model.action_space:
            raise SystemExit(f"the options do not match the model: it has {model.observation_space.shape} -> {model.action_space}, the environment {env.observation_space.shape} -> {env.action_space}")
        versions, warnings = run_config.versions(env), run_config.version_warnings(config, env)
        for w in warnings:
            log(f"WARNING: {w}")
        games.make_venv(env)
        for label, policy in policies.items():
            results[label] = run_episodes(games.copies(), policy, args.episodes, label, log, tasks)
    finally:
        games.close()

    out = Path(f"{str(args.model).removesuffix('.zip')}_eval.json")
    out.write_text(json.dumps({"env": options, "eval_tasks": args.eval_tasks, "versions": versions, "warnings": warnings, "results": results}, indent=1), encoding="utf-8")
    table = "\n".join(evaluation_table(results))
    print(table)
    out.with_suffix(".md").write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
