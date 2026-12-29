"""Runs bot-only matches and summarises the metrics: compare difficulty levels or your own bots.

Without --port it uses the fake mod (fast, no game; there `player` bots stand still, because it has no map, so the default is `rule`). With --port it plays in the real game (needs the game at the menu and the map geometry so the bots can walk).
Usage: uv run python scripts/run_matches.py --crew player:normal --impostor player:hard --episodes 20 --port 7777 [--map Skeld] [--out measurements/evaluation/episodes.jsonl]
"""

import argparse

from amongus_rl import amongus_v1
from amongus_rl.assist import AssistConfig
from amongus_rl.evaluation import evaluate
from amongus_rl.mapgeo import MapGeometry
from amongus_rl.metrics import MetricsLogger


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crew", default=None, help="default: player:normal on the real game, rule on the fake mod")
    ap.add_argument("--impostor", default=None, help="the same")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--players", type=int, default=7)
    ap.add_argument("--impostors", type=int, default=1)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--map", default="Skeld")
    ap.add_argument("--time-scale", type=float, default=5.0)
    ap.add_argument("--out", default=None, help="JSON Lines with one record per episode")
    args = ap.parse_args()
    default = "rule" if args.port is None else "player:normal"
    args.crew, args.impostor = args.crew or default, args.impostor or default
    sink = MetricsLogger(args.out) if args.out else None
    if args.port is None:
        geo = None
        make = lambda: amongus_v1.parallel_env(num_players=args.players, num_impostors=args.impostors, max_cycles=args.steps, metrics_sink=sink)  # noqa: E731
    else:
        geo = MapGeometry.load(args.map)
        make = lambda: amongus_v1.parallel_env(num_players=args.players, num_impostors=args.impostors, max_cycles=args.steps, mod_address=("127.0.0.1", args.port), auto_start=True,  # noqa: E731
                                               map_name=args.map, assist=AssistConfig.from_yaml("config/assist_tasks.yaml", "assisted"), metrics_sink=sink,
                                               mod_config={"time_scale": args.time_scale, "disable_game_end": False})
    out = evaluate(make, args.crew, args.impostor, args.episodes, args.seed, geo)
    s = out["summary"]
    print(f"league: {out['league']} | crew {args.crew} x impostor {args.impostor} | {s['episodes']} episodes, {s.get('steps_mean', 0):.0f} steps on average, winners {s.get('winners')}")
    for role, r in s.get("by_role", {}).items():
        print(f"  {role:9} win {r['win_rate'] * 100:5.1f}%  return {r['return_mean']:+.2f}  tasks {r['tasks_frac_mean'] if r['tasks_frac_mean'] is not None else '-'}  invalid {r['invalid_actions_mean']:.1f}")


if __name__ == "__main__":
    main()
