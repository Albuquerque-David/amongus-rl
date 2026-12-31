"""A match in the real game where ALL the players are `PlayerBot`s: they walk the map using the geometry, do the tasks (the dummies by the table's time),
and the impostor pretends to work and kills. Shows the task progress and, at the end, who won.

Prerequisites: game at the main menu and the map geometry generated (`scripts/extract_map_geometry.py`, which saves it in `measurements/maps/`).
Usage: uv run python scripts/npc_match.py --port 7777 [--level normal] [--players 7] [--steps 4000] [--time-scale 5] [--render human] [--assist config/assist_tasks.yaml]
"""

import argparse
import time

import numpy as np

from amongus_rl import amongus_v1
from amongus_rl.assist import AssistConfig
from amongus_rl.client import ModClient
from amongus_rl.director import MatchDirector
from amongus_rl.mapgeo import MapGeometry
from amongus_rl.playerbot import LEVELS, PlayerBot


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7777)
    ap.add_argument("--map", default="Skeld")
    ap.add_argument("--level", choices=list(LEVELS), default="normal", help="the bots' level")
    ap.add_argument("--players", type=int, default=7)
    ap.add_argument("--impostors", type=int, default=1)
    ap.add_argument("--steps", type=int, default=4000, help="environment steps (6 per second of game time)")
    ap.add_argument("--time-scale", type=float, default=5.0)
    ap.add_argument("--render", choices=["none", "human"], default="none", help="human: map window (pygame)")
    ap.add_argument("--assist", default="config/assist_tasks.yaml", help="YAML with the task times (they apply to the local player and to the dummies)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--peaceful", action="store_true", help="the impostor neither kills nor sabotages (so the crew can win by tasks)")
    args = ap.parse_args()

    geo = MapGeometry.load(args.map)
    # Starts from a new match: the environment's director is idempotent and would reuse a match that was already running.
    c = ModClient(args.host, args.port)
    c.hello()
    MatchDirector(c).fresh()
    c.close()
    env = amongus_v1.parallel_env(
        num_players=args.players, num_impostors=args.impostors, mod_address=(args.host, args.port), auto_start=True, map_name=args.map,
        assist=AssistConfig.from_yaml(args.assist, "assisted"), max_cycles=args.steps,
        mod_config={"time_scale": args.time_scale, "disable_game_end": False},
        render_mode=None if args.render == "none" else "human",
    )
    obs, infos = env.reset(seed=args.seed)
    bots = {a: PlayerBot(env.layout, seed=args.seed * 100 + i, skill=args.level, index=i, kills=not args.peaceful, sabotages=not args.peaceful) for i, a in enumerate(env.possible_agents)}
    for bot in bots.values():
        bot.bind(geometry=geo, map_size=env.map_size)
    roles = {p["id"]: p["role"] for p in env._state["players"]}
    print(f"match started: {args.players} players, impostor(s): {[a for a, r in roles.items() if r == 'impostor']}; map_size {env.map_size:.1f}")
    t0 = time.time()
    last = {}
    step = 0
    while env.agents:
        acts = {a: bots[a].act(obs[a], infos.get(a)) for a in env.agents}
        obs, _, _, _, infos = env.step(acts)
        step += 1
        if step % 300 == 0 or not env.agents:
            players = env._state["players"]
            done = {p["id"][-1]: f"{p['tasks_done']}/{p['tasks_total']}" for p in players}
            moved = {k: round(float(np.hypot(*(np.array(p["pos"]) - np.array(last.get(p["id"], p["pos"]))))), 1) for k, p in zip(done, players)}
            last = {p["id"]: p["pos"] for p in players}
            alive = sum(1 for p in players if p["alive"])
            labels = {a[-1]: bots[a].status() for a in env.possible_agents}
            print(f"step {step:5d} ({time.time() - t0:4.0f}s real) phase {env._state['phase']:8} alive {alive}/{len(players)} tasks {done} moved(300 steps) {moved} | {labels}", flush=True)
    s = env._state
    print(f"\nend at step {step}: phase {s['phase']}, winner {s.get('winner')} ({s.get('end_reason')})")
    for p in s["players"]:
        print(f"  {p['id']}: {p['role']:8} alive={p['alive']} tasks {p['tasks_done']}/{p['tasks_total']}")
    env.close()


if __name__ == "__main__":
    main()
