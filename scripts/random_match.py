"""Plays a match from start to finish with random agents, through the PettingZoo environment.

Usage:
  uv run python scripts/random_match.py                      # fake mod, no window
  uv run python scripts/random_match.py --render human       # pygame window
  uv run python scripts/random_match.py --record matches/   # records JSON Lines
  uv run python scripts/random_match.py --port 7777          # real mod (game open)
"""

import argparse

from amongus_rl import amongus_v1
from amongus_rl.bots import RandomBot


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=None, help="real mod port; without it the fake mod is used")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--players", type=int, default=4)
    ap.add_argument("--impostors", type=int, default=1)
    ap.add_argument("--max-cycles", type=int, default=2000)
    ap.add_argument("--render", choices=["human", "rgb_array"], default=None)
    ap.add_argument("--view-agent", default=None, help="e.g. player_0 (shows only that player's view)")
    ap.add_argument("--record", default=None, help="folder to record the match in")
    args = ap.parse_args()

    env = amongus_v1.parallel_env(
        num_players=args.players,
        num_impostors=args.impostors,
        max_cycles=args.max_cycles,
        mod_address=(args.host, args.port) if args.port else None,
        map_view=False,  # no map geometry (with the real game it would need map_name); the fake mod does not need it
        render_mode=args.render,
        view_agent=args.view_agent,
        record_dir=args.record,
    )
    try:
        obs, _ = env.reset(seed=args.seed)
        bots = {a: RandomBot(env.layout, seed=args.seed + i) for i, a in enumerate(env.agents)}
        info: dict = {}
        steps = 0
        while env.agents:
            actions = {a: bots[a].act(obs[a]) for a in env.agents}
            obs, rew, term, trunc, info = env.step(actions)
            env.render()
            steps += 1
        winner = next(iter(info.values())).get("winner") if info else None
        print(f"end after {steps} steps: winner = {winner or 'nobody (truncated)'}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
