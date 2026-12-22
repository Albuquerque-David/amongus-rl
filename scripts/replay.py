"""Replays a recorded match (JSON Lines) in the simplified visualisation.

Usage: uv run python scripts/replay.py matches/match_00001_seed123.jsonl [--view-agent player_0] [--fps 20]
"""

import argparse

from amongus_rl.recorder import read_match
from amongus_rl.viz import Renderer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--view-agent", default=None)
    ap.add_argument("--vision-radius", type=float, default=8.0)
    ap.add_argument("--map-size", type=float, default=None)
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()

    header, states = read_match(args.path)
    map_size = args.map_size or float(header.get("mod", {}).get("map_size", 20.0))
    r = Renderer(map_size, args.vision_radius, mode="human", fps=args.fps)
    try:
        for state in states:
            r.draw(state, args.view_agent)
            for event in r.pg.event.get():
                if event.type == r.pg.QUIT:
                    return
    finally:
        r.close()


if __name__ == "__main__":
    main()
