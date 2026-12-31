"""Draws the task lists of the evaluations, once, with the game's own draw, and saves them in `examples/eval_tasks.json` (used by `--eval-tasks fixed`).

  uv run python examples/draw_eval_tasks.py --lists 10

Each list is what the game gave a crewmate in one match. The numbers (`type_id`) are the tasks' places in the map's own list, so they belong to one version of the game: draw again
after an update of the game that changes them (the evaluation stops if the game answers with other tasks). Results obtained with different files cannot be compared.
The game draws the panels of Fix Wiring again in every match: the `room` in the file is only where they were in the match of the draw.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crew_task_env import AGENT, EVAL_TASKS, CrewTaskEnv  # noqa: E402

from amongus_rl.launcher import GameLauncher, port_open  # noqa: E402


def draw(env: CrewTaskEnv, n: int) -> list[list[dict]]:
    """The agent's tasks in `n` new matches, as the game drew them."""
    lists = []
    for k in range(n):
        env.reset(seed=k)
        lists.append([{"type_id": int(t["type_id"]), "type": t["type"], "room": t["room"]} for t in env.inner.env.lab.tasks(AGENT, max_age=0) if t.get("type_id", -1) >= 0])
        env.step(0)   # a match nobody has played yet is reused by the next `reset`: one step makes it start, and draw, another
        print(f"list {k + 1}/{n}: " + ", ".join(f"{t['type']} ({t['room']})" for t in lists[-1]), flush=True)
    return lists


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lists", type=int, default=10)
    ap.add_argument("--port", type=int, default=7777)
    ap.add_argument("--out", type=Path, default=EVAL_TASKS)
    args = ap.parse_args()
    launcher = None if port_open(args.port) else GameLauncher("headless", port=args.port)   # a game that is already open is used and left open
    try:
        if launcher:
            launcher.start()
        env = CrewTaskEnv(args.port, settle=1.0)
        try:
            data = {"map": "Skeld", "game_version": env.inner.env.versions().get("game_version"), "lists": draw(env, args.lists)}
        finally:
            env.close()
    finally:
        if launcher:
            launcher.stop()
    args.out.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
