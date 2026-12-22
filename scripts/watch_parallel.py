"""Watch the trained PPO agent play in SEVERAL copies of the real game at once, each in its own small window on your screen (a 2x2 grid with `wmctrl`, if it is installed).

  uv run --extra train python scripts/watch_parallel.py --model measurements/training/ppo/ppo_final --preset poc --copies 4

Needs an unlocked X11 screen (DISPLAY). It is NOT a training run: the saved policy plays and nothing is learned. The windows are closed at the end.
For local/private use only (see the documentation, "Responsible use").
"""

import argparse
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples"))   # the PPO example (crew_task_env, train_ppo)

ENV_OPTIONS = {"hint", "no_close", "task_use_only"}   # what `--preset` sets here: the environment options of the training preset
FIRST_PORT = 7777   # copy i listens on FIRST_PORT + i


def windows() -> dict[str, str]:
    """Open windows by id (`wmctrl -l`), or {} if wmctrl is not installed."""
    if shutil.which("wmctrl") is None:
        return {}
    out = subprocess.run(["wmctrl", "-l"], capture_output=True, text=True).stdout
    return {line.split()[0]: line.split(None, 3)[3] if len(line.split(None, 3)) > 3 else "" for line in out.splitlines() if line.strip()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a file saved by examples/train_ppo.py (PPO or, with `--lstm`, RecurrentPPO; without .zip)")
    ap.add_argument("--copies", type=int, default=4, help="copies of the game, each in its own small window")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--steps", type=int, default=600, help="steps per episode")
    ap.add_argument("--seed", type=int, default=1000, help="seed of the first copy's first episode (copy i, episode e: seed + 10 * e + i)")
    ap.add_argument("--pace", type=float, default=0.0, help="extra pause (s) after every step, to make it easier to watch")
    ap.add_argument("--origin", default="40,40", help="x,y of the top-left window on the screen")
    ap.add_argument("--preset", choices=["none", "poc", "nohint"], default="none", help="the environment options of train_ppo.py's preset (hint, compact actions, task-use-only)")
    ap.add_argument("--deterministic", action="store_true", help="the most likely action instead of sampling from the policy")
    ap.add_argument("--hint", choices=["none", "path"], default="none", help="must match the training (`--preset poc` sets `path`)")
    ap.add_argument("--no-close", action="store_true")
    ap.add_argument("--ship-view", choices=["centered", "fixed"], default=None, help="must match the training (`--ship-view` of train_ppo.py)")
    ap.add_argument("--task-use-only", action="store_true")
    pre, _ = ap.parse_known_args()
    if pre.preset in ("poc", "nohint"):
        from train_ppo import PRESETS

        ap.set_defaults(**{k: v for k, v in PRESETS[pre.preset].items() if k in ENV_OPTIONS})
    args = ap.parse_args()

    from crew_task_env import CrewTaskEnv, load_model

    from amongus_rl.launcher import GameLauncher, kill_game, port_open, running

    n = args.copies
    ox, oy = (int(v) for v in args.origin.split(","))
    launchers, envs = [], []
    try:
        for i in range(n):
            before = set(windows())
            lau = GameLauncher("small", port=FIRST_PORT + i, instance=i + 1)
            launchers.append(lau)
            lau.start()
            time.sleep(2.0)
            new = [w for w in windows() if w not in before]
            for w in new:   # tile: 2 columns, the window frame needs some room around the 640x360 game area
                subprocess.run(["wmctrl", "-i", "-r", w, "-e", f"0,{ox + (i % 2) * 670},{oy + (i // 2) * 430},640,360"], check=False)
            print(f"game {i + 1}/{n} open", flush=True)
        model = load_model(args.model, device="cpu")
        envs = [CrewTaskEnv(FIRST_PORT + i, args.steps, time_scale=8.0, ticks=5, hint=args.hint, settle=0.5, no_close=args.no_close, task_use_only=args.task_use_only, ship_view=args.ship_view) for i in range(n)]
        with ThreadPoolExecutor(n) as pool:
            for ep in range(args.episodes):
                obs = list(pool.map(lambda i: envs[i].reset(seed=args.seed + 10 * ep + i)[0], range(n)))
                done, tasks = [False] * n, [0] * n
                memory, start = None, np.ones(n, dtype=bool)   # a recurrent policy's memory (LSTM state), cleared at the start of each episode; a plain PPO ignores it
                print(f"episode {ep + 1}/{args.episodes} started", flush=True)

                def step_one(i, action):
                    """Steps copy i (in a thread of the pool: the copies play at the same time), unless its episode is over."""
                    if done[i]:
                        return
                    o, _, term, trunc, info = envs[i].step(int(action))
                    obs[i] = o
                    tasks[i] = info.get("tasks_done", tasks[i])
                    done[i] = bool(term or trunc)

                for _ in range(args.steps):
                    actions, memory = model.predict(np.stack(obs), state=memory, episode_start=start, deterministic=args.deterministic)
                    start = np.zeros(n, dtype=bool)
                    list(pool.map(lambda i: step_one(i, actions[i]), range(n)))
                    if args.pace:
                        time.sleep(args.pace)
                    if all(done):
                        break
                print(f"episode {ep + 1}: tasks done per game {tasks}", flush=True)
    finally:
        for e in envs:
            try:
                e.close()
            except Exception:  # noqa: BLE001
                pass
        for lau in launchers:
            lau.stop()
        kill_game()
        print("games closed and confirmed:", not running() and not any(port_open(FIRST_PORT + i) for i in range(n)))


if __name__ == "__main__":
    main()
