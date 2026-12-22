"""Opens or closes the game in an execution mode and waits for the mod to answer at the main menu.

  uv run python scripts/launch_game.py window      # normal window (through Steam)
  uv run python scripts/launch_game.py small       # small 640x360 window (needs an unlocked screen)
  uv run python scripts/launch_game.py headless    # no graphics at all (-batchmode -nographics; starts its own Xvfb)
  uv run python scripts/launch_game.py offscreen   # no window, with the GPU (-batchmode; `pixels` works; starts its own Xvfb)
  uv run python scripts/launch_game.py --stop      # closes the game and checks it (process and port)

For local/private use only. Prints how the game is running (`hello.graphics`).
"""

import argparse
import json
import sys

from amongus_rl.launcher import MODES, GameLauncher, LauncherError, kill_game, port_open, running


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", choices=MODES)
    ap.add_argument("--port", type=int, default=7777)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--stop", action="store_true", help="close the game and check it")
    args = ap.parse_args()
    if args.stop or not args.mode:
        ok = kill_game() and not port_open(args.port)
        print("game closed and confirmed (no process, port free)" if ok else f"STILL OPEN: process={running()} port={port_open(args.port)}")
        raise SystemExit(0 if ok else 1)
    launcher = GameLauncher(args.mode, port=args.port)
    try:
        hello = launcher.start(timeout=args.timeout)
    except LauncherError as exc:
        print(f"failed: {exc}", file=sys.stderr)
        launcher.stop()
        raise SystemExit(1)
    print(f"game open in {args.mode} mode: {json.dumps({k: v for k, v in (hello.get('graphics') or {}).items() if k != 'args'})}")
    if args.mode in ("headless", "offscreen"):
        print("(this mode's Xvfb stays up until `--stop`)")


if __name__ == "__main__":
    main()
