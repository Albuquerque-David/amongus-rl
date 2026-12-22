"""Waits for the mod to answer and the game to reach the main menu (used by scripts/restart_game.sh).

Usage: uv run python scripts/wait_for_mod.py [--port 7777] [--timeout 240]
Exits with 0 when the main menu is ready; 1 on timeout.
"""

import argparse
import sys
import time

from amongus_rl.client import ModClient, ModError


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7777)
    ap.add_argument("--timeout", type=float, default=240.0)
    args = ap.parse_args()

    deadline = time.time() + args.timeout
    last = ""
    while time.time() < deadline:
        try:
            client = ModClient(args.host, args.port, timeout=5.0)
            try:
                client.hello()
                dump = client.admin("ui_dump")
            finally:
                client.close()
            if dump.get("phase") == "menu" and dump.get("main_menu") and not dump.get("loading_overlay"):
                print("mod answering and main menu ready")
                return
            last = f"the mod answered, but the game is not at a ready menu yet (phase {dump.get('phase')}, main_menu={dump.get('main_menu')}, Loading screen={dump.get('loading_overlay')})"
        except (OSError, ModError) as exc:
            last = f"waiting for the mod ({exc.__class__.__name__})"
        time.sleep(2.0)
    print(f"timed out: {last}", file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
