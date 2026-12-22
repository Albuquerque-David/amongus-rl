#!/usr/bin/env bash
# Closes Among Us (if open), installs the mod, opens the game through Steam and waits for the main menu with the mod answering.
# Usage: scripts/restart_game.sh [--no-install] [--no-launch] [--port 7777] [--timeout 240]
#   --no-install  does not rebuild/copy the DLL        --no-launch  only closes (and installs), does not open
# Variables: AMONGUS_DIR (game folder, default: Steam on Linux), AMONGUS_APPID (default 945360).
# WARNING: opens a window, plays sound and takes focus. Only run it when you are free to use the game (or tell whoever uses the computer).
# For local/private use only: this does not touch the Steam client, only the game process.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APPID="${AMONGUS_APPID:-945360}"
PORT=7777
TIMEOUT=240
INSTALL=1
LAUNCH=1
while [ $# -gt 0 ]; do
  case "$1" in
    --no-install) INSTALL=0 ;;
    --no-launch) LAUNCH=0 ;;
    --port) PORT="$2"; shift ;;
    --timeout) TIMEOUT="$2"; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

running() { pgrep -x 'Among Us.exe' >/dev/null 2>&1; }  # by process name (not by command line: `-f` would match any command that mentions the game)

if running; then
  echo "[game] closing Among Us..."
  pkill -TERM -x 'Among Us.exe' || true
  for _ in $(seq 1 30); do running || break; sleep 1; done
  if running; then
    echo "[game] did not close within 30 s; forcing (SIGKILL)." >&2
    pkill -KILL -x 'Among Us.exe' || true
    sleep 2
  fi
fi
echo "[game] closed."

if [ "$INSTALL" = 1 ]; then
  log="$(mktemp)"
  if ! "$ROOT/scripts/install_mod.sh" >"$log" 2>&1; then
    grep -E " error |error:" "$log" >&2 || tail -20 "$log" >&2
    rm -f "$log"
    echo "the mod did not build or install: the game was not opened" >&2
    exit 1
  fi
  grep -E "Build succeeded|Installed" "$log" || true
  rm -f "$log"
fi

if [ "$LAUNCH" = 1 ]; then
  echo "[game] opening through Steam (appid $APPID)..."
  (steam "steam://rungameid/$APPID" >/dev/null 2>&1 &)
  (cd "$ROOT" && uv run python scripts/wait_for_mod.py --port "$PORT" --timeout "$TIMEOUT")
  sleep 3  # let the menu settle
fi
