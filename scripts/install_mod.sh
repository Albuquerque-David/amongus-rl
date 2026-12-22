#!/usr/bin/env bash
# Builds the mod and copies the DLL to BepInEx/plugins/ in the game folder.
# Usage: scripts/install_mod.sh [game-folder]
#   or set AMONGUS_DIR. Default: the Steam install on Linux (~/.local/share/Steam).
set -euo pipefail

GAME_DIR="${1:-${AMONGUS_DIR:-$HOME/.local/share/Steam/steamapps/common/Among Us}}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [ ! -d "$GAME_DIR/BepInEx/interop" ]; then
  echo "Could not find $GAME_DIR/BepInEx/interop." >&2
  echo "Install BepInEx 6 IL2CPP (Windows x64) in the game and open it once (see the documentation, Getting started > Game setup)." >&2
  exit 1
fi

dotnet build "$ROOT/mod/AmongUsRL" -c Release -p:AmongUsDir="$GAME_DIR"
mkdir -p "$GAME_DIR/BepInEx/plugins"
cp "$ROOT/mod/AmongUsRL/bin/Release/net6.0/AmongUsRL.dll" "$GAME_DIR/BepInEx/plugins/"
echo "Installed to $GAME_DIR/BepInEx/plugins/AmongUsRL.dll"
