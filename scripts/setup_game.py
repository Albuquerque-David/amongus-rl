"""Sets up the real game for the environment in one command: BepInEx, its first start, the mod and the map geometry.

Usage: uv run python scripts/setup_game.py [game-folder] [--bepinex-zip FILE] [--skip-map] [--port 7777]

The game folder defaults to $AMONGUS_DIR, else Steam's `steamapps/common/Among Us`. Each step is skipped when it is already done, so the script can be run again:
  1. BepInEx 6 IL2CPP (Windows x64, build 6.0.0-be.793): downloaded from builds.bepinex.dev (or `--bepinex-zip`), checked against its SHA-256 and extracted into
     the game folder. An existing BepInEx is left as it is.
  2. BepInEx's first start: the game opens without a window, BepInEx generates `BepInEx/interop/` (a few minutes) and the game is closed.
  3. The mod: built and copied to `BepInEx/plugins/` (`scripts/install_mod.sh`).
  4. The map geometry: the game opens without a window, The Skeld is extracted into `measurements/maps/skeld.npz` and the game is closed (`--skip-map` skips it).

Linux with Steam and Proton only; it needs the .NET SDK 8 and Xvfb. Run it from the repository root, with the game closed. It does not change Steam's launch
options: they are only needed to open the game from Steam (the `window` mode). See the documentation, Getting started > Game setup.
"""

import argparse
import hashlib
import io
import os
import pathlib
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

from amongus_rl.launcher import GameLauncher, game_dir, running
from amongus_rl.mapgeo import maps_dir

ROOT = pathlib.Path(__file__).resolve().parents[1]
BEPINEX_URL = "https://builds.bepinex.dev/projects/bepinex_be/793/BepInEx-Unity.IL2CPP-win-x64-6.0.0-be.793%2Bdbc82f0.zip"
BEPINEX_SHA256 = "5b63d7d0e92a2448ccd13b738ff95ff1cc1026c6d718555d4df8e6c824953ac4"


def step(n: int, text: str) -> None:
    print(f"\n[{n}/4] {text}", flush=True)


def install_bepinex(game: pathlib.Path, zip_file: str | None) -> None:
    step(1, "BepInEx")
    if (game / "BepInEx" / "core").is_dir():
        print("already installed: left as it is")
        return
    if zip_file:
        data = pathlib.Path(zip_file).expanduser().read_bytes()
    else:
        print("downloading", BEPINEX_URL)
        req = urllib.request.Request(BEPINEX_URL, headers={"User-Agent": "amongus-rl-setup"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != BEPINEX_SHA256:
        sys.exit(f"the BepInEx zip's SHA-256 is {digest}, expected {BEPINEX_SHA256}: not the pinned build 6.0.0-be.793 (Windows x64); nothing was extracted")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():   # only plain relative paths inside the game folder
            if name.startswith(("/", "\\")) or ":" in name or ".." in pathlib.PurePosixPath(name.replace("\\", "/")).parts:
                sys.exit(f"unexpected path in the BepInEx zip: {name!r}; nothing was extracted")
        z.extractall(game)
    print(f"extracted {len(z.namelist())} files into the game folder")


def first_start(game: pathlib.Path, timeout: float) -> None:
    step(2, "BepInEx's first start (generates BepInEx/interop/)")
    interop = game / "BepInEx" / "interop" / "Assembly-CSharp.dll"
    if interop.exists():
        print("already done")
        return
    log = game / "BepInEx" / "LogOutput.log"
    t0 = time.time()
    launcher = GameLauncher("headless")
    try:
        launcher.start(wait_for_mod=False)
        print("the game is open without a window; waiting for BepInEx (this takes a few minutes)", flush=True)
        while time.time() - t0 < timeout:
            fresh = log.exists() and log.stat().st_mtime >= t0
            if interop.exists() and fresh and "Chainloader startup complete" in log.read_text(errors="replace"):
                print(f"done in {time.time() - t0:.0f} s")
                return
            time.sleep(5)
        sys.exit(f"BepInEx did not finish within {timeout:.0f} s: see {log}")
    finally:
        print("game closed:", launcher.stop())


def install_mod(game: pathlib.Path) -> None:
    step(3, "the mod")
    subprocess.run([str(ROOT / "scripts" / "install_mod.sh"), str(game)], check=True)


def extract_map(port: int, skip: bool) -> None:
    step(4, "the map geometry of The Skeld")
    target = maps_dir() / "skeld.npz"
    if skip:
        print("skipped (--skip-map)")
        return
    if target.exists():
        print(f"already there: {target} (delete it to extract it again)")
        return
    with GameLauncher("headless", port=port):
        subprocess.run([sys.executable, str(ROOT / "scripts" / "extract_map_geometry.py"), "--port", str(port)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game", nargs="?", default=None, help="the game folder (default: $AMONGUS_DIR, else Steam's)")
    ap.add_argument("--bepinex-zip", default=None, help="use this BepInEx zip instead of downloading it (it must be the pinned build)")
    ap.add_argument("--skip-map", action="store_true", help="do not extract the map geometry")
    ap.add_argument("--port", type=int, default=7777, help="the mod's port while extracting the map")
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds to wait for BepInEx's first start")
    args = ap.parse_args()
    if sys.platform != "linux":
        sys.exit("this script supports Linux with Steam and Proton only")
    if args.game:
        os.environ["AMONGUS_DIR"] = str(pathlib.Path(args.game).expanduser().resolve())   # the launcher reads it too
    game = game_dir()
    if not (game / "Among Us.exe").exists():
        sys.exit(f"could not find the game in {game}: install it with Steam, or pass its folder (or set AMONGUS_DIR)")
    missing = [tool for tool in ("dotnet", "Xvfb") if shutil.which(tool) is None]
    if missing:
        sys.exit(f"missing: {', '.join(missing)} (the .NET SDK 8 builds the mod; Xvfb runs the game without a window)")
    if running():
        sys.exit("the game is open: close it first")
    print("game folder:", game)
    install_bepinex(game, args.bepinex_zip)
    first_start(game, args.timeout)
    install_mod(game)
    extract_map(args.port, args.skip_map)
    print("\nDone. Next: a first match (see the documentation, Getting started > Game setup).")


if __name__ == "__main__":
    main()
