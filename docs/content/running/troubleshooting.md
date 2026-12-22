# Troubleshooting

Common problems with the real game, the message you see, and the fix. Messages are those of the launcher (`LauncherError`), the environment, the match director
(`DirectorError`) and the mod. When the cause is unclear, read `BepInEx/LogOutput.log` in the game folder: every line of the mod is there.

## Installing and loading the mod

| Symptom | Fix |
|---|---|
| `install_mod.sh`: `Could not find .../BepInEx/interop.` | BepInEx is missing or the game never started with it. Install BepInEx 6 IL2CPP (Windows x64), set the Steam launch option and start the game once ([Game setup](../getting-started/real-game.md#1-install-bepinex)) |
| No "MOD" stamp in the upper-right corner, no `loaded, port 7777` line in `BepInEx/LogOutput.log` | The mod is not loaded. Check the launch option `WINEDLLOVERRIDES="winhttp=n,b" %command%`, that BepInEx is the IL2CPP Windows x64 build, that `AmongUsRL.dll` is in `BepInEx/plugins/`, and that the game is v19s |
| `ModError: incompatible protocol: mod=... python=...` | The installed mod and the Python package come from different versions. Rebuild and reinstall the mod (`scripts/install_mod.sh`) and restart the game |
| `RuntimeError: the mod does not offer [...] (observation features)` | Same: an older mod. Rebuild, reinstall, restart the game |

## Opening the game

| Symptom | Fix |
|---|---|
| `could not find the Steam folder (set STEAM_DIR)` | Set `STEAM_DIR` to your Steam folder |
| `could not find Proton (set AMONGUS_PROTON to its folder)` | Install **Proton - Experimental** in Steam, or set `AMONGUS_PROTON` to a Proton folder that contains the `proton` script |
| `` the `steam` command is not on the PATH `` | `window` mode opens the game through the `steam` command: install Steam or put it on the `PATH`, or use another mode |
| `` LauncherError: the X display :N (`display=`/DISPLAY_HEADLESS) is not running `` | The launcher was given an X server (`display=`, `DISPLAY_HEADLESS`, or another copy's `display`) that has been closed. Start it again, or leave `display` unset so the launcher opens its own `Xvfb` |
| `` the headless mode needs `Xvfb` ... `` | Install the `xvfb` package (also needed by `offscreen`). `could not find a free display number for Xvfb` or `Xvfb did not start`: set `DISPLAY_HEADLESS` to an X server you already run |
| `` the `small` mode opens a window and needs a DISPLAY (unlocked screen) `` | Run it from a desktop session, or use `offscreen` or `headless` |
| `the game closed by itself (code ...)` or `timed out: ...` in `window` or `small` | A locked or blank screen keeps the game from starting in these modes. Unlock the screen, or use `offscreen` or `headless` |
| `timed out: the mod answered, but the game is not on a ready menu yet` | The game is still loading or sits in a room. Raise the timeout (`--timeout`, `start(timeout=...)`), or return the game to the main menu |
| `timed out` in `window` mode with `port` other than 7777 | A game opened by Steam always listens on 7777. Use 7777, or a mode the launcher starts itself (`small`, `offscreen`, `headless`) |
| `the game opened but is not in a no-graphics mode` | Another game answered on that port (for example one opened from Steam). Close it with `uv run python scripts/launch_game.py --stop` and start again |
| `the game is already open (use restart=True to close it first)` | You passed `restart=False`. Close the game first, or keep the default |
| The game keeps running, or the port stays busy, after a script crashed | `uv run python scripts/launch_game.py --stop` closes every copy and checks that the process and the port are gone |
| The normal game window is 640x360 after using `small` or `offscreen` | The game was closed outside the launcher. `uv run python scripts/launch_game.py --stop` restores the saved size; if the saved copy is gone (it lives in the system's temporary folder), change the resolution in the game's settings |

## Connecting and starting matches

| Symptom | Fix |
|---|---|
| `ConnectionRefusedError` on `reset()` | Nothing listens on the port: the game is closed, the mod did not load, or `mod_address` has the wrong port |
| A request hangs, then `TimeoutError`, while the game is open | The mod serves one Python connection at a time. Close the other program connected to the same port (another environment, a script) |
| `ModError: blocked: ...`, and the lower-left corner shows `LOCKED: ...` | The mod's safety lock: see the next table |
| `RuntimeError: the mod has N players, but the environment expects M` | With `auto_start=False` a running match must have exactly `num_players` players. Use `auto_start=True`, or start a match of the right size |
| `DirectorError: the match has N players, expected M` | A match of another size is running and the automatic start reuses running matches. Return the game to the main menu (or restart it) and reset again |
| `DirectorError: the open match is Practice (FreePlay), not a Local room` | Return the game to the main menu; the environment creates a Local room itself |
| `DirectorError: timed out waiting for ...`, or `the game's Loading screen did not go away in time` | Starting a room failed twice (the director retries once). Restart the game (`scripts/restart_game.sh --no-install`, or `GameLauncher.start()`). Make sure no other program uses UDP port 22023, which the Local room needs (a local game server, or another copy of the game started without the launcher). If it says `last phase='menu'` every time, the game may be refusing to host because the account has ban points for leaving matches (see the next row) |
| Ban points for leaving matches pile up | Check that `IgnoreBanOnLocalServer = true` (the default, under `[Safety]`) in `BepInEx/config/dev.amongus-rl.mod.cfg`. It only acts while the selected server region is `127.0.0.1`, `localhost` or `::1` ([Game setup](../getting-started/real-game.md#ban-points-for-leaving)) |
| The game looks frozen between steps | Expected in strict mode: it waits for the next step. Closing the environment releases it ([Time](time.md#strict-mode-the-default)) |

### The safety lock

The mod only operates in Local mode, Practice, or online play on a server at `localhost`, `127.x`, `10.x`, `172.16.x` to `172.31.x`, `192.168.x`, or one listed in
`[Safety] AllowedHosts`. Otherwise it controls nothing and answers every request with `blocked: <reason>`.

| Reason | Fix |
|---|---|
| `online server '...' is not local/private` | The game is in online play on a public server. Return to the main menu: the environment uses Local mode. For your own private server on another address, add it to `[Safety] AllowedHosts` |
| `online server not identified`, `could not verify the server (...)` | Same: leave online play. When in doubt the mod blocks |
| `the mod stamp text is empty` | `[Stamp] ShowText` is on with an empty `[Stamp] Text`: restore the text or turn `ShowText` off |
| `the game's mod stamp could not be shown` | Look for `[stamp] could not show the game's mod stamp` in `BepInEx/LogOutput.log`; the game version may have changed. Reinstall the mod and restart the game |
| `the mod stamp could not be shown` | Look for `[stamp] FAILED` in `BepInEx/LogOutput.log`, reinstall the mod and restart the game |

More in [Security and trust](../project/security.md) and [Mod configuration](../reference/mod-config.md).

## Map geometry and observations

| Symptom | Fix |
|---|---|
| `MapGeometryError: no geometry for 'Skeld' ...` | Extract it with the game at the main menu (`uv run python scripts/extract_map_geometry.py --port 7777`). The file is looked up in `measurements/maps/` relative to the current directory: run from the repository root or set `AMONGUS_RL_MAPS`. Or pass `map_view=False` |
| `` ValueError: the `map` observation with the real game needs map_name ... `` | Pass `map_name="Skeld"`, or `map_view=False` |
| `` ValueError: the geometry has no `ghost_bounds` ... `` | The geometry file is outdated: extract it again |
| `` RuntimeError: the `pixels` observation does not exist with the game without graphics ... `` | `headless` has no image. Use `pixels=None`, or `window`, `small` or `offscreen` ([Execution modes](execution-modes.md#pixels-in-each-mode)) |
| `ValueError: pixels must be (height, width) with at least 8 each` | Pass a `(height, width)` tuple, both 8 or more |
| `` ValueError: `realtime` and mod_config['pause_between_steps'] contradict each other `` | Remove `pause_between_steps` from `mod_config` and use `realtime` only |
| `ModuleNotFoundError: No module named 'pygame'` with `render_mode` | Install the `viz` extra (`uv sync --extra viz`) |

## Training (PPO example)

| Symptom | Fix |
|---|---|
| `log.txt` has `the games could not be started again: stopping the training` | A game crashed and 5 attempts to open the games again failed. Read each `recovery attempt N failed` line and `BepInEx/LogOutput.log`, close every copy (`uv run python scripts/launch_game.py --stop`), then run the same command with `--resume`: it continues from the last good checkpoint ([PPO example](../training/ppo-example.md#checkpoints-crashes-and---resume)) |
| `too many recoveries (more than 8 in the last hour)` | The games keep dying. Read `BepInEx/LogOutput.log`, close every copy (`uv run python scripts/launch_game.py --stop`), then continue with `--resume`: the script opens the games again |

## Several copies

| Symptom | Fix |
|---|---|
| The second copy cannot create its room | The installed mod is older than the room-port shift: rebuild and install it (`scripts/install_mod.sh`) |
| `port N is already in use` | Another copy or program listens on that port. Pick another `port` or close it |
| `` several copies of the game at once are only supported in the `small` window mode and the no-window modes `` | `window` cannot be one of several copies: use `small`, `offscreen` or `headless` |
| A second copy hangs before loading anything | Two games share one Wine prefix. Give every extra copy an `instance` of 1 or more ([Several copies](multiple-copies.md)) |
| Steam still lists the game as playing after the copies closed | A stale entry of the Steam client for copies started outside it. Restart the Steam client |
