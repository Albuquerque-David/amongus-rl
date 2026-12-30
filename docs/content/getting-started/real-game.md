# Game setup

This page sets up Among Us with the mod on Linux, starts it for the first time, extracts the map geometry and plays a first match against the real game.
Do [Installation](installation.md) first.

> **Note:** Linux with Steam and Proton is the tested platform. Windows is not tested or supported. The mod only operates in Local or Practice mode or on a
> local/private server, never on the official servers. See [Responsible use](../project/responsible-use.md).

## Requirements

| What | Detail |
|---|---|
| Among Us | your own copy on Steam (app id 945360), version **v19.1s** (Unity 2022.3.44f1). Turn off automatic updates for the game: a new version can break the mod |
| Steam and Proton | the game runs through Proton. The `small`, `offscreen` and `headless` [execution modes](../running/execution-modes.md) start it with **Proton - Experimental**: install it in Steam, or set `AMONGUS_PROTON` to another Proton folder |
| BepInEx | BepInEx 6 IL2CPP, **Windows x64** build `6.0.0-be.793`, from [builds.bepinex.dev](https://builds.bepinex.dev/projects/bepinex_be). The Windows build, because the game runs through Proton |
| .NET SDK | 8, to build the mod (it targets `net6.0`) |
| `Xvfb` | for the `headless` and `offscreen` modes and for `scripts/setup_game.py` (package `xvfb`) |

The default game folder is `~/.local/share/Steam/steamapps/common/Among Us`. If yours is elsewhere, set `AMONGUS_DIR` to it: the install script and the
launcher read it.

## The short way: one script

With the game closed, from the repository root:

```bash
uv run python scripts/setup_game.py                        # game in the default Steam folder
uv run python scripts/setup_game.py "/path/to/Among Us"    # or pass the game folder
```

It does sections 1, 2 and 4 below without opening any window, and skips any step that is already done, so it is safe to run again:

1. downloads the pinned BepInEx build, checks its SHA-256 and extracts it into the game folder (an existing BepInEx is left as it is; `--bepinex-zip` uses a zip you
   already have);
2. opens the game once without a window, so BepInEx generates `BepInEx/interop/`, then closes it;
3. builds and installs the mod (`scripts/install_mod.sh`);
4. opens the game without a window, extracts the map geometry and closes it (`--skip-map` skips this).

It does not set Steam's launch option (step 1.2 below). That option is only needed to open the game from Steam, in the `window`
[execution mode](../running/execution-modes.md) and with `scripts/restart_game.sh`. If step 4 times out at the main menu, see [Troubleshooting](../running/troubleshooting.md).
The sections below are the same steps by hand.

## 1. Install BepInEx

1. Extract the BepInEx zip into the game folder, so that `BepInEx/` and `winhttp.dll` sit next to `Among Us.exe`.
2. In Steam, open the game's **Properties** and set the launch option `WINEDLLOVERRIDES="winhttp=n,b" %command%`, so Proton loads BepInEx.
3. Start the game once from Steam, wait for the main menu, then close it. BepInEx generates `BepInEx/interop/` on this first start, which takes longer than usual.

## 2. Build and install the mod

```bash
scripts/install_mod.sh                                  # game in the default Steam folder
scripts/install_mod.sh "/path/to/Among Us"              # or pass the game folder
AMONGUS_DIR="/path/to/Among Us" scripts/install_mod.sh  # or set it in the environment
```

The script stops if `BepInEx/interop/` is missing, runs `dotnet build mod/AmongUsRL -c Release -p:AmongUsDir=<game folder>` and copies `AmongUsRL.dll` to
`BepInEx/plugins/`. The build references the game's interop assemblies and the `BepInEx.Unity.IL2CPP` package from BepInEx's NuGet feed (configured in
`mod/nuget.config`). The repository ships no prebuilt binaries. To uninstall, delete the DLL (details in [Security and trust](../project/security.md)).

## 3. Start the game with the mod

```bash
scripts/restart_game.sh
```

It closes the game if it is open, rebuilds and installs the mod, opens the game through Steam and waits until the mod answers at a ready main menu.
It opens a window, plays sound and takes focus.

| Option | Default | Meaning |
|---|---|---|
| `--no-install` | off | do not rebuild or copy the DLL |
| `--no-launch` | off | only close the game (and install), do not open it |
| `--port` | `7777` | the port to wait on for the mod (a game opened by Steam always listens on 7777) |
| `--timeout` | `240` | seconds to wait for the main menu |

`AMONGUS_DIR` (game folder) and `AMONGUS_APPID` (default `945360`) are read from the environment. To open the game without rebuilding, or without a window, use
`scripts/launch_game.py` ([Execution modes](../running/execution-modes.md)).

Check that the mod is running:

- the game's "MOD" stamp (a crewmate with the word MOD) is in the upper-right corner. If a `LOCKED: ...` notice shows in the lower-left corner, see
  [Troubleshooting](../running/troubleshooting.md);
- `BepInEx/LogOutput.log` has a line ending in `loaded, port 7777`;
- `BepInEx/config/dev.amongus-rl.mod.cfg` exists. It holds the mod's settings ([Mod configuration](../reference/mod-config.md)).

Leave the game at the main menu: the environment and the scripts create the room themselves.

## 4. Extract the map geometry

The `map` observation, A\* navigation and the bots that walk to their tasks need the Skeld's geometry. It is derived from Innersloth's map design, so the
project does not distribute it: you generate it from your own game. With the game at the main menu:

```bash
uv run python scripts/extract_map_geometry.py --port 7777
```

The script creates a Local room with 7 players, starts a match and asks the mod to measure the walkable area with the game's own physics (read-only). It writes
`measurements/maps/skeld.npz` (walkable grid, reachable area, walls, shadows, rooms, and the consoles, vents and doors) and prints a summary. Its options are in
[Map and navigation](../environment/map-and-navigation.md#extracting-it).

- `measurements/` is not in git. The environment looks for the file in `measurements/maps/` **relative to the current directory**: run from the repository root,
  or set `AMONGUS_RL_MAPS` to the folder.
- Without the file, `parallel_env(..., map_name="Skeld")` raises `MapGeometryError`. Pass `map_view=False` to go without the `map` observation.

## 5. A first match

```bash
uv run python scripts/npc_match.py --port 7777 --peaceful              # bots walk the map and do their tasks
uv run python scripts/npc_match.py --port 7777 --render human          # a normal match, in the pygame monitor
```

In `scripts/npc_match.py` every player is a [`PlayerBot`](../bots/bots.md#playerbot): crewmates do their tasks at the `assisted` level, report bodies and vote; the impostor
pretends to work, kills and sabotages (with `--peaceful`, it only pretends). It prints progress every 300 steps and the winner at the end. Its options are in [Bots](../bots/bots.md#a-bot-match-on-the-real-game-scriptsnpc_matchpy).

The same in Python:

```python
from amongus_rl import amongus_v1

env = amongus_v1.parallel_env(num_players=7, mod_address=("127.0.0.1", 7777), auto_start=True, map_name="Skeld")
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {a: env.action_space(a).sample(mask=obs[a]["action_mask"]) for a in env.agents}
    obs, rewards, terminations, truncations, infos = env.step(actions)
env.close()
```

- `auto_start=True`: on every `reset()` the environment creates a Local room, adds dummy players up to `num_players`, starts the match and waits for the intro to
  end. Without it, a match with exactly `num_players` players must already be running.
- `pixels=(72, 128)` adds the screen image; it needs a mode that draws ([Execution modes](../running/execution-modes.md)).
- `mod_config={"time_scale": 5.0}` speeds the game up ([Time](../running/time.md)).

Next: what your agent observes and does ([Environment overview](../environment/overview.md)), how to run the game without a window or in several copies
([Execution modes](../running/execution-modes.md)), and a first training run ([PPO example](../training/ppo-example.md)).

## Ban points for leaving

Closing the game in the middle of a match, or starting matches again and again, earns the game's own ban points for leaving. They are stored on your computer and
also count when you play online, and with enough of them the game refuses to host a room. The environment leaves matches all the time, so the mod keeps those
points from growing, and from blocking a room, while the game's selected server region points to `127.0.0.1`, `localhost` or `::1`. It never acts on the official
servers. The option is `IgnoreBanOnLocalServer` under `[Safety]` in `BepInEx/config/dev.amongus-rl.mod.cfg`, on by default.

## Files in the game folder

| Path | What |
|---|---|
| `BepInEx/plugins/AmongUsRL.dll` | the mod |
| `BepInEx/config/dev.amongus-rl.mod.cfg` | the mod's settings, created on the first start with the mod |
| `BepInEx/LogOutput.log` | BepInEx's log, including the mod's lines |
| `BepInEx/amongus-rl/task_durations.jsonl` | how long each task minigame stayed open, used to calibrate the assisted level |
