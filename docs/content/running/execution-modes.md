# Execution modes

The game is the simulator and always runs. The execution mode decides whether it draws, whether it has a window and so whether the `pixels` observation exists.
How you follow a match (the game's window, the pygame monitor or nothing) is a separate choice. This page covers both, `GameLauncher` and `scripts/launch_game.py`.

## The four modes

| Mode | Window | The game draws | `pixels` |
|---|---|---|---|
| `window` | the normal game window | yes | yes |
| `small` | a 640x360 window | yes | yes |
| `offscreen` | none | to textures, with the GPU | yes |
| `headless` | none | nothing | no |

- Everything but `pixels` works in every mode: the state-based observations (`obs`, `map`, `minimap`, `tasks`, `meeting`, `sabotage`, `spirit`), `ui` and the
  virtual mouse. The game builds its interface even when it does not draw it.
- In `window` and `small`, a locked or blank screen keeps the game from starting. `headless` and `offscreen` run with the screen locked.
- The `pixels` image includes the game's own light and shadow mask (lights out, walls hiding what is behind them), also in `offscreen`.

### Which mode for what

| You want to | Mode | Follow it with |
|---|---|---|
| see the real game, try the mouse interface | `window` | the game window, plus the monitor if you like |
| train while watching, with `pixels`, at a lower cost | `small` | the small window |
| follow a match without the game drawing anything | `headless` | the pygame monitor |
| train on a server, data only (the lightest) | `headless` | nothing: logs and metrics |
| train on a server with `pixels` | `offscreen` | nothing: logs and metrics |

## How each mode starts (Linux)

- **`window`** runs `steam steam://rungameid/945360`, as if you pressed Play: Steam's launch options (the BepInEx override) apply. The `steam` command must be on
  the `PATH`, and the mod listens on port 7777.
- **`small`, `offscreen` and `headless`** call Proton directly with Unity's arguments, inside the Steam Linux Runtime 4 container when it is installed. The launcher
  sets `WINEDLLOVERRIDES="winhttp=n,b"` itself and passes the port to the mod in `AMONGUSRL_PORT`. Proton is `Proton - Experimental` from your Steam library unless
  `AMONGUS_PROTON` says otherwise.
- **`offscreen` and `headless`** need an X server only for Wine to start; nothing is drawn on it. The launcher starts its own `Xvfb` on a free display (`:90`
  and up) and closes it with the game; a later `start()` opens a new one if that `Xvfb` is gone. To use an existing X server, set `DISPLAY_HEADLESS` (for example
  `DISPLAY_HEADLESS=:99`) or pass `display=`; if that server is not running, `start()` raises `LauncherError`.
- **`small`** needs `DISPLAY` (an X11 screen).
- Unity stores the window size in the game's Wine registry. `small` and `offscreen` save your previous size and restore it when the launcher closes the game.

## From the command line

```bash
uv run python scripts/launch_game.py window       # or: small, offscreen, headless
uv run python scripts/launch_game.py headless --port 7777 --timeout 240
uv run python scripts/launch_game.py --stop       # closes the game and confirms it: no process, port free
```

- It waits until the mod answers at a ready main menu and prints how the game says it runs (`hello.graphics`). The game stays open after the script exits.
- It does not build or install the mod (`scripts/restart_game.sh` does, see [Game setup](../getting-started/real-game.md)).
- `--stop` closes **every** copy of the game, the game's leftover Wine processes and the launcher's `Xvfb`, and restores the saved window size.

## From Python: `GameLauncher`

```python
from amongus_rl import amongus_v1
from amongus_rl.launcher import GameLauncher

with GameLauncher("offscreen") as game:   # opens the game and waits for the mod at the main menu
    env = amongus_v1.parallel_env(num_players=7, mod_address=game.address, auto_start=True, map_name="Skeld", pixels=(72, 128))
    obs, infos = env.reset(seed=0)
    print(env.game_mode)                  # "offscreen"
    ...
    env.close()
# leaving the block closes the game and checks that nothing is left
```

Without `with`, call `start()` and `stop()` yourself.

| Parameter | Default | Meaning |
|---|---|---|
| `mode` | `"window"` | `window`, `small`, `offscreen` or `headless` |
| `port` | `7777` | the mod's TCP port (ignored by `window`, which always uses 7777) |
| `host` | `"127.0.0.1"` | where Python reaches the mod |
| `display` | `DISPLAY_HEADLESS`, else none | X display for `offscreen` and `headless`; none starts an `Xvfb` |
| `extra_args` | `()` | extra Unity command-line arguments (not used by `window`) |
| `appid` | `AMONGUS_APPID`, else `"945360"` | the game's Steam app id |
| `exclusive` | `True` | one game at a time: `start()` closes an open game and `stop()` closes everything of the game. `False`: one of [several copies](multiple-copies.md) |
| `extra_env` | none | extra environment variables for the game process |
| `instance` | `0` | copy number; `1` and up run in a private copy of the Wine prefix ([Several copies](multiple-copies.md)) |
| `udp_offset` | `10 * instance` | shift of the local room's UDP ports ([Several copies](multiple-copies.md)) |

| Member | What it does |
|---|---|
| `start(timeout=240.0, restart=True)` | opens the game and waits until the mod answers at a ready main menu (no Loading screen); returns the mod's `hello`. With `restart=False` an open game raises `LauncherError` instead of being closed. In `offscreen` and `headless` it also checks that the game really runs in batch mode |
| `stop()` | closes the game and the `Xvfb` this launcher started; returns `True` if no game process and nothing on the port is left |
| `address` | `(host, port)`, for `mod_address=` |
| `hello` | the mod's `hello` from the last `start()` |

The module also has `kill_game()` (what `--stop` does), `running()` (is any game process open), `port_open(port)` and `game_dir()`. Failures raise
`LauncherError` with a message that says what is missing ([Troubleshooting](troubleshooting.md)).

### Environment variables

| Variable | Meaning | Default |
|---|---|---|
| `AMONGUS_DIR` | the game folder | `<Steam folder>/steamapps/common/Among Us` |
| `STEAM_DIR` | the Steam folder | the first that exists of `~/.local/share/Steam` and `~/.steam/steam` |
| `AMONGUS_PROTON` | the Proton folder (the one with the `proton` script) | `<Steam folder>/steamapps/common/Proton - Experimental` |
| `AMONGUS_APPID` | the game's Steam app id | `945360` |
| `DISPLAY_HEADLESS` | an existing X display for `offscreen` and `headless` | a new `Xvfb` |
| `AMONGUSRL_CACHE` | where the Wine prefix copies go | `~/.cache/amongus-rl` |

## How the game is running

After `reset()`, `env.game_mode` is `window`, `small`, `offscreen`, `headless` or `fake`, and `env.graphics` is the mod's own report (`batch_mode`, `device`,
`width`, `height`, `fullscreen`, `quality`, `target_fps`, `args`, `cameras`). `headless` is recognised by the `Null` graphics device, `offscreen` by batch mode with a
device, and `small` by a width of 800 or less. Before the first `reset()` the environment has not talked to the mod yet and reports `fake`.

## `pixels` in each mode

`pixels=(height, width)` (8 or more each) adds the local player's screen as an RGB `uint8` image, read from the game at every step; the other agents get zeros.
It exists in `window`, `small` and `offscreen`. In `headless` there is no image to read and `reset()` raises a `RuntimeError` saying so: use `pixels=None` or
another mode. What the image shows: [Observation](../environment/observation.md).

## Following a match: the pygame monitor

`render_mode="human"` opens a pygame window with a top-down view drawn from the state; `render_mode="rgb_array"` makes `env.render()` return that image instead.
Call `env.render()` after each step.

- It works in every mode, `headless` and the fake mod included.
- It draws the players, the map (the extracted geometry when `map_name` is set and the file exists), room names, vents, pending tasks, closed doors and banners for
  a sabotage or meeting in progress.
- `view_agent="player_0"` shows only that player's field of view.
- It needs pygame (the `viz` extra, or the development group in a checkout).

```python
env = amongus_v1.parallel_env(num_players=7, mod_address=("127.0.0.1", 7777), auto_start=True, map_name="Skeld", render_mode="human")
```

