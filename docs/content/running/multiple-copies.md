# Several copies of the game at once

Training speed scales with the number of copies of the game. This page shows how to run several copies on one machine, what the launcher does for each one, and the
limits. It works on Linux only.

## What each copy gets

| What | Why | How |
|---|---|---|
| its own mod port | Python talks to each copy separately | `port=` reaches the mod in `AMONGUSRL_PORT`; the mod listens there instead of 7777 |
| its own Wine prefix | two games in one prefix block each other: the second hangs before loading anything | with `instance` 1 or more, the game's prefix (`steamapps/compatdata/945360`) is copied to `~/.cache/amongus-rl/prefix_<instance>` on first use (about 0.4 GB each) and reused after |
| its own room ports | a Local room always uses UDP 22023 (and 22024 for announcements), so two copies could not host a room at the same time | the launcher passes `udp_offset` (default `10 * instance`) in `AMONGUSRL_UDP_OFFSET`, and the mod adds it to those two ports through the game's own port settings before the room opens |

- Only those two ports move. The game's rules and behaviour are untouched, and a single copy (offset 0) uses the game's own ports.
- `AMONGUSRL_CACHE` moves the cache folder of the Wine prefixes.
- All copies share the game folder (the same mod and config file) and can share one X display.

## Opening copies from Python

```python
from amongus_rl import amongus_v1
from amongus_rl.launcher import GameLauncher, kill_game

launchers = []
for i in range(4):
    display = launchers[0].display if launchers else None   # all copies on the first copy's Xvfb
    game = GameLauncher("headless", port=7777 + i, instance=i + 1, display=display)
    game.start()
    launchers.append(game)

envs = [amongus_v1.parallel_env(num_players=7, mod_address=g.address, auto_start=True, map_name="Skeld") for g in launchers]
...
for env in envs:
    env.close()
for game in launchers:
    game.stop()   # closes only its own copy
kill_game()       # then the shared Xvfb
```

- `instance` 1 or more implies `exclusive=False`. To run copy 0 in the game's own prefix, pass `instance=0, exclusive=False` (it keeps the game's normal UDP
  ports); the PPO example does this.
- Pass the first copy's `display` to the others, as above. Without it every `offscreen` or `headless` copy starts its own `Xvfb`, and `kill_game()` only
  closes the last one started.

With `exclusive=False`:

- the mode must be `small`, `offscreen` or `headless` (`window` raises `LauncherError`);
- `start()` leaves the other copies alone, and fails if the port is already in use;
- `stop()` closes only this copy, leaving the other copies and the shared screen running. A copy with its own prefix (`instance` 1 or more) is closed with all of its
  Wine (wineserver and services, Unity's crash handler), so the next game started in that prefix does not hang.

> **Note:** an exclusive launcher (the default), `kill_game()` and `scripts/launch_game.py --stop` close **every** copy of the game on the machine.

## Training and watching

```bash
uv run --extra train --extra viz --extra tb python examples/train_ppo.py --preset poc --envs 4
uv run --extra train python scripts/watch_parallel.py --model measurements/training/ppo/ppo_final --copies 4
```

- `examples/train_ppo.py --envs N` opens N `headless` copies on ports `--port` to `--port + N - 1` (copy 0 in the game's own prefix) and trains PPO with one
  Stable-Baselines3 `SubprocVecEnv` worker per copy. `--n-steps` is the total per update, split between the copies. The evaluations are split between
  the copies too; per-part timing is off with more than one copy. Details in [PPO example](../training/ppo-example.md).
- `scripts/watch_parallel.py` lets a saved policy play in N `small` windows (640x360), tiled in two columns when `wmctrl` is installed. Nothing is learned.
  It needs an unlocked X11 screen and closes the games at the end.

| `watch_parallel.py` option | Default | Meaning |
|---|---|---|
| `--model` | required | a file saved by `examples/train_ppo.py`, without `.zip` |
| `--copies` | `4` | number of copies |
| `--episodes` | `1` | episodes per copy |
| `--max-cycles`, `--time-scale` | as in training | steps per episode and game speed |
| `--seed` | `1000` | first seed |
| `--pace` | `0.0` | extra pause (s) after every step, to make it easier to watch |
| `--origin` | `40,40` | position of the top-left window on the screen |
| `--preset`, `--hint`, `--no-close`, `--task-use-only`, `--ship-view`, `--ticks` | as in training | the environment options, read from the model's `run_config.json`; only a model without that file needs them ([PPO example](../training/ppo-example.md#evaluating-and-watching-a-policy)) |
| `--deterministic` | off | pick the policy's most likely action |

## How far it scales

- Each copy is a whole game and uses more than one CPU thread. Add copies while the CPU has free threads; past that point they only slow each other down.
- The copies move in lockstep: one step of every copy per learner step, so the slowest copy sets the pace.
- Resetting a match (the game creating the room and loading the match) is the biggest remaining cost per episode ([Time](time.md#what-a-reset-costs)).

## Limits and housekeeping

- Linux only, and only in the `small`, `offscreen` and `headless` modes.
- The Steam client lists a copy started outside it as "playing" and can keep a stale entry until the Steam client is restarted.
- A prefix copy is a snapshot taken on first use. To refresh one (for example after changing the game's Wine settings), delete
  `~/.cache/amongus-rl/prefix_<instance>`; it is copied again on the next start. Deleting `~/.cache/amongus-rl` frees all the space.
