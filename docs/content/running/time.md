# Time: strict and realtime

This page explains how much game time a step covers, how game time passes between steps (strict or realtime), how to speed the game up, and what
`infos[agent]["game_time"]` reports.

## A step

- One `env.step()` runs the game for `fixed_updates_per_step` physics ticks (default **5**). A tick is 1/30 s of game time (the game's own physics step), so a
  step is **1/6 s of game time**: 6 steps per game second.
- In strict mode every step covers exactly that game time, at every speed and whatever the frame rate.
- `mod_config={"fixed_updates_per_step": 8}` makes a step 0.27 s of game time: more game time for the same cost per step. Anything counted in steps
  (`max_cycles`, the bots' reaction delays) then covers more game time too.

## Strict mode (the default)

![Strict mode: the game runs only during a step and stays frozen while your code works, however long it takes. Realtime mode: the game keeps running between steps, so a slow update lets game time pass without a step](../../static/img/time-modes-light.svg#gh-light-mode-only)![Strict mode: the game runs only during a step and stays frozen while your code works, however long it takes. Realtime mode: the game keeps running between steps, so a slow update lets game time pass without a step](../../static/img/time-modes-dark.svg#gh-dark-mode-only)

The game stays frozen between steps for as long as your agent takes; there is no timeout. The world only advances when the agent acts, so a slow learning update
never costs it anything, and the environment is a proper MDP.

- Only two things let game time pass between steps: operations that change the room or the world (creating a room, starting a match, "play again", leaving,
  lab shortcuts) and the waits of the automatic start during `reset()`. Reading the state never does.
- When Python disconnects (`env.close()`, or your process ends), the mod releases the game and every value set through `mod_config` returns to the mod's config file.
- In strict mode `infos[agent]["game_time"]["skipped"]` is always 0.

## Speed: `time_scale`

Set the speed in `mod_config`. Without it the mod uses `TimeScale` from its config file (default `1.0`).

```python
env = amongus_v1.parallel_env(num_players=7, mod_address=("127.0.0.1", 7777), auto_start=True, map_name="Skeld", mod_config={"time_scale": 8.0})
```

- **`1`**: normal speed; a step takes about 1/6 s of real time.
- **Above 1, in strict mode**: the mod runs each step one tick per frame, as fast as the computer can, without waiting for real time, and lifts the frame rate
  limit by itself. A step costs a few milliseconds and covers exactly the same game time. So any value above 1 means "as fast as possible"; the value itself
  still sets the speed of the match intro during an automatic start.
- `mod_config={"exact_fast_steps": False}` brings back the old behaviour: the speed is a plain time scale, and a step can run a few ticks long.
- The automatic start (`auto_start=True`) always creates and starts the room at normal speed: at high speed the game drops its local connection.

## Realtime mode

If you would rather lose steps than wait (playing against people, evaluating in real time), pass `realtime=True`:

```python
env = amongus_v1.parallel_env(num_players=7, mod_address=("127.0.0.1", 7777), auto_start=True, map_name="Skeld",
                              realtime=True, mod_config={"time_scale": 1.0})
```

- The game never waits: it keeps running at `time_scale` while your agent is slow.
- `infos[agent]["game_time"]["skipped"]` says how much game time passed without a step; `env.skipped_seconds` adds it up over the episode and starts again at
  0 on every `reset()`.
- A movement keeps going for 1 s of real time without a new step and then stops, like a released key.
- The frame rate limit is not lifted automatically: at high speeds add `"uncap_frame_rate": True` to `mod_config`.
- It is **not a strict MDP**. Do not train with it unless that is what you want.
- Choose the mode with `realtime` only. Setting `pause_between_steps` in `mod_config` as well raises `ValueError` when the two disagree.

## `infos[agent]["game_time"]`

Every agent gets it after every `step()`:

```python
obs, rewards, terminations, truncations, infos = env.step(actions)
infos["player_0"]["game_time"]   # {"elapsed": 0.167, "nominal": 0.167, "skipped": 0.0}
```

| Key | Meaning |
|---|---|
| `elapsed` | game seconds between the previous state and this one |
| `nominal` | what a step is meant to take: `fixed_updates_per_step` ticks |
| `skipped` | `elapsed - nominal` when it exceeds the noise margin (2 frames of game time, `2 * time_scale / 60` s, and at least 0.05 s), otherwise `0.0` |

## Speed-related `mod_config` keys

| Key | Default | Effect |
|---|---|---|
| `time_scale` | config `TimeScale`, `1.0` | game speed (see above) |
| `fixed_updates_per_step` | config `FixedUpdatesPerStep`, `5` | physics ticks per step |
| `exact_fast_steps` | config `ExactFastSteps`, `true` | exact steps above 1x in strict mode |
| `uncap_frame_rate` | config `UncapFrameRate`, `false` | no frame rate limit and no vsync (automatic in strict mode above 1x) |
| `mute_audio` | config `MuteAudio`, `false` | switch the game's audio off (saves the audio mixing work) |

These keys override the config file only for the current connection. The file itself is described in [Mod configuration](../reference/mod-config.md).
`skip_countdown` and the other lab shortcuts are in [Rules and lab shortcuts](../environment/rules-and-lab-shortcuts.md).

## What a reset costs

With `auto_start=True`, `reset()` goes back to a fresh match: "play again" after a finished match, or leaving and recreating the room after a cut one, then adding
the dummy players, loading the match and playing its intro. The environment parameter `start_settle` (default `3.0` s) adds a pause between those stages so the
game can finish loading; the PPO example's presets use `0.1`. With a small `start_settle`, nearly all of a reset is the game creating the room and
loading the match. All parameters: [Environment overview](../environment/overview.md).
