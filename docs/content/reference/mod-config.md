# Mod configuration file

Every entry of the mod's BepInEx configuration file: section, type, default, what it does, and which Python option overrides it at run time.

## The file

- Path: `BepInEx/config/dev.amongus-rl.mod.cfg` inside the game folder (by default `~/.local/share/Steam/steamapps/common/Among Us`). BepInEx creates it the first time the game runs with the mod, with each entry's description, type and default.
- Edit it while the game is closed; it is read when the game starts.
- Entries marked with a Python override can be changed per connection by the `reset` message (`parallel_env(mod_config={...})` or the environment's own parameters). Those changes are not written to the file and end when Python disconnects. See [Mod protocol](protocol.md#reset).
- `tests/test_mod_defaults.py` locks the defaults of the entries that could change the game's rules, and `tests/test_mod_policy.py` checks the stamp and the safety lock.

Example: speed the game up for every connection.

```ini
[Test]
TimeScale = 4
```

## Environment

| Entry | Type | Default | What it does | Python override |
|---|---|---|---|---|
| `FixedUpdatesPerStep` | int | `5` | physics ticks per step. A tick is `Time.fixedDeltaTime` (1/30 s of game time in this game), so a step is 1/6 s. Independent of the frame rate | `fixed_updates_per_step` |
| `PauseBetweenSteps` | bool | `true` | strict mode: the game is frozen (`Time.timeScale = 0`) between steps, with no timeout, until the next step or until Python disconnects. `false` is the realtime mode | `pause_between_steps` (the environment always sends it: `realtime=True` sends `false`) |

## Safety

| Entry | Type | Default | What it does | Python override |
|---|---|---|---|---|
| `AllowedHosts` | string | empty | comma-separated extra server hosts where the mod may operate in online play, besides loopback and private networks. Each must match the server's host name exactly (case-insensitive, without scheme or port). Official servers are never allowed | none |
| `IgnoreBanOnLocalServer` | bool | `true` | keeps the game's ban points for leaving a match from growing, and from blocking a room, while the server region selected in the game points to `127.0.0.1`, `localhost` or `::1`. Those points are stored on your computer and also count online, so without it every abandoned lab match would penalise your account. Not a rule of play; it never acts on official servers | none |

How the lock decides: [Security and trust](../project/security.md#where-the-mod-operates).

## Stamp

| Entry | Type | Default | What it does | Python override |
|---|---|---|---|---|
| `ShowText` | bool | `false` | also draws a text stamp in the lower-left corner (for example for screen recordings). The stamp the mod policy asks for is the game's own (upper right), always on, with no option | none |
| `Text` | string | `AmongUs-RL \| modded game (research mod) \| not affiliated with or endorsed by Innersloth` | the text of that optional stamp. When `ShowText` is on and the text is empty, the mod locks itself. When the mod is locked, a `LOCKED: <reason>` notice is drawn there whatever `ShowText` says | none |

## Test

Lab options and debugging aids. The lab options' defaults keep the game's rules (`tests/test_mod_defaults.py` locks them).

| Entry | Type | Default | What it does | Python override |
|---|---|---|---|---|
| `MinPlayers` | int | `0` | `0` leaves the game alone; above 0 it replaces the host's minimum number of players needed to start a match | none |
| `DisableGameEnd` | bool | `false` | turns off the game's end-of-match check, so a match never ends by itself (solo tests). When turned back off, the check returns only while a match is in progress | `disable_game_end` |
| `SkipCountdown` | bool | `false` | the `start` operation cuts the lobby's 5 s countdown to 0.5 s | `skip_countdown` (also `parallel_env(skip_countdown=True)`) |
| `TimeScale` | float | `1` | game speed (`Time.timeScale`). Rules measured in game time do not change | `time_scale` |
| `UncapFrameRate` | bool | `false` | no frame-rate limit and no vsync. In strict mode any speed above 1 already uncaps it | `uncap_frame_rate` |
| `ExactFastSteps` | bool | `true` | with strict mode and a speed above 1, each frame advances exactly one physics tick (`Time.captureFramerate`), so every step is exactly `FixedUpdatesPerStep` ticks and runs as fast as the computer can. `false`: the speed is a plain time scale and a step can run a few ticks long | `exact_fast_steps` |
| `MuteAudio` | bool | `false` | switches the game's audio off | `mute_audio` |

Meeting and minigame aids. They act only while a Python client is connected, and Python can switch each one per connection with the `reset` config key in
the last column (no game restart; back to the file's value when Python disconnects). `AutoProceed` is on by default because it stands in for the room host (checked in the game: with it off, an assisted match stays on the vote result screen);
the other two are lab aids and are off:

| Entry | Type | Default | What it does | When it does nothing | `reset` config |
|---|---|---|---|---|---|
| `AutoCloseMinigames` | bool | `false` | closes any open minigame | when `human_ui` is on (the environment sets it at the `human` level) or the virtual mouse was used in this connection. With assistance on, it also leaves task minigames, the emergency button and repairs in progress open | `auto_close_minigames` |
| `AutoVote` | bool | `false` | in the voting phase, each dummy that has not voted, and the local player, votes for a random living player | with assisted meetings (votes come from the `target` action); for the local player also with `human_ui` or the virtual mouse | `auto_vote` |
| `AutoProceed` | bool | `true` | clicks "Proceed" after the vote result | when meetings are not assisted and `human_ui` is on or the virtual mouse was used in this connection (the `human` level: the agent clicks it) | `auto_proceed` |

> **Note:** at the `human` assistance level the dummies have no screen and no `target` choice, so they do not vote (they abstain, like a player who never
> clicks) unless you turn `AutoVote` on. The PPO example turns `auto_close_minigames` on, so a minigame its agent opens and does not operate (the emergency button, for example) cannot trap it.

## Not in the file

| Setting | Where | Default | What it does |
|---|---|---|---|
| `AMONGUSRL_PORT` | environment variable of the game process | `7777` | the mod's TCP port; `GameLauncher(port=...)` sets it |
| `AMONGUSRL_UDP_OFFSET` | environment variable of the game process | `0` | added to the local room's UDP ports 22023 and 22024, so several copies can each host a room; `GameLauncher(instance=...)` sets it ([Several copies](../running/multiple-copies.md)) |
| `human_ui`, `show_pointer`, `perf`, `num_dummies` | `reset` config only | off | see [Mod protocol](protocol.md#reset) |
