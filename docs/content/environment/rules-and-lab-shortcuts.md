# Rules and lab shortcuts

The game runs with its own rules; the mod is only a bridge between it and the environment. This page states that principle, what the mod never does, and every
lab shortcut that exists in the code: what it does, its default (off) and how a test turns it on.

## The principle

1. The mod reads the game's state and applies actions through the game's own code paths, the ones the game checks: the HUD buttons, the game's kill, vote and
   ability commands, the game's task path. See [Architecture](../project/architecture.md#how-actions-reach-the-game).
2. Rule values (cooldowns, distances, vision, timers, the number of impostors and tasks) come from the game and the room's options.
3. An agent acts like a human player, with the keyboard and the [mouse](mouse.md). Nothing completes a task, votes or calls a meeting for the agent unless you
   turn on an [assistance level](assistance.md).
4. What the mod cannot do faithfully is left unavailable (masked out), not approximated in silence.
5. Lab shortcuts are optional, off by default and listed on this page. Results obtained with one do not compare with the defaults.

## What the mod never does

- It never runs outside Local mode, Practice, or a local or private server. When it cannot verify the server, or cannot show the game's mod stamp, it blocks itself; see
  [Security and trust](../project/security.md#where-the-mod-operates).
- It never changes a rule value. The few values it holds itself are for dummy players and are listed under [Dummy players](#dummy-players).
- Outside the lab commands below, it never acts through a path that skips the game's checks: an action the game does not allow does nothing.
- At the `human` level it never completes a task, calls a meeting, votes or presses "Proceed" for the player with a screen.
- It never adds hidden information to the observation. Its diagnostics (including the reading of a minigame's internal state, used by scripted test experts)
  are separate commands that the environment does not use for the observation.
- It never moves your real mouse or presses real keys: the pointer is virtual, inside the game.
- It never writes Python's adjustments to its configuration file: they last for the connection and revert when Python disconnects.
- It never turns on a lab shortcut by itself. `tests/test_mod_defaults.py` locks the defaults of the configuration file.

## Lab shortcuts

Lab shortcuts change a match in ways a player cannot. They exist for tests, demos and the training aids of the examples.

### In the configuration file

The mod's file is `BepInEx/config/dev.amongus-rl.mod.cfg` in the game folder, created the first time the game runs with the mod; every entry is described in
[Mod configuration](../reference/mod-config.md). The rule-changing entries, all in `[Test]`:

| Entry | What it does | Default | How a test turns it on |
|---|---|---|---|
| `MinPlayers` | above `0`, replaces the host's minimum number of players needed to start a match | `0` (leaves the game alone) | the file only |
| `DisableGameEnd` | turns off the game's end-of-match check: the match never ends by itself, so episodes end only by truncation. Turned back off, the check returns only while a match is in progress | `false` | `mod_config={"disable_game_end": True}`, or the file |
| `SkipCountdown` | cuts the lobby's 5 s countdown before the match to 0.5 s (there is no gameplay in it) | `false` | `parallel_env(skip_countdown=True)`, or the file |

```python
from amongus_rl import amongus_v1

env = amongus_v1.parallel_env(num_players=7, mod_address=("127.0.0.1", 7777), auto_start=True, map_name="Skeld",
                              skip_countdown=True, mod_config={"disable_game_end": True})    # two lab shortcuts, for this connection only
```

### Commands

These are admin operations that your code asks for; the environment never sends them. The ones an experiment needs most have a method in `env.lab`; the others go
through `env.lab.command(op, ...)`, with the parameters in [Mod protocol](../reference/protocol.md).

| Command | What it does |
|---|---|
| `set_roles` | forces players' roles, overriding the game's draw (`{"player_0": "Engineer", ...}`, names from `role_type`) |
| `set_tasks` | gives a player exactly the listed tasks, through the game's task command, to test one minigame without waiting for the draw |
| `complete_tasks` | completes all of a player's tasks through the game's task command (for example to unlock the Judge, who needs them done) |
| `kill` | kills a player through the game's kill command without the game's checks (to test ghost roles) |
| `teleport` | places a player's body at a position, or at the nearest free point if that one is inside a wall or furniture; it does not check that the point can be reached on foot |
| `set_option` | changes a room option of the match: one that is on or off, for example anonymous votes, or a number, for example the kill cooldown |
| `spirit_lab` | delivers a Spirit Guide message to the local player through the game's own receiving path (there is only one game client to send one) |
| `sabotage_probe` | reads the sabotage systems; with `system` and `byte` it also sends one raw system update (used to measure what each repair needs) |
| `vote` | casts a vote through the game's vote command at any assistance level |

```python
obs, infos = env.reset()                                            # the shortcuts act on a running match
env.lab.set_roles({"player_0": "Engineer"})                         # forces the role and waits until the game applies it
env.lab.teleport("player_3", (-9.0, -7.3))                          # game units, like the state's positions
env.lab.command("set_option", name="KillCooldown", value=25.0)      # any other operation of the mod
obs, rewards, terminations, truncations, infos = env.step({})        # the game applies them on its next ticks
```

| `env.lab` | What it is |
|---|---|
| `state` | the whole game state of the last step, hidden information included: for statistics, tests and rewards of your own, never for an agent |
| `player(player)` | one player's entry in `state` |
| `status()` | the state right now, asked of the game |
| `tasks(player=None)` | the task list of a player, or everybody's; each task has its number on the map, `type_id` |
| `set_roles(roles)` | forces roles and waits until the game applies them |
| `set_tasks(player, tasks)` | gives a player exactly these tasks, by `type_id` or by type name. With the numbers that `tasks` gave in one match, another match gets the same tasks |
| `teleport(player, pos)` | puts a player at a position |
| `command(op, **params)` | any other operation; returns the mod's reply |

With `env = amongus_v1.single_agent_env(...)` the environment that has `lab` is `env.env`.

- In strict mode these commands let the game run until your next step (the same holds for the match director's operations); queries never do.
- An observation from before the command is out of date until the next step.

### In the examples

The [PPO example](../training/ppo-example.md) uses some of these shortcuts in training, all opt-in: `set_roles` (the agent is always a crewmate),
`disable_game_end` (an episode is a fixed number of steps), `--skip-countdown`, and `--curriculum`, which teleports the agent near a pending console at the start
of training episodes. Its evaluation always starts from the game's normal start. The environment itself never uses them.

### Display only

These draw on the screen or set names, and change nothing in the match:

| What | How | Default |
|---|---|---|
| the virtual pointer, drawn as a dot (red and larger while pressed) | `mod_config={"show_pointer": True}` | off |
| a label at the top of the screen | the `demo_label` command | none |
| a screenshot saved as a PNG | the `screenshot` command | none |
| readable player names, through the game's own name command | `player_names` (see [Environment overview](overview.md)) | on, `"generic"`; `player_names=None` keeps the game's names |

The read-only queries (`status`, `tasks_report`, `map_geometry`, `frame`, `ui_dump`, `get_options`, `role_dump`, `map_consoles`, `bodies_dump`,
`sabotage_log`, `trace_log`, `in_wall`) are listed in [Mod protocol](../reference/protocol.md).

## Meeting and minigame aids

Three aids in `[Test]` act for players. None changes a rule; they act only while Python is connected and never while the mod is locked. `AutoProceed` is on by
default, because it does what the room host does and a meeting would stall without it. The other two act for a player who did not choose to, so they are lab aids
and are off by default. Each can be switched per connection from Python, with the `reset` config keys `auto_vote`, `auto_proceed` and `auto_close_minigames`
(for example `mod_config={"auto_vote": True}`), with no game restart.

| Entry | Default | What it does | When it does nothing |
|---|---|---|---|
| `AutoVote` | off | when voting opens, casts a random vote (for a random living player, never skip) for every dummy that has not voted, and for the local player | when meetings are assisted (votes come from `target`); for the local player also at the `human` level or once the virtual mouse was used |
| `AutoProceed` | on | presses "Proceed" after the vote result | at the `human` level, or once the virtual mouse was used, unless meetings are assisted |
| `AutoCloseMinigames` | off | closes any open minigame | at the `human` level, or once the virtual mouse was used. With assistance it also leaves open task minigames, repairs and the emergency button |

What that means in practice:

- At the `human` level (the default), the environment sends `human_ui`, which turns all three off for the local player. Dummy players cannot click, so they do
  not vote (they abstain) unless you turn `AutoVote` on.
- At the `assisted` level with `meeting: true` (the shipped default), every agent votes with `target` and "Proceed" is automatic. With `AutoCloseMinigames` on,
  minigames that are not tasks or repairs (the Scientist's vitals, the Detective's notebook...) are closed until your agent sends a mouse event; the PPO example
  turns it on, because its agent has no `close` action.
- With `meeting: false` and `AutoVote` on, every player votes at random, the local one included until it uses the mouse.
- `mod_config={"human_ui": ...}` overrides the value the environment derives from the level.

## Assistance levels

The `assisted` and `instant` levels are optional shortcuts of the interface, not of the rules: they complete minigames after a set time through the game's own
path and turn menu choices into action parts. The default is `human`, and every result carries the level's signature. See [Assistance](assistance.md).

## Settings that do not change the rules

- Speed and stepping (`TimeScale`, `UncapFrameRate`, `ExactFastSteps`, `MuteAudio`, `FixedUpdatesPerStep`, `PauseBetweenSteps`, and their `mod_config` keys)
  change how fast the simulation runs and how a step is cut, not the rules measured in game time. See [Time](../running/time.md).
- The pause between steps (strict mode) freezes the game while your agent thinks; `realtime=True` turns it off.
- To create dummy players the mod fills their appearance with empty cosmetics, places them only at free points of the lobby, moves players stuck in walls or
  furniture before the start (`tidy_lobby`), and swallows an exception that a memory clean-up of the game throws with dummies, which would abort the start.
  The full list of game methods the mod touches is in [Security and trust](../project/security.md#what-the-mod-changes-in-the-game).

## Dummy players

The dummies are the game's own players with no game client, created in the lobby; the game assigns their roles and tasks. The mod does for them what a client
would do, through the game's paths, and reads from the game what they may do. Where the game does not run something for a player without a client, the mod
fills in:

- Kill cooldown: 10 s when the match's introduction ends (what the game gives the local impostor), paused during meetings, restarted at the room's
  `KillCooldown` after each meeting and after each kill.
- Ability cooldowns: the room's option for the role (`ShapeshifterCooldown`, `PhantomCooldown`, `TrackerCooldown`, `GuardianAngelCooldown`,
  `SpiritGuideCooldownSeconds`), counted from each use. The initial cooldown at the start of a match is not applied.
- Tasks and repairs: a configured time standing at the console, see [Assistance](assistance.md#dummy-players).
- Reports: after a dummy reports, no dummy can report for the next 30 steps (about 5 s of game time), so one body is not reported many times before the
  meeting opens.
- Fallbacks, used only if the room's options cannot be read: a kill distance of 1.8 units and a kill cooldown of 25 s.
- Scientist's vitals: the game's role opens the vitals on the client's own screen and drains and recharges only its own player's battery. For a dummy the mod
  keeps the vitals open without a screen and drains the battery of the dummy's own role (`currentCharge`; full is the role's `RoleBatteryCharge`, from the room's options) by
  1 per second of game time, as the game does for the local Scientist; the vitals close at 0, at a meeting or with `close`, and they cannot open while
  communications are sabotaged (the game disables the local Scientist's button then). When the dummy completes a task, the mod calls the role's own `Recharge()`,
  as the game does for the local Scientist. While its vitals are open the dummy stands still and cannot start a task.
- Judge's overrule: the role's `TryOverrule` refuses a dummy, but the host's path for the request (`MeetingHud.CmdQueueOverruleVotes`) accepts it and the game
  applies it in the result as for the local Judge. The mod also does on the dummy's role what `TryOverrule` and the result do on a client's own Judge: a nonce
  drawn in the role's own range, the overruled player, "already overruled in this meeting", and the use consumed at the result (`ConsumeOverruleVotesUsage`).
- Unavailable, because the game produces nothing for a player with no client: the Detective's notebook and Interrogate (the clue data is only created by the
  client's own role) and `pet` (the button is never offered to a dummy).

## Checking the defaults

```bash
uv run pytest tests/test_mod_defaults.py tests/test_mod_policy.py
grep -E "^(MinPlayers|DisableGameEnd|SkipCountdown|TimeScale) =" ~/.local/share/Steam/steamapps/common/"Among Us"/BepInEx/config/dev.amongus-rl.mod.cfg
```

The first command checks the defaults in the source; the second shows your installed file, which should read `0`, `false`, `false` and `1`. Use your
game folder if it is not in the default Steam location.
