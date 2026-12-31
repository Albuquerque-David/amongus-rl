# Architecture

This page explains how the pieces fit together: the Python package, the mod inside the game, the fake mod, what happens during one `step()`, and how each action reaches the game.

![Architecture: your code talks PettingZoo or Gymnasium to the amongus_rl Python package, which talks local TCP with JSON Lines to a thin mod (C#) inside the real Among Us; without the game, the package talks to the fake mod instead](../../static/img/architecture-light.svg#gh-light-mode-only)![Architecture: your code talks PettingZoo or Gymnasium to the amongus_rl Python package, which talks local TCP with JSON Lines to a thin mod (C#) inside the real Among Us; without the game, the package talks to the fake mod instead](../../static/img/architecture-dark.svg#gh-dark-mode-only)

## The pieces

| Piece | Where | What it does |
|---|---|---|
| Your code | anywhere | talks to the environment through the PettingZoo `ParallelEnv` or Gymnasium `Env` API |
| Python package | `src/amongus_rl/` | builds observations, masks, rewards and metrics from the raw state; runs the scripted bots; drives the match |
| Wire protocol | local TCP, JSON Lines | one request, one reply; see [Mod protocol](../reference/protocol.md) |
| Mod | `mod/AmongUsRL/` (C#, BepInEx 6 IL2CPP) | reads the game's state and applies inputs through the game's own code paths |
| Game | your copy of Among Us | the simulator: rules, physics, roles, tasks, meetings |
| Fake mod | `src/amongus_rl/fake_mod.py` | a toy game that speaks the same protocol, for development and CI |

The game is never modified. The mod changes no rule; rule values (cooldowns, distances, the impostor count, tasks) come from the game and the room. See [Rules and lab shortcuts](../environment/rules-and-lab-shortcuts.md).

## Python package

| Module | Role |
|---|---|
| `amongus_v1` | entry point: `parallel_env(...)` and `single_agent_env(...)` |
| `env` | `AmongUsParallelEnv`: spaces, `reset`, `step`, `state()`, observation building, rewards, `render` |
| `single_agent` | Gymnasium wrapper: you control one player, bots play the others |
| `protocol` | wire format: message shapes, action names, role/task/room enums, documented state fields |
| `client` | `ModClient`: the TCP client (`hello`, `reset`, `step`, `admin`, `close`) |
| `director` | `MatchDirector`: takes the game from the main menu to a running match (`auto_start=True`) |
| `actions` | `ActionSpec`: the action `Dict`, the mask, conversion from Gymnasium actions to the wire format |
| `layout` | the observation layout (vector fields, map layers, `ui` slots), shared by env, bots and viz |
| `assist` | `AssistConfig`: the assistance levels and task durations |
| `localmap`, `mapgeo` | the `map`, `minimap` and `ship` observations; map geometry, field of view and A* paths |
| `bots`, `botapi`, `playerbot`, `evaluation` | the simple bots, the public bot API, `PlayerBot` (a package: memory, goals, meetings, levels), the match runner |
| `rewards` | the optional intermediate reward terms (`intermediate_rewards`) and the no-leak rule |
| `llm` | the optional LLM chat: `LLMChat`, `LLMSpeaker` and the chat wrappers |
| `metrics`, `recorder` | per-episode metrics and sinks; match recording and replay |
| `training`, `plots` | reference RL/MARL loops with `NullLearner`; the live plot |
| `launcher` | `GameLauncher`: opens and closes the game in each execution mode |
| `viz` | the pygame monitor (`render_mode="human"` or `"rgb_array"`) |
| `names` | player display names |
| `debug` | the validation mode (`debug=True`) |
| `spec_doc` | generates the [spaces reference](../reference/spaces.md) from the code |
| `fake_mod` | the toy game server |

## The mod

| File | What it contains |
|---|---|
| `Plugin.cs` | entry point and [config file](../reference/mod-config.md); the socket server; the per-frame pump (`Ticker`) that serves requests, times steps and pauses the game; admin operations; the state JSON; the safety lock and the stamp; dummy creation; menu automation (host a Local room, play again); end-of-match hook; assisted tasks; task-duration recorder; ban-points option |
| `Actions.cs` | the local player's mask (`can`) and how buttons, mouse, chat and menu choices are applied; the chat log |
| `DummyActions.cs` | what the dummies (players without a game client) do: vents, sabotage, role abilities, Spirit Guide messages; read-only dumps |
| `NpcTasks.cs` | the dummies' tasks and sabotage repairs (time at the console, then the game's own step) |
| `SabotageRepair.cs` | the system updates a repair minigame sends; the `sabotage_probe` diagnostic |
| `VirtualMouse.cs` | the virtual pointer and the clickable elements of the open interface (`ui`) |
| `Observe.cs` | Spirit Guide messages each player sees; the `frame` capture (`pixels`) |
| `GameInfo.cs` | meeting, sabotage, cooldowns and the game's map overlay, read for the observation |
| `MapGeometry.cs` | the `map_geometry` operation (bounds, walkable grid, line of sight) |
| `RoleViews.cs` | the role logic the game runs only for the client's own player, done for dummies (Scientist's vitals and recharge, Judge's overrule); the players' pets |
| `RewardFacts.cs` | read-only game facts for the optional rewards and the debug mode (kills, the body a meeting was called for, who started a sabotage, the Detective's interrogations, the Spirit Guide's messages, the Viper's dissolved bodies, the Noisemaker's alerts, room options); never part of the observation |
| `LocalPorts.cs` | with several copies of the game, shifts each copy's local room ports (`AMONGUSRL_UDP_OFFSET`); nothing otherwise |
| `MinigameOracle.cs` | read-only internals of the open minigame, returned by `ui_dump` for scripted test experts; never part of the observation |
| `Trace.cs` | read-only trace of the game's calls to role and meeting methods (`trace_log`), off until asked |

Threads: the socket runs on a background thread and only queues requests. Everything that touches the game runs on Unity's main thread, once per frame, in a postfix on `AmongUsClient.Update` (with `HudManager.Update` as a fallback). One request is served at a time.

## The fake mod

- A toy game (not Among Us) on a square world of side 20, with toy roles, vents and tasks. It exists so the package can be developed and tested without the game; the CI uses it.
- `parallel_env(...)` without `mod_address` starts one automatically on a free local port and stops it on `env.close()`.
- It speaks the same protocol and implements the director's admin operations (`status`, `host_local`, `add_dummies`, `tidy_lobby`, `start`, `set_roles`, `set_tasks`, `teleport`, `play_again`, `exit_to_menu`, `assist_config`, `release`, `vote`, `set_map`, `tasks_report`, `frame`, `pets`, `set_pet`). Other operations return an error, which the environment tolerates.
- It is deterministic for a given seed and uses `num_players`, `num_impostors` and `tasks_per_crew` from `reset`; the real game ignores them (see [Where the rules come from](#where-the-rules-come-from)).
- To run it on its own (port 7777):

```bash
uv run python -m amongus_rl.fake_mod
```

## The step cycle

```mermaid
sequenceDiagram
    participant A as Your code
    participant P as amongus_rl
    participant M as Mod
    participant G as Among Us
    A->>P: env.step(actions)
    P->>M: one "step" message
    M->>G: apply the actions (next frame)
    G-->>M: 5 physics ticks (default)
    M-->>P: the state after those ticks
    Note over M,G: strict mode: frozen until the next step
    P-->>A: observations, masks, rewards
```

1. `env.step(actions)` converts each agent's action to the wire format (`ActionSpec.to_wire`) and sends a single `step` message with every agent's action, ghosts included. A missing action is a no-op.
2. The mod reads the line, and on the next frame applies the actions: movement is stored per player, buttons, mouse, chat and menu choices are applied (table below).
3. The game runs for `FixedUpdatesPerStep` physics ticks (default 5, that is 1/6 s of game time), counted on the local player's physics update. A click in progress delays the end of the step until the game has seen it; a 2 s real-time limit ends the step if physics stops.
4. The mod replies with the state after those ticks. In strict mode (the default) it then sets `Time.timeScale = 0`: the game stays frozen until the next `step`, however long your code takes. With `realtime=True` the game keeps running. See [Time](../running/time.md).
5. The environment keeps the players of the previous state if the game removed them at the end, reads the screen with the `frame` operation if `pixels` is on, computes the rewards, builds each agent's observation and mask (from each player's `can`), and fills `infos`, metrics, the recording and the debug checks.

Besides `step`, the environment sends a few queries: `tasks_report` (cached, re-read every few steps or when a task is completed) and `frame` once per step with `pixels`. Queries never let game time pass.

## How actions reach the game

| Part | Local player (the game client's own player, `player_0`) | Dummies (the other players) |
|---|---|---|
| `move` | normalised velocity set on every physics tick (`PlayerPhysics.SetNormalizedVelocity`) | the same |
| `buttons` | the HUD button's own click (`ActionButton.DoClick()`; `use` calls `PlayerControl.UseClosest()`), only when `can` allows it | `kill` through `CmdCheckMurder`, `report` through `CmdReportDeadBody`, `use` as a timed task at the console, `vent` through the game's vent RPCs, `ability` through the role's own commands; other buttons do not exist without a HUD |
| `mouse` | a virtual pointer injected into the game's `Controller`, or a click delivered to the interface button under it | none (no screen) |
| `chat` | the game's free-chat field and send | the chat RPC |
| `target`, `sabotage`, `vent_to`, `images` | only with assistance: the game's vote command, the sabotage map's room methods, the vent's arrows, the Spirit Guide feed | the same game paths, only with assistance |

An action the game does not allow does nothing. Details: [Actions](../environment/actions.md), [Mouse](../environment/mouse.md).

## Reset and the match director

`env.reset()`:

1. connects and sends `hello` (the protocol version and the mod's features are checked);
2. with `auto_start=True`, runs the director: from the main menu it hosts a Local-mode room, waits for the local player, adds dummies, moves anyone stuck in furniture (`tidy_lobby`), presses Start and waits for the introduction to end. A finished match uses the game's "Play Again"; a match cut by truncation is left (`exit_to_menu`) and a new one is created;
3. sets the player names (`set_name`), the pets if the `pets` option asks for them (`set_pet`) and the assistance (`assist_config`);
4. sends `reset`, which (in strict mode) freezes the running match at its current state until the first step;
5. measures the map bounds (`map_geometry`) and builds the first observations.

## Where the rules come from

- Roles, tasks, the number of impostors, cooldowns, kill and report distances, light radius and vote options come from the game and the room's options.
- With the real game, `num_impostors` and `tasks_per_crew` do not change the room, and the `seed` passed to `reset` does not change the game's draws (roles, spawn positions). They only drive the fake mod; `num_players` sets how many dummies the director adds, and `map_name` selects the geometry file and, when the director creates the match, the room's map (a running match keeps its own).
- Rule-changing lab shortcuts exist for tests, off by default: [Rules and lab shortcuts](../environment/rules-and-lab-shortcuts.md).
