# Mod protocol

The wire protocol between the Python package (client) and the mod inside the game (server). You need it to change the mod, write another client, or debug a session; the environment hides it otherwise. The fake mod speaks the same protocol.

## Transport

- TCP on the loopback interface only: `127.0.0.1`, port 7777, or the value of the `AMONGUSRL_PORT` environment variable seen by the game process.
- UTF-8, one JSON object per line (JSON Lines, `\n`). Every message has a `type`.
- Strict request and reply: the client sends one line and waits for exactly one line back (except `close`, which gets no reply).
- One client at a time: the mod serves a connection until it closes, then accepts the next. A second client waits in the queue meanwhile.
- No authentication. See [Security and trust](../project/security.md).
- Protocol version: `2`, in `src/amongus_rl/protocol.py` (`PROTOCOL_VERSION`) and `mod/AmongUsRL/Plugin.cs` (`ProtocolVersion`). `ModClient.hello()` raises `ModError` when they differ.

A session:

```text
-> {"type":"hello"}
<- {"type":"hello","protocol":2,"mod_version":"0.1.0","features":[...],...}
-> {"type":"reset","seed":0,"config":{"num_players":7,"pause_between_steps":true,"human_ui":true}}
<- {"type":"state","tick":0,"phase":"playing","players":[...],...}
-> {"type":"step","actions":{"player_0":{"move":3,"buttons":["use"]},"player_1":{"move":7}}}
<- {"type":"state","tick":1,...}
-> {"type":"close"}
```

From Python, `ModClient` wraps it:

```python
from amongus_rl.client import ModClient

client = ModClient("127.0.0.1", 7777)          # timeout=30.0 seconds by default
print(client.hello()["features"])
state = client.admin("status")                 # every admin op: client.admin(op, **params)
print(state["phase"], [p["id"] for p in state["players"]])
client.close()
```

## Messages

| Request `type` | Reply | Purpose |
|---|---|---|
| `hello` | `hello` | version and capabilities |
| `reset` | `state` | start an episode and set run-time options |
| `step` | `state` | apply every player's action, run one step |
| `admin` | `state` or an op-specific `type` | match control, queries, diagnostics, lab shortcuts |
| `close` | none | end the session |

Errors come back as `{"type": "error", "message": "..."}`; `ModClient` raises `ModError` with the message. Unknown types answer `unknown type`, unknown admin operations `unknown op: <name>`. A line that is not valid JSON, or is not an object with a string `type`, also gets an `error` reply, and the connection stays open. Some queries report a soft failure inside their own reply instead (an `error` field in `map_geometry`, `frame`, `set_option`, `sabotage_probe`).

## Hello

| Field | Meaning |
|---|---|
| `protocol` | protocol version (`2`) |
| `game_version` | the game's version string |
| `mod_version` | `0.1.0` (`fake` for the fake mod) |
| `features` | `body_positions`, `spirit_msg`, `frame`, `light_radius`, `dummy_actions`, `meeting`, `sabotage_info`, `cooldowns`, `reward_facts`, `judge_overruled`, `role_facts`, `closed_doors` (where each closed door is), `cooldown_full` (the full duration of each cooldown). The environment refuses a mod that lacks what it needs (`reward_facts`, `judge_overruled` and `role_facts` only when a reward term that reads them is turned on) |
| `map_size` | provisional `20.0`; the environment measures the real bounds with `map_geometry` |
| `step_game_seconds`, `fixed_delta_time` | game time of a step, and of one physics tick |
| `time_scale`, `pause_between_steps` | the values in use |
| `graphics` | how the game is running: `batch_mode`, `device`, `width`, `height`, `fullscreen`, `quality`, `target_fps`, `args`, `cameras` (the environment derives `env.game_mode` from it) |

The fake mod sends only `protocol`, `game_version` (`toy`), `mod_version`, `features` (without `dummy_actions`) and `map_size` (plus `graphics` when a test passes `FakeModServer(graphics=...)`).

## Reset

`{"type": "reset", "seed": int | null, "config": {...}}`. The reply is the state.

It sets the step counter (`tick`) to 0 and clears the chat log, the Spirit Guide inboxes, the dummies' vent and ability state, the stored meeting result and the episode's hidden facts (`kills`, `failed_kills`, `interrogations`, `spirit_messages`, `dissolves`, `noisemaker_alerts` and who started the active sabotage). The real mod does not use `seed` (the game makes its own draws); the fake mod does.

| `config` key | Type | Effect |
|---|---|---|
| `num_players` | int | its presence marks an episode reset: in strict mode, a match in progress is frozen at this state until the first step. Without it (a speed-only reset, as the director sends) the game is not frozen. The value is not used by the real mod |
| `time_scale` | float | game speed (`[Test] TimeScale`) |
| `pause_between_steps` | bool | `true` strict, `false` realtime (`[Environment] PauseBetweenSteps`); the environment always sends it |
| `fixed_updates_per_step` | int | physics ticks per step (`[Environment] FixedUpdatesPerStep`) |
| `exact_fast_steps` | bool | `[Test] ExactFastSteps` |
| `uncap_frame_rate` | bool | `[Test] UncapFrameRate` |
| `mute_audio` | bool | `[Test] MuteAudio` |
| `skip_countdown` | bool | `[Test] SkipCountdown` |
| `disable_game_end` | bool | `[Test] DisableGameEnd` |
| `human_ui` | bool | the local player operates minigames, votes and "Proceed" by mouse: turns off the `AutoCloseMinigames`, `AutoVote` and `AutoProceed` aids for it. The environment sends `true` at the `human` assistance level |
| `auto_vote`, `auto_proceed`, `auto_close_minigames` | bool | switch the mod's meeting and minigame aids for this connection (defaults: off, on, off); see [Rules and lab shortcuts](../environment/rules-and-lab-shortcuts.md#meeting-and-minigame-aids) |
| `show_pointer` | bool | draws the virtual pointer on screen (demos) |
| `perf` | bool | writes a `[perf]` timing line to the log every 200 steps |
| `num_dummies` | int | adds that many dummies (host only, in a room) |

The environment also sends `num_impostors` and `tasks_per_crew` (used by the fake mod only) and everything in `parallel_env(mod_config=...)`. The bracketed names are the [config file](mod-config.md) entries the key overrides. Run-time values last for the connection only: when the client disconnects, the mod goes back to the config file's values, turns off assistance and the virtual mouse, and releases the pause.

## Step

`{"type": "step", "actions": {"<player>": Action, ...}}`, where `<player>` is `player_N` or `local`. Players that are unknown or not controllable from this game client are ignored; a player without an entry does nothing. The reply is the state after the step's physics ticks.

Every Action field is optional:

| Field | Value | Notes |
|---|---|---|
| `move` | int `0`..`8` | `0` still; `1`..`8` clockwise from up: up, up-right, right, down-right, down, down-left, left, up-left |
| `buttons` | list of names | `use`, `report`, `kill`, `vent`, `sabotage`, `ability`, `ability2`, `pet`, `map`, `admin`, `close`; several in one step. The local player's are applied in the order `close`, `map`, `sabotage`, `use`, `report`, `kill`, `vent`, `ability`, `ability2`, `pet`, `admin`, each only if `can` allows it |
| `mouse` | `{"event", "x", "y"}` | event `none`, `move`, `press`, `release` or `click`; `x`, `y` in `[0, 1]`, origin at the top-left corner of the screen. Local player only; events other than `move` only while an interface is open |
| `chat` | string | trimmed and cut to 100 characters; sent only while the game shows the chat button |
| `target` | `player_N` or `skip` | assistance only: vote, or an ability's target |
| `sabotage` | `lights`, `comms`, `reactor`, `oxygen`, `heli`, `seismic`, `mushroom`, `door_0`..`door_15` | assistance only; `sabotage_doors` in the state maps each door slot to a room |
| `vent_to` | `left`, `center`, `right` | assistance only, inside a vent |
| `images` | up to 3 ints `0`..`55` | assistance only: a Spirit Guide message |

What each part does in the game: [Actions](../environment/actions.md) and [Mouse](../environment/mouse.md).

## State

Every `reset`, `step` and most `admin` replies carry the full state: `{"type": "state", ...}`. The [spaces reference](spaces.md) (section 2.2) lists every state and player field; the test `tests/test_spaces_doc.py` fails if the fake mod sends a field that `protocol.py` does not document. Things to know:

- `phase` is `lobby`, `playing`, `meeting` or `ended`; the real mod also sends `menu` outside a room. After the game decides the winner the phase stays `ended` until the lobby, the menu or a new match.
- When a match ends the game may remove the characters, so `players` can be shorter or empty.
- `ui` is empty unless the local player has an interface open; `meeting` is `null` outside a meeting with no stored result; `minimap` and `spirit_msg` are `null` when there is nothing to show.
- Some fields are hidden information that the environment uses only for the [rewards](../environment/rewards-and-episodes.md#intermediate-rewards) and the [debug mode](../environment/debug-mode.md), never for an observation: `kills`, `failed_kills`, `interrogations`, `spirit_messages`, `dissolves`, `noisemaker_alerts`, `meeting.body`, `sabotage_info.by` and each player's `protected_by` and `overruled`. The real mod records them with Harmony hooks on the game's own methods (`PlayerControl.MurderPlayer`, `MeetingRoomManager.AssignSelf`, `SabotageSystemType.UpdateSystem`, `DetectiveRole.Interrogate`, `ViperDeadBody.FixedUpdate`, `NoisemakerRole.NotifyOfDeath`, and the Spirit Guide's send) and reads `protectedByGuardianId` and the Judge role's `HasAlreadyOverruledThisMeeting`; the hooks only read. `room_options` (`task_bar_mode`, `confirm_ejects`) comes from the options the game uses in the match (`LogicOptions`).

Each player's `can` (what is valid now; it becomes the action mask):

| Key | Type | Meaning |
|---|---|---|
| `use`, `report`, `kill`, `vent`, `sabotage`, `ability`, `ability2`, `pet`, `map`, `admin`, `close` | bool | the HUD button is usable now (dummies: what the game logic allows without a HUD) |
| `mouse` | bool | an interface that accepts clicks is open (minigame, meeting, map or chat) |
| `chat` | bool | the game accepts a chat message now |
| `targets`, `skip` | list, bool | valid `target` values (assistance only; empty otherwise) |
| `sabotages` | list | valid `sabotage` names (assistance only) |
| `vent_to` | list | valid vent exits (assistance only) |
| `spirit` | bool | a Spirit Guide message can be sent now (assistance only) |

## Admin operations

`{"type": "admin", "op": "<name>", ...params}`. Unless stated, the reply is the state.

Match control:

| Op | Params | What it does |
|---|---|---|
| `status` | | nothing; returns the state |
| `release` | | lets the game run until the next step (the director's waits) |
| `host_local` | | from the main menu, opens a Local-mode room (menu automation, up to 30 s; poll `status` for the `lobby` phase) |
| `add_dummies` | `n` (default 6) | adds dummies (host only, in the lobby) |
| `tidy_lobby` | | moves players whose body is inside a wall or furniture to the nearest free point |
| `set_map` | `map`: id or map name | the room's map (host option, in the lobby) |
| `start` | | presses Start (the normal 5 s countdown unless `SkipCountdown`) |
| `play_again` | | presses "Play Again" on the end screen (up to 30 s) |
| `exit_to_menu` | | leaves the room |
| `set_name` | `player` (default `local`), `name` | the display name, through the game's `RpcSetName` |
| `set_pet` | `player` (default `local`), `pet` | equips a pet through the game's `RpcSetPet`, for this match only, and only one the game lists as unlocked for the account; reply `set_pet` with `ok`, `error` and `unlocked` (the environment's `pets` option) |
| `assist_config` | `config` | the assistance level and durations, see [Assistance](../environment/assistance.md) |
| `vote` | `player` (default `local`), `target` (`player_N` or `skip`) | votes through the game's own vote command while voting is open (the environment uses the `target` action instead) |

Queries (read-only):

| Op | Params | Reply |
|---|---|---|
| `tasks_report` | | `tasks_report`: every player's tasks (type, `type_id` = its number in the map's task list, room, step, console positions), the map's consoles, system consoles, vents, the map's task list and the room's task counts |
| `frame` | `width` (default 128, 8..1920), `height` (default 72, 8..1080) | `frame`: `width`, `height`, `format` (`rgb8`), `rgb` (base64, row 0 at the top), `aspect_ok`, camera details. Use the window's aspect ratio |
| `map_geometry` | `what`: `meta` (default), `rows`, `probe`, `colliders`, `los` | `meta`: bounds, body shape, rooms, doors, spawn points. `rows` (`x0`, `y0`, `res`, `nx`, `row0`, `row1`, optional `layers` or `mask`, `pad`, `wall`): walkable bits, base64, least significant first. `probe` (`x`, `y`, `r`): colliders near a point. `colliders`: per-layer summary. `los` (`pairs` of `[x1, y1, x2, y2]`): the game's own line-of-sight test |
| `get_options` | | the room's options and whether votes are anonymous |
| `ui_dump` | | menu, minigame, meeting and pointer details, and the buttons on screen |
| `role_dump` | `player` | a player's role state (target, cooldown, Judge, Detective, Tracker, Scientist battery details), its pet and its HUD buttons |
| `pets` | | `pets`: `unlocked` (the pet ids the game lists as unlocked for this account: the free ones and those the account owns) and what each player wears |
| `map_consoles`, `bodies_dump`, `sabotage_log`, `in_wall` | | map tables, bodies in the scene, recent system updates, players stuck in walls |
| `trace_log` | `on`, `clear` (optional bools) | `trace_log`: turns the trace of the game's role and meeting calls on or off and returns its lines |

Lab shortcuts and display (tests and demos only; the environment's defaults never send them; see [Rules and lab shortcuts](../environment/rules-and-lab-shortcuts.md)):

| Op | Params | What it does |
|---|---|---|
| `set_roles` | `roles`: `{"player_1": "Engineer", ...}` | forces roles, overriding the game's draw |
| `set_tasks` | `player`, `types`: each one a `type_id` of `tasks_report`, or a task type name (`"Type#k"` = its k-th instance, from 0) | gives a player exactly these tasks |
| `complete_tasks` | `player` | completes a player's tasks; reply `complete_tasks` with `completed` |
| `teleport` | `player`, `pos`: `[x, y]` | places a player's body there, or at the nearest free point |
| `kill` | `player` (victim), `by` (optional killer) | kills through the game's kill RPC |
| `set_option` | `name` (a room option: on/off, e.g. `AnonymousVotes`, or a number, e.g. `KillCooldown`), `value` | changes a room option; reply `set_option` |
| `spirit_lab` | `images` (optional) | delivers a Spirit Guide message to the local player; reply `spirit_lab` |
| `sabotage_probe` | optional `system`, `byte`, `player`, `click_doors` | reads the sabotage systems and the timer of each room's doors; can send one raw system update, or click a room's doors in the open sabotage map; reply `sabotage_probe` |
| `screenshot` | `path` | saves the screen as a PNG in `BepInEx/amongus-rl/screenshots/`, named after the file name of `path` (any folder in `path` is ignored); replies with the saved path |
| `demo_label` | `text` | draws a label at the top of the screen (empty text removes it) |

`player` accepts `local` or `player_N` and defaults to `local`.

## Pause and timing

- In strict mode the game is frozen between steps with no timeout. Only these operations let game time pass, until the next step: `release`, `host_local`, `play_again`, `start`, `exit_to_menu`, `set_map`, `add_dummies`, `tidy_lobby`, `set_roles`, `set_name`, `set_option`, `set_tasks`, `complete_tasks`, `teleport`, `kill`, `vote`, `spirit_lab`, `set_pet`. Queries never do. `tests/test_mod_pause_policy.py` locks this.
- The move command of a player stays in force for 1 s of real time without a new step (it matters only in realtime mode).
- A step ends after `FixedUpdatesPerStep` physics ticks, or after 2 s of real time if physics stops.

## Safety lock

When the [safety lock](../project/security.md#where-the-mod-operates) is engaged, every request, `hello` included, is answered with `{"type": "error", "message": "blocked: <reason>"}`, and the mod controls nothing.

## Logs

The mod writes to the BepInEx log (`BepInEx/LogOutput.log` in the game folder) with a tag per area, for example `[lock]`, `[pause]`, `[phase]`, `[admin]`, `[auto]`, `[dummies]`, `[assist]`, `[action]`, `[lab]`, `[meeting]`, `[stamp]`, `[ports]`, `[perf]`. About every 2 s, while there are players, it also writes the current state as a `[test A]` line.
