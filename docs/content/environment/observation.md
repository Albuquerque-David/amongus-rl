# Observation

What each agent receives at every `reset()` and `step()`: the keys of the observation, what a human-only observation means in practice, the field of view,
what changes for ghosts, and the `infos` dict. The exact index of every entry is in the [Full reference](../reference/spaces.md).

## The principle

An agent observes only what a person in that player's seat could see on the screen or know. In practice:

| The agent gets | The agent never gets |
|---|---|
| its own position, role, tasks, cooldowns and whether it is inside a vent | another player's role (an impostor only learns who the other impostors are) |
| the floor plan, and the vents within its field of view (impostors and the Engineer know all of them) | anyone, or any body, outside its field of view |
| the players and bodies in its field of view now | where the hidden players are, or who has died before a meeting shows it (except what a Scientist's open vitals show, as in the game) |
| what the meeting screen shows (who voted, the votes, who was ejected) | another player's tasks or task progress |
| the sabotage alert and its countdown, and the closed doors in its field of view (impostors know all of them, and the sabotage cooldown) | who sent a Spirit Guide message |
| the chat, and the Spirit Guide messages addressed to it | what another player sees on their screen (`ui`, `pixels`, `minimap` are its own) |

The full state with every player is `env.state()`, for centralised training only (see [Environment overview](overview.md#full-state)).

## Keys at a glance

Every value is a NumPy array; `env.observation_space(agent)` is the matching `gymnasium.spaces.Dict`. Shapes are for 7 players (N = 7).

| Key | Shape | Present | What it is |
|---|---|---|---|
| `obs` | `(71,)` = `35 + 6 * (N - 1)` | always | you, then one block per other player |
| `map` | `(6, 32, 32)` | unless `map_view=False` | top-down layers around you |
| `minimap` | `(3, 64, 64)` | unless `map_view=False` | the game's own map of the ship, while you have it open |
| `ship` | `(3, 64, 64)` | only with `ship_view` (off by default) | the whole ship, always on, with the consoles of your pending tasks |
| `tasks` | `(16, 144)` | always | your task list, as in the HUD |
| `meeting` | `(103,)` = `12 + 5N + N(N + 1)` | always | the meeting screen: state, votes, who was ejected |
| `sabotage` | `(26,)` | always | the sabotage alert and countdown, the closed doors you know of, and (impostors) the cooldown |
| `spirit` | `(3, 3, 56)` | always | the Spirit Guide messages you see |
| `ui` | `(32, 5)` | always | the clickable elements of your open interface |
| `vitals` | `(N, 3)` | only with `extra_obs` (off by default) | what your own vitals show while they are open (the Scientist) |
| `pet` | `(2,)` | only with `extra_obs` (off by default) | whether you wear a pet and are petting it |
| `pixels` | `(H, W, 3)` | with `pixels=(H, W)` | the game screen, downscaled |
| `action_mask` | dict of `int8` arrays | always | what is valid now |

All keys are `float32` in [0, 1], except `obs` (in [-1, 1]), `pixels` (`uint8`, 0 to 255) and `action_mask`.

## Field of view

Whether you see another player or a body (the `visible` flag of `obs`, and the `others` and `bodies` layers of `map`):

- **Alive:** it is within your light radius, nothing that blocks light lies between you, and the game draws it for you: a ghost, a player inside a vent and an invisible Phantom are never shown to a living player.
  - The radius is your `light_radius`, computed by the game every step (`ShipStatus.CalculateLightRadius`): it depends on your role, a lights sabotage and the
    room's vision options. The fake mod has no light radius, so `vision_radius` is used.
  - What blocks light is the game's `Shadow` layer, taken from the [map geometry](map-and-navigation.md#map-geometry). On the Skeld this test agrees with the
    game's own line-of-sight test on about 98.8% of the pairs and never sees through what the game blocks.
  - With `map` on, `vision_radius` (default 8) also caps the radius: raise it if your room's vision options give a larger light radius.
  - A closed door blocks light too, with the collider the game turns on for it: nobody and nothing behind it is seen, and the `visible` layer of `map` stops there. The door
    itself is seen.
  - With `map_view=False` there is no geometry: only the radius counts, and walls do not hide anyone.
- **In a meeting:** everyone is at the table, so every player is visible.
- **Ghost:** unlimited vision: every player and every body, at any distance and through walls.

The `pixels` image carries the game's own light and shadow mask.

> **Note:** a shapeshifted player is still reported under their real identity, while the game draws them as the player they imitate.

## Ghosts

A player who dies becomes a ghost and keeps playing (see [Rewards and episodes](rewards-and-episodes.md)). Their observation changes like a ghost's screen:

- `alive` becomes 0 and the role one-hot switches to the ghost role the game assigns (`CrewmateGhost`, `ImpostorGhost`, `GuardianAngel` or `SpiritGuide`);
  `is_crew` and `is_impostor` keep the team.
- Unlimited vision: every block of `obs` is visible, `others` shows every living player in the window and `bodies` every body.
- In `map`, `walkable` becomes the rectangle a ghost can fly over (through walls and furniture, up to the map's outer limit) and `visible` covers all of it.
- The action mask comes from the game: walking, tasks (crewmate ghosts), chat and the ghost abilities. See [Actions](actions.md).

## The obs vector

### You

The first 35 entries:

| Fields | What they are |
|---|---|
| `x`, `y` | your position divided by `env.map_size` (a player knows where they are on the map) |
| `alive`, `is_crew`, `is_impostor` | life and team |
| `tasks_left` | fraction of your tasks not done (0 if you have none) |
| `time` | `tick / max_cycles`, capped at 1: how close the truncation is |
| `ph_lobby`, `ph_playing`, `ph_meeting`, `ph_ended` | the phase, one-hot |
| `in_vent`, `ui_open` | inside a vent; an interface is open (minigame, map, chat...) |
| `role_*` | your exact role, one-hot over the game's 15 roles (`Crewmate`, `Impostor`, `Scientist`, `Engineer`, ... `SpiritGuide`) |
| `spirit_recent_0` to `_2` | how fresh each visible Spirit Guide message is (see [Spirit Guide messages](#spirit-guide-messages)) |
| `cd_kill`, `cd_ability`, `cd_ability2`, `cd_sabotage` | remaining fraction of each cooldown, 0 = ready |

Each cooldown is a fraction of its full duration in the room's options (`KillCooldown`, the role's cooldown, the sabotage system's own delay), so the same value always
means the same number of seconds. A match starts with 10 s of kill cooldown, for example, which reads 0.4 in a room with a 25 s cooldown. `cd_ability` also counts down a running
effect (shapeshifted, invisible, tracking, in a vent), so its scale is the longer of the role's cooldown and duration. When the game does not report the full duration
(`cd_ability2`), the scale is the largest value seen in the episode. For the local player the seconds are the number the HUD button shows; for dummy players, the game's own timers.

### Other players

Then one block of 6 entries per other player, in agent order, skipping yourself: for `player_2` in a 7-player match, the blocks are `player_0`, `player_1`,
`player_3`, ..., `player_6`.

| Field | Value |
|---|---|
| `visible` | 1 if the player is in your [field of view](#field-of-view) |
| `rel_x`, `rel_y` | their position minus yours, divided by `2 * env.map_size` (the 2 keeps far-away players, seen by ghosts or in meetings, inside [-1, 1]); 0 if not visible |
| `alive` | 1 if alive; 0 if not visible |
| `teammate` | 1 only if both of you are impostors, visible or not |
| `spoke` | 1 if they have a message you can read among the recent chat messages (a ghost's messages count only for ghosts), visible or not |

A block out of view carries nothing but `teammate` and `spoke`.

### Decoding the vector

`env.layout` reads the vector by field name:

```python
from amongus_rl import amongus_v1
from amongus_rl.layout import SLOT_FIELDS

env = amongus_v1.parallel_env(num_players=7, num_impostors=2)
obs, infos = env.reset(seed=0)
o = obs["player_0"]["obs"]
me = env.layout.self_view(o)                      # {"x": ..., "alive": 1.0, "role_Crewmate": 1.0, ...}
others = [a for a in env.possible_agents if a != "player_0"]
for agent, row in zip(others, env.layout.slots(o)):        # one row of 6 per other player
    print(agent, dict(zip(SLOT_FIELDS, row.tolist())))
```

## Map and minimap

- `map`: six layers (`walkable`, `visible`, `others`, `bodies`, `tasks`, `vents`) of a 16 x 16-unit window centred on you, north up.
- `minimap`: the game's own map of the whole ship (`floor`, `you`, `tasks`), only while you have it open with the `map` button.
- `ship` (optional): the whole ship with the same three layers, always on. Off unless you pass `ship_view="centered"` or `ship_view="fixed"`.

All three need the map geometry with the real game. Layers, options and how they are built: [Map and navigation](map-and-navigation.md).

### Why `ship` exists

A human knows where the tasks are: the game's map shows an icon at each one, and a player opens it whenever they need it. The agent has two views of that, and each falls
short:

- the local `map` marks the consoles of your pending tasks (`tasks` layer), but only those within its window, 8 units from you;
- the `minimap` shows the whole ship, but it is all zeros until the agent presses the `map` button, and again once it closes the map. A policy without memory forgets
  what it showed, so it sees the far tasks only on the steps the map is open.

`ship` stands for that map picture, the floor plan with you and your pending tasks, present at every step, so the agent neither has to open the map nor remember it. The
two versions differ in how the picture is framed:

| Version | Framing | What the policy has to do |
|---|---|---|
| `fixed` | the same picture as `minimap`: north up, the ship's bounding square fitted into the image (about 0.66 units per cell on the Skeld), the same at every step | compare the cell of `you` with the cells of `tasks` |
| `centered` | 1 unit per cell, centred on you (your cell is row 31, column 32), north up; the picture moves with you | read the direction to a task from where its dot lies relative to the centre |

`centered` covers about 32 units around you, so a console farther than that is not drawn; `fixed` always shows the whole ship.

## Tasks

`tasks` is your task list as the HUD shows it, one row per line, sorted by task id; empty rows are zeros.

| Columns | What they are |
|---|---|
| 0 to 2 | `present`, `done`, `progress` (current step / the task's steps) |
| 3 to 84 | the task type, one-hot over the game's `TaskTypes` |
| 85 to 143 | the room, one-hot over the game's `SystemTypes` |

- An impostor sees their fake tasks, as in the HUD.
- During a sabotage its repair appears as one more line; it is not one of your tasks and `tasks_left` does not count it. HUD text lines that are not tasks
  (a role's hint) are left out.
- `amongus_rl.layout.task_row_type(row)` and `task_row_room(row)` give a row's type and room as the game's names.
- The list is read again when any player completes a task, otherwise every 12 steps, so the progress inside a multi-step task can lag about 2 seconds of game
  time.

Every task, with how it is done: [Tasks](../reference/tasks.md).

## Meeting

`meeting` holds what the game's meeting screen shows, during a meeting and, as the last result, until the next one starts.

- **Scalars:** a meeting is active; its state (discussion, voting, results); the anonymous-votes option; results available; the results are from the last
  meeting; tie; skip votes; nobody ejected; whether the game said if the ejected player was an impostor (the Confirm Impostor option) and its answer.
- **Per player:** dead; has voted (the vote sticker is public); reported the body or called the meeting; votes received (after the count); ejected.
- **Who voted for whom:** an N x (N + 1) matrix (rows = voters, last column = skip), filled only when anonymous votes are off, as on the game's screen. With
  anonymous votes you get only the count per player.
- During a meeting every player is visible in `obs`.

## Sabotage

`sabotage` is the alert on the screen:

- which sabotage is active, one-hot: `lights`, `comms`, `reactor`, `oxygen`, `heli`, `seismic`, `mushroom`, plus `active`;
- `countdown`: the time left, for the sabotages that have one;
- `cooldown`: the sabotage system's cooldown, for impostors only: a crewmate always gets 0, since the game shows it on the sabotage button;
- `door_0` to `door_15`: the closed doors you know of, one slot per door room of the current map. An impostor knows them all. A living crewmate knows only the ones in its
  field of view (the same test as for players), and none during a meeting; a ghost sees the whole ship.

**Communications sabotaged.** As on the game's screen, a crewmate (alive or a ghost) loses its task list: `tasks` keeps only the line of the repair. An impostor keeps its list. The task
icons disappear for everyone: the task layer of `map` and `ship` shows only the repair's console, and `minimap` shows no icon.

## Spirit Guide messages

A Spirit Guide (a ghost role) sends a living player a message of up to 3 images, out of the game's set of 56. The game shows it in the recipient's HUD for a few
seconds; a new one shows at most every 3 s and up to 3 are visible at once.

- `spirit` `(3, 3, 56)`: message `k` (0 = the newest) x image position `j` x the image's index, one-hot. All zeros = no message.
- `spirit_recent_0` to `_2` in `obs`: 1 when the message just appeared, falling to 0 as it fades.
- `infos[agent]["spirit_images"]`: the images of the messages that appeared in this step, in order of arrival.
- There is no sender anywhere: the game does not show it either.
- A dummy player receives messages like the local player: the game would drop a message sent to a dummy (it has no network client), so the mod keeps it when
  it is sent and replays the game's queue and fade-out.

## Clickable elements: ui

`ui` lists up to 32 clickable elements of the open interface (a minigame, the meeting, a menu): `x`, `y`, `w`, `h` normalised on the screen (origin at the
top-left) and `kind / 9`. Their names come in `infos[agent]["ui"]`. Only the local player has a screen; the other agents get zeros. How to click them:
[Mouse](mouse.md).

## Action mask

`action_mask` has one 0/1 array per part of the action (`move`, `buttons`, `mouse_event`, `chat`, `target`, `sabotage`, `vent_to`, `images`), computed from
what the game allows now. `env.action_space(agent).sample(mask=obs[agent]["action_mask"])` respects it. Details: [Actions](actions.md).

## Optional keys: extra_obs

`extra_obs` adds keys that are off by default, so the default observation space does not change: `extra_obs=("vitals", "pet")` turns both on.

- `vitals` `(N, 3)`: row `i` is `player_i`, one-hot over `alive`, `dead`, `disconnected`, the three states the game's vitals panel shows. It is filled only
  while your own vitals panel is open: a Scientist's `ability`, or, for the local player, `use` at the vitals console of the maps that have one (not the
  Skeld). All zeros otherwise, and while communications are sabotaged (the game hides the panels then). For the local player the rows are read from the game's open vitals panels; for a dummy Scientist, which has no screen,
  from the same player data the panels read, while the mod keeps its vitals open under the game's battery rules ([Actions](actions.md#the-local-player-and-dummy-players)).
  A death shows on the vitals at once, before any meeting, as it does in the game; nothing in it says who killed.
- `pet` `(2,)`: `has_pet` (you wear a pet) and `petting` (you are petting it now). Only about yourself; see [Pets](actions.md#pets).

## Screen pixels

`pixels=(height, width)` adds the game screen, downscaled: `uint8` RGB, row 0 at the top.

- Each side must be at least 8 (the mod accepts up to 1920 x 1080). Use the game window's aspect ratio, e.g. `(72, 128)` for 16:9; another ratio changes the
  framing.
- The image includes the game's light and shadow mask (lights out, walls hiding what is behind them), also with no window.
- Only the local player has a screen: it gets the image, the other agents get zeros. On the fake mod, `player_0` gets a toy image that only tests the path.
- The game must draw: `window`, `small` or `offscreen`. With `headless`, `reset()` raises `RuntimeError`. See [Execution modes](../running/execution-modes.md).
- Each step costs one more request to the mod.

## The infos dict

`infos[agent]` carries what is not part of the observation.

| Key | When | What it is |
|---|---|---|
| `names` | every `reset()` and `step()` | the players' display names; index `i` is `player_i` (see [Player names](overview.md#player-names)) |
| `assist` | `reset()` | the assistance level's signature, e.g. `"human:af69f424"` |
| `chat` | every `step()` | the chat messages new in this step, e.g. `[{"from": "player_3", "text": "hi", "tick": 120, "dead": false}]`. A message written by a ghost (`dead`) reaches only ghosts: a living agent does not get it, and its `spoke` flags do not count it. The vector only says who spoke (`spoke`) |
| `game_time` | every `step()` | game time the step took, in seconds: `{"elapsed", "nominal", "skipped"}`. See [Time](../running/time.md) |
| `winner` | the step a match ends | `"crew"` or `"impostor"` |
| `episode` | the last step (end or truncation) | `{"r", "l", "t", ...}` in the Gymnasium / Stable-Baselines3 format, plus the match's and the player's fields. See [Metrics and recording](../bots/metrics-and-recording.md) |
| `spirit_images` | the step a message appears, for its recipient | a list of image-index lists |
| `ui` | each step an interface is open, local player only | the names and geometry of the clickable elements |
| `debug` | with `debug` on | `{"reward_terms", "reward_deferred", "reward_released", "reward_pending", "issues"}`. See [Debug mode](debug-mode.md) |

## Seeing it in practice

`scripts/show_step.py` prints everything one `step()` returns for one agent, with the arrays decoded into words (more in [Debug mode](debug-mode.md)):

```bash
uv run --extra viz python scripts/show_step.py --game fake
```
