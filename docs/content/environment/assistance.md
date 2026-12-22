# Assistance levels

Assistance levels let the mod take over interface work (task minigames, sabotage repairs, the emergency button, votes and other menu choices) so you can train
one skill at a time. This page covers the three levels, the durations file `config/assist_tasks.yaml` and `AssistConfig`. The default level, `human`, assists
nothing.

## The three levels

| Level | What happens | Use it for |
|---|---|---|
| `human` (default) | the agent does everything with the keyboard and the [mouse](mouse.md); the menu-choice parts of the action are masked out | results that compare with a human player |
| `assisted` | interface work takes a configured amount of game time, then the mod finishes it through the game's own path; menu choices become action parts | isolating what you train: movement, strategy, meetings... |
| `instant` | as `assisted`, with every time set to 0: done on the next physics tick | tests and debugging |

Assistance changes how much interface work an action needs, never the game's rules. You still walk to the console, the game decides whether `use` reaches it,
the player cannot walk while the minigame is open, and the task advances through the game's own task path. Closing the minigame before the time is up cancels,
without completing anything.

## What each level changes

| Interface work | `human` | `assisted` and `instant` |
|---|---|---|
| a task minigame | operate it with the mouse ([Skeld tasks](../reference/tasks.md)) | keep it open for the task's time; the mod completes the step and closes it |
| a sabotage repair (lights, comms, reactor, oxygen) | operate the repair minigame | keep it open for the repair's time; the mod sends the update the minigame would send |
| the emergency button | click its big button | after `emergency_seconds` the mod presses it, as soon as the game's button is active |
| voting | portrait, confirm, then "Proceed" | the `target` part; "Proceed" is automatic |
| the Judge's overrule | the overrule button | `ability` + `target` |
| the Shapeshifter's target | a portrait in the menu | `ability` + `target` |
| choosing a sabotage | an icon on the sabotage map | the `sabotage` part |
| moving between vents | not available | the `vent_to` part |
| a Spirit Guide message | the panel, clicks, then `ability2` | the `images` part, sent to the nearest living player |

- The reactor needs two different players at its two consoles at the same time. The assisted repair keeps the reactor's minigame open until the other console is
  held too; if someone else fixes a sabotage first, the repair stops.
- The assisted emergency button waits for the game: at the start of a match the button is blocked, and the press happens when it unblocks (if the window is still
  open).
- The action parts behind menu choices are described in [Actions](actions.md).

## Choosing a level

```python
from amongus_rl import amongus_v1
from amongus_rl.assist import AssistConfig

env = amongus_v1.parallel_env(num_players=7, mod_address=("127.0.0.1", 7777), auto_start=True, map_name="Skeld",
                              assist=AssistConfig.from_yaml("config/assist_tasks.yaml", "assisted"))
```

`assist=` (also accepted by `single_agent_env`) takes:

| Value | Result |
|---|---|
| `None` (default) | the `human` level |
| an `AssistConfig` | as given |
| a `dict` | `AssistConfig(**value)`. `{"level": "assisted"}` has no tables, so every task and repair takes `default_seconds` (8 s) |
| a path (`str` or `Path`) | the YAML file, at the level written in it (`assisted` in the shipped file) |

## The durations file

`config/assist_tasks.yaml` gives the times in seconds of game time. Its keys:

| Key | Meaning | Shipped value |
|---|---|---|
| `level` | the level used when the file is loaded without one | `assisted` |
| `default_seconds` | time of a task that is in no table | `8` |
| `emergency_seconds` | the emergency button: time until the meeting is called | `3` |
| `meeting` | assisted voting through `target`, with automatic "Proceed" | `true` |
| `by_length` | time per task category: `Common`, `Short`, `Long` | `8`, `6`, `12` |
| `tasks` | time per task type, on every map | empty |
| `maps.<Map>.tasks` | time per task type on one map | an entry per map and type |
| `repairs` | time per sabotage repair: `lights`, `comms`, `reactor`, `oxygen` | `6`, `6`, `4`, `6` |
| `single_session` | task types whose minigame does all its steps in one opening | `CleanO2Filter`, `ClearAsteroids`, `StartReactor` |

- Order of resolution, most specific first: `maps.<Map>.tasks.<Type>`, then `tasks.<Type>`, then `by_length.<Category>`, then `default_seconds`. `<Map>` is the
  room's map as the game names it (`Skeld`, `MiraHQ`, `Polus`, `Airship`, `Fungle`); the category is the one the game reports for the task.
- The time counts per opening of the minigame. A task done at several consoles (Upload Data, Fuel Engines, Divert Power...) takes the time again at each
  console.
- A `single_session` task has many game steps done in one opening (6 leaves, 20 asteroids, 5 reactor rounds). Its time covers the whole session, and at the end
  the mod completes all the remaining steps at once.
- `meeting: false` keeps the rest of the assistance but gives `target` no votes: the local player then votes with the mouse. See the note on `AutoVote` below.
- The shipped times are provisional estimates per category, not measurements of people playing. Calibrate them for your needs. The Skeld's resolved times are
  in [Skeld tasks](../reference/tasks.md).
- To measure, the mod appends a line to `BepInEx/amongus-rl/task_durations.jsonl` in the game folder each time a task minigame closes: the task type, category,
  steps before and after, whether a step was completed, how long it stayed open in seconds of real time, whether the mod closed it, and the game speed at the
  time. It is meant for timing people who play at normal speed; ignore the lines the mod closed itself.

## AssistConfig

`amongus_rl.assist.AssistConfig` is a dataclass with the file's keys as fields:

| Field | Type | Default |
|---|---|---|
| `level` | `str` | `"human"` |
| `default_seconds` | `float` | `8.0` |
| `emergency_seconds` | `float` | `3.0` |
| `meeting` | `bool` | `True` |
| `by_length` | `dict[str, float]` | `{}` |
| `tasks` | `dict[str, float]` | `{}` |
| `maps` | `dict[str, dict[str, dict[str, float]]]` | `{}` |
| `single_session` | `tuple[str, ...]` | `()` |
| `repairs` | `dict[str, float]` | `{}` |

| Member | What it does |
|---|---|
| `active` | `True` unless the level is `human` |
| `seconds(map_name, task_type, length=None)` | the time of one opening, after the resolution order; `0` at `instant` |
| `repair_seconds(kind)` | the time of a repair; `default_seconds` for a kind not listed; `0` at `instant` |
| `to_payload()` | the dict sent to the mod at every `reset()` |
| `signature()` | a short id, `"<level>:<8 hex digits>"`, that changes with any value |
| `AssistConfig.from_yaml(path, level=None)` | loads a file; `level` overrides the file's |
| `AssistConfig.coerce(value)` | what `assist=` does with its argument |

Invalid values raise `ValueError`: an unknown level, a negative time, a category other than `Common`, `Short` or `Long` in `by_length`, or a kind other than
`lights`, `comms`, `reactor` or `oxygen` in `repairs`.

```python
from amongus_rl.assist import AssistConfig

cfg = AssistConfig(level="assisted", by_length={"Common": 8, "Short": 6, "Long": 12}, tasks={"SwipeCard": 4})
cfg.seconds("Skeld", "SwipeCard", "Common")    # 4.0: the type's entry wins over the category
cfg.seconds("Skeld", "FixWiring", "Common")    # 8.0: from the category
cfg.signature()                                # "assisted:" followed by 8 hex digits
```

## Results are tagged

Results obtained with assistance do not compare with the `human` level, or with another configuration. The environment marks them:

- `infos[agent]["assist"]` on `reset()` holds the signature (`human:...` at the default level);
- the episode record and recorded matches carry it too ([Metrics and recording](../bots/metrics-and-recording.md)).

## Dummy players

Dummy players have no screen, so they cannot operate minigames at any level. Their tasks and repairs always take the times of the configuration:

- a crew dummy (alive or a ghost) that presses `use` within reach of the console of a pending task stands still for the task's time; then the task advances
  through the game's own path. Who may use a console, from where and through which walls is decided by the game. Leaving the reach, a meeting or the end of the
  match cancels the work;
- a living crew dummy at the repair console of the sabotage in progress stands still for the repair's time, then the mod sends the update the repair minigame
  would send. On the reactor it stays until the sabotage clears, since the reactor needs a second player at the other console;
- impostor dummies do not do tasks (their tasks are fake in the game).

This holds at the `human` level too. With `assist=None`, every dummy task and repair takes `default_seconds` (8 s). To give the dummies the file's times while
your agent stays at the `human` level, load the file at that level:

```python
assist = AssistConfig.from_yaml("config/assist_tasks.yaml", "human")    # the agent uses the mouse; dummies use the file's times
```

Votes, sabotage choices, vent moves and Spirit Guide messages of dummies are menu choices, so they need the `assisted` or `instant` level.

## Things to know

- `close` and a click outside the window close the minigame, and that cancels an assisted task. A policy that presses `close` or clicks at random rarely keeps a
  minigame open long enough.
- The mod has two lab aids, off by default, that you can turn on per connection: `AutoCloseMinigames` closes minigames that are not tasks, repairs or the
  emergency button (the vitals, the Detective's notebook...) until your agent sends its first mouse event; `AutoVote` votes at random for players that cannot
  vote by themselves when meetings are not assisted (`meeting: false`, or dummies at the `human` level). Details:
  [Rules and lab shortcuts](rules-and-lab-shortcuts.md#meeting-and-minigame-aids).
- The fake mod accepts the levels too, with its toy rules.
