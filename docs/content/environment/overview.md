# Environment overview

This page covers the Python API: the two environments, every constructor parameter, the `reset`/`step` loop, what `step()` returns, agents, the episode
lifecycle, the full state and player names. What each agent observes is in [Observation](observation.md); what it can do is in [Actions](actions.md).

## Two interfaces

| Function | Returns | Use it for |
|---|---|---|
| `amongus_v1.parallel_env(**kwargs)` | `AmongUsParallelEnv`, a [PettingZoo](https://pettingzoo.farama.org) `ParallelEnv` | multi-agent RL: every player is an agent and all act at the same time |
| `amongus_v1.single_agent_env(agent="player_0", bot="rule", bot_options=None, **kwargs)` | `SingleAgentEnv`, a [Gymnasium](https://gymnasium.farama.org) `Env` | single-agent RL: you control one player, scripted bots play the others |

Both take the same keyword arguments (below). Without `mod_address` they start the **fake mod**, a toy game that runs in-process and needs nothing installed
(it is not Among Us); with `mod_address` they drive the real game through the mod.

```python
from amongus_rl import amongus_v1

env = amongus_v1.parallel_env(num_players=5, num_impostors=1)        # fake mod
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {a: env.action_space(a).sample(mask=obs[a]["action_mask"]) for a in env.agents}   # random valid actions
    obs, rewards, terminations, truncations, infos = env.step(actions)
print(infos["player_0"]["episode"])                                    # per-episode statistics, on the last step
env.close()
```

The same with the real game (set up in [Game setup](../getting-started/real-game.md)):

```python
env = amongus_v1.parallel_env(
    num_players=7,
    mod_address=("127.0.0.1", 7777),   # the mod inside the running game
    auto_start=True,                   # reset() creates the room, adds the dummy players and starts the match
    map_name="Skeld",                  # the map geometry for the `map` observation (or pass map_view=False)
)
```

The environment's name is `amongus_v1` (`env.metadata["name"]`). A change to the observations, actions or rewards becomes a new version, `amongus_v2`.

## Parameters

| Parameter | Default | What it does |
|---|---|---|
| `num_players` | `4` | players, and so agents (at least 3). With the real game: your own player plus `num_players - 1` dummy players added by the mod. `reset()` raises `RuntimeError` if the match has a different number |
| `num_impostors` | `None` (the fake mod uses 1) | impostors: at least 1 and less than half the players. Applied by the fake mod only; with the real game the room's own settings decide, and the environment warns once if what you asked for is not what the room has |
| `tasks_per_crew` | `None` (the fake mod uses 2) | tasks per crewmate. Applied by the fake mod only; with the real game the room's own settings decide, with the same warning |
| `max_cycles` | `500` | steps before the episode is truncated |
| `vision_radius` | `8.0` | field-of-view radius (game units) when the mod does not report the game's light radius (the fake mod). With the `map` observation on, it is also the farthest the field of view reaches. See [Field of view](observation.md#field-of-view) |
| `intermediate_rewards` | `None` | extra reward terms, by name and weight, such as `{"task_done": w, "kill": w}`. An unknown name raises `ValueError`. See [Rewards and episodes](rewards-and-episodes.md) |
| `mod_address` | `None` | `(host, port)` of the mod, e.g. `("127.0.0.1", 7777)`. `None` starts the fake mod |
| `auto_start` | `False` | real game: `reset()` creates a Local room, adds the dummy players, starts the match and waits for its introduction to end. With `False`, `reset()` uses the match already running in the game |
| `start_settle` | `3.0` | seconds to wait between the steps of the automatic start |
| `map_name` | `None` | the map geometry to load, e.g. `"Skeld"`. Needed by `map` with the real game; also used by the monitor and by the single-agent `player` bots. With the real game it is also the room's map: when the environment creates the match, it sets that map as the host option in the lobby (an already running match keeps its own). See [Map and navigation](map-and-navigation.md) |
| `map_view` | `None` | the `map` window as `(cells per side, cell side in game units)`. `None` or `True` = `(32, 0.5)`; `False` turns off `map`, `minimap` and `ship` |
| `ship_view` | `None` | `None` (off), `"centered"` or `"fixed"`: adds the `ship` observation, the whole ship always on with your pending task consoles. Any other value raises `ValueError`, and so does a `ship_view` with `map_view=False`. See [The ship observation](map-and-navigation.md#the-ship-observation) |
| `extra_obs` | `()` | optional observation keys: `"vitals"` (what your own vitals show while open: the Scientist) and `"pet"` (whether you wear a pet and are petting it). Any other name raises `ValueError`. See [Optional keys](observation.md#optional-keys-extra_obs) |
| `pets` | `None` | `None`: every player keeps the pet it wears. One pet id (for every player), or `{agent: pet_id}` (for some of them), equips it at every `reset()` through the game's own RPC, for the match only. With the real game only a pet the game lists as unlocked for your account is accepted (`env.available_pets()`); a refused one raises `ValueError`. See [Pets](actions.md#pets) |
| `pixels` | `None` | `(height, width)` of the game screen to add as the `pixels` observation (each at least 8). See [Screen pixels](observation.md#screen-pixels) |
| `assist` | `None` | assistance level. `None` = `human`; or an `AssistConfig`, a dict of its fields, or the path of a YAML file. See [Assistance](assistance.md) |
| `player_names` | `"generic"` | display names of the players. See [Player names](#player-names) |
| `realtime` | `False` | `False` (strict): the game waits for your agent between steps. `True`: the game keeps running. See [Time](../running/time.md) |
| `mod_config` | `None` | dict passed to the mod at every reset, e.g. `{"time_scale": 8.0}`. `pause_between_steps` is set by `realtime`; passing a contradicting value raises `ValueError`. See [Time](../running/time.md) |
| `skip_countdown` | `False` | lab shortcut, off by default: skips the lobby countdown before the match (no gameplay happens in it). See [Rules and lab shortcuts](rules-and-lab-shortcuts.md) |
| `debug` | `False` | `True` or `"strict"`: cross-checks every observation, state and reward. See [Debug mode](debug-mode.md) |
| `metrics_sink` | `None` | callable that receives each finished episode's record. See [Metrics and recording](../bots/metrics-and-recording.md) |
| `record_dir` | `None` | folder where every match is written as a JSON Lines file, for replay. See [Metrics and recording](../bots/metrics-and-recording.md) |
| `render_mode` | `None` | the simplified pygame monitor: `"human"` (a window) or `"rgb_array"` (`render()` returns an image). See [Execution modes](../running/execution-modes.md) |
| `view_agent` | `None` | monitor only: draw one agent's view (the players within `vision_radius` of it) instead of everything |

`single_agent_env` adds two parameters:

| Parameter | Default | What it does |
|---|---|---|
| `agent` | `"player_0"` | the player you control |
| `bot` | `"rule"` | the scripted bot that plays every other player: `"random"`, `"rule"`, `"player:<level>"` or any registered bot. See [Bots](../bots/bots.md) |
| `bot_options` | `None` | a dict of constructor arguments given to each of those bots |

## What step() returns

```python
obs, rewards, terminations, truncations, infos = env.step(actions)   # each one a dict keyed by agent name
```

| Part | Type | What it is |
|---|---|---|
| `obs[agent]` | `dict` of arrays | the agent's observation, including its `action_mask`. See [Observation](observation.md) |
| `rewards[agent]` | `float` | +1 / -1 for the winning / losing team on the step the match ends, 0 otherwise, plus any `intermediate_rewards` you turned on (those the player cannot know yet are paid on the last step) |
| `terminations[agent]` | `bool` | the match ended with a winner (all agents at once) |
| `truncations[agent]` | `bool` | `max_cycles` steps passed without an end (all agents at once) |
| `infos[agent]` | `dict` | what is not part of the observation: new chat messages, display names, the step's game time, episode statistics at the end... See [The infos dict](observation.md#the-infos-dict) |

`actions` is a dict keyed by agent. An agent missing from it does nothing for that step; `env.actions.noop()` builds an explicit do-nothing action. The action
format and the mask are in [Actions](actions.md).

## Agents

- Agents are named `player_0` to `player_{N-1}`. `env.possible_agents` never changes.
- `env.agents` holds every player during an episode, **the dead included**: a player who dies becomes a ghost and keeps acting until the match ends. It is
  empty once the episode is over.
- With the real game, `player_0` is your own game client's player (the local player); the others are dummy players the mod adds to the room and moves through
  the game's own code paths. Only the local player has a screen, so only it gets `ui`, `pixels` and `minimap` content; the other agents get zeros there.
- Every agent has the same spaces: `env.observation_space(agent)` and `env.action_space(agent)`.

## Episode lifecycle

1. `reset(seed=None, options=None)` returns `(obs, infos)` for every agent. The first call connects: it starts the fake mod, or connects to `mod_address`.
   `options` is ignored.
2. `seed` seeds the environment's generator, which picks the seed sent to the mod. The fake mod replays the same match for the same seed; the real game does not
   take a seed, so its matches are not reproducible.
3. With `auto_start=True` and the real game, `reset()` makes sure a fresh match is running: from the main menu it creates a Local room, adds the dummy players
   and starts; after a match that ended it uses the game's "play again"; after a match that was cut short (truncation, or `reset()` in the middle) it leaves
   the room and creates a new one, so an episode never inherits the previous one's roles or tasks.
4. Each `step()` advances the game by the same amount of game time. See [Time](../running/time.md).
5. The episode ends for every agent on the same step: a **termination** when the game declares a winner, a **truncation** when the step count reaches
   `max_cycles`. On that step every agent gets `infos[agent]["episode"]`, `metrics_sink` receives the episode's record (also kept in `env.last_episode`) and
   `env.agents` becomes empty.
6. Call `reset()` for the next match. `step()` or `state()` before the first `reset()` raises `RuntimeError`.
7. `env.close()` closes the connection and stops the fake mod.

Rewards, ghosts and resets in more detail: [Rewards and episodes](rewards-and-episodes.md).

## Full state

`env.state()` returns one vector with every player, for centralised training (QMIX and similar) and debugging. It has no vision filter, so it is not a
human-like observation: do not feed it to a policy that acts on its own.

| Part | Entries |
|---|---|
| per player | `x`, `y` (divided by `env.map_size`), `alive`, `is_impostor`, `tasks_done / tasks_total` |
| then | `tick / max_cycles` (capped at 1), and the phase as one-hot: `lobby`, `playing`, `meeting`, `ended` |

Its size is `5 * num_players + 5` (40 with 7 players); `env.state_space` is the matching `Box(-1, 1)`. Exact indices: [Full reference](../reference/spaces.md).

## Other members

| Member | What it is |
|---|---|
| `env.map_size` | the game units positions are divided by. Real game: measured from the map at `reset()` (the largest coordinate in absolute value); fake mod: `20.0` |
| `env.layout` | helpers to decode the `obs` vector by field name. See [Observation](observation.md#decoding-the-vector) |
| `env.actions` | the action helper: `noop()`, the spaces and the mask format |
| `env.game_mode` | how the game runs: `window`, `small`, `offscreen`, `headless`, or `fake` |
| `env.graphics` | what the game reports about its graphics (`batch_mode`, `device`, `width`, `height`...); empty on the fake mod |
| `env.progress()` | live counters of the match: `tasks_done`, `tasks_total` (all players), `alive`, `players` |
| `env.last_episode` | the full record of the last finished episode |
| `env.skipped_seconds` | game time that passed without a step in this episode (only grows with `realtime=True`) |
| `env.debug_report()` | summary of the debug mode, or `None` when it is off |
| `env.available_pets()` | the pet ids the `pets` option accepts: those the game lists as unlocked for your account (it connects first if needed). See [Pets](actions.md#pets) |
| `env.pending_tasks(agent)` | every pending task of a player, with its console positions. For scripted bots and tests: privileged information, not part of any observation |
| `env.render()` | draws the monitor when `render_mode` is set |

## Single agent (Gymnasium)

`single_agent_env` wraps the parallel environment: your action goes to `agent`, and one scripted bot per other player chooses theirs from its own observation.

```python
from amongus_rl import amongus_v1

env = amongus_v1.single_agent_env(agent="player_0", bot="rule", max_cycles=300)   # fake mod
obs, info = env.reset(seed=0)
terminated = truncated = False
while not (terminated or truncated):
    action = env.action_space.sample(mask=obs["action_mask"])
    obs, reward, terminated, truncated, info = env.step(action)
env.close()
```

- `env.observation_space` and `env.action_space` are the controlled player's; `reset()` and `step()` return only its observation, reward and info.
- `bot` is any registered bot, with its level: on the real game, `bot="player:normal"` plays a whole match in both roles (it needs a geometry file for `map_name`, and the
  `assisted` level). `bot_options` is a dict given to each bot, such as `{"kills": False, "sabotages": False}` for peaceful players. See [Bots](../bots/bots.md).
- The bots are re-seeded from the `reset()` seed.
- `env.env` is the underlying parallel environment; `env.progress()`, `env.render()` and `env.close()` pass through to it.
- It passes Gymnasium's `check_env`. To give each player a different bot, drive the parallel environment yourself: see [Using bots in a match](../bots/bots.md#using-bots-in-a-match).

## Player names

Every player gets a readable display name in the game, above the character and in the chat, instead of the game's `Bot1`, `Bot2`... The built-in bots use the
same names when they chat, so what a bot writes matches what the screen shows.

| `player_names` | Names |
|---|---|
| `"generic"` (default) | `Ada`, `Ben`, `Cleo`, `Dan`, `Eli`, `Faye`, `Gus`... (15 names) |
| `"colors"` | `Red`, `Blue`, `Green`, `Pink`... (12 names) |
| `"nostromo"` | `Ripley`, `Dallas`, `Kane`, `Ash`... (8 names) |
| a list, e.g. `["Ripley", "Ash", "Kane"]` | yours: one per player, in agent order, 1 to 10 characters, all different (case is ignored) |
| `None` | the names the game gave are kept |

- A preset shorter than `num_players` is completed with the generic names. A bad setting raises `ValueError` when the environment is created.
- The names are applied at every `reset()` through the game's own name change (`RpcSetName`). Your account and saved settings are not touched, and screenshots
  no longer show the in-game name of whoever runs the environment.
- `infos[agent]["names"]` lists them, index `i` being `player_i` (with `None`, the agent names). The fake mod has no names to change but reports them too.
- Presets live in `amongus_rl.names.NAME_PRESETS`.
