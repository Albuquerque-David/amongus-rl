# Metrics and recording

The environment measures every episode, per player and per match, and can record whole matches for replay. This page covers `info["episode"]`, the full episode
record, the metric sinks (JSON Lines, CSV, Stable-Baselines3 Monitor, TensorBoard, Weights & Biases), `scripts/summarize_metrics.py`, and recording and replay.

## `info["episode"]`

On the last step of every episode (termination or truncation), `infos[agent]["episode"]` holds the standard Gymnasium / Stable-Baselines3 dictionary for that player,
with the Among Us fields added:

```python
infos["player_3"]["episode"]
# {"r": -1.0, "l": 1102, "t": 51.2, "agent": "player_3", "episode": 7, "winner": "impostor", "end_reason": "ImpostorsByKill", "truncated": False, "meetings": 2,
#  "role": "crew", "role_type": "Engineer", "team_won": False, "tasks_done": 3, "tasks_total": 4, "tasks_frac": 0.75, "kills": 0, ...}
```

`r` (this player's return), `l` (steps) and `t` (seconds) are the keys of Gymnasium's `RecordEpisodeStatistics` and the Stable-Baselines3 `Monitor`: Stable-Baselines3's
`rollout/ep_rew_mean` and CleanRL read them. The other keys are the match fields and this player's fields of the record below. `single_agent_env` returns the same
dictionary in `info["episode"]`.

## The episode record

The full record of the match, every player included, is in `env.last_episode` after the episode ends, and it is what the sinks receive. The schema is versioned:
changing a field changes `metrics_version`.

| Field | What it is |
|---|---|
| `metrics_version` | the schema version (1) |
| `episode` | the episode's index, counted from 0 since the environment was created |
| `steps`, `seconds`, `steps_per_second` | steps, real time and speed of the episode |
| `winner` | `"crew"`, `"impostor"` or `None` (truncated) |
| `end_reason` | the game's reason, such as `CrewmatesByVote` or `ImpostorsByKill` |
| `truncated` | the episode reached `max_cycles` |
| `meetings` | meetings held |
| `assist` | the assistance level's signature |
| `agents` | one record per player, below |

| Per-player field | What it is |
|---|---|
| `agent`, `role`, `role_type` | the player, its team (`crew`, `impostor`) and its exact role (`Crewmate`, `Engineer`, `Shapeshifter`...) |
| `team_won` | its team won |
| `return` | the sum of its rewards in the episode |
| `tasks_done`, `tasks_total`, `tasks_frac` | its tasks (`tasks_frac` is `None` when `tasks_total` is 0) |
| `alive_at_end`, `died_at_step`, `ghost_steps` | alive at the end; the step it died (`None` if it did not); steps spent as a ghost |
| `kills` | kills credited to it: a death in a step where it pressed a valid `kill` (an approximation: if two impostors pressed in the same step, both count) |
| `reports` | valid `report` presses that started a meeting |
| `votes_correct`, `votes_wrong`, `votes_skip` | its votes for a real impostor, for anyone else, and skips (counted once per meeting, and only with public votes) |
| `distance` | game units walked |
| `stuck_steps` | steps it was alive, asked to move, could move, and did not |
| `invalid_actions` | steps in which its action broke the action mask |

The true roles and votes come from the game's full state and serve analysis only: they never enter any agent's observation.

## Sinks

Pass a sink to `parallel_env(metrics_sink=...)` (or `single_agent_env`): it receives the episode record at the end of every episode. Any callable works, for example
`metrics_sink=lambda record: print(record["winner"])`. The metrics are collected whether or not you pass a sink.

```python
from amongus_rl import amongus_v1
from amongus_rl.metrics import CompositeSink, MetricsLogger, Sb3MonitorSink, TensorBoardSink

sink = CompositeSink(MetricsLogger("measurements/run/episodes.jsonl"),      # one episode per line
                     Sb3MonitorSink("measurements/run/monitor"),            # <agent>.monitor.csv in SB3's Monitor format
                     TensorBoardSink("measurements/run/tb"))                # uv run --extra tb tensorboard --logdir measurements/run/tb
env = amongus_v1.parallel_env(num_players=5, metrics_sink=sink)
...
env.close()
sink.close()          # env.close() does not close the sinks
```

| Sink | What it writes | Who reads it |
|---|---|---|
| `MetricsLogger(path)` | the record as one JSON line per episode; the file is opened at each episode, so you can read it while training runs | `amongus_rl.metrics.read_jsonl`, pandas, `scripts/summarize_metrics.py` |
| `CsvMetricsLogger(path)` | one row per player per episode: the match fields plus the per-player fields | spreadsheets, pandas |
| `Sb3MonitorSink(directory, env_id="amongus_v1", extra_keys=(...))` | one `<agent>.monitor.csv` per player: a `#{"t_start": ..., "env_id": ...}` line, then `r,l,t` (`t` = seconds since the sink was created) and the extra columns (default `winner`, `team_won`, `tasks_frac`, `kills`, `invalid_actions`) | `stable_baselines3.common.monitor.load_results`, `results_plotter` |
| `TensorBoardSink(logdir, window=100, writer=None)` | TensorBoard events (tags below); needs `torch` or `tensorboardX` (the `tb` extra), or pass your own `writer` | TensorBoard |
| `WandbSink(run=None, **init_kwargs)` | the same tags as `TensorBoardSink`, to Weights & Biases; needs `wandb`; without `run` it calls `wandb.init(**init_kwargs)` | Weights & Biases |
| `CompositeSink(*sinks)` | sends each record to every sink; its `close()` closes those that have one | |

`TensorBoardSink` tags, with the cumulative number of steps on the x axis (like Stable-Baselines3's `num_timesteps`), averaged over the last `window`
player-episodes:

| Tag | What it is |
|---|---|
| `rollout/ep_rew_mean`, `rollout/ep_len_mean` | mean return and length |
| `amongus/win_rate/<role>` | win rate per team (`crew`, `impostor`) |
| `amongus/tasks_frac_mean` | mean fraction of tasks done (players with tasks) |
| `amongus/invalid_actions_mean` | mean steps with an invalid action |
| `time/episodes` | episodes so far |

> **Note:** the sinks see every player of the match. In a single-agent run, the sink's `rollout/ep_rew_mean` averages your agent's return with the bots'.

## Summaries

`amongus_rl.metrics.summarize(records)` summarises a list of episode records: episodes, mean steps, truncations, wins per team and, per role, `samples`, `win_rate`,
`return_mean`, `tasks_frac_mean`, `invalid_actions_mean`, `stuck_steps_mean` and `kills_mean`. `evaluate` returns the same summary (see [Bots](bots.md#comparing-bots)).

`scripts/summarize_metrics.py` prints it for a `MetricsLogger` file:

```bash
uv run python scripts/summarize_metrics.py measurements/training/rl/episodes.jsonl
uv run python scripts/summarize_metrics.py measurements/training/rl/episodes.jsonl --json
```

```python
from amongus_rl.metrics import read_jsonl, summarize

print(summarize(read_jsonl("measurements/training/rl/episodes.jsonl")))
```

## Recording matches

`parallel_env(record_dir="measurements/matches")` writes every match to that folder, one JSON Lines file per `reset()`, named `match_00001_seed<seed>.jsonl` (the seed
the environment sent to the mod for that match):

| Line | Content |
|---|---|
| first | `{"kind": "header", "format": 1, "seed": ..., "config": {...}, "mod": {...}}`: the match configuration (with `max_cycles` and the assistance level) and what the mod reported about itself |
| second | `{"kind": "reset", "state": {...}}`: the game's state at the start |
| then, one per step | `{"kind": "step", "actions": {...}, "state": {...}}`: the actions as sent to the mod, and the state after the step |

A recording holds the game's full state (every role, every position): it is the ground truth, not what an agent saw. Read it with `amongus_rl.recorder`:

```python
from amongus_rl.recorder import iter_records, read_match

header, states = read_match("measurements/matches/match_00001_seed123.jsonl")     # the reset state, then one per step
for record in iter_records("measurements/matches/match_00001_seed123.jsonl"):   # every line, actions included
    ...
```

`scripts/random_match.py` plays a match with `RandomBot`s and can record it (its options are in
[Installation](../getting-started/installation.md#first-match-without-the-game)):

```bash
uv run python scripts/random_match.py --record measurements/matches               # the fake mod, no window
```

## Replay

`scripts/replay.py` plays a recording back in the simplified monitor (pygame), drawn from the recorded states. Close the window to stop.

```bash
uv run --extra viz python scripts/replay.py measurements/matches/match_00001_seed123.jsonl
uv run --extra viz python scripts/replay.py measurements/matches/match_00001_seed123.jsonl --view-agent player_0 --fps 10
```

| Flag | Default | What it does |
|---|---|---|
| `path` | required | the recording |
| `--view-agent` | none | show only this player's field of view |
| `--vision-radius` | 8.0 | the view radius used with `--view-agent` |
| `--map-size` | from the recording | the map size |
| `--fps` | 20 | frames per second |
