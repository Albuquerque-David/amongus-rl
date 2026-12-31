# Training flow

Before you plug in a real algorithm, you can run the whole training flow with a learner that learns nothing: episodes and resets, metrics, a live plot and TensorBoard.
This page covers the reference loops in `amongus_rl.training`, the `NullLearner`, the live plot, TensorBoard, `examples/null_training.py` and how
to use other RL libraries. For learners that do learn, see the [examples](examples.md).

![Training flow: a learner sends actions to the environment and receives observation, mask and reward; the environment steps the real game or the fake mod, and at every episode feeds the live plot, the metric sinks (JSON Lines, CSV, SB3 Monitor, TensorBoard, Weights and Biases) and the episode statistics in infos](../../static/img/training-flow-light.svg#gh-light-mode-only)![Training flow: a learner sends actions to the environment and receives observation, mask and reward; the environment steps the real game or the fake mod, and at every episode feeds the live plot, the metric sinks (JSON Lines, CSV, SB3 Monitor, TensorBoard, Weights and Biases) and the episode statistics in infos](../../static/img/training-flow-dark.svg#gh-dark-mode-only)

## The null learner run

`examples/null_training.py` runs one training session with the `NullLearner`: random valid actions, a constant learning rate and zero loss. The rewards are the
environment's own (0 during the match, +1/-1 at the end).

```bash
uv run --extra viz python examples/null_training.py --mode marl --game fake --seconds 30 --monitor       # MARL on the fake mod: no game needed
uv run --extra viz python examples/null_training.py --mode rl --game headless --seconds 60 --monitor --out measurements/training/rl   # RL on the real game, no graphics
uv run --extra viz --extra tb python examples/null_training.py --mode rl --game headless --seconds 600 --no-plot --out measurements/training/rl --tensorboard   # text only, TensorBoard events
```

- `--mode rl` is Gymnasium: you control `player_0` and scripted bots play the others (`rule` bots on the fake mod, [`PlayerBot`](../bots/bots.md#playerbot) on the real game).
- `--mode marl` is PettingZoo: every agent is driven by the same policy (parameter sharing). Multi-agent RL is experimental: see [the roadmap](../project/roadmap.md#multi-agent-rl-experimental).
- With the real game, the script opens the game in the chosen execution mode and closes it at the end (`--no-launch` uses a game that is already open). The match has
  7 players on The Skeld, the `assisted` level and game speed 8. On the fake mod it has 5 players.

![The live training plot (drawn here with the fake mod): reward, episode length, tasks done, win rate, learning rate and speed](../../../assets/plot.png)

| Flag | Default | What it does |
|---|---|---|
| `--mode` | `rl` | `rl` (one agent, Gymnasium) or `marl` (every agent, PettingZoo) |
| `--game` | `offscreen` | `fake` (the fake mod) or a real-game execution mode: `window`, `small`, `headless`, `offscreen` (see [Execution modes](../running/execution-modes.md)) |
| `--seconds` | 60 | how long to run |
| `--port` | 7777 | the mod's port |
| `--no-plot` | off | terminal output only, no live plot |
| `--plot-mode` | `auto` | `auto` or `window`: open the live plot window; `image`: open nothing (with `--out`, `plot.png` is still saved) |
| `--monitor` | off | open the simplified match monitor (pygame) in its own window |
| `--max-cycles` | 300 | steps per episode (an episode that reaches it is truncated) |
| `--policy` | `random` | `random`, `random_nomouse` or `noop` (see [The null learner](#the-null-learner)) |
| `--learning-rate` | 3e-4 | the learning rate the learner reports |
| `--lr-schedule` | `constant` | `constant` or `linear` (decays to 0) |
| `--out` | none | folder for `episodes.jsonl` (one full episode record per line), `plot.png` and, with `--tensorboard`, the `tb/` events |
| `--tensorboard` | off | write TensorBoard events under `<out>/tb` (needs `--out` and the `tb` extra) |
| `--no-launch` | off | use the game that is already open |

The terminal prints a status line every 5 s: elapsed time, steps, steps per second, episodes, mean reward, tasks done and learning rate. At the end it prints the final
metrics. `scripts/summarize_metrics.py` summarises `episodes.jsonl` per role (see [Metrics and recording](../bots/metrics-and-recording.md)).

## The reference loops

`amongus_rl.training` has two small, generic loops. Replacing the learner takes a few lines (the plot and the monitor window need the `viz` extra):

```python
from amongus_rl import amongus_v1
from amongus_rl.plots import RL_CHARTS, LivePlot
from amongus_rl.training import NullLearner, run_single_agent

env = amongus_v1.single_agent_env(agent="player_0", bot="rule", render_mode="human")   # the fake mod; "human" opens the monitor window
learner = NullLearner()
plot = LivePlot("RL", RL_CHARTS)
print(run_single_agent(env, learner, seconds=30, plot=plot, show_monitor=True))
env.close()
```

| Function | What it drives |
|---|---|
| `run_single_agent(env, learner, ...)` | RL: a Gymnasium `single_agent_env`; the learner controls `env.agent`, the environment's bots play the rest |
| `run_parallel(env, learner, ...)` | MARL: a PettingZoo `parallel_env`; the learner controls every agent (parameter sharing), ghosts included |

Both take the same keyword arguments and stop after `seconds` or `steps`, whichever comes first (pass at least one):

| Argument | Default | What it does |
|---|---|---|
| `seconds` | `None` | wall-clock budget |
| `steps` | `None` | environment-step budget |
| `update_every` | 64 | call `learner.update()` every N steps |
| `log_every` | 20 | compute the metrics every N steps and send them to `plot` and `on_log` |
| `draw_every` | 3 | redraw the plot and, with `show_monitor`, the monitor every N steps |
| `plot` | `None` | a `LivePlot`; closing its window stops the loop |
| `show_monitor` | `False` | call `env.render()` (create the environment with `render_mode="human"` to get a window) |
| `print_every` | 5.0 | seconds between status lines; 0 turns them off |
| `on_log` | `None` | `on_log(step, values)`, called with the metrics every `log_every` steps (for your own logger) |
| `window` | 20 | episodes in the rolling averages |
| `seed` | 0 | seed of the first `reset()` |

A learner is any object with these methods:

| Method | When it is called |
|---|---|
| `act(agent, observation, action_space)` | every step, for each controlled agent; returns an action `Dict` |
| `observe(agent, reward, done)` | after every step, for each controlled agent |
| `update()` | every `update_every` steps; returns a dict of metrics (for example `train/loss`) |
| `bind(spec)` | optional: called once with the environment's `ActionSpec` (`spec.noop()` builds a do-nothing action) |

The loops return the last metrics. These are the tags they compute (Stable-Baselines3 / TensorBoard convention):

| Tag | What it is |
|---|---|
| `rollout/ep_rew_mean` | mean episode return of the controlled agents (RL: just your agent; MARL: the mean over all players) |
| `rollout/crew_rew_mean` | the same, over the crewmates only |
| `rollout/ep_len_mean` | mean episode length (steps) |
| `game/tasks_done_frac` | fraction of all players' tasks done (before the first episode ends: the match in progress) |
| `game/crew_win_rate` | fraction of episodes the crew won |
| `game/episodes` | episodes finished |
| `time/steps_per_second`, `time/total_steps` | speed and steps so far |
| `train/learning_rate`, `train/loss`, `train/updates` | what the `NullLearner`'s `update()` reports |

The averages cover the last `window` episodes.

## The null learner

`NullLearner` acts with valid actions, never changes and reports fixed values. Use it to test the flow, or as a template for your own learner.

| Argument | Default | What it does |
|---|---|---|
| `learning_rate` | 3e-4 | the learning rate it reports |
| `schedule` | `"constant"` | `"constant"`, or `"linear"` (decays to 0 over `total_updates`) |
| `total_updates` | 1000 | updates of the linear schedule |
| `policy` | `"random"` | `"random"`: a random valid action, sampled with the action mask; `"random_nomouse"`: the same, but the mouse is never used; `"noop"`: does nothing |
| `seed` | 0 | seed of the action sampling |

Why `random_nomouse`: without the assisted meeting (the `human` level, or `meeting: false` in the assistance), once an agent has used the virtual mouse in a match,
the mod stops pressing "Proceed" automatically after a vote (the agent is then expected to click it). A random agent that clicked once leaves the first meeting stuck
on its results screen. Without the mouse, the meeting flow keeps going. With the assisted meeting (the default of the `assisted` level) "Proceed" stays automatic either way.

## Live plot

`amongus_rl.plots.LivePlot` draws the learning curves in a desktop window (seaborn and matplotlib with Tk, from the `viz` extra). It is a quick look; for long runs use
[TensorBoard](#tensorboard).

```python
from amongus_rl.plots import RL_CHARTS, LivePlot

plot = LivePlot("my run", RL_CHARTS)
plot.log(1000, {"rollout/ep_rew_mean": 0.2, "train/learning_rate": 3e-4})
plot.draw()                                   # cheap to call every step: it redraws at most every `min_interval` seconds
plot.save_png("measurements/plot.png")
plot.close()
```

| Argument | Default | What it does |
|---|---|---|
| `title` | required | the figure's title |
| `charts` | `RL_CHARTS` | which charts to draw: `RL_CHARTS`, `MARL_CHARTS` or your own list of `ChartSpec(key, title, fmt)` |
| `show` | `None` | `None` or `True`: open a window on the first `draw()` (without a usable display it falls back to off-screen); `False`: draw nothing on screen, `save_png()` still works |
| `max_points` | 600 | points kept per chart |
| `min_interval` | 1.0 | seconds between full redraws |
| `figsize` | `(14.0, 7.5)` | figure size in inches |

- `RL_CHARTS`: episode reward, episode length, tasks done, crew win rate, learning rate, steps per second. `MARL_CHARTS` has the crew reward instead of the episode length.
- `log(step, values)` adds a point to every chart whose tag is in `values`; other numbers appear in the subtitle.
- Closing the window sets `plot.closed`, and the reference loops stop.
- `save_png(path, width=1500, height=780, scale=1.5)` writes a static image.

## TensorBoard

TensorBoard is the standard way to follow a real run. It needs `tensorboardX` or `torch`; the `tb` extra brings `tensorboardX` and the viewer.

```bash
uv run --extra viz --extra tb python examples/null_training.py --mode rl --game headless --seconds 600 --no-plot --out measurements/training/rl --tensorboard
uv run --extra tb tensorboard --logdir measurements/training/rl/tb
```

`examples/null_training.py --tensorboard` writes two kinds of events into `<out>/tb`:

- the episode metrics of `amongus_rl.metrics.TensorBoardSink` (`rollout/ep_rew_mean`, `rollout/ep_len_mean`, `amongus/...`), over all players of each match (see
  [Metrics and recording](../bots/metrics-and-recording.md));
- the other curves the live plot draws (`train/...`, `time/...`, `game/...`), over environment steps.

## Using another library

The environment is plain PettingZoo (`parallel_env`) and Gymnasium (`single_agent_env`), so any library can drive it (Stable-Baselines3, CleanRL, RLlib, TorchRL,
BenchMARL...). What to know:

- The observation is a nested `Dict` with an `action_mask` inside. Libraries that only read flat vectors need a flattening adapter; the package does not include one yet.
  `examples/discrete_env.py` shows a simple one (see [Examples](examples.md)), and `examples/crew_task_env.py` the PPO example's.
- The action space is a `Dict` of independent parts, including a `Text` chat. Stable-Baselines3 does not accept a `Dict` action space: map a `Discrete` or
  `MultiDiscrete` action of your own onto it, as the examples do. `space.sample(mask=obs["action_mask"])` samples a valid action.
- At the end of each episode, `infos[agent]["episode"]` has the standard `r`, `l`, `t` keys of Gymnasium's `RecordEpisodeStatistics` and the Stable-Baselines3
  `Monitor`, which Stable-Baselines3 (`rollout/ep_rew_mean`) and CleanRL read (see [Metrics and recording](../bots/metrics-and-recording.md)).
- `env.state()` gives the full state, for centralised training (for example QMIX).
- `single_agent_env(bot=...)` takes any registered bot for the other players: `random`, `rule`, `player:<level>` or your own (see [Bots](../bots/bots.md)).
