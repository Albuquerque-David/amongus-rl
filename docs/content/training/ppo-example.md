# PPO example

`examples/train_ppo.py` trains one crewmate to do its tasks with PPO (Stable-Baselines3) on the real game, against scripted bots. This page covers the learning problem,
the options and presets, memory (`--lstm`), running on several copies of the game, checkpoints and `--resume`, evaluation and what to know when you design
a reward on this environment. It is a deliberately small first problem, not a benchmark.

It is the main example, but Stable-Baselines3 is not the only option: [Examples](examples.md) has PPO and DQN in plain PyTorch, A2C and DQN with
Stable-Baselines3, and a multi-agent PPO.

<div class="video-pair">
<div>
<video src="/media/trained-agent.mp4" poster="/media/trained-agent.webp" controls muted playsinline preload="none" aria-label="The trained policy playing the real game"></video>
<p><strong>Trained</strong> (<code>--preset nohint</code>): it walks from the Cafeteria to Admin (Swipe Card), Electrical and Navigation (Divert Power, both halves) and Weapons: 3 of its 4 tasks.</p>
</div>
<div>
<video src="/media/random-agent.mp4" poster="/media/random-agent.webp" controls muted playsinline preload="none" aria-label="The random policy playing the real game"></video>
<p><strong>Random policy:</strong> it stays in the Cafeteria and opens the map. No task done.</p>
</div>
</div>

*The real game, one 600-step episode each, at twice the game's speed; the agent is Bot0, in red. This policy was trained and recorded with an earlier bot, `TaskBot`
(since removed), in the other seats.*

## Requirements

- The real game set up with the mod, and the map geometry of The Skeld extracted (see [Game setup](../getting-started/real-game.md)). The script opens the game
  without graphics (`headless`) and closes it at the end.
- The `train` extra (Stable-Baselines3, sb3-contrib and PyTorch; training runs on the CPU), `viz` for the report's learning curve and `tb` for TensorBoard.
  `train_ppo.py` needs all three, as in the commands below: it always writes TensorBoard events and draws the curve in the report.

## Quick start

```bash
uv run --extra train --extra viz --extra tb python examples/train_ppo.py --hours 0.05 --episodes-baseline 1 --episodes-eval 1   # a short smoke run, one copy of the game
uv run --extra train --extra viz --extra tb python examples/train_ppo.py --preset poc --envs 4 --hours 4                        # with the GPS hint: four copies of the game, about 4 hours
uv run --extra train --extra viz --extra tb python examples/train_ppo.py --preset nohint --envs 4 --hours 24 --seed 1           # no helpers: no GPS hint, no curriculum
uv run --extra tb tensorboard --logdir measurements/training/ppo/tb                                                             # follow it while it trains
uv run --extra train python examples/eval_ppo.py --model measurements/training/ppo/ppo_final --episodes 20 --envs 4             # evaluate it again
```

Give each run its own `--out` folder: `episodes.jsonl` and `log.txt` are appended to, and `--resume` continues whatever checkpoint the folder holds.

A run does, in order (everything goes to `--out`, by default `measurements/training/ppo/`):

Before that it writes `run_config.json`: the options, the seed and the versions of the game, the mod and the code (see [Outputs](#outputs)).

1. **Baselines:** a random policy and a scripted [`PlayerBot`](../bots/bots.md#playerbot) at level `hard` play `--episodes-baseline` episodes each as the agent. `PlayerBot` sees
   what the agent sees, plus the map's floor plan.
2. **Training** for `--hours`, or until `--total-steps`, with verified checkpoints every `--chunk` steps and TensorBoard curves. If a game dies, the script restarts it and goes on (see
   [Checkpoints, crashes and `--resume`](#checkpoints-crashes-and---resume) for when that fails).
3. **Evaluation** of the trained policy at the normal start of the game, played like the baselines: deterministic, then sampling from the policy, then the random
   policy again.
4. **Report:** `REPORT.md`, a learning curve and the raw results.

## The learning problem

- The agent is `player_0`, forced to be a crewmate (lab shortcut `set_roles`). The other six players are peaceful `PlayerBot`s (`kills=False, sabotages=False`). The end of the match is turned off
  (`disable_game_end`), so an episode is `--max-cycles` steps of "do as many tasks as you can". With the default 5 ticks per step, 600 steps are 100 s of game time.
- The `assisted` level completes a task after a few seconds at its console, with the minigame open; nothing is solved on screen (see [Assistance](../environment/assistance.md)).
- Only the agent is rewarded; the bots learn nothing.

These lab conditions live in this example only. See [Rules and lab shortcuts](../environment/rules-and-lab-shortcuts.md).

### Observation

The agent gets the environment's full default observation, every key and every layer, flattened into one vector of values in [-1, 1]:

1. every key except the two images, sorted by name, the action mask included (`use` lights up next to a console);
2. the local `map` (6 x 32 x 32);
3. the game's `minimap` (3 x 64 x 64), filled while the agent has the game's map open, zeros otherwise;
4. with `--ship-view`, the `ship` image (3 x 64 x 64, see [A whole-ship view](#a-whole-ship-view));
5. with `--hint path`, 11 more values (see [Learning helpers](#learning-helpers)).

`examples/map_extractor.py` (`MapExtractor`, a Stable-Baselines3 features extractor) cuts the vector at those places: a small CNN reads each image, a linear layer the
rest, and a final layer joins them into 128 features. The policy and value networks have one hidden layer of 128 units each.

### Actions

The example maps a `Discrete` action onto the environment's action `Dict`:

| Action set | Size | Actions |
|---|---|---|
| default | `Discrete(28)` | a movement (9: stand still or 8 directions) combined with nothing, `use` or `close` (27), plus the `map` button |
| `--no-close` | `Discrete(20)` | a movement combined with nothing or `use` (18), one `close` without movement, plus the `map` button |

The `map` button opens and closes the game's map, which fills the `minimap` observation.

### Reward

The reward is computed in the training code; the agent never sees it as an input:

- +1 per task the agent completes;
- `--step-reward` per unit of task progress (the fraction of a task's steps done), if set;
- a potential-based approach term `phi' - phi`, with `phi = -(distance to the nearest pending task console) / 30`, plus 0.3 when the console is within 1 unit. The
  distance is the straight line by default, the walking distance with `--shaping-distance walk`, and the remaining length of the planned route with `--hint path`;
- -0.0005 per step.

Between two task advances the approach term adds up to `phi_end - phi_start` over any path, so walking in circles or standing still pays nothing. It is a learning aid, not a
strictly neutral one: the agent maximises a discounted return, and only the form `gamma * phi' - phi` (`--shaping discounted`) is known to leave the best policy as it was
(Ng, Harada and Russell, 1999). In both forms the term is skipped on the step in which a task advances, so that result holds between two advances, not across them.
`--shaping none` turns the term off. Whatever the shaping, compare policies by tasks done, not by the shaped return.

### Policy and memory

By default the policy is a feed-forward network: it decides each step from that step's observation only, so it forgets what the game's map showed as soon as the map
closes. `--lstm` gives it a memory: RecurrentPPO from sb3-contrib, with an LSTM of 128 units between the features extractor and the heads. The evaluation scripts detect
a recurrent model by themselves and keep its memory between the steps of an episode.

## A whole-ship view

`--ship-view centered` or `--ship-view fixed` adds the environment's optional `ship` observation (see [The ship observation](../environment/map-and-navigation.md#the-ship-observation)):
the whole ship, always on, with the consoles of the agent's pending tasks. Unlike `--hint path` it is not a GPS: it stands for the game's map, present at every step, so the
agent does not need to open the map and remember it. It gets its own small CNN in the features extractor, like `map` and `minimap`.

- `centered`: 1 unit per cell, centred on the agent, so the direction to a task is where its dot lies relative to the centre. It reaches about 32 units around the agent.
- `fixed`: the same picture as `minimap`, always on, north up, the whole ship.

It is off by default and no preset turns it on.

A model trained with it has a different input size. `examples/eval_ppo.py` and `scripts/watch_parallel.py` read the choice from the run's `run_config.json`.

## Learning helpers

Learning from scratch is hard here: a task needs the agent to reach a console, press `use` and keep the minigame open for 6-12 game seconds. The example has opt-in helpers.
They are **lab helpers that live only in this example**: the environment keeps its full action space and has no reward shaping or shortcuts.

| Flag | What it does |
|---|---|
| `--hint path` | adds the next move along a planned route to the nearest pending console (9 values, one-hot), the distance to it (divided by 30, at most 1) and whether it has arrived. A GPS: it needs the map geometry and the task list, which a human does not have |
| `--no-close` | the compact action set: `close` becomes one action instead of a third of them |
| `--task-use-only` | `use` is ignored unless a pending task console is within 1.5 units (the movement still happens) |
| `--step-reward R` | pays R per unit of task progress, on top of the +1 for the whole task |
| `--part-reward` | every step (console) of a task pays like a whole one-console task (1 + R) and finishing pays nothing extra; off by default |
| `--curriculum` | starts each training episode near a pending console (lab shortcut `teleport`) and moves the start farther away as the agent succeeds, up to the normal start of the game |
| `--skip-countdown` | lab shortcut: cuts the lobby countdown before each match (no gameplay in it); a new match takes about 5 s less |

The curriculum starts each episode within `--curriculum-start` game units of a pending console. When, in the last `--curriculum-window` episodes that started at the current level, 60% made
some task progress (at least 0.2 of a task; a whole task with `--level-metric tasks`), the distance grows by `--curriculum-step`. Beyond `--curriculum-max` the normal
start is used. `--mix-normal` keeps a fraction of the episodes at the normal start anyway, so the agent does not forget it. The evaluations always use the normal start.

## The `poc` preset

`--preset poc` sets the options of the proof of concept, GPS hint included. A flag you pass explicitly wins over the preset (for example `--preset poc --hint none`);
`--no-curriculum` turns the curriculum off.

| Option | `poc` value |
|---|---|
| `--hint` | `path` |
| `--no-close`, `--task-use-only`, `--curriculum`, `--skip-countdown` | on |
| `--step-reward` | 0.5 |
| `--mix-normal` | 0.4 |
| `--level-metric` | `tasks` |
| `--shaping` | `undiscounted` |
| `--settle` | 0.1 |
| `--ent-coef`, `--lr` | 0.01, 5e-4 |
| `--n-steps`, `--batch`, `--epochs` | 512, 64, 10 |
| `--chunk` | 5120 |
| `--eval-every`, `--eval-small` | 20480, 6 |
| `--episodes-baseline`, `--episodes-eval` | 6, 6 |

## The `nohint` preset

`--preset nohint` is for learning the tasks with **no GPS and no curriculum**: every episode starts at the game's normal start, the agent gets the environment's full
default observation, and the approach reward follows the walking distance around the walls.

| Option | `nohint` value |
|---|---|
| `--hint` | `none` |
| `--no-close`, `--task-use-only`, `--skip-countdown` | on |
| `--step-reward` | 0.5 |
| `--shaping`, `--shaping-distance` | `undiscounted`, `walk` |
| `--settle` | 0.1 |
| `--ent-coef`, `--lr` | 0.01, 2.5e-4 |
| `--n-steps`, `--batch`, `--epochs`, `--target-kl` | 2048, 256, 4, 0.03 |
| `--chunk` | 8192 |
| `--episodes-baseline`, `--episodes-eval` | 6, 10 |

What matters in the learner settings: small steps (`--lr`, few `--epochs`), a limit on how far one update may move the policy (`--target-kl`; an approximate KL of
0.01 to 0.03 per update is healthy), and rollouts large enough that most of them contain a reward.

The approach reward is skipped on the step in which a task advances or finishes: at that moment the nearest pending console becomes another one, the distance jumps,
and without the skip the approach term would take back most of the task's reward. This holds for every preset.

## All options

| Flag | Default | What it does |
|---|---|---|
| `--preset` | `none` | `poc`: the proof of concept with the GPS hint; `nohint`: learning with no hint (both above) |
| `--hours` | 6.0 | training time budget (with `--resume`, the total over all the runs) |
| `--total-steps` | 0 | train until the model has done this many steps, however long it takes; `--hours` is then ignored. Rounded up to a whole PPO update; with `--resume` it counts the steps already done. Use it to compare runs: hours depend on the machine. 0 = use `--hours` |
| `--max-cycles` | 600 | steps per episode |
| `--time-scale` | 8.0 | game speed |
| `--ticks` | 5 | physics ticks per step (5 = 1/6 s of game time; more ticks cover more game time per step). See [Time](../running/time.md) |
| `--hint` | `none` | `none` or `path` (the GPS helper) |
| `--step-reward` | 0.0 | reward per unit of task progress |
| `--part-reward` | off | every step of a multi-console task pays the full task reward (1 + `--step-reward`) |
| `--no-close` | off | compact 20-action set |
| `--task-use-only` | off | ignore `use` away from a pending task console |
| `--shaping` | `undiscounted` | `none`, `undiscounted` or `discounted` (the approach term, see [Reward](#reward)) |
| `--shaping-distance` | `straight` | without `--hint path`: `straight` (through walls) or `walk` (around them) |
| `--curriculum` | off | start near a console and move away as the agent succeeds |
| `--no-curriculum` | off | turn the curriculum off when a preset turned it on |
| `--curriculum-start` | 2.0 | first start distance from a console (game units) |
| `--curriculum-step` | 2.5 | how much the distance grows per level |
| `--curriculum-max` | 35.0 | beyond this, the normal start |
| `--curriculum-window` | 10 | episodes looked at to pass a level |
| `--target-kl` | none | stop a round of epochs early when the approximate KL between the old and the new policy passes this value |
| `--level-metric` | `progress` | what passes a level: `progress` (0.2 of a task) or `tasks` (a whole task) |
| `--mix-normal` | 0.0 | with the curriculum, fraction of episodes at the normal start anyway |
| `--eval-every` | 0 | every N training steps, play a few episodes at the normal start, sampling from the policy, and log them (its time does not count as training time); 0 = off |
| `--eval-small` | 4 | episodes per periodic evaluation |
| `--ship-view` | none | `centered` or `fixed`: adds the environment's `ship` observation (see [A whole-ship view](#a-whole-ship-view)) |
| `--lstm` | off | a policy with memory (RecurrentPPO) |
| `--resume` | off | continue from the last good checkpoint in `--out` |
| `--skip-countdown` | off | lab shortcut: cut the lobby countdown |
| `--settle` | 1.0 | pause (s) between the steps of the automatic match start (the environment's default is 3) |
| `--seed` | 0 | PPO seed |
| `--lr` | 3e-4 | PPO learning rate |
| `--ent-coef` | 0.02 | PPO entropy coefficient |
| `--n-steps` | 1200 | PPO steps collected per update, in total over all copies |
| `--batch` | 300 | PPO minibatch size |
| `--epochs` | 6 | PPO passes over each batch |
| `--episodes-baseline` | 4 | episodes of each baseline |
| `--episodes-eval` | 6 | episodes of each final evaluation |
| `--eval-tasks` | `game` | the tasks of every evaluation episode, the baselines' included: `game` = the game's own draw; `fixed` = the same lists for every policy (see [Evaluating and watching a policy](#evaluating-and-watching-a-policy)) |
| `--chunk` | 6000 | training steps between checkpoints |
| `--envs` | 1 | copies of the game to train on at once |
| `--out` | `measurements/training/ppo` | output folder |
| `--port` | 7777 | the mod's port (the first one, with `--envs`) |

The other PPO settings are fixed: discount 0.99, GAE lambda 0.95, clip range 0.2.

## Several copies of the game

`--envs N` trains on N copies of the game at once, each in its own process, on ports `--port`, `--port`+1, and so on; every copy hosts its own room. The script opens
and closes the copies itself; what they need (about 0.4 GB of disk per extra copy, Linux) is in [Several copies of the game](../running/multiple-copies.md).

- `--n-steps` is the total per update, split between the copies, so an update sees as many steps as with one copy.
- The baselines, the periodic evaluation (`--eval-every`) and the final evaluation are split between the copies too.
- The "where the time went" breakdown of the report is off with more than one copy.

## Checkpoints, crashes and `--resume`

- Every `--chunk` steps the model is saved, read back and checked (a readable file with finite weights). Only a model that passes becomes `ppo_good.zip`, and
  `checkpoint.json` records the steps, the curriculum level and the hours trained. A save never leaves a broken file, even after a power cut.
- If the network's weights become non-finite, the model goes back to the last good checkpoint.
- If a game dies (with several copies: if a worker dies or does not answer for 300 s), the script closes the games and starts them again (up to 5 attempts). With
  several copies it closes every copy together with what the games left running (their Wine processes and the shared `Xvfb` screen) and opens them with new
  launchers, as a new run would; a launcher also opens a new `Xvfb` when the one it started is gone. It stops if the games cannot be started again or after more than
  8 recoveries in one hour; then run the same command with `--resume`.
- `--resume` continues from `ppo_good.zip`: the model, the curriculum level and the hours already trained. Run the same command again with `--resume` added (keep
  `--lstm` if you used it). If there is no checkpoint yet it starts from scratch, so the same command works for the first start and after a crash.
- A run cannot be resumed with other options that change the problem (`--hint`, `--no-close`, `--task-use-only`, `--ship-view`, `--ticks`): the script compares them with
  `run_config.json` and stops.
- If a game dies during the final evaluation, the model and the report are still written; run `examples/eval_ppo.py` for the evaluation.
- A resumed run does not play the baselines again (the report takes them from `baselines.json`), keeps its TensorBoard run name (so its curve stays in one piece), and the model keeps the PPO settings it was saved with.

## Outputs

| File in `--out` | What it holds |
|---|---|
| `REPORT.md` | the evaluation table (tasks per episode: mean with a 95% interval, max, median, distribution; task progress; median step of the first task; shaped return; `use` presses), the periodic evaluations, throughput and where the time went, the curriculum's final level, the learning curve |
| `run_config.json` | what the policy was trained with: the environment options, the PPO options, the seed, the number of copies, the mod's settings and the assistance, the versions of the game, the mod, this package and the learning libraries, and the commit of the code. For a resumed run, also the versions it had before |
| `learning_curve.html`, `learning_curve.png` | tasks done and shaped return per training episode, with moving averages (if the PNG cannot be written, `REPORT.md` says why) |
| `episodes.jsonl` | one line per training episode: `timesteps`, `wall_s`, `return` (shaped), `length`, `tasks_done`, `progress`, `spawn_radius` (0 = normal start), `near_frac`, `use_presses`, `use_ignored`, `first_task_step`, `mean_dist` |
| `evals.jsonl` | one line per periodic evaluation: `timesteps`, mean `tasks_done`, `progress`, `shaped_return`, `near_frac`, `mean_dist`, `use_presses`, and `tasks_list`, `tasks_max` |
| `results.json`, `baselines.json` | every evaluation episode of the baselines and the trained policy; the baselines alone, for `--resume` |
| `tb/` | TensorBoard, one run per training, named after the preset, the seed and the start time: `<preset>[_lstm]_s<seed>_<YYYYMMDD-HHMM>_0` (for example `nohint_s1_20261218-0930_0`; Stable-Baselines3 adds the `_0`). Stable-Baselines3's tags (`rollout/ep_rew_mean` is the shaped return) plus `amongus/tasks_done`, `amongus/task_progress`, `amongus/spawn_radius` and, with periodic evaluation, `eval/tasks_done`, `eval/task_progress` |
| `ppo_final.zip` | the trained model |
| `ppo_good.zip`, `checkpoint.json` | the last good checkpoint, for `--resume` (`checkpoint.json` also keeps the TensorBoard run name) |
| `ppo_latest.zip` | only after a save that failed its check (a save that passes is renamed to `ppo_good.zip`) |
| `log.txt` | every log line of every run, with timestamps |

`episodes.jsonl` here has its own format: it is not the environment's episode record, so `scripts/summarize_metrics.py` does not read it.

## Evaluating and watching a policy

Both scripts take the environment options from the `run_config.json` next to the model, so no option is needed, and they refuse a flag that contradicts it. For a model without
that file (trained before v0.2.0) pass the options of its training: the same `--preset`, or the same single flags.

```bash
uv run --extra train python examples/eval_ppo.py --model measurements/training/ppo/ppo_final --episodes 20 --envs 4
uv run --extra train python scripts/watch_parallel.py --model measurements/training/ppo/ppo_final --copies 4
```

`examples/eval_ppo.py` plays the trained policy (sampling, then deterministic), a random policy and the scripted `PlayerBot` (level `hard`) at the normal start. It
opens the games itself (`headless`), writes `<model>_eval.json` (options, versions, every episode) and `<model>_eval.md` (the same table as the report), and closes them. It
warns when the game, the mod or this package is not the version the policy was trained on.

**Same conditions, not same matches.** The real game takes no seed: two episodes are never the same match. What can be repeated is the task list. With `--eval-tasks fixed`,
episode `k` of every policy gets list `k` of `examples/eval_tasks.json`, so no policy is lucky with easier tasks. `examples/draw_eval_tasks.py` makes that file: the lists are
ones the game itself drew, given back with the lab shortcut `set_tasks` (so a result has to say it used it). The lists belong to one version of the game; draw them again after an
update that changes them. One thing still varies: the game draws the panels of Fix Wiring again in every match, so that task keeps its number and not its rooms. Without the flag the game draws the tasks of every episode.

**What the interval means.** The 95% interval is a bootstrap over the episodes of one policy. More episodes make it narrower, but it says nothing about how much the result would
change if the training were repeated. To compare algorithms or options, train several seeds of each and treat each trained policy as one sample.

| Flag | Default | What it does |
|---|---|---|
| `--model` | required | a model saved by `train_ppo.py` (PPO or RecurrentPPO) |
| `--episodes` | 20 | episodes per policy |
| `--envs` | 1 | copies of the game to play on at once |
| `--eval-tasks` | `game` | `game` (the game's own draw) or `fixed` (the lists of `examples/eval_tasks.json`) |
| `--max-cycles`, `--time-scale` | as in training | steps per episode and game speed |
| `--preset` | none | only for a model without `run_config.json`: `poc` or `nohint`, the environment options of that training preset |
| `--hint`, `--no-close`, `--task-use-only`, `--ship-view`, `--ticks` | as in training | only needed for a model without `run_config.json` |
| `--skip-baselines` | off | only the trained policy |
| `--port` | 7777 | the mod's port |

`scripts/watch_parallel.py` lets the policy play in several copies of the game at once, each in a small window on your screen. Nothing is learned. It needs an unlocked
X11 screen and uses ports 7777 and up; its options are in [Several copies of the game](../running/multiple-copies.md#training-and-watching).

## Designing a reward on this environment

- A random `close` cancels the minigame an assisted task needs open for 6-12 game seconds. With `close` in a third of its actions, a random policy never finishes a task
  and never discovers the reward (hence `--no-close`).
- The two forms of the approach reward differ in what a step pays. `gamma * phi' - phi` also pays `(1 - gamma) * (-phi)` every step: with `phi` negative, a little for standing
  far from the console. The learner's value estimate cancels it, provided that it bootstraps at the time limit (below); without that, it is a real bonus for staying away.
  `phi' - phi` pays nothing for standing still, but it is not neutral under a discounted return. The default is the undiscounted form.
- The player starts next to the emergency button, so a `use` there calls an emergency meeting. In this example, which has no vote action, that freezes the player for the
  rest of the episode (hence `--task-use-only`).
- Truncation at `--max-cycles` is reported to Stable-Baselines3 as a time limit (`TimeLimit.truncated`), so it bootstraps the value at the cut instead of treating it as
  the end of the game.

## Files of the example

| File | What it holds |
|---|---|
| `examples/train_ppo.py` | the training script: baselines, training, recovery, checkpoints, evaluation, report |
| `examples/crew_task_env.py` | `CrewTaskEnv`, the learning problem as a Gymnasium environment (flat observation, `Discrete` actions, shaped reward, helpers, curriculum); `run_episodes`, `ModelPolicy` and `load_model` (loads PPO or RecurrentPPO) |
| `examples/eval_stats.py` | the numbers of every evaluation table: mean, bootstrap interval, distribution |
| `examples/run_config.py` | `run_config.json`: saving, reading and checking the options of a run |
| `examples/draw_eval_tasks.py` | draws the fixed task lists of the evaluations, with the game's own draw |
| `examples/map_extractor.py` | `MapExtractor`, the features extractor (a CNN per image) |
| `examples/eval_ppo.py` | the evaluation of a saved policy against the baselines |
