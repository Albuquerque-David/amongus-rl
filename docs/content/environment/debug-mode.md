# Debug mode

The environment can check itself while it runs: every observation, every state change and every reward is cross-checked against the mod's own state. This page covers
the debug mode and the three scripts that show you what the agent receives: `scripts/inspect_env.py`, `scripts/audit_observation.py` and `scripts/show_step.py`.

Run it before a long training run: a wrong observation, a leak of hidden information or a wrong reward shows up in minutes instead of after hours of training.

## Turning it on

Pass `debug` to `parallel_env` or `single_agent_env`:

| `debug` | What happens |
|---|---|
| `False` (default) | nothing: none of the checking code runs, and `infos` has no `debug` key |
| `True` | every `reset()` and `step()` is checked; problems are reported in `infos` and in `env.debug_report()` |
| `"strict"` | the same, and the first problem raises `amongus_rl.debug.DebugViolation` |

Any other value raises `ValueError`. The debug mode never changes what the agent receives.

```python
from amongus_rl import amongus_v1
from amongus_rl.botapi import make_bot

env = amongus_v1.parallel_env(num_players=5, max_cycles=300, debug=True, intermediate_rewards={"task_done": 0.1})   # the fake mod
obs, infos = env.reset(seed=0)
bots = {a: make_bot("smart:hard", env.layout, seed=i, index=i) for i, a in enumerate(env.possible_agents)}
while env.agents:
    actions = {a: bots[a].act(obs[a], infos.get(a)) for a in env.agents}
    obs, rewards, terminations, truncations, infos = env.step(actions)
print(infos["player_0"]["debug"])   # e.g. {'reward_terms': {'outcome': -1.0, 'task_done': 0.2}, 'reward_deferred': {}, 'reward_released': {'task_done': 0.2}, 'reward_pending': {}, 'issues': []}
print(env.debug_report())           # e.g. {'steps_checked': 139, 'ok': True, 'problems': {}, 'first_examples': {}, 'checks': 33}
env.close()
```

With `single_agent_env`, the result is in `info["debug"]` and the report in `env.env.debug_report()` (the wrapped parallel environment).

## What you get

`infos[agent]["debug"]`, at every reset and step:

| Key | What it is |
|---|---|
| `reward_terms` | the named parts of this step's reward: `outcome` (+1/-1 when the match ends with a winner) and the intermediate terms you turned on in `intermediate_rewards`, as paid on this step (a term that paid 0 is left out). Empty at `reset()` |
| `reward_deferred` | the terms accrued in this step but held back by the [no-leak rule](rewards-and-episodes.md#the-no-leak-rule), because the player cannot know them yet |
| `reward_released` | the held terms paid on this step: empty except on the episode's last step, where everything held is paid (it is part of `reward_terms`) |
| `reward_pending` | everything held so far in the episode, per term (empty again after the last step) |
| `issues` | this step's problems as `"<code>: <message>"` strings, empty when all is well. Problems with the state and the rewards appear in every agent's list; problems with an observation only in that agent's |

`env.debug_report()` summarises the run (it returns `None` when the debug mode is off):

| Key | What it is |
|---|---|
| `steps_checked` | resets and steps checked so far |
| `ok` | `True` when no problem other than a `warning:` was found |
| `problems` | each problem code found, with how many times |
| `first_examples` | the first message of each problem code |
| `checks` | how many kinds of check exist (33) |

## What it checks

Each problem has a code. The full list is `amongus_rl.debug.CHECKS`:

| Code | What must hold |
|---|---|
| `obs.space` | the observation is inside the declared observation space |
| `obs.position` | the player's own position in the vector equals the state's position divided by the map size |
| `obs.alive` | the `alive` flag equals the state's |
| `obs.role` | the crew/impostor flags equal the state's role |
| `obs.role_type` | the role one-hot equals the state's role type |
| `obs.tasks_left` | tasks left equals `(total - done) / total` |
| `obs.phase` | the phase one-hot equals the state's phase |
| `obs.slot` | a visible player's relative position, life and team equal the state's |
| `obs.leak.hidden` | a player out of view carries no position and no life |
| `obs.leak.range` | nobody is visible farther than the viewer's light radius (checked while the viewer is alive and not in a meeting) |
| `obs.leak.door` | nobody is visible through a closed door (same conditions; needs the `map` observation) |
| `obs.leak.teammate` | a crewmate is never told who the impostors are |
| `obs.leak.sabotage` | a crewmate is not told the sabotage cooldown, nor of a closed door it does not see |
| `obs.leak.comms` | with communications sabotaged, a crewmate's task list shows only the repair |
| `obs.leak.undrawn` | a living player is never shown someone the game does not draw for them (a ghost, a player inside a vent, an invisible Phantom) |
| `obs.mask` | the action mask is consistent: the dead cannot kill or report, nobody can kill outside the match, and the no-op of `move`, `mouse_event`, `target`, `sabotage`, `vent_to` and the empty image slot are always valid |
| `obs.tasks` | a crewmate's task list has its tasks and as many done as the state counts (the repair of an active sabotage is an extra line and is not counted) |
| `state.tick` | the tick never goes backwards |
| `state.phase` | phases follow the allowed order (`lobby`, `playing`, `meeting`, `ended`); a match that ended stays ended |
| `state.alive` | nobody comes back to life |
| `state.tasks` | tasks done never decrease and never exceed the total |
| `state.role` | roles do not change during a match |
| `state.winner` | a winner shows up exactly when the match ends |
| `state.kills` | a new kill in `kills` has a victim that was alive and is now dead, and an impostor killer; a new blocked kill in `failed_kills` has a living victim |
| `state.meeting.body` | the body a meeting was called for (`meeting.body`) is a dead player |
| `state.protected_by` | a player's `protected_by` names a Guardian Angel |
| `warning:state.winner.unexplained` | the winner is explained by the numbers: all crew tasks done or no impostor left for the crew; impostors at least as many as the living crew, or an active sabotage, for the impostors |
| `reward.sum` | each reward is the sum of its named terms |
| `reward.finite` | rewards are finite numbers |
| `reward.outcome` | the outcome is +1 for the winning team and -1 for the other only on the step the match ends with a winner, 0 otherwise (so a truncation pays nothing) |
| `reward.outcome.twice` | the outcome is paid once per episode |
| `reward.intermediate` | each intermediate term accrues (paid now plus deferred) its weight times what happened, recomputed from the state on its own: `task_done`, `kill`, `own_kill`, `sabotage_kill`, `own_task_done`, `alive`, `death`, `vented`, the ability terms that read a state change, `detective_interrogate`, `spirit_message`, `viper_ability`, `noisemaker_alert`, `guardian_save`, `body_reported`, `emergency_called`, `sabotage_started`, `sabotage_repaired` and the `win_by_*` terms |
| `reward.unexplained` | without intermediate rewards, every step before the end pays exactly 0 |
| `reward.term.unknown` | only `outcome` and the intermediate terms you turned on are paid or held |
| `reward.deferred.early` | the [no-leak rule](rewards-and-episodes.md#the-no-leak-rule): a term the player cannot know yet is never paid before the episode's last step (`vote_correct`, `vote_wrong` and `accused_impostor` never; `ejected_impostor` only when the room confirms ejections; `task_done` only for the agent's own tasks unless the room's task bar updates always; `kill` only for the deaths the impostor saw) |
| `reward.deferred.release` | held terms are paid only on the episode's last step, all of them and exactly once |

A code that starts with `warning:` marks something that may be legitimate game behaviour (the game has other ways to end a match). It is reported and counted, but it
does not set `ok` to `False` and never raises in strict mode.

## Strict mode

With `debug="strict"`, `reset()` or `step()` raises `DebugViolation` (a subclass of `AssertionError`) at the end of the first step that has a problem other than a
warning. The message lists every problem of that step. The step itself has already been applied to the game.

## What it cannot check

The debug mode checks the environment's logic and that the state the mod reports is consistent with itself. It cannot tell whether a value the mod reports is true to
the game (for example, whether the light radius is the game's own). For that, compare the observation with the screen: see
[Comparing with the screen](#comparing-with-the-screen).

## Step by step: `scripts/inspect_env.py`

Runs a match with scripted bots under the debug mode and prints one agent's observation, decoded into words, step by step:

```bash
uv run python scripts/inspect_env.py --game fake --steps 120                      # the fake mod, no game needed
uv run python scripts/inspect_env.py --game fake --strict                         # stop at the first problem
uv run python scripts/inspect_env.py --game real --mode headless --steps 400      # the real game (opened and closed by the script)
uv run python scripts/inspect_env.py --game real --bot smart:hard --agent player_2 --every 5 --jsonl measurements/inspect.jsonl
```

Each line is one step of one agent: tick, phase, role, alive or dead, position, tasks left, who it sees (relative position; `*` marks a dead player), the valid buttons,
the reward with its named terms, and the problems found (`OK` when there are none). New chat messages are printed below the step. At the end it prints how many steps
were checked and each kind of problem with its first example and its meaning. The exit code is 1 if any problem other than a warning was found.

| Flag | Default | What it does |
|---|---|---|
| `--game` | `fake` | `fake` (5 players, the fake mod) or `real` (7 players on The Skeld; needs the map geometry) |
| `--mode` | `headless` | real game: `window`, `small`, `headless` or `offscreen` (see [Execution modes](../running/execution-modes.md)) |
| `--steps` | 200 | steps to run (a new episode starts when one ends) |
| `--agent` | `player_0` | whose observation to print |
| `--bot` | `rule` | who plays every player: `rule`, `task` or `smart:<level>` (`task` and `smart` walk the map only with the real game) |
| `--every` | 1 | print one step out of N (steps with problems are always printed) |
| `--assist` | `assisted` | real game: `human`, `assisted` or `instant` (the bots do not use the mouse, so with `human` they do little) |
| `--speed` | 8.0 | real game: game speed |
| `--max-cycles` | 100000 | steps before truncation |
| `--task-reward` | 0.0 | turn on the `task_done` intermediate reward with this weight, to check it too |
| `--kill-reward` | 0.0 | turn on the `kill` intermediate reward with this weight, to check it too |
| `--strict` | off | use `debug="strict"`: stop at the first problem |
| `--jsonl` | none | write every checked step (decoded view, reward, terms, issues) to this file |
| `--port` | 7777 | the mod's port |

## Comparing with the screen

`scripts/audit_observation.py` checks what the debug mode cannot: whether the observation agrees with what the game really shows. It plays a match on the real game and records, for the local player,
the game screen next to the decoded observation:

```bash
uv run --extra viz python scripts/audit_observation.py --bot smart:hard --steps 600 --every 20     # offscreen game, no window
uv run --extra viz python scripts/audit_observation.py --mode window --bot task --every 10 --out measurements/audit/mine
```

It writes, by default under `measurements/audit/<date>-<time>/`:

| File | What it holds |
|---|---|
| `index.html` | the review page: each captured screen with an overlay, next to a table of what the agent was told |
| `observations.csv` | one row per step (load it with `pandas.read_csv`): position, life, role, tasks, light radius, who is visible, valid buttons, task list, meeting, sabotage, reward, issues |
| `frames/step_NNNN.png` | the screen exactly as the game rendered it |
| `frames/step_NNNN_overlay.png` | the same screen with the observation drawn on it |
| `steps/step_NNNN.json` | the game's own state for every player (the truth) and the decoded observation of that step |

The overlay: a white circle is the light radius the observation uses; a green ring marks each player the observation says is visible and a red ring each player it says
is hidden, drawn where the game's state puts them. A character inside a red ring, or a green ring with nobody under it, is a disagreement.

A step is captured every `--every` steps and whenever something happens (phase change, a death, task progress, a sabotage, a new chat message).

| Flag | Default | What it does |
|---|---|---|
| `--mode` | `offscreen` | `window`, `small` or `offscreen` (`headless` has no image to capture) |
| `--bot` | `smart:hard` | who plays every player: `task`, `rule` or `smart:<level>` |
| `--steps` | 600 | steps to run |
| `--every` | 20 | capture one step out of N (events are captured as well) |
| `--max-captures` | 120 | at most this many screens |
| `--size` | `960x540` | capture size, width x height |
| `--speed` | 2.0 | game speed (a low speed keeps the screen and the state in step; 1 is normal) |
| `--assist` | `assisted` | `human`, `assisted` or `instant` |
| `--out` | `measurements/audit/<date>-<time>` | output folder |
| `--port` | 7777 | the mod's port |

> **Note:** the screens show whatever the game draws. Look at the images before you share them.

## Everything one step returns: `scripts/show_step.py`

Plays a few steps with scripted bots, then prints everything the last `env.step()` returned for one agent: every observation key (shape, type, range and content in
words), the action mask, the reward, the termination and truncation flags, the `infos`, and `env.state()`.

```bash
uv run --extra viz python scripts/show_step.py --game fake                   # the fake mod, no game needed
uv run --extra viz python scripts/show_step.py --game real --steps 150       # the real game, offscreen, so `pixels` holds the screen
uv run --extra viz python scripts/show_step.py --game real --agent player_2 --bot smart:hard
```

It saves under `measurements/step/`: `pixels.png` and `pixels_x4.png` (the `pixels` image, native size and enlarged), `step.npz` (the raw arrays, for `numpy.load`) and
`step.json` (the same in readable form). Only the local player has a screen: the other agents' `pixels` are zeros.

| Flag | Default | What it does |
|---|---|---|
| `--game` | `fake` | `fake` (5 players) or `real` (7 players on The Skeld, `assisted` level, speed 4) |
| `--mode` | `offscreen` | real game: `window`, `small` or `offscreen` (a mode with graphics, for `pixels`) |
| `--agent` | `player_0` | whose step to show |
| `--bot` | `smart:medium` | who plays every player: `rule`, `task` or `smart:<level>` |
| `--steps` | 120 | how long to play before looking at a step |
| `--pixels` | `72,128` | the `pixels` size as height,width |
| `--port` | 7777 | the mod's port |

For the meaning of each key, see [Observation](observation.md) and the [full reference](../reference/spaces.md).
