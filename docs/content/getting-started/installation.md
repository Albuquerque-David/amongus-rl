# Installation

This page installs the Python package and plays a first match on the **fake mod**, a toy game that speaks the same protocol as the real mod. You need neither the
game nor a GPU for it. To set up Among Us itself, continue with [Game setup](real-game.md).

## Requirements

| What | Version |
|---|---|
| Python | 3.11 or newer (tested with 3.11 and 3.12) |
| uv | any recent version; the project uses uv as its only package manager |

## Install

```bash
git clone https://github.com/Albuquerque-David/amongus-rl.git
cd amongus-rl
uv sync
```

`uv sync` creates `.venv/` with the core dependencies (NumPy, Gymnasium, PettingZoo, PyYAML) and the development group (pytest, ruff, pygame, TensorBoard and the
plotting libraries). Run everything with `uv run ...` from the repository root.

### Optional extras

| Extra | Installs | Needed for |
|---|---|---|
| `viz` | pygame, seaborn, plotly, kaleido, pillow | the pygame monitor (`render_mode="human"`), the live plot window, figures in reports |
| `tb` | tensorboard, tensorboardX | TensorBoard events |
| `train` | Stable-Baselines3, sb3-contrib, PyTorch | the training examples in `examples/` |

```bash
uv sync --extra viz --extra tb                             # add extras to the environment
uv run --extra train python examples/train_ppo.py --help   # or enable one for a single command
```

- In a checkout, the development group already contains everything in `viz` and `tb`.
- PyTorch is installed from the PyTorch CPU index (the CPU build, far smaller than the default CUDA build).

### Using the package from another project

```bash
uv add --editable ../amongus-rl
```

Keep the install editable: the scripts in `scripts/`, the examples and running [several copies of the game](../running/multiple-copies.md) need the files of the
checkout.

## First match without the game

```bash
uv run pytest                                              # the test suite (fake mod, no game)
uv run python scripts/random_match.py                      # one match of random agents
uv run python scripts/random_match.py --render human       # the same, in the pygame monitor
uv run python scripts/run_matches.py --crew rule --impostor rule --episodes 20   # bots against bots, with a summary
```

`scripts/random_match.py` options:

| Option | Default | Meaning |
|---|---|---|
| `--players` | `4` | number of players |
| `--impostors` | `1` | number of impostors |
| `--seed` | `0` | seed of the match and the agents |
| `--max-cycles` | `2000` | steps before the episode is truncated |
| `--render` | none | `human` (pygame window) or `rgb_array` |
| `--view-agent` | none | show only one player's view, e.g. `player_0` |
| `--record` | none | folder to record the match in (JSON Lines) |
| `--port`, `--host` | none, `127.0.0.1` | the real mod's address; without `--port` the fake mod is used. With the real game it plays the match already running, which must have exactly `--players` players (it does not create one) |

The bots and `scripts/run_matches.py` are described in [Bots](../bots/bots.md).

## First match in Python

```python
from amongus_rl import amongus_v1

env = amongus_v1.parallel_env(num_players=5, num_impostors=1)   # no mod_address: the fake mod
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {a: env.action_space(a).sample(mask=obs[a]["action_mask"]) for a in env.agents}   # valid actions only
    obs, rewards, terminations, truncations, infos = env.step(actions)
print(infos["player_0"]["episode"])   # {"r": ..., "l": ..., "t": ..., "winner": ..., ...}
env.close()

single = amongus_v1.single_agent_env(agent="player_0", bot="rule")   # Gymnasium: you control one player, bots play the others
obs, info = single.reset(seed=0)
single.close()
```

Every parameter of both functions is in [Environment overview](../environment/overview.md).

## What the fake mod is

![The fake mod in the pygame monitor: five players as coloured dots on an open square, a dead player as a cross, a reactor sabotage alert at the top, and the tick, the alive count, the tasks and the reward of each player at the bottom](../../static/img/fake-mod.png)

- A toy game (`src/amongus_rl/fake_mod.py`) that the environment starts by itself on a free local port when you do not pass `mod_address`, and stops on `env.close()`.
- It serves the same protocol, observation space and action space as the real mod, so your code, the tests and the CI run without the game.
- It is **not Among Us**: the map is an open square and the rules are simplified. Results on it say nothing about the real game.
- `env.game_mode` is `"fake"` with it.

Next: set up Among Us itself in [Game setup](real-game.md), or read what an agent observes and does in [Environment overview](../environment/overview.md).
