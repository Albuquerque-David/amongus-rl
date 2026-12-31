<p align="center">
  <img src="assets/logo.svg" alt="amongus-rl logo: a crewmate, two arrows and a button" width="160">
</p>

<h1 align="center">amongus-rl</h1>

<p align="center">
  <a href="https://github.com/Albuquerque-David/amongus-rl/actions/workflows/ci.yml"><img src="https://github.com/Albuquerque-David/amongus-rl/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://albuquerque-david.github.io/amongus-rl/"><img src="https://img.shields.io/badge/docs-online-d71e22" alt="Documentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&amp;logoColor=white" alt="Python 3.11 | 3.12">
  <img src="https://img.shields.io/badge/uv-managed-DE5FE9?logo=uv&amp;logoColor=white" alt="uv">
  <img src="https://img.shields.io/badge/Gymnasium-API-0081A5" alt="Gymnasium">
  <img src="https://img.shields.io/badge/PettingZoo-API-1E9E5A" alt="PettingZoo">
  <img src="https://img.shields.io/badge/C%23-BepInEx%206%20IL2CPP-512BD4?logo=dotnet&amp;logoColor=white" alt="C# mod: BepInEx 6 IL2CPP">
  <img src="https://img.shields.io/badge/platform-Linux%20(Steam%20%2B%20Proton)-FCC624?logo=linux&amp;logoColor=black" alt="Platform: Linux with Steam and Proton">
</p>

<p align="center">
  A reinforcement-learning environment where the game is the real <b>Among Us</b>.<br>
  Gymnasium and PettingZoo APIs, human actions (keyboard and mouse), human observations.
</p>

<p align="center">
  <img src="assets/trained-agent.webp" alt="A PPO policy (Bot0, in red) doing its tasks in the real game, at twice the game's speed" width="100%"><br>
  <sub>A PPO policy (Bot0, in red) doing its tasks in the real game, shown at twice the game's speed.</sub>
</p>

The game runs untouched, with its own rules. A small mod (BepInEx, C#) reads the game state and presses what a player would press. Python hands everything to you
through the standard **Gymnasium** API (one agent against scripted bots) and **PettingZoo** API (every player is an agent; multi-agent RL is experimental). Your agent
acts like a human, with keyboard **and mouse**, and only observes what a human player could see or know. A **fake mod** (a toy game that speaks the same protocol)
lets you develop and test without the game.

> *This mod is not affiliated with Among Us or Innersloth LLC, and the content contained therein is not endorsed or otherwise sponsored by Innersloth LLC. Portions of the materials contained herein are property of Innersloth LLC. © Innersloth LLC.*
>
> A non-commercial research project. The mod shows an on-screen stamp and **only operates in Local/Practice mode or on a local/private server**.
> It does not distribute the game: everyone uses their own copy. **Never use it against the official servers.** The animation above is footage of the game with the notice burned into every frame; it is shown for illustration only.

## How it works

<p align="center">
  <img src="docs/static/img/architecture-light.svg#gh-light-mode-only" alt="Architecture: your code talks PettingZoo or Gymnasium to the amongus_rl Python package, which talks local TCP with JSON Lines to a thin mod (C#) inside the real Among Us; without the game, the package talks to the fake mod instead" width="100%">
  <img src="docs/static/img/architecture-dark.svg#gh-dark-mode-only" alt="Architecture: your code talks PettingZoo or Gymnasium to the amongus_rl Python package, which talks local TCP with JSON Lines to a thin mod (C#) inside the real Among Us; without the game, the package talks to the fake mod instead" width="100%">
</p>

Your code calls `reset()` and `step()`. The package sends the actions to the mod over a local socket; the mod applies them through the game's own code paths,
advances the game by a fixed amount of game time and returns the state, which the package turns into each player's observation, action mask and reward.

## Quick start (no game needed)

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Albuquerque-David/amongus-rl.git && cd amongus-rl
uv sync                                    # core + development tools
uv run pytest                              # the test suite, on the fake mod
uv run python scripts/random_match.py      # a random match on the fake mod (a toy game, not Among Us)
```

Optional extras: `train` (Stable-Baselines3, sb3-contrib, PyTorch CPU), `viz` (pygame monitor, plots), `tb` (TensorBoard), e.g. `uv sync --extra train`.
Details in [Installation](docs/content/getting-started/installation.md).

```python
from amongus_rl import amongus_v1

# PettingZoo: every player is an agent. Without mod_address it starts the fake mod.
env = amongus_v1.parallel_env(num_players=5, num_impostors=1)
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {a: env.action_space(a).sample(mask=obs[a]["action_mask"]) for a in env.agents}   # valid actions only
    obs, rewards, terminations, truncations, infos = env.step(actions)
env.close()

# Gymnasium: you control one player, scripted bots play the others.
single = amongus_v1.single_agent_env(agent="player_0", bot="rule")
obs, info = single.reset(seed=0)
single.close()
```

## The real game

Linux with Steam and Proton, your own copy of Among Us, the .NET SDK 8 and Xvfb. With the game closed, from the repository root:

```bash
uv run python scripts/setup_game.py               # BepInEx, its first start, the mod and the map geometry; safe to run again
uv run python scripts/launch_game.py headless     # or: window, small, offscreen
```

Then pass `mod_address=("127.0.0.1", 7777), auto_start=True, map_name="Skeld"` to `parallel_env`. Requirements, the manual steps and the first match are in
[Game setup](docs/content/getting-started/real-game.md); the ways to run the game are in [Execution modes](docs/content/running/execution-modes.md).

## Observation space

A `Dict` per agent. Shapes for 7 players (N = 7); see [Observation](docs/content/environment/observation.md).

| Key | Shape | What it is |
|---|---|---|
| `obs` | `(71,)` | the player itself (position, role, phase, tasks left, cooldowns), then one block per other player (visible, relative position, alive, teammate, spoke) |
| `map` | `(6, 32, 32)` | top-down layers around the agent: walkable, field of view, players and bodies seen, own task consoles, vents |
| `minimap` | `(3, 64, 64)` | the game's own map of the ship, while the player has it open |
| `tasks` | `(16, 144)` | the player's own task list, as in the HUD |
| `meeting` | `(103,)` | the meeting screen: state, votes, who was ejected |
| `sabotage` | `(26,)` | the active sabotage, its countdown and cooldown, closed doors |
| `spirit` | `(3, 3, 56)` | the Spirit Guide messages the player sees |
| `ui` | `(32, 5)` | the clickable elements of the open interface |
| `action_mask` | dict | what is valid now, one part per action field |
| optional | | `pixels` (the game screen), `ship` (the whole ship, always on), `vitals`, `pet` |

No privileged information: other players' roles, anyone outside the field of view and other players' tasks are never in it. The full state for centralised
training is `env.state()`.

## Action space

A `Dict`; the parts are independent, so in one step an agent can walk, press buttons, click and type. See [Actions](docs/content/environment/actions.md).

| Part | Space | What it does |
|---|---|---|
| `move` | `Discrete(9)` | stand still or walk in one of 8 directions |
| `buttons` | `MultiBinary(11)` | the HUD buttons: use, report, kill, vent, sabotage, ability, ability 2, pet, map, admin, close |
| `mouse` | `Dict(event: Discrete(5), pos: Box(0, 1, (2,)))` | a mouse event (move, press, release, click) at an `(x, y)` of the screen |
| `chat` | `Text(100)` | text typed into the game chat |
| `target`, `sabotage`, `vent_to`, `images` | `Discrete` / `MultiDiscrete` | menu choices a human makes with the mouse; only with an [assistance level](docs/content/environment/assistance.md) on (masked out by default) |

The action covers every role and state, ghosts included; the action mask filters what is valid at each step. Every index and value is in the
[full reference](docs/content/reference/spaces.md).

## Training examples

The main example is PPO with Stable-Baselines3 on the real game (`examples/train_ppo.py`, optional LSTM): see
[PPO example](docs/content/training/ppo-example.md). Stable-Baselines3 is not required: [other examples](docs/content/training/examples.md) show PPO and DQN in plain
PyTorch, A2C and DQN with Stable-Baselines3, and multi-agent PPO. They need the `train` extra and run on the fake mod by default:

```bash
uv run --extra train python examples/cleanrl_ppo.py --game fake --steps 20000
```

## Documentation

The full documentation lives in [`docs/`](docs/content/intro.md) and is published as a website.

- **Getting started:** [installation](docs/content/getting-started/installation.md), [game setup](docs/content/getting-started/real-game.md)
- **Running the game:** [execution modes](docs/content/running/execution-modes.md), [several copies](docs/content/running/multiple-copies.md), [time](docs/content/running/time.md), [troubleshooting](docs/content/running/troubleshooting.md)
- **Environment:** [overview](docs/content/environment/overview.md), [observation](docs/content/environment/observation.md), [actions](docs/content/environment/actions.md), [mouse](docs/content/environment/mouse.md), [rewards and episodes](docs/content/environment/rewards-and-episodes.md), [LLM chat](docs/content/environment/llm-chat.md), [debug mode](docs/content/environment/debug-mode.md)
- **Training:** [training flow](docs/content/training/training-flow.md), [PPO example](docs/content/training/ppo-example.md), [other examples](docs/content/training/examples.md), [bots](docs/content/bots/bots.md), [metrics](docs/content/bots/metrics-and-recording.md)
- **Reference:** [observation, state and actions](docs/content/reference/spaces.md), [tasks](docs/content/reference/tasks.md), [maps](docs/content/reference/maps/skeld.md), [mod protocol](docs/content/reference/protocol.md), [mod settings](docs/content/reference/mod-config.md)
- **Project:** [architecture](docs/content/project/architecture.md), [security and trust](docs/content/project/security.md), [responsible use](docs/content/project/responsible-use.md), [third-party software](docs/content/project/third-party.md), [contributing](docs/content/project/contributing.md), [roadmap](docs/content/project/roadmap.md)

## Status

The first version covers the **Skeld** map. The PPO example trains a crewmate to do its tasks in the real game. Multi-agent RL is experimental: every player can be an agent through
PettingZoo, but only `player_0` has a screen and mouse. What works and what is missing is in the [roadmap](docs/content/project/roadmap.md).

## Responsible use

A research tool. Lab shortcuts exist for tests only: they are optional and **off by default**. Please do not use it, or anything derived from it, against other people's
matches or the official servers. What the mod installs and does on your computer: [Security and trust](docs/content/project/security.md); how the project follows
Innersloth's mod policy: [Responsible use](docs/content/project/responsible-use.md).

## Development note

This project was developed with the help of Claude (Anthropic), an AI assistant, used for writing code, tests and documentation under the author's direction.
Design decisions, validation and research questions are the author's.

## Citation

If you use this environment in your research, please cite it: GitHub's "Cite this repository" button gives the reference from [CITATION.cff](CITATION.cff).

## License

The code is under the [MIT License](LICENSE). It covers this project's own code and documentation only: Among Us and its assets belong to Innersloth LLC and are not
included.
