---
slug: /overview
---

# amongus-rl

A reinforcement-learning environment where the simulator is the **real Among Us** game: single-agent RL, and multi-agent RL (MARL) as an **experimental**
feature (see [what works and what is missing](project/roadmap.md#multi-agent-rl-experimental)).

![A PPO policy trained with no GPS hint or curriculum (Bot0, in red) doing its tasks in the real game, at twice the normal game speed](../../assets/trained-agent.webp)

The game runs untouched, with its own rules. A small mod (BepInEx, C#) reads the game state and presses what a player would press. Python hands everything to you
through the standard [**PettingZoo**](https://pettingzoo.farama.org) API (multi-agent matches) and the [**Gymnasium**](https://gymnasium.farama.org) API (one agent against bots). Your agent acts like a human, with keyboard **and
mouse**, and only observes what a human player could see or know.

> *This mod is not affiliated with Among Us or Innersloth LLC, and the content contained therein is not endorsed or otherwise sponsored by Innersloth LLC. Portions of
> the materials contained herein are property of Innersloth LLC. © Innersloth LLC.*
>
> A non-commercial research project. The mod shows an on-screen stamp and **only operates in Local/Practice mode or on a local/private server**. It does not
> distribute the game: everyone uses their own copy. **Never use it against the official servers.** See [Responsible use](project/responsible-use.md).

## How it works

![Architecture: your code talks PettingZoo or Gymnasium to the amongus_rl Python package, which talks local TCP with JSON Lines to a thin mod (C#) inside the real Among Us; without the game, the package talks to the fake mod instead](../static/img/architecture-light.svg#gh-light-mode-only)![Architecture: your code talks PettingZoo or Gymnasium to the amongus_rl Python package, which talks local TCP with JSON Lines to a thin mod (C#) inside the real Among Us; without the game, the package talks to the fake mod instead](../static/img/architecture-dark.svg#gh-dark-mode-only)

```mermaid
sequenceDiagram
    participant A as Your code
    participant P as amongus_rl
    participant M as Mod
    participant G as Among Us
    A->>P: step(actions)
    P->>M: actions (local TCP, JSON Lines)
    M->>G: press what a player would press
    G-->>M: a fixed amount of game time
    M-->>P: the game state
    P-->>A: observations, masks, rewards
```

Your code calls `reset()` and `step()`. The Python package sends the actions to the mod over a local socket. The mod applies them through the game's own code paths,
advances the game by a fixed amount of game time and returns the state. The package turns that state into each player's observation, action mask and reward.
Details in [Architecture](project/architecture.md).

## Highlights

- **Standard APIs.** A PettingZoo `ParallelEnv`, with `state()` for centralised training, and a single-agent Gymnasium wrapper, both with an action mask.
  `parallel_api_test` and `check_env` pass against the real game.
- **Human actions.** Movement, the HUD buttons, the **mouse** (click and drag at an `(x, y)` on the screen) and typed chat, for every role and state, ghosts included.
- **Human observations.** The player's own state, the map around them with the **game's own field of view**, meetings, sabotages, the task list, the game's map
  and, optionally, the screen pixels. No privileged information.
- **Runs your way.** In a window, in a small window, off-screen or with no graphics at all, several copies at once on Linux, and a **fake mod** to develop
  without the game.
- **Bots and metrics.** Scripted bots that play both roles at three levels, and metrics in the formats of Gymnasium, Stable-Baselines3, TensorBoard and Weights & Biases.
- **Self-checking.** A debug mode that cross-checks every observation, state and reward before you train.
- **Training examples.** The main one is PPO with Stable-Baselines3 on the real game: one crewmate learns to do its tasks, with or without learning helpers;
  optional memory (LSTM). Short [examples](training/examples.md) show other algorithms: PPO and DQN in plain PyTorch, A2C and DQN with Stable-Baselines3, and
  multi-agent PPO.
- **Ready-made rewards and LLM chat.** Optional [reward terms](environment/rewards-and-episodes.md) to mix with your own, and optional chat messages
  written by a local language model ([LLM chat](environment/llm-chat.md)).

## Where to go next

| If you want to | Read |
|---|---|
| try it in five minutes, without the game | [Installation](getting-started/installation.md) |
| set up the real game | [Game setup](getting-started/real-game.md) |
| understand what your agent sees and does | [Environment overview](environment/overview.md), [Observation](environment/observation.md), [Actions](environment/actions.md) |
| train an agent | [Training flow](training/training-flow.md), [PPO example](training/ppo-example.md), [other examples](training/examples.md) (PPO and DQN in plain PyTorch, A2C, multi-agent PPO) |
| write your own reward | [Rewards and episodes](environment/rewards-and-episodes.md) |
| watch a match of scripted bots | [Bots](bots/bots.md) |
| look up an exact index or field | [Full reference](reference/spaces.md) |
| know what the mod does on your computer | [Security and trust](project/security.md) |
| contribute | [Contributing](project/contributing.md) |
