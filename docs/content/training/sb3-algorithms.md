# A2C and DQN with Stable-Baselines3

`examples/sb3_algorithms.py` trains [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)'s A2C or DQN. One agent (`player_0`) plays against scripted bots
through the [shared view](examples.md#the-shared-view-discrete_envpy).

```bash
uv run --extra train python examples/sb3_algorithms.py --algo a2c --game fake --steps 20000        # the fake mod: no game needed
uv run --extra train python examples/sb3_algorithms.py --algo dqn --game headless --steps 20000    # the real game, opened without a window and closed at the end
```

- **`--algo a2c`:** A2C with the library's default fully connected policy, updated every 16 steps.
- **`--algo dqn`:** DQN with a small replay buffer (`--buffer`, 2,000 transitions) that stores each observation once (`optimize_memory_usage`), since an observation is
  about 22,000 numbers.
- **Action mask:** A2C and DQN do not read it. They may press a button that does nothing now, and the game ignores it. sb3-contrib's MaskablePPO reads it through
  `DiscreteEnv.action_masks()`.
- **Output:** the library's log in the terminal, and the model in `<out>/model.zip` (load it with `A2C.load` or `DQN.load`).

Any other algorithm of the library that takes a `Discrete` action plugs in the same way: add it to `ALGOS`. It is an example, not a tuned recipe. Besides the
[common options](examples.md#running-them), it takes `--algo` and `--buffer`.

## The code

<!-- example-code: examples/sb3_algorithms.py -->
```python
"""Other Stable-Baselines3 algorithms on the environment: A2C and DQN.

  uv run --extra train python examples/sb3_algorithms.py --algo a2c --game fake --steps 20000        # the toy mod: no game needed
  uv run --extra train python examples/sb3_algorithms.py --algo dqn --game headless --steps 20000    # the real game, opened without a window and closed at the end

One agent (`player_0`) against scripted bots, through `discrete_env.DiscreteEnv` (the full observation flattened, `Discrete(99)` actions). A2C and DQN do not read the action mask:
they may press a button that does nothing now, and the game simply ignores it. (sb3-contrib's MaskablePPO reads it, through `DiscreteEnv.action_masks()`.)
Any other algorithm of the library that takes a `Discrete` action plugs in the same way. This is an example, not a tuned recipe: it is not checked to learn anything.
"""

import argparse
from pathlib import Path

from discrete_env import DiscreteEnv, add_common_args, open_game
from stable_baselines3 import A2C, DQN
from stable_baselines3.common.monitor import Monitor

ALGOS = {
    "a2c": lambda env, args: A2C("MlpPolicy", env, n_steps=16, learning_rate=7e-4, seed=args.seed, device=args.device, verbose=1),
    # The replay buffer holds about 22,000 numbers per observation: keep it small, and store each observation once (`optimize_memory_usage`).
    "dqn": lambda env, args: DQN("MlpPolicy", env, buffer_size=args.buffer, learning_starts=500, train_freq=4, target_update_interval=500, exploration_fraction=0.5,
                                 optimize_memory_usage=True, replay_buffer_kwargs={"handle_timeout_termination": False}, seed=args.seed, device=args.device, verbose=1),
}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, steps=20_000)
    ap.add_argument("--algo", choices=sorted(ALGOS), default="a2c")
    ap.add_argument("--buffer", type=int, default=2_000, help="DQN's replay buffer size (transitions)")
    args = ap.parse_args(argv)
    out = Path(args.out or f"measurements/examples/sb3_{args.algo}")

    with open_game(args.game, args.port):
        env = Monitor(DiscreteEnv(args.game, args.port, args.max_cycles, args.time_scale))
        try:
            model = ALGOS[args.algo](env, args)
            model.learn(args.steps)
            out.mkdir(parents=True, exist_ok=True)
            model.save(out / "model")
            print("model saved to", out / "model.zip")
            returns = env.get_episode_rewards()
            return {"steps": int(model.num_timesteps), "episodes": len(returns), "mean_return": float(sum(returns) / len(returns)) if returns else 0.0}
        finally:
            env.close()


if __name__ == "__main__":
    main()
```
