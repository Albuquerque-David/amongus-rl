# DQN in plain PyTorch

`examples/cleanrl_dqn.py` is DQN in one file, in the style of [CleanRL](https://github.com/vwxyzjn/cleanrl), using only PyTorch. One agent (`player_0`) plays against
scripted bots through the [shared view](examples.md#the-shared-view-discrete_envpy).

```bash
uv run --extra train python examples/cleanrl_dqn.py --game fake --steps 20000        # the fake mod: no game needed
uv run --extra train python examples/cleanrl_dqn.py --game headless --steps 20000    # the real game, opened without a window and closed at the end
```

- **Network:** a fully connected Q-network of two layers of 256 units, and a target network copied from it every `--target-every` steps (500).
- **Action masking:** invalid actions are left out of the greedy choice, of the random exploration and of the target's maximum.
- **Exploration:** epsilon falls linearly from `--eps-start` (1.0) to `--eps-end` (0.05) over `--eps-fraction` (half) of the steps.
- **Replay buffer:** `--buffer` transitions (2,000). An observation is about 22,000 numbers, so the buffer keeps them in float16: 2,000 transitions take about 180 MB.
- **Episode end:** a time limit (`--max-cycles`) is not treated as the end of the game: the value after it is still bootstrapped.
- **Output:** the episode returns in the terminal, and the weights in `<out>/q.pt`.

It is an example of how to plug an algorithm in, not a tuned recipe. Besides the [common options](examples.md#running-them), it takes `--buffer`, `--batch`, `--lr`,
`--gamma`, `--learning-starts`, `--train-every`, `--target-every`, `--eps-start`, `--eps-end` and `--eps-fraction` (see `--help`).

## The code

<!-- example-code: examples/cleanrl_dqn.py -->
```python
"""DQN in plain PyTorch, in one file (in the style of CleanRL), with action masking. No Stable-Baselines3.

  uv run --extra train python examples/cleanrl_dqn.py --game fake --steps 20000        # the toy mod: no game needed
  uv run --extra train python examples/cleanrl_dqn.py --game headless --steps 20000    # the real game, opened without a window and closed at the end

One agent (`player_0`) against scripted bots, through `discrete_env.DiscreteEnv`. The invalid actions are left out of the greedy choice, of the random exploration and of
the target's maximum. The replay buffer keeps the observations in float16 (one observation is about 22,000 numbers): `--buffer` 2,000 takes about 180 MB.
This is an example of how to plug an algorithm in, not a tuned recipe: it is not checked to learn anything.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from discrete_env import DiscreteEnv, add_common_args, open_game
from torch import nn


def q_network(n_obs: int, n_actions: int, hidden: int = 256) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_obs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_actions))


class Replay:
    """A ring buffer of transitions (observation, mask of the next observation, action, reward, next observation, end)."""

    def __init__(self, size: int, n_obs: int, n_actions: int, rng: np.random.Generator):
        self.size, self.n, self.k, self.rng = size, 0, 0, rng
        self.obs = np.zeros((size, n_obs), np.float16)
        self.next_obs = np.zeros((size, n_obs), np.float16)
        self.next_mask = np.zeros((size, n_actions), bool)
        self.action = np.zeros(size, np.int64)
        self.reward = np.zeros(size, np.float32)
        self.term = np.zeros(size, np.float32)

    def add(self, obs, action, reward, next_obs, next_mask, term) -> None:
        k = self.k
        self.obs[k], self.action[k], self.reward[k], self.next_obs[k], self.next_mask[k], self.term[k] = obs, action, reward, next_obs, next_mask, term
        self.k, self.n = (k + 1) % self.size, min(self.n + 1, self.size)

    def sample(self, batch: int, device: torch.device) -> list[torch.Tensor]:
        i = self.rng.integers(0, self.n, batch)
        cols = (self.obs[i].astype(np.float32), self.action[i], self.reward[i], self.next_obs[i].astype(np.float32), self.next_mask[i], self.term[i])
        return [torch.as_tensor(c, device=device) for c in cols]


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, steps=20_000)
    ap.add_argument("--buffer", type=int, default=2_000, help="replay buffer size (transitions)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--learning-starts", type=int, default=500, help="random steps before the first update")
    ap.add_argument("--train-every", type=int, default=4, help="steps between updates")
    ap.add_argument("--target-every", type=int, default=500, help="steps between copies of the network into the target network")
    ap.add_argument("--eps-start", type=float, default=1.0)
    ap.add_argument("--eps-end", type=float, default=0.05)
    ap.add_argument("--eps-fraction", type=float, default=0.5, help="fraction of the steps over which epsilon falls from start to end")
    args = ap.parse_args(argv)
    out = Path(args.out or "measurements/examples/cleanrl_dqn")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    with open_game(args.game, args.port):
        env = DiscreteEnv(args.game, args.port, args.max_cycles, args.time_scale)
        try:
            return train(env, args, device, out)
        finally:
            env.close()


def train(env: DiscreteEnv, args, device: torch.device, out: Path) -> dict:
    rng = np.random.default_rng(args.seed)
    n_obs, n_act = env.observation_space.shape[0], int(env.action_space.n)
    q, target = q_network(n_obs, n_act).to(device), q_network(n_obs, n_act).to(device)
    target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=args.lr)
    replay = Replay(args.buffer, n_obs, n_act, rng)

    obs, info = env.reset(seed=args.seed)
    m = info["action_mask"]
    ep_return, returns, t0 = 0.0, [], time.time()
    for step in range(1, args.steps + 1):
        eps = args.eps_start + (args.eps_end - args.eps_start) * min(step / (args.eps_fraction * args.steps), 1.0)
        if rng.random() < eps:
            a = int(rng.choice(np.flatnonzero(m)))   # explore among the valid actions only
        else:
            with torch.no_grad():
                qv = q(torch.as_tensor(obs, device=device)[None])[0]
                a = int(qv.masked_fill(~torch.as_tensor(m, device=device), -torch.inf).argmax())
        next_obs, r, term, trunc, info = env.step(a)
        replay.add(obs, a, r, next_obs, info["action_mask"], float(term))   # a time limit is not an end: the value after it is still bootstrapped
        ep_return += r
        obs, m = next_obs, info["action_mask"]
        if term or trunc:
            returns.append(ep_return)
            print(f"step {step}: episode return {ep_return:+.2f}, epsilon {eps:.2f}")
            ep_return = 0.0
            obs, info = env.reset()
            m = info["action_mask"]

        if step > args.learning_starts and step % args.train_every == 0:
            o, act, rew, no, nm, done = replay.sample(args.batch, device)
            with torch.no_grad():
                best_next = target(no).masked_fill(~nm, -torch.inf).max(dim=1).values
                y = rew + args.gamma * best_next * (1.0 - done)
            loss = nn.functional.smooth_l1_loss(q(o).gather(1, act[:, None]).squeeze(1), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 1000 == 0:
                print(f"step {step}: {step / (time.time() - t0):.0f} steps/s, loss {loss.item():.4f}")
        if step % args.target_every == 0:
            target.load_state_dict(q.state_dict())

    out.mkdir(parents=True, exist_ok=True)
    torch.save(q.state_dict(), out / "q.pt")
    print("model saved to", out / "q.pt")
    return {"steps": args.steps, "episodes": len(returns), "mean_return": float(np.mean(returns)) if returns else 0.0}


if __name__ == "__main__":
    main()
```
