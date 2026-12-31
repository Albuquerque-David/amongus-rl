# PPO in plain PyTorch

`examples/cleanrl_ppo.py` is PPO in one file, in the style of [CleanRL](https://github.com/vwxyzjn/cleanrl), using only PyTorch. One agent (`player_0`) plays against
scripted bots through the [shared view](examples.md#the-shared-view-discrete_envpy).

```bash
uv run --extra train python examples/cleanrl_ppo.py --game fake --steps 20000        # the fake mod: no game needed
uv run --extra train python examples/cleanrl_ppo.py --game headless --steps 20000    # the real game, opened without a window and closed at the end
```

- **Network:** a fully connected network of two layers of 256 units, shared by the policy and the value.
- **Action masking:** invalid actions get a very low logit, so they are never sampled, and the update uses the same mask.
- **Update:** every `--rollout` steps (256), generalised advantage estimation, then `--epochs` passes (4) over `--minibatches` minibatches (4) with the clipped
  objective. The learning rate falls linearly to zero.
- **Output:** the episode returns in the terminal, and the weights in `<out>/agent.pt`.

It is an example of how to plug an algorithm in, not a tuned recipe. Besides the [common options](examples.md#running-them), it takes `--rollout`, `--epochs`,
`--minibatches`, `--lr`, `--gamma`, `--gae-lambda`, `--clip`, `--ent-coef`, `--vf-coef` and `--max-grad-norm` (see `--help`).

## The code

<!-- example-code: examples/cleanrl_ppo.py -->
```python
"""PPO in plain PyTorch, in one file (in the style of CleanRL), with action masking. No Stable-Baselines3.

  uv run --extra train python examples/cleanrl_ppo.py --game fake --steps 20000        # the toy mod: no game needed
  uv run --extra train python examples/cleanrl_ppo.py --game headless --steps 20000    # the real game, opened without a window and closed at the end

One agent (`player_0`) against scripted bots, through `discrete_env.DiscreteEnv`: the full observation flattened, `Discrete(99)` actions, the invalid ones masked out.
The network is a small MLP shared by the policy and the value. This is an example of how to plug an algorithm in, not a tuned recipe: it is not checked to learn anything.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from discrete_env import DiscreteEnv, add_common_args, open_game
from torch import nn
from torch.distributions import Categorical


def layer(n_in: int, n_out: int, std: float = np.sqrt(2)) -> nn.Linear:
    lin = nn.Linear(n_in, n_out)
    nn.init.orthogonal_(lin.weight, std)
    nn.init.zeros_(lin.bias)
    return lin


class Agent(nn.Module):
    def __init__(self, n_obs: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.body = nn.Sequential(layer(n_obs, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh())
        self.actor = layer(hidden, n_actions, std=0.01)
        self.critic = layer(hidden, 1, std=1.0)

    def value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(self.body(x)).squeeze(-1)

    def act(self, x: torch.Tensor, mask: torch.Tensor, action: torch.Tensor | None = None):
        """(action, log-probability, entropy, value). Invalid actions get a very low logit, so they are never sampled."""
        h = self.body(x)
        dist = Categorical(logits=self.actor(h).masked_fill(~mask, -1e8))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(h).squeeze(-1)


def advantages(rew: torch.Tensor, val: torch.Tensor, start: torch.Tensor, done: torch.Tensor, next_v: torch.Tensor, gamma: float, lam: float) -> torch.Tensor:
    """Generalised advantage estimation over a rollout (first dimension = time; `ippo_marl.py` adds one column per agent). `start[t]` = 1 if step t began an episode, `done` and `next_v`:
    whether the last step ended one, and the value of the state after it. The value of a state cut by the clock is already in `rew`."""
    adv, last = torch.zeros_like(rew), torch.zeros_like(next_v)
    for t in reversed(range(len(rew))):
        final = t == len(rew) - 1
        nonterm = 1.0 - (done if final else start[t + 1])
        delta = rew[t] + gamma * (next_v if final else val[t + 1]) * nonterm - val[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, steps=20_000)
    ap.add_argument("--rollout", type=int, default=256, help="steps collected before each update")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    args = ap.parse_args(argv)
    out = Path(args.out or "measurements/examples/cleanrl_ppo")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    with open_game(args.game, args.port):
        env = DiscreteEnv(args.game, args.port, args.max_cycles, args.time_scale)
        try:
            return train(env, args, device, out)
        finally:
            env.close()


def train(env: DiscreteEnv, args, device: torch.device, out: Path) -> dict:
    n_obs, n_act, T = env.observation_space.shape[0], int(env.action_space.n), args.rollout
    agent = Agent(n_obs, n_act).to(device)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    obs_b = torch.zeros((T, n_obs), device=device)
    mask_b = torch.zeros((T, n_act), dtype=torch.bool, device=device)
    act_b, logp_b, rew_b, done_b, val_b = (torch.zeros(T, device=device) for _ in range(5))

    o, info = env.reset(seed=args.seed)
    obs, m, done = torch.as_tensor(o, device=device), torch.as_tensor(info["action_mask"], device=device), torch.tensor(0.0, device=device)
    ep_return, returns, step, t0 = 0.0, [], 0, time.time()
    updates = max(args.steps // T, 1)
    for update in range(updates):
        for g in opt.param_groups:   # the learning rate falls linearly to zero
            g["lr"] = args.lr * (1.0 - update / updates)
        for t in range(T):
            obs_b[t], mask_b[t], done_b[t] = obs, m, done
            with torch.no_grad():
                a, logp, _, v = agent.act(obs[None], m[None])
            act_b[t], logp_b[t], val_b[t] = a, logp, v
            o, r, term, trunc, info = env.step(int(a))
            step += 1
            ep_return += r
            rew_b[t] = r
            done = torch.tensor(float(term or trunc), device=device)
            if trunc and not term:   # cut by the clock, not the end of the game: the state it stopped at still has a future, so its value goes into the reward (`done` hides it from the GAE below)
                with torch.no_grad():
                    rew_b[t] += args.gamma * agent.value(torch.as_tensor(o, device=device)[None])[0]
            if term or trunc:
                returns.append(ep_return)
                print(f"step {step}: episode return {ep_return:+.2f}")
                ep_return = 0.0
                o, info = env.reset()
            obs, m = torch.as_tensor(o, device=device), torch.as_tensor(info["action_mask"], device=device)

        # The advantages, then the clipped PPO update.
        with torch.no_grad():
            adv = advantages(rew_b, val_b, done_b, done, agent.value(obs[None])[0], args.gamma, args.gae_lambda)
            ret = adv + val_b
        idx = np.arange(T)
        size = max(T // args.minibatches, 1)
        for _ in range(args.epochs):
            np.random.shuffle(idx)
            for s in range(0, T, size):
                mb = idx[s: s + size]
                _, logp, ent, v = agent.act(obs_b[mb], mask_b[mb], act_b[mb].long())
                ratio = (logp - logp_b[mb]).exp()
                a_mb = adv[mb]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8) if len(mb) > 1 else a_mb
                pg = torch.max(-a_mb * ratio, -a_mb * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                loss = pg - args.ent_coef * ent.mean() + args.vf_coef * 0.5 * ((v - ret[mb]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                opt.step()
        print(f"update {update + 1}/{updates}: {step} steps, {step / (time.time() - t0):.0f} steps/s, loss {loss.item():.3f}")

    out.mkdir(parents=True, exist_ok=True)
    torch.save(agent.state_dict(), out / "agent.pt")
    print("model saved to", out / "agent.pt")
    return {"steps": step, "episodes": len(returns), "mean_return": float(np.mean(returns)) if returns else 0.0}


if __name__ == "__main__":
    main()
```
