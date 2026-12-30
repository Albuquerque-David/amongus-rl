# Multi-agent PPO

`examples/ippo_marl.py` trains every player at once on the PettingZoo environment (`parallel_env`), with PPO in plain PyTorch. It uses the
[shared view](examples.md#the-shared-view-discrete_envpy) for each agent.

```bash
uv run --extra train python examples/ippo_marl.py --game fake --steps 20000        # the fake mod: no game needed
uv run --extra train python examples/ippo_marl.py --game headless --steps 20000    # the real game, opened without a window and closed at the end
```

- **One network per team:** the crewmates share one policy and the impostors another (parameter sharing). Each agent acts on its own observation, and each team's
  network learns from all of its agents' steps.
- **Teams:** read from each agent's observation (`is_impostor`), so ghosts keep playing for their team. The set of agents stays the same for the whole match.
- **Critic:** each agent's own observation (independent PPO, IPPO). For a centralised critic (MAPPO), give the critic `env.state()` instead (see
  the [generated reference](../reference/spaces.md#2-full-state)).
- **Steps:** `--steps` counts game steps. Every game step gives one sample per player, 7 on The Skeld.
- **Output:** the mean return of each team at the end of every match, and the weights in `<out>/crew.pt` and `<out>/impostor.pt`.

It reuses the network of [PPO in plain PyTorch](cleanrl-ppo.md) (`Agent` in `cleanrl_ppo.py`) and takes the same PPO options, with `--rollout` 128 by default. It is an
example of how to plug a multi-agent algorithm in, not a tuned recipe. Multi-agent RL on this environment is experimental: see
[the roadmap](../project/roadmap.md#multi-agent-rl-experimental).

## The code

<!-- example-code: examples/ippo_marl.py -->
```python
"""Multi-agent PPO (IPPO) in plain PyTorch on the PettingZoo environment: every player is an agent, and each team shares one network.

  uv run --extra train python examples/ippo_marl.py --game fake --steps 20000        # the toy mod: no game needed
  uv run --extra train python examples/ippo_marl.py --game headless --steps 20000    # the real game, opened without a window and closed at the end

The crewmates share one policy and the impostors another (parameter sharing): each agent acts on its own observation, and each team's network learns from all of its
agents' steps. A team is read from the observation (`is_impostor`), so ghosts keep playing for their team. `--steps` counts game steps; every step gives one sample per player.
Each agent sees only its own observation, the critic too (independent PPO). For a centralised critic (MAPPO), feed the critic `env.state()` instead.
This is an example of how to plug a multi-agent algorithm in, not a tuned recipe: it is not checked to learn anything.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from cleanrl_ppo import Agent, advantages
from discrete_env import N_ACTIONS, Flattener, add_common_args, is_impostor, make_parallel, mask, open_game, to_action

TEAMS = ("crew", "impostor")


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, steps=20_000)
    ap.add_argument("--rollout", type=int, default=128, help="game steps collected before each update")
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
    out = Path(args.out or "measurements/examples/ippo_marl")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    with open_game(args.game, args.port):
        env = make_parallel(args.game, args.port, args.max_cycles, args.time_scale)
        try:
            return train(env, args, device, out)
        finally:
            env.close()


def train(env, args, device: torch.device, out: Path) -> dict:
    agents = list(env.possible_agents)
    flat = Flattener(env.observation_space(agents[0]))
    N, T, n_obs = len(agents), args.rollout, flat.size
    nets = {team: Agent(n_obs, N_ACTIONS).to(device) for team in TEAMS}
    opts = {team: torch.optim.Adam(nets[team].parameters(), lr=args.lr, eps=1e-5) for team in TEAMS}
    obs_b = torch.zeros((T, N, n_obs), device=device)
    mask_b = torch.zeros((T, N, N_ACTIONS), dtype=torch.bool, device=device)
    imp_b = torch.zeros((T, N), dtype=torch.bool, device=device)   # True = the agent plays for the impostors
    act_b, logp_b, rew_b, done_b, val_b = (torch.zeros((T, N), device=device) for _ in range(5))

    def read(obs: dict):
        o = torch.as_tensor(np.stack([flat(obs[a]) for a in agents]), device=device)
        m = torch.as_tensor(np.stack([mask(obs[a]) for a in agents]), device=device)
        imp = torch.as_tensor([is_impostor(obs[a]) for a in agents], device=device)
        return o, m, imp

    def evaluate(o, m, imp, action=None):
        """Every agent's (action, log-probability, entropy, value), each from its own team's network."""
        res = [torch.zeros(len(o), device=device) for _ in range(4)]
        for team, rows in (("crew", ~imp), ("impostor", imp)):
            if rows.any():
                outs = nets[team].act(o[rows], m[rows], None if action is None else action[rows])
                for r, x in zip(res, outs):
                    r[rows] = x.float()
        return res

    obs, _ = env.reset(seed=args.seed)
    o, m, imp = read(obs)
    done = torch.zeros(N, device=device)
    ep_return = torch.zeros(N, device=device)
    returns = {team: [] for team in TEAMS}
    step, episodes, t0 = 0, 0, time.time()
    updates = max(args.steps // T, 1)
    for update in range(updates):
        for team in TEAMS:   # the learning rate falls linearly to zero
            for g in opts[team].param_groups:
                g["lr"] = args.lr * (1.0 - update / updates)
        for t in range(T):
            obs_b[t], mask_b[t], imp_b[t], done_b[t] = o, m, imp, done
            with torch.no_grad():
                a, logp, _, v = evaluate(o, m, imp)
            act_b[t], logp_b[t], val_b[t] = a, logp, v
            obs, rewards, terms, truncs, _ = env.step({name: to_action(int(a[i])) for i, name in enumerate(agents) if name in env.agents})
            step += 1
            rew_b[t] = torch.as_tensor([float(rewards.get(name, 0.0)) for name in agents], device=device)
            ep_return += rew_b[t]
            if not env.agents:   # the match (episode) is over for everyone
                for i in range(N):
                    returns["impostor" if imp[i] else "crew"].append(float(ep_return[i]))
                print(f"step {step}: episode over, mean return crew {ep_return[~imp].mean().item():+.2f}, impostors {ep_return[imp].mean().item():+.2f}")
                cut = torch.as_tensor([bool(truncs.get(name)) and not terms.get(name) for name in agents], device=device)
                if cut.any():   # cut by the clock, not the end of the match: the state it stopped at still has a future, so its value goes into the reward (`done` hides it from the GAE below)
                    with torch.no_grad():
                        rew_b[t] += args.gamma * evaluate(*read(obs))[3] * cut
                ep_return.zero_()
                episodes += 1
                obs, _ = env.reset()
                done = torch.ones(N, device=device)
            else:
                done = torch.zeros(N, device=device)
            o, m, imp = read(obs)

        # The advantages of every agent at once (columns), then one PPO update per team on its agents' samples.
        with torch.no_grad():
            adv = advantages(rew_b, val_b, done_b, done, evaluate(o, m, imp)[3], args.gamma, args.gae_lambda)
            ret = adv + val_b
        for team in TEAMS:
            rows = imp_b if team == "impostor" else ~imp_b
            if not rows.any():
                continue
            net, opt = nets[team], opts[team]
            OB, M, A, LP, ADV, RET = obs_b[rows], mask_b[rows], act_b[rows].long(), logp_b[rows], adv[rows], ret[rows]
            idx = np.arange(len(OB))
            size = max(len(OB) // args.minibatches, 1)
            for _ in range(args.epochs):
                np.random.shuffle(idx)
                for s in range(0, len(OB), size):
                    mb = idx[s: s + size]
                    _, logp, ent, v = net.act(OB[mb], M[mb], A[mb])
                    ratio = (logp - LP[mb]).exp()
                    a_mb = ADV[mb]
                    a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8) if len(mb) > 1 else a_mb
                    pg = torch.max(-a_mb * ratio, -a_mb * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                    loss = pg - args.ent_coef * ent.mean() + args.vf_coef * 0.5 * ((v - RET[mb]) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), args.max_grad_norm)
                    opt.step()
        print(f"update {update + 1}/{updates}: {step} game steps, {step / (time.time() - t0):.0f} game steps/s")

    out.mkdir(parents=True, exist_ok=True)
    for team in TEAMS:
        torch.save(nets[team].state_dict(), out / f"{team}.pt")
    print("models saved to", out)
    return {"steps": step, "episodes": episodes, **{f"mean_return_{team}": float(np.mean(r)) if r else 0.0 for team, r in returns.items()}}


if __name__ == "__main__":
    main()
```
