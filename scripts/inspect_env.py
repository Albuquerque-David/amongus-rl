"""Look at what the agent is given, step by step, and check it against the game's own state (the environment's debug mode, `amongus_rl.debug`).

  uv run python scripts/inspect_env.py --game fake --steps 120                              # toy mod: no game needed
  uv run python scripts/inspect_env.py --game real --mode headless --steps 400              # the real game (opens it and closes it at the end)
  uv run python scripts/inspect_env.py --game real --bot smart:hard --agent player_2 --every 5 --jsonl run.jsonl
  uv run python scripts/inspect_env.py --game fake --strict                                 # stop at the first problem

Each printed line is one step of one agent: tick, phase, role, position, tasks left, who it sees (relative position), the valid buttons, the reward with its named terms and the problems the
validator found (nothing after `OK`). At the end: how many steps were checked, every kind of problem with its first example, and the exit code is 1 if there was any (a `warning:` is shown
but does not fail). `--jsonl` writes every checked step, so a suspicious one can be looked at afterwards.
"""

import argparse
import json
import sys
import time

from amongus_rl import amongus_v1, protocol
from amongus_rl.assist import AssistConfig
from amongus_rl.botapi import BotAI, make_bot
from amongus_rl.bots import RuleBot, TaskBot
from amongus_rl.debug import CHECKS, DebugViolation
from amongus_rl.launcher import GameLauncher, LauncherError, port_open, running
from amongus_rl.layout import SLOT_FIELDS


def make_bots(env, spec: str, geometry) -> dict:
    """One bot per player: `rule` (RuleBot; also what `task` falls back to without the map geometry), `task` (TaskBot: walks the map to its tasks) or any registered
    bot spec such as `smart:hard`."""
    bots = {}
    for i, agent in enumerate(env.possible_agents):
        if spec == "rule" or (spec == "task" and geometry is None):
            bots[agent] = RuleBot(env.layout, seed=i)
        elif spec == "task":
            bot = TaskBot(env.layout, seed=i)
            bot.bind(geometry, env.map_size, lambda a=agent: env.pending_tasks(a))
            bots[agent] = bot
        else:
            bot = make_bot(spec, env.layout, seed=i, index=i)
            if geometry is not None:
                bot.bind(geometry=geometry, map_size=env.map_size)
            bots[agent] = bot
    return bots


def bot_actions(env, bots: dict, obs: dict, infos: dict) -> dict:
    """The bots' actions for every agent still playing: a BotAI also reads its new chat messages (`infos`), the simple bots only their observation."""
    return {a: (bots[a].act(obs[a], infos.get(a)) if isinstance(bots[a], BotAI) else bots[a].act(obs[a])) for a in env.agents}


def decode(env, agent: str, obs: dict) -> dict:
    """The agent's observation in words: what a person reading the vector would want to know."""
    lay = env.layout
    sv = lay.self_view(obs["obs"])
    rs = env.map_size * lay.rel_scale
    sees = [{"player": f"player_{j if j < int(agent.split('_')[1]) else j + 1}", "dx": round(float(r[1]) * rs, 2), "dy": round(float(r[2]) * rs, 2), "alive": bool(r[3]), "teammate": bool(r[4])}
            for j, r in enumerate(lay.slots(obs["obs"])) if r[SLOT_FIELDS.index("visible")] > 0.5]
    return {
        "role": "impostor" if sv["is_impostor"] else "crew", "alive": bool(sv["alive"]), "pos": [round(sv["x"] * env.map_size, 2), round(sv["y"] * env.map_size, 2)],
        "tasks_left": round(sv["tasks_left"], 3), "sees": sees,
        "valid_buttons": [n for n, v in zip(protocol.BUTTONS, obs["action_mask"]["buttons"]) if v],
    }


def line(step: int, env, agent: str, view: dict, reward: float, terms: dict, issues: list[str]) -> str:
    """The printed line of one step (see the module docstring)."""
    s = env._state
    sees = " ".join(f"{o['player']}({o['dx']:+.1f},{o['dy']:+.1f}){'*' if not o['alive'] else ''}" for o in view["sees"]) or "-"
    status = "OK" if not issues else " | ".join(issues)
    return (f"step {step:4d} tick {s['tick']:5d} {s['phase']:8} {agent} {view['role']:8} {'alive' if view['alive'] else 'dead '} pos ({view['pos'][0]:+6.1f},{view['pos'][1]:+6.1f}) "
            f"tasks left {view['tasks_left']:.2f} | sees: {sees} | can: {','.join(view['valid_buttons']) or '-'} | reward {reward:+.2f} {terms or ''} | {status}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", default="fake", choices=["fake", "real"])
    ap.add_argument("--mode", default="headless", choices=["window", "small", "headless", "offscreen"], help="real game: how to run it")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--agent", default="player_0", help="whose observation to print")
    ap.add_argument("--bot", default="rule", help="who plays every player: rule, task or smart:<level> (task and smart walk the map with the real game)")
    ap.add_argument("--every", type=int, default=1, help="print one step out of N (issues are always printed)")
    ap.add_argument("--assist", default="assisted", choices=["human", "assisted", "instant"], help="real game: interface assistance level (the bots do not use the mouse, so `human` plays little)")
    ap.add_argument("--speed", type=float, default=8.0, help="real game: game speed")
    ap.add_argument("--max-cycles", type=int, default=100000)
    ap.add_argument("--task-reward", type=float, default=0.0, help="optional intermediate reward per task done (to check it too)")
    ap.add_argument("--kill-reward", type=float, default=0.0, help="optional intermediate reward per kill (to check it too)")
    ap.add_argument("--strict", action="store_true", help="stop at the first problem")
    ap.add_argument("--jsonl", default=None, help="write every checked step to this file")
    ap.add_argument("--port", type=int, default=7777)
    args = ap.parse_args()

    inter = {k: v for k, v in (("task_done", args.task_reward), ("kill", args.kill_reward)) if v}
    launcher, geometry = None, None
    kw: dict = {"num_players": 5}
    if args.game == "real":
        from amongus_rl.mapgeo import MapGeometry

        geometry = MapGeometry.load("Skeld")
        launcher = GameLauncher(args.mode, port=args.port)
        try:
            launcher.start()
        except LauncherError as exc:
            raise SystemExit(f"could not open the game: {exc}")
        kw = {"num_players": 7, "mod_address": ("127.0.0.1", args.port), "auto_start": True, "map_name": "Skeld", "assist": AssistConfig.from_yaml("config/assist_tasks.yaml", args.assist),
              "mod_config": {"time_scale": args.speed, "uncap_frame_rate": args.speed > 1.0, "disable_game_end": False}}
    env = amongus_v1.parallel_env(max_cycles=args.max_cycles, debug="strict" if args.strict else True, intermediate_rewards=inter, **kw)
    out = open(args.jsonl, "w") if args.jsonl else None
    failed = False
    try:
        obs, infos = env.reset(seed=0)
        bots = make_bots(env, args.bot, geometry)
        if args.agent not in env.possible_agents:
            raise SystemExit(f"unknown agent {args.agent}; valid: {env.possible_agents}")
        print(f"checking {len(CHECKS)} things per step; printing {args.agent}'s observation (bots: {args.bot})")
        print(line(0, env, args.agent, decode(env, args.agent, obs[args.agent]), 0.0, {}, infos[args.agent]["debug"]["issues"]))
        for step in range(1, args.steps + 1):
            if not env.agents:
                t0 = time.time()
                obs, infos = env.reset()
                print(f"  (the episode ended; the next one was ready after {time.time() - t0:.1f} s)")
                for b in bots.values():
                    b.reset()
                continue
            obs, rew, _, _, infos = env.step(bot_actions(env, bots, obs, infos))
            a = args.agent if args.agent in infos else next(iter(infos))
            dbg = infos[a]["debug"]
            view = decode(env, a, obs[a])
            if out:
                out.write(json.dumps({"step": step, "tick": env._state["tick"], "phase": env._state["phase"], "agent": a, "view": view, "reward": rew.get(a, 0.0), "terms": dbg["reward_terms"], "issues": dbg["issues"]}) + "\n")
            if step % args.every == 0 or dbg["issues"]:
                print(line(step, env, a, view, rew.get(a, 0.0), dbg["reward_terms"], dbg["issues"]))
            for m in infos[a].get("chat", []):   # the meeting chat, as the agents read it
                print(f"      chat  {m.get('from')}: {m.get('text')}")
    except DebugViolation as exc:
        failed = True
        print(f"\nSTRICT MODE STOPPED: {exc}")
    finally:
        rep = env.debug_report()
        env.close()
        if out:
            out.close()
        if launcher is not None:
            print("\ngame closed and confirmed:", launcher.stop() and not running() and not port_open(args.port))
    print(f"\n=== debug report: {rep['steps_checked']} steps checked, {'no problems' if rep['ok'] and not rep['problems'] else 'problems found'} ===")
    for code, n in rep["problems"].items():
        print(f"  {code}  x{n}   e.g. {rep['first_examples'][code]}")
        print(f"      meaning: {CHECKS.get(code, '')}")
    sys.exit(1 if failed or not rep["ok"] else 0)


if __name__ == "__main__":
    main()
