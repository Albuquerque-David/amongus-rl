"""Show, in practice, EVERYTHING that one call of `env.step()` hands back at an instant of the game, for one agent:

    obs, rewards, terminations, truncations, infos = env.step(actions)

  uv run --extra viz python scripts/show_step.py --game fake                         # toy mod: no game needed
  uv run --extra viz python scripts/show_step.py --game real --steps 150             # the real game (offscreen: with the `pixels` image); opens it and closes it at the end
  uv run --extra viz python scripts/show_step.py --game real --agent player_2 --bot smart:hard

It runs the match for `--steps` steps with scripted bots, then prints what the last `step()` returned for `--agent`: every key of its observation (shape, type, range, and the content in words),
the action mask, the reward, the termination and truncation flags and the `infos`. Everything is also saved under `measurements/step/`:
  pixels.png / pixels_x4.png   the `pixels` image the agent got (native size, and enlarged)
  step.npz                     the raw arrays (`obs`, `ui`, `action_mask/...`, `pixels`...), loadable with `numpy.load`
  step.json                    the same in readable form (decoded observation, rewards, infos)
"""

import argparse
import json
from pathlib import Path

import numpy as np
from inspect_env import bot_actions, make_bots

from amongus_rl import amongus_v1, protocol
from amongus_rl.layout import MAP_LAYERS, MAX_TASKS, SLOT_FIELDS, task_row_room, task_row_type

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "measurements" / "step"


def describe_array(x: np.ndarray) -> str:
    """Shape, type, range and how many values are non-zero."""
    return f"shape {tuple(x.shape)}, dtype {x.dtype}, min {x.min():.3g}, max {x.max():.3g}, non-zero {int(np.count_nonzero(x))}/{x.size}"


def section(title: str) -> None:
    print(f"\n{'-' * 100}\n{title}\n{'-' * 100}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", default="fake", choices=["fake", "real"])
    ap.add_argument("--mode", default="offscreen", choices=["window", "small", "offscreen"], help="real game: how to run it (needs graphics for `pixels`)")
    ap.add_argument("--agent", default="player_0")
    ap.add_argument("--bot", default="smart:medium", help="who plays every player: rule, task or smart:<level>")
    ap.add_argument("--steps", type=int, default=120, help="how long to play before looking at a step")
    ap.add_argument("--pixels", default="72,128", help="the `pixels` size as HEIGHT,WIDTH")
    ap.add_argument("--port", type=int, default=7777)
    args = ap.parse_args()
    h, w = (int(v) for v in args.pixels.split(","))

    launcher = geometry = None
    kw: dict = {"num_players": 5, "pixels": (h, w)}
    if args.game == "real":
        from amongus_rl.assist import AssistConfig
        from amongus_rl.launcher import GameLauncher
        from amongus_rl.mapgeo import MapGeometry

        geometry = MapGeometry.load("Skeld")
        launcher = GameLauncher(args.mode, port=args.port)
        launcher.start()
        kw = {"num_players": 7, "pixels": (h, w), "mod_address": ("127.0.0.1", args.port), "auto_start": True, "map_name": "Skeld", "assist": AssistConfig.from_yaml("config/assist_tasks.yaml", "assisted"),
              "mod_config": {"time_scale": 4.0, "uncap_frame_rate": True, "disable_game_end": False}}
    env = amongus_v1.parallel_env(max_cycles=100000, **kw)
    try:
        obs, infos = env.reset(seed=0)
        bots = make_bots(env, args.bot, geometry)
        for _ in range(args.steps):
            if not env.agents:
                obs, infos = env.reset()
                for b in bots.values():
                    b.reset()
            obs, rewards, terminations, truncations, infos = env.step(bot_actions(env, bots, obs, infos))
        a = args.agent
        o = obs[a]
        lay = env.layout
        sv = lay.self_view(o["obs"])
        state = env._state

        print(f"agent {a}, after {args.steps} steps; game phase {state['phase']!r}, tick {state['tick']}")
        print("\nobs, rewards, terminations, truncations, infos = env.step(actions)   # PettingZoo parallel API: every one is a dict keyed by agent name\n")

        section(f"1. obs[{a!r}]: a dict of arrays, one per kind of information")
        for key in env.observation_space(a).spaces:
            if isinstance(o[key], dict):
                print(f"  obs[{key!r}]: a dict of arrays, one per action part: {list(o[key])}")
            else:
                print(f"  obs[{key!r}]: {describe_array(np.asarray(o[key]))}")

        section("1.1  obs['obs']: the player's own state, then one slot per OTHER player (a flat float32 vector in [-1, 1])")
        print(f"  size {o['obs'].size} = {lay.self_size} own fields + {lay.n_slots} slots x {len(SLOT_FIELDS)} fields {SLOT_FIELDS}")
        print("  own fields:")
        names = list(sv.items())
        for i in range(0, len(names), 3):
            print("    " + "   ".join(f"{k}={v:+.3f}" for k, v in names[i:i + 3]))
        print("  other players (visible=0 means out of view: its position and life are then 0, nothing leaks):")
        print(f"    {'slot':>4} {'player':>9} " + " ".join(f"{f:>8}" for f in SLOT_FIELDS))
        for j, row in enumerate(lay.slots(o["obs"])):
            other = j if j < int(a.split("_")[1]) else j + 1
            print(f"    {j:>4} {'player_' + str(other):>9} " + " ".join(f"{float(v):>8.3f}" for v in row))

        section("1.2  obs['action_mask']: which actions are valid right now (1 = valid); a masked-out action should not be sampled")
        for part, m in o["action_mask"].items():
            m = np.asarray(m)
            if part == "buttons":
                print(f"  buttons: valid = {[n for n, v in zip(protocol.BUTTONS, m) if v]}   (all: {list(protocol.BUTTONS)})")
            elif part == "sabotage":
                print(f"  sabotage: valid = {[n for n, v in zip(protocol.SABOTAGES, m) if v]}")
            else:
                print(f"  {part}: {describe_array(m)}")

        section("1.3  obs['tasks']: the task list as the game's HUD shows it (up to %d rows: present, done, progress, type one-hot, room one-hot)" % MAX_TASKS)
        for row in o["tasks"]:
            if row[0] > 0.5:
                ty, rm = task_row_type(row), task_row_room(row)
                print(f"  {ty} in {rm}: done={bool(row[1] > 0.5)}, progress={row[2]:.2f}")
        if not (o["tasks"][:, 0] > 0.5).any():
            print("  (no tasks: an impostor sees fake ones, a ghost keeps its own)")

        section("1.4  the other keys")
        for key in ("meeting", "sabotage", "spirit", "ui"):
            print(f"  obs[{key!r}]: {describe_array(np.asarray(o[key]))}")
        if "map" in o:
            lay_names = [str(n) for n in MAP_LAYERS]
            m = np.asarray(o["map"])
            print(f"  obs['map']: {describe_array(m)}   layers: {lay_names}; non-zero cells per layer: {[int(np.count_nonzero(m[i])) for i in range(m.shape[0])]}")
        px = np.asarray(o["pixels"])
        print(f"  obs['pixels']: {describe_array(px)}   (the game screen, reduced, RGB uint8; only the local player has one: the others get zeros)")
        print("  top-left 3x5 patch of the red channel:")
        for r in px[:3, :5, 0]:
            print("    " + " ".join(f"{int(v):>3}" for v in r))

        section("2. rewards, terminations, truncations")
        print(f"  rewards      = { {k: round(float(v), 4) for k, v in rewards.items()} }   # +1 / -1 for the winning / losing team when the match ends, 0 otherwise")
        print(f"  terminations = {terminations}   # True when the match ended (somebody won)")
        print(f"  truncations  = {truncations}   # True when `max_cycles` steps passed without an end")

        section(f"3. infos[{a!r}]: extra information that is not part of the observation")
        for k, v in infos[a].items():
            text = repr(v)
            print(f"  {k}: {text if len(text) < 150 else text[:147] + '...'}")

        section("4. around it")
        print(f"  env.state()                  global state for centralised training: {describe_array(env.state())}")
        print(f"  env.action_space({a!r})  {env.action_space(a)}")
        print(f"  env.agents                   {env.agents}")

        OUT.mkdir(parents=True, exist_ok=True)
        from PIL import Image

        Image.fromarray(px).save(OUT / "pixels.png")
        Image.fromarray(np.kron(px, np.ones((4, 4, 1), np.uint8))).save(OUT / "pixels_x4.png")
        arrays = {k: np.asarray(v) for k, v in o.items() if k != "action_mask"} | {f"action_mask/{k}": np.asarray(v) for k, v in o["action_mask"].items()}
        np.savez_compressed(OUT / "step.npz", **arrays)
        (OUT / "step.json").write_text(json.dumps({"agent": a, "own": sv, "rewards": rewards, "terminations": terminations, "truncations": truncations,
                                                   "infos": infos[a], "obs_shapes": {k: list(np.asarray(v).shape) for k, v in o.items() if k != "action_mask"}}, indent=1, default=str), encoding="utf-8")
        print(f"\nsaved to {OUT}/ : pixels.png, pixels_x4.png, step.npz, step.json")
    finally:
        env.close()
        if launcher is not None:
            from amongus_rl.launcher import port_open, running

            print("game closed and confirmed:", launcher.stop() and not running() and not port_open(args.port))


if __name__ == "__main__":
    main()
