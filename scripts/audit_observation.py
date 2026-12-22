"""Audit what the agent observes against what the game really shows: saves, for the local player, the game screen and the decoded observation at every step it captures, in one folder to review.

  uv run --extra viz python scripts/audit_observation.py --bot smart:hard --steps 600 --every 20            # offscreen game (GPU, no window); opens it and closes it at the end
  uv run --extra viz python scripts/audit_observation.py --mode window --bot task --every 10 --out audit   # watch the real window while it records
  open  <out>/index.html                                                                                    # the review page: each screen next to what the agent was told

What it writes (default `measurements/audit/<time>/`):
  index.html            every captured step: the screen with an overlay, and a table of the decoded observation next to it (open it in a browser)
  observations.csv      ONE ROW PER STEP (a dataframe: `pandas.read_csv`): position, life, role, tasks, cooldowns, light radius, who is visible, valid buttons, task list, meeting, sabotage, reward, issues
  frames/step_NNNN.png  the screen exactly as the game rendered it;  frames/step_NNNN_overlay.png  the same screen with the observation drawn on it
  steps/step_NNNN.json  everything about that step: the game's own state for every player (truth) and the decoded observation (what the agent got)

The overlay (the camera follows the local player; the scale comes from the camera's orthographic size): a white circle is the light radius the observation uses; GREEN rings mark the players the
observation says are visible, RED rings the players it says are NOT visible (drawn where the game's state puts them). If a character shows on screen inside a red ring, or a green ring has nobody under it,
the observation disagrees with the screen. A step is captured every `--every` steps and whenever something happens: phase change, a death, task progress, a sabotage, a new chat message.
Needs a mode with graphics (`offscreen`, `small` or `window`); `headless` has no image to capture.
The screens show whatever the game draws, including your in-game player name: the default folder is under `measurements/` (not in git); do not publish the images without looking at them.
"""

import argparse
import base64
import csv
import dataclasses
import html
import json
import time
from pathlib import Path

import numpy as np
from inspect_env import bot_actions, decode, make_bots
from PIL import Image, ImageDraw

from amongus_rl import amongus_v1
from amongus_rl.assist import AssistConfig
from amongus_rl.botapi import Perceiver
from amongus_rl.debug import DebugViolation
from amongus_rl.launcher import GameLauncher, LauncherError, port_open, running
from amongus_rl.layout import TASK_FIELDS, task_row_room, task_row_type

ROOT = Path(__file__).resolve().parent.parent
GREEN, RED, WHITE = (60, 220, 90), (255, 70, 70), (255, 255, 255)


def grab(env, width: int, height: int) -> tuple[np.ndarray, dict]:
    """The game screen (the mod's `frame`) and the reply, which also carries the camera's orthographic size."""
    reply = env._client.admin("frame", width=width, height=height)
    if reply.get("error"):
        raise SystemExit(f"the game could not give a screen image: {reply['error']}")
    img = np.frombuffer(base64.b64decode(reply["rgb"]), np.uint8).reshape(height, width, 3)
    return img, reply


def decode_tasks(obs: dict) -> list[str]:
    """The task list of the observation in words: `type@room progress`."""
    out = []
    for row in obs["tasks"]:
        if row[TASK_FIELDS.index("present")] < 0.5:
            continue
        ty, rm = task_row_type(row), task_row_room(row)
        progress = "done" if row[TASK_FIELDS.index("done")] > 0.5 else f"{row[TASK_FIELDS.index('progress')]:.0%}"
        out.append(f"{ty}@{rm} {progress}")
    return out


def draw_overlay(img: np.ndarray, reply: dict, me: dict, others: list[dict], view: dict, light: float) -> Image.Image:
    """The screen with the observation drawn on it (see the module docstring); the screen as it is if the reply has no camera size."""
    h, w = img.shape[:2]
    im = Image.fromarray(img)
    ortho = reply.get("ortho")
    if not ortho:
        return im
    ppu = h / (2.0 * float(ortho))                                  # pixels per world unit
    d = ImageDraw.Draw(im)

    def px(pos):
        return (w / 2 + (pos[0] - me["pos"][0]) * ppu, h / 2 - (pos[1] - me["pos"][1]) * ppu)

    def ring(c, r, color, width=2):
        d.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), outline=color, width=width)

    ring((w / 2, h / 2), light * ppu, WHITE, 1)
    d.text((w / 2 + 4, h / 2 - light * ppu - 11), f"light radius {light:.2f}", fill=WHITE)
    ring((w / 2, h / 2), 0.35 * ppu, WHITE, 2)                      # the local player (should be under the character)
    visible = {o["player"] for o in view["sees"]}
    for p in others:
        c = px(p["pos"])
        if not (-20 <= c[0] <= w + 20 and -20 <= c[1] <= h + 20):
            continue
        color = GREEN if p["id"] in visible else RED
        ring(c, 0.45 * ppu, color, 2)
        d.text((c[0] + 0.45 * ppu + 2, c[1] - 6), p["id"].split("_")[1] + ("" if p["alive"] else "x"), fill=color)
    return im


def csv_row(step: int, state: dict, me: dict, view: dict, obs: dict, p, reward: float, issues: list[str]) -> dict:
    """One row of `observations.csv`."""
    return {
        "step": step, "tick": state["tick"], "phase": state["phase"], "x": view["pos"][0], "y": view["pos"][1], "alive": int(view["alive"]), "role": view["role"], "role_type": me.get("role_type"),
        "tasks_done": me["tasks_done"], "tasks_total": me["tasks_total"], "tasks_left": view["tasks_left"], "light_radius": round(float(me.get("light_radius") or 0.0), 3),
        "n_visible": len(view["sees"]), "visible": " ".join(o["player"].split("_")[1] for o in view["sees"]), "valid_buttons": " ".join(view["valid_buttons"]),
        "task_list": "; ".join(decode_tasks(obs)), "meeting_active": int(bool(p.meeting and p.meeting.active)), "sabotage_active": int(bool(state.get("sabotage_active"))),
        "reward": reward, "issues": " | ".join(issues),
    }


def write_index(out: Path, shots: list[dict]) -> None:
    """The review page, `index.html`: every captured step, its screen with the overlay next to a table of the decoded observation."""
    rows = []
    for s in shots:
        kv = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>" for k, v in s["table"].items())
        rows.append(f'<section><h3>step {s["step"]} · {html.escape(s["why"])}</h3><div class="row"><a href="{s["overlay"]}"><img src="{s["overlay"]}"></a><table>{kv}</table></div>'
                    f'<p><a href="{s["raw"]}">raw screen</a> · <a href="{s["json"]}">full state and observation (json)</a></p></section>')
    css = ("body{font:14px system-ui,sans-serif;margin:24px;max-width:1500px}.row{display:flex;gap:20px;align-items:flex-start}img{width:760px;border:1px solid #ccc}"
           "table{border-collapse:collapse}td{border:1px solid #ddd;padding:3px 8px;vertical-align:top}section{margin-bottom:34px}h3{margin:0 0 8px}")
    legend = ("<p>White circle: the light radius the observation uses. <b style='color:#2a2'>Green</b> ring: the observation says this player is visible. <b style='color:#c22'>Red</b> ring: the observation "
              "says it is NOT visible (drawn at the game's true position). A character inside a red ring, or a green ring with nobody under it, is a disagreement.</p>")
    (out / "index.html").write_text(f"<!doctype html><meta charset=utf-8><title>observation audit</title><style>{css}</style><h1>Observation audit</h1>{legend}{''.join(rows)}", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="offscreen", choices=["window", "small", "offscreen"])
    ap.add_argument("--bot", default="smart:hard", help="who plays every player: task, rule or smart:<level>")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--every", type=int, default=20, help="capture one step out of N (events are captured as well)")
    ap.add_argument("--max-captures", type=int, default=120)
    ap.add_argument("--size", default="960x540", help="screen capture size WxH (16:9 like the game window)")
    ap.add_argument("--speed", type=float, default=2.0, help="game speed (a low speed keeps the screen and the state in step; 1 = normal)")
    ap.add_argument("--assist", default="assisted", choices=["human", "assisted", "instant"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--port", type=int, default=7777)
    args = ap.parse_args()

    width, height = (int(v) for v in args.size.lower().split("x"))
    out = Path(args.out) if args.out else ROOT / "measurements" / "audit" / time.strftime("%Y%m%d-%H%M%S")
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "steps").mkdir(exist_ok=True)

    from amongus_rl.mapgeo import MapGeometry

    geometry = MapGeometry.load("Skeld")
    launcher = GameLauncher(args.mode, port=args.port)
    try:
        launcher.start()
    except LauncherError as exc:
        raise SystemExit(f"could not open the game: {exc}")
    env = amongus_v1.parallel_env(num_players=7, mod_address=("127.0.0.1", args.port), auto_start=True, map_name="Skeld", max_cycles=100000, debug=True,
                                  assist=AssistConfig.from_yaml("config/assist_tasks.yaml", args.assist),
                                  mod_config={"time_scale": args.speed, "uncap_frame_rate": args.speed > 1.0, "disable_game_end": False})
    rows: list[dict] = []
    shots: list[dict] = []
    try:
        obs, infos = env.reset(seed=0)
        agent = env._screen_agent()
        idx = int(agent.split("_")[1])
        bots = make_bots(env, args.bot, geometry)
        perceive = Perceiver(env.layout, env.map_size)
        prev_key, last_cap = None, -10**9
        print(f"auditing {agent} (the local player); bots: {args.bot}; writing to {out}")
        for step in range(0, args.steps + 1):
            if step:
                if not env.agents:
                    obs, infos = env.reset()
                    for b in bots.values():
                        b.reset()
                    prev_key = None
                else:
                    obs, rew, _, _, infos = env.step(bot_actions(env, bots, obs, infos))
            if agent not in obs:
                continue
            state = env._state
            me = next(p for p in state["players"] if p["id"] == agent)
            others = [p for p in state["players"] if p["id"] != agent]
            view = decode(env, agent, obs[agent])
            info = infos.get(agent, {})
            dbg = info.get("debug", {"issues": [], "reward_terms": {}})
            p = perceive(obs[agent], info, step, idx)
            reward = float(sum(dbg["reward_terms"].values()))
            rows.append(csv_row(step, state, me, view, obs[agent], p, reward, dbg["issues"]))

            key = (state["phase"], sum(not q["alive"] for q in state["players"]), sum(q["tasks_done"] for q in state["players"]), bool(state.get("sabotage_active")), len(info.get("chat", [])) > 0)
            why = "first step" if prev_key is None else ("phase / death / task / sabotage / chat changed" if key != prev_key else "")
            prev_key = key
            if not why and step - last_cap >= args.every:
                why = f"every {args.every} steps"
            if why and len(shots) < args.max_captures:
                last_cap = step
                img, reply = grab(env, width, height)
                name = f"step_{step:04d}"
                Image.fromarray(img).save(out / "frames" / f"{name}.png")
                draw_overlay(img, reply, me, others, view, float(me.get("light_radius") or env.vision_radius)).save(out / "frames" / f"{name}_overlay.png")
                detail = {
                    "step": step, "tick": state["tick"], "phase": state["phase"], "why": why, "ortho": reply.get("ortho"),
                    "truth": {"local": {k: v for k, v in me.items() if k not in ("ui",)}, "others": [{k: q.get(k) for k in ("id", "pos", "alive", "role", "role_type")} for q in others]},
                    "observation": {"self": env.layout.self_view(obs[agent]["obs"]), "decoded": view, "tasks": decode_tasks(obs[agent]),
                                    "meeting": dataclasses.asdict(p.meeting) if p.meeting else None, "sabotage": p.sabotage, "chat": info.get("chat", []), "mask_buttons": view["valid_buttons"]},
                    "debug": dbg,
                }
                (out / "steps" / f"{name}.json").write_text(json.dumps(detail, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
                shots.append({"step": step, "why": why, "raw": f"frames/{name}.png", "overlay": f"frames/{name}_overlay.png", "json": f"steps/{name}.json",
                              "table": {"phase": state["phase"], "role": f"{view['role']} ({me.get('role_type')})", "alive": view["alive"], "position": view["pos"],
                                        "tasks": f"{me['tasks_done']}/{me['tasks_total']} done; list: {', '.join(decode_tasks(obs[agent])) or '-'}",
                                        "light radius": round(float(me.get("light_radius") or 0.0), 2), "visible (per the observation)": ", ".join(o["player"] for o in view["sees"]) or "-",
                                        "valid buttons": ", ".join(view["valid_buttons"]) or "-", "sabotage active": bool(state.get("sabotage_active")),
                                        "meeting": (p.meeting.state if p.meeting and p.meeting.active else "-"), "debug issues": "; ".join(dbg["issues"]) or "none"}})
            if step % 100 == 0:
                print(f"  step {step}: {len(shots)} screens captured", flush=True)
    except DebugViolation as exc:
        print(f"debug mode stopped: {exc}")
    finally:
        env.close()
        print("game closed and confirmed:", launcher.stop() and not running() and not port_open(args.port))
    with open(out / "observations.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["step"])
        w.writeheader()
        w.writerows(rows)
    write_index(out, shots)
    print(f"{len(rows)} steps in observations.csv, {len(shots)} screens with overlay; open {out / 'index.html'}")


if __name__ == "__main__":
    main()
