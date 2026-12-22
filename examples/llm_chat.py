"""Players that talk through a local language model (LLM) in the game chat.

  uv run python examples/llm_chat.py                                   # the fake mod (toy game) and a local Ollama with qwen2.5:3b
  uv run python examples/llm_chat.py --wait-for-response               # each step waits for the reply and sends it at once
  uv run python examples/llm_chat.py --backend openai --base-url http://127.0.0.1:1234/v1 --model <model>   # LM Studio, llama.cpp server, vLLM...
  uv run python examples/llm_chat.py --game offscreen --port 7777      # the real game, opened through the launcher
  uv run python examples/llm_chat.py --game offscreen --emergency      # ... and player_0 presses the emergency button at the start, so everyone talks in a meeting

Every player is a scripted `SmartBot` (it stands in for your policy: movement, tasks, votes). The chat is written by the model:
- the agents in `--agents` speak through `LLMChatParallelWrapper` (the way to give an RL agent a voice);
- with the real game, the other bots use `SmartBot(chat="llm")` and speak in meetings when their level decides to talk.
The fake mod has no meetings and its chat is always open, so there every agent speaks through the wrapper, a few times, one after another.
The model only gets what each player can know (see the documentation, "LLM chat"). Install Ollama and pull a model first: `ollama pull qwen2.5:3b`.
"""

import argparse
import statistics
import time

from amongus_rl import amongus_v1, protocol
from amongus_rl.botapi import LEVELS, SmartBot
from amongus_rl.llm import BACKENDS, DEFAULT_MODEL, LLMChat, LLMChatParallelWrapper


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", choices=["fake", "window", "small", "headless", "offscreen"], default="fake", help="fake = the toy mod (no game needed); otherwise the real game in that mode")
    ap.add_argument("--port", type=int, default=7777)
    ap.add_argument("--no-launch", action="store_true", help="real game: use the game that is already open")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--backend", choices=BACKENDS, default="ollama")
    ap.add_argument("--base-url", default=None, help="the model server (default: Ollama's http://127.0.0.1:11434, or http://127.0.0.1:8080/v1 for --backend openai)")
    ap.add_argument("--timeout", type=float, default=20.0, help="seconds per request")
    ap.add_argument("--wait-for-response", action="store_true", help="the step waits for the reply (default: the reply goes into a later step when ready)")
    ap.add_argument("--agents", default=None, help="comma-separated agents that speak through the wrapper (default: all on the fake mod, player_0 on the real game)")
    ap.add_argument("--players", type=int, default=None, help="default: 6 on the fake mod, 7 on the real game")
    ap.add_argument("--steps", type=int, default=600, help="steps to play at most")
    ap.add_argument("--pace", type=float, default=None, help="seconds between steps (default: 1/6 on the fake mod, like the game's 6 steps per second; 0 on the real game)")
    ap.add_argument("--level", choices=list(LEVELS), default="medium", help="the bots' level")
    ap.add_argument("--time-scale", type=float, default=1.0, help="real game speed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--emergency", action="store_true", help="real game: player_0 (who starts next to the Cafeteria's emergency button) presses it at the start, so a meeting is called "
                    "the game's own way (the button's `use`, with the assisted minigame) and the players talk")
    args = ap.parse_args()

    fake = args.game == "fake"
    players = args.players or (6 if fake else 7)
    pace = (1 / 6 if fake else 0.0) if args.pace is None else args.pace
    llm = LLMChat(model=args.model, backend=args.backend, base_url=args.base_url, timeout=args.timeout)

    t0 = time.perf_counter()
    if not llm.warmup():
        print(f"the model server at {llm.url} did not answer: the players will say nothing (is it running? `ollama pull {args.model}`)")
    else:
        print(f"model {args.model} ready ({args.backend}, {llm.url}) in {time.perf_counter() - t0:.1f}s")

    launcher = None
    if fake:
        env = amongus_v1.parallel_env(num_players=players, max_cycles=args.steps)
    else:
        from amongus_rl.assist import AssistConfig
        from amongus_rl.launcher import GameLauncher

        launcher = None if args.no_launch else GameLauncher(args.game, port=args.port)
        if launcher is not None:
            launcher.start()
        env = amongus_v1.parallel_env(num_players=players, max_cycles=args.steps, mod_address=("127.0.0.1", args.port), auto_start=True, map_name="Skeld",
                                      assist=AssistConfig.from_yaml("config/assist_tasks.yaml", "assisted"), mod_config={"time_scale": args.time_scale, "disable_game_end": False})
    agents = [a.strip() for a in args.agents.split(",")] if args.agents else (list(env.possible_agents) if fake else ["player_0"])
    options = {"wait_for_response": args.wait_for_response}
    if fake:   # no meetings in the toy game: a few messages each, one speaker after another
        options.update(max_messages=2, min_gap_steps=90)
    env_llm = LLMChatParallelWrapper(env, llm, agents=agents, **options)
    if fake:
        for k, a in enumerate(agents):
            env_llm.speakers[a].delay_steps = 6 + 15 * k
    bots = {a: SmartBot(env.layout, seed=args.seed * 100 + i, skill=args.level, index=i, **({} if fake or a in agents else {"chat": "llm", "llm": llm, "llm_options": options}))
            for i, a in enumerate(env.possible_agents)}

    try:
        obs, infos = env_llm.reset(seed=args.seed)
        names = infos[env.possible_agents[0]]["names"]
        geometry = None
        if not fake:
            from amongus_rl.mapgeo import MapGeometry

            geometry = MapGeometry.load("Skeld") if MapGeometry.available("Skeld") else None
        for b in bots.values():
            b.reset()
            b.bind(geometry, env.map_size)
        print(f"match: {players} players ({', '.join(names)}); the model writes for: {', '.join(names[env.possible_agents.index(a)] for a in agents)}\n")
        step = 0
        called = False
        t_start = time.perf_counter()
        while env.agents and step < args.steps:
            actions = {a: bots[a].act(obs[a], infos.get(a)) for a in env.agents}
            if args.emergency and not fake and not called and "player_0" in actions:
                phase = (env._state or {}).get("phase")
                if phase == "meeting":
                    called = True
                    print(f"[step {step:4d}] meeting called by the emergency button", flush=True)
                else:   # stand still and press `use` (the HUD button) next to the emergency button, as a person would
                    press = actions["player_0"]
                    press["move"] = 0
                    press["buttons"] = press["buttons"] * 0
                    press["buttons"][protocol.BUTTONS.index("use")] = 1
            obs, _, _, _, infos = env_llm.step(actions)
            step += 1
            shown = set()
            for info in infos.values():
                for m in info.get("chat", []):
                    key = (m["from"], m["text"], m["tick"])
                    if key not in shown:
                        shown.add(key)
                        who = names[env.possible_agents.index(m["from"])] if m["from"] in env.possible_agents else m["from"]
                        print(f"[step {step:4d}] {who}{' (ghost)' if m.get('dead') else ''}: {m['text']}", flush=True)
            if pace:
                time.sleep(pace)
        wall = time.perf_counter() - t_start
        state = env._state or {}
        print(f"\n{step} steps in {wall:.1f}s; phase {state.get('phase')}, winner {state.get('winner')}")
        latencies = [x for sp in env_llm.speakers.values() for x in sp.latencies] + [x for b in bots.values() if b.speaker for x in b.speaker.latencies]
        sent = sum(len(sp.sent) for sp in env_llm.speakers.values()) + sum(len(b.speaker.sent) for b in bots.values() if b.speaker)
        dropped = sum(sp.dropped for sp in env_llm.speakers.values()) + sum(b.speaker.dropped for b in bots.values() if b.speaker)
        if latencies:
            print(f"messages sent: {sent}, dropped (late): {dropped}; seconds per reply: mean {statistics.mean(latencies):.2f}, median {statistics.median(latencies):.2f}, max {max(latencies):.2f}")
        else:
            print(f"messages sent: {sent}, dropped (late): {dropped}")
    finally:
        env.close()
        if launcher is not None:
            print("game closed:", launcher.stop())


if __name__ == "__main__":
    main()
