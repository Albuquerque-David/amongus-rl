"""Evaluation protocol: puts bots (`botapi.make_bot`) in the roles, plays N episodes with fixed seeds and returns the metrics summary (`metrics.summarize`).

It is the match runner: it serves to compare bot levels, measure each one's difficulty and, later, evaluate a trained agent against them. An evaluation is
reproducible in what the environment controls (seeds, assistance, map); the real game is not deterministic, so repeating with the same seed gives similar, not identical, matches.
"""

from __future__ import annotations

from typing import Any, Callable

from .botapi import BOT_REGISTRY, make_bot
from .metrics import summarize


def evaluate(make_env: Callable[[], Any], crew: str = "smart:medium", impostor: str = "smart:medium", episodes: int = 10, seed: int = 0, geometry: Any = None,
             overrides: dict[int, str] | None = None) -> dict[str, Any]:
    """Plays `episodes` matches. `crew` and `impostor` are `name` or `name:level`; `overrides` swaps the bot of one player (index) in every match (e.g. the agent under evaluation).
    Returns `{"records": [...], "summary": {...}, "league": "observation"|"privileged", "lineup": {...}}`."""
    env = make_env()
    records: list[dict[str, Any]] = []
    privileged = False
    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            roles = {p["id"]: p["role"] for p in env._state["players"]}
            bots = {}
            for i, a in enumerate(env.possible_agents):
                spec = (overrides or {}).get(i) or (impostor if roles[a] == "impostor" else crew)
                privileged |= BOT_REGISTRY[spec.partition(":")[0]].league == "privileged"
                b = make_bot(spec, env.layout, seed=(seed + ep) * 100 + i, index=i)
                if hasattr(b, "bind"):
                    if hasattr(b, "tasks_fn") or spec.startswith("task"):  # privileged bot: receives the environment's task list
                        b.bind(geometry, env.map_size, lambda a=a: env.pending_tasks(a))
                    else:
                        b.bind(geometry=geometry, map_size=env.map_size)
                b.reset()
                bots[a] = b
            infos = {a: {} for a in env.possible_agents}
            while env.agents:
                acts = {}
                for a in env.agents:
                    try:
                        acts[a] = bots[a].act(obs[a], infos.get(a))
                    except TypeError:                         # older bots take only act(obs)
                        acts[a] = bots[a].act(obs[a])
                obs, _, _, _, infos = env.step(acts)
            if env.last_episode is not None:
                records.append(env.last_episode)
    finally:
        env.close()
    return {"records": records, "summary": summarize(records), "league": "privileged" if privileged else "observation", "lineup": {"crew": crew, "impostor": impostor, "overrides": overrides or {}}}
