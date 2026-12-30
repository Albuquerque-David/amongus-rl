"""What a policy was trained with, saved next to it (`run_config.json`), so that an evaluation rebuilds the same problem by itself instead of trusting the flags someone types months later."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import subprocess
from pathlib import Path

FILE = "run_config.json"
# The options of `CrewTaskEnv` that a training run sets. The first group changes what the policy sees, does or how long a step lasts: a policy cannot be evaluated with other values.
FIXED = ("hint", "no_close", "task_use_only", "ship_view", "ticks")
FREE = ("max_cycles", "time_scale", "settle", "skip_countdown", "step_reward", "part_reward", "shaping", "shaping_distance", "mix_normal")
DEFAULTS = {"hint": "none", "no_close": False, "task_use_only": False, "ship_view": None, "ticks": 5, "max_cycles": 600, "time_scale": 8.0, "settle": 1.0, "skip_countdown": False,
            "step_reward": 0.0, "part_reward": False, "shaping": "undiscounted", "shaping_distance": "straight", "mix_normal": 0.0}


def env_options(args: argparse.Namespace) -> dict:
    """The `CrewTaskEnv` options in a training command line."""
    return {k: getattr(args, k) for k in FIXED + FREE}


def _commit() -> str | None:
    """The commit of the code (with `+changes` if the working tree has any), None outside a git checkout."""
    root = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return commit + ("+changes" if dirty else "")


def versions(env) -> dict:
    """What the run runs on: this package, the code's commit, the game, the mod and the learning libraries (`env` is the `CrewTaskEnv`)."""
    out = {"amongus_rl": importlib.metadata.version("amongus-rl"), "commit": _commit(), **env.inner.env.versions()}
    for package in ("stable-baselines3", "sb3-contrib", "torch", "numpy"):
        try:
            out[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def check_resume(out: Path, args: argparse.Namespace) -> None:
    """Refuses to continue a policy (`--resume`) on another problem than the one it was trained on. Before any game is opened."""
    path = out / FILE
    if not (getattr(args, "load", "") and path.exists()):
        return
    old = json.loads(path.read_text(encoding="utf-8"))["env"]
    changed = {k: (old.get(k), getattr(args, k)) for k in FIXED if old.get(k) != getattr(args, k)}
    if changed:
        raise SystemExit("--resume: the policy was trained with other options (saved, now): " + ", ".join(f"{k} {a!r}, {b!r}" for k, (a, b) in changed.items()))


def save(out: Path, args: argparse.Namespace, env) -> dict:
    """Writes `run_config.json` in the run's folder. The versions a resumed run had before are kept in `resumed_from`."""
    inner = env.inner.env
    config = {"env": env_options(args), "assist": inner.assist.signature(), "mod_config": dict(inner.mod_config), "observation_size": int(env.observation_space.shape[0]),
              "training": {k: v for k, v in sorted(vars(args).items()) if k not in FIXED + FREE + ("load", "out")}, "versions": versions(env)}
    path = out / FILE
    if getattr(args, "load", "") and path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        config["resumed_from"] = [*old.get("resumed_from", []), old["versions"]]
    path.write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
    return config


def load(model: str | Path) -> dict | None:
    """The configuration saved in the folder of a model, None for a model with no such file."""
    path = Path(model).parent / FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def add_env_flags(ap: argparse.ArgumentParser) -> None:
    """The flags of a script that plays a saved policy. None of them is needed for a model with its `run_config.json`."""
    no = argparse.SUPPRESS
    ap.add_argument("--preset", choices=["poc", "nohint"], default=no, help="for a model without run_config.json: the environment options of that preset of train_ppo.py")
    ap.add_argument("--hint", choices=["none", "path"], default=no, help="as in the training (read from the model's run_config.json)")
    ap.add_argument("--no-close", action="store_true", default=no, help="as in the training (idem)")
    ap.add_argument("--task-use-only", action="store_true", default=no, help="as in the training (idem)")
    ap.add_argument("--ship-view", choices=["centered", "fixed"], default=no, help="as in the training (idem)")
    ap.add_argument("--ticks", type=int, default=no, help="physics ticks per step, as in the training (idem)")
    ap.add_argument("--time-scale", type=float, default=no, help="game speed (default: the training's)")
    ap.add_argument("--max-cycles", type=int, default=no, help="steps per episode (default: the training's)")


def resolve(model: str | Path, args: argparse.Namespace) -> tuple[dict, dict | None]:
    """(the environment options to play `model` with, its saved configuration). They come from `run_config.json`; a flag that contradicts what the policy was trained with is refused."""
    given = {k: v for k, v in vars(args).items() if k in FIXED + FREE}
    config = load(model)
    if config is None:
        preset = {}
        if getattr(args, "preset", None):
            from train_ppo import PRESETS

            preset = {k: v for k, v in PRESETS[args.preset].items() if k in FIXED + ("step_reward",)}
        return {**DEFAULTS, **preset, **given}, None
    if getattr(args, "preset", None) and args.preset != config["training"].get("preset"):
        raise SystemExit(f"{model} was trained with --preset {config['training'].get('preset')}, not {args.preset} (see {FILE}); leave the flag out")
    wrong = {k: v for k, v in given.items() if k in FIXED and v != config["env"].get(k)}
    if wrong:
        raise SystemExit(f"{model} was trained with other options (see {FILE}): " + ", ".join(f"{k} = {config['env'].get(k)!r}, not {v!r}" for k, v in wrong.items()) + "; leave the flags out")
    return {**DEFAULTS, **config["env"], **given}, config


def version_warnings(config: dict | None, env) -> list[str]:
    """What is not the version the policy was trained on. It may not matter, but whoever reads the result should know."""
    if config is None:
        return [f"the model has no {FILE}: the options come from the flags and nothing checks them against the training"]
    now, then = versions(env), config["versions"]
    return [f"{k}: trained on {then.get(k)}, running {now.get(k)}" for k in ("game_version", "mod_version", "amongus_rl") if then.get(k) != now.get(k)]
