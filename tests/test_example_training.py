"""The PPO example's learner pieces (the CNN extractor, PPO and RecurrentPPO, saving, loading, acting with memory) on a dummy environment: no game needed.

Needs the `train` extra (Stable-Baselines3, sb3-contrib, PyTorch); the test is skipped without it.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")
pytest.importorskip("sb3_contrib")

import gymnasium as gym  # noqa: E402

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


crew = _load("crew_task_env")
extractor = _load("map_extractor")

IMAGES = [(6, 32, 32), (3, 64, 64), (3, 64, 64)]   # the local map, the minimap and the optional `ship` view
N_BEFORE = 120
N = N_BEFORE + sum(c * h * w for c, h, w in IMAGES) + 11   # + the 11 numbers of the `path` hint


class Dummy(gym.Env):
    observation_space = gym.spaces.Box(-1.0, 1.0, (N,), np.float32)
    action_space = gym.spaces.Discrete(20)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self.observation_space.sample(), {}

    def step(self, a):
        self.t += 1
        return self.observation_space.sample(), float(a == 3), False, self.t >= 20, {}


def _policy_kwargs(lstm=False):
    kw = {"features_extractor_class": extractor.MapExtractor, "features_extractor_kwargs": {"n_before": N_BEFORE, "images": IMAGES}, "net_arch": [32]}
    if lstm:
        kw["lstm_hidden_size"] = 32
    return kw


@pytest.mark.parametrize("lstm", [False, True])
def test_the_example_policy_trains_saves_loads_and_acts(tmp_path, lstm):
    from stable_baselines3.common.vec_env import DummyVecEnv

    venv = DummyVecEnv([Dummy] * 2)
    if lstm:
        from sb3_contrib import RecurrentPPO as Algo
        policy = "MlpLstmPolicy"
    else:
        from stable_baselines3 import PPO as Algo
        policy = "MlpPolicy"
    model = Algo(policy, venv, n_steps=16, batch_size=16, n_epochs=2, policy_kwargs=_policy_kwargs(lstm), device="cpu", verbose=0, seed=0)
    model.learn(64)
    model.save(tmp_path / "m")
    loaded = crew.load_model(tmp_path / "m", device="cpu")
    assert type(loaded).__name__ == ("RecurrentPPO" if lstm else "PPO")
    policy_fn = crew.ModelPolicy(lambda: loaded, deterministic=False)
    env = Dummy()
    obs, _ = env.reset()
    actions = [policy_fn(env, obs) for _ in range(5)]
    assert all(0 <= a < 20 for a in actions)
    policy_fn.reset()
    assert policy_fn.state is None


def test_the_extractor_cuts_the_flat_observation_back_into_its_images():
    import torch

    ex = extractor.MapExtractor(Dummy.observation_space, N_BEFORE, IMAGES, features_dim=16)
    assert ex.n_after == 11
    out = ex(torch.zeros(3, N))
    assert out.shape == (3, 16)


def test_the_recovery_opens_the_copies_like_a_new_run(monkeypatch):
    """After a game died, `Games.restart` closes everything the games left (`kill_game`: their Wine and the shared screen) and opens the copies with NEW launchers, so
    nothing of the failed start (the name of a screen that was closed) is reused. In the 24 h run the old launchers kept the closed screen and every recovery failed."""
    ppo = _load("train_ppo")
    events = []
    screens = iter(":90 :91 :92".split())

    class FakeLauncher:
        def __init__(self, mode, port, instance=0, exclusive=True, display=None):
            self.port, self.instance, self.display, self.up = port, instance, display, False

        def start(self):
            if self.display is None:
                self.display = next(screens)   # copy 0 opens a screen, the others share it
            self.up = True
            events.append(("start", self.instance, self.display))

        def stop(self):
            self.up = False
            events.append(("stop", self.instance))
            return True

    class FakeVenv:
        def close(self):
            events.append(("venv closed",))

    monkeypatch.setattr(ppo, "GameLauncher", FakeLauncher)
    monkeypatch.setattr(ppo, "kill_game", lambda: events.append(("kill_game",)) or True)
    monkeypatch.setattr(ppo, "port_open", lambda port: False)
    monkeypatch.setattr(ppo.Games, "new_env", lambda self, port: type("Env", (), {"spawn_radius": None})())
    args = ppo.build_parser().parse_args(["--envs", "3"])
    games = ppo.Games(args, log=lambda msg: None)
    games.open_env()
    first = list(games.launchers)
    assert [ev for ev in events if ev[0] == "start"] == [("start", 0, ":90"), ("start", 1, ":90"), ("start", 2, ":90")]
    events.clear()
    games.venv = FakeVenv()
    games.restart()
    assert events[:5] == [("venv closed",), ("stop", 0), ("stop", 1), ("stop", 2), ("kill_game",)]
    assert events[5:] == [("start", 0, ":91"), ("start", 1, ":91"), ("start", 2, ":91")]   # a new screen, shared by every copy
    assert not any(a is b for a in games.launchers for b in first) and games.recoveries == 1
