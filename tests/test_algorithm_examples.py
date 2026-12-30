"""The algorithm examples (CleanRL-style PPO and DQN, Stable-Baselines3 A2C and DQN, multi-agent IPPO) train a few steps on the toy mod and save their model: no game needed.

Needs the `train` extra (PyTorch, Stable-Baselines3); skipped without it. They only check that each example runs end to end, not that it learns.
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES))

discrete_env = importlib.import_module("discrete_env")

CASES = {
    "cleanrl_ppo": (["--steps", "128", "--rollout", "64", "--max-cycles", "50"], "agent.pt"),
    "cleanrl_dqn": (["--steps", "150", "--learning-starts", "50", "--buffer", "100", "--max-cycles", "50"], "q.pt"),
    "sb3_algorithms_a2c": (["--algo", "a2c", "--steps", "64", "--max-cycles", "50"], "model.zip"),
    "sb3_algorithms_dqn": (["--algo", "dqn", "--steps", "150", "--buffer", "100", "--max-cycles", "50"], "model.zip"),
    "ippo_marl": (["--steps", "64", "--rollout", "32", "--max-cycles", "30"], "crew.pt"),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_example_trains_on_the_toy_mod_and_saves_its_model(tmp_path, case):
    if case.startswith("sb3_"):
        pytest.importorskip("stable_baselines3")
    args, saved = CASES[case]
    module = importlib.import_module("sb3_algorithms" if case.startswith("sb3_") else case)
    result = module.main(["--game", "fake", "--out", str(tmp_path), *args])
    assert result["steps"] > 0 and result["episodes"] >= 1
    assert (tmp_path / saved).exists()


@pytest.mark.parametrize("example", ["cleanrl_ppo", "ippo_marl"])
def test_an_episode_cut_by_the_clock_keeps_the_value_of_where_it_stopped(tmp_path, monkeypatch, example):
    """The last step of an episode cut at `--max-cycles` is worth its reward plus the discounted value of the state it stopped at; a cut is not the end of the game."""
    import torch

    module = importlib.import_module(example)
    real_act, real_advantages, seen = module.Agent.act, module.advantages, []
    # a critic that always says 100, far above any reward of the toy game
    monkeypatch.setattr(module.Agent, "act", lambda self, x, mask, action=None: (*real_act(self, x, mask, action)[:3], torch.full((len(x),), 100.0)))
    monkeypatch.setattr(module.Agent, "value", lambda self, x: torch.full((len(x),), 100.0))
    monkeypatch.setattr(module, "advantages", lambda rew, *a: (seen.append(rew.clone()), real_advantages(rew, *a))[1])
    module.main(["--game", "fake", "--out", str(tmp_path), "--steps", "40", "--rollout", "40", "--max-cycles", "20"])
    big = (seen[0].reshape(40, -1) > 50).all(dim=1)
    assert big.nonzero().flatten().tolist() == [19, 39]


def test_the_discrete_view_keeps_the_whole_observation_and_masks_buttons():
    env = discrete_env.DiscreteEnv("fake", max_cycles=20)
    try:
        obs, info = env.reset(seed=0)
        raw = env.inner.env.observation_space("player_0")
        assert obs.shape == env.observation_space.shape
        assert env.flat.size == sum(int(np.prod(sp.shape)) for sp in _leaves(raw))   # every key, nothing cut
        m = info["action_mask"]
        assert m.shape == (discrete_env.N_ACTIONS,) and m[0]
        for k in np.flatnonzero(m):   # every allowed action presses at most one button the environment allows
            pressed = np.flatnonzero(discrete_env.to_action(int(k))["buttons"])
            assert len(pressed) <= 1
        obs, r, term, trunc, info = env.step(int(np.flatnonzero(m)[-1]))
        assert obs.shape == env.observation_space.shape
    finally:
        env.close()


def _leaves(space):
    import gymnasium as gym

    for k in space.spaces:
        sp = space.spaces[k]
        yield from _leaves(sp) if isinstance(sp, gym.spaces.Dict) else [sp]


def test_an_action_index_is_a_movement_with_one_button():
    a = discrete_env.to_action(discrete_env.N_MOVES * 2 + 3)   # movement 3 (right) with the second button
    assert a["move"] == 3
    names = [discrete_env.protocol.BUTTONS[i] for i in np.flatnonzero(a["buttons"])]
    assert names == [discrete_env.BUTTONS[1]]
    assert discrete_env.to_action(5)["buttons"].sum() == 0
