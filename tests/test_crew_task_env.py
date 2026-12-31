"""The reward pieces of the PPO example (examples/crew_task_env.py), which need no game."""

import importlib.util
import math
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("crew_task_env", Path(__file__).resolve().parent.parent / "examples" / "crew_task_env.py")
crew = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(crew)


def total(mode: str, potentials: list[float]) -> float:
    return sum(crew.shaping_term(mode, a, b) for a, b in zip(potentials, potentials[1:]))


def test_undiscounted_shaping_adds_up_to_the_end_minus_the_start_whatever_the_path():
    wander = [-1.0, -0.4, -0.9, -0.2, -0.7, -0.3, -1.0, -0.5]
    assert total("undiscounted", wander) == pytest.approx(wander[-1] - wander[0])


def test_undiscounted_shaping_pays_nothing_for_a_cycle():
    cycle = [-0.8, -0.2, -0.8, -0.2, -0.8]   # to and fro near the console, back where it started
    assert total("undiscounted", cycle) == pytest.approx(0.0)


def test_undiscounted_shaping_pays_nothing_for_standing_still_far_or_near():
    far = [-1.0] * 601      # 600 steps standing far from the console
    near = [-0.1] * 601     # 600 steps standing right next to it
    assert total("undiscounted", far) == pytest.approx(0.0) == pytest.approx(total("undiscounted", near))


def test_discounted_shaping_adds_up_to_the_end_minus_the_start_in_the_discounted_return():
    wander = [-1.0, -0.4, -0.9, -0.2, -0.7, -0.3, -1.0, -0.5]
    paid = sum(crew.GAMMA**t * crew.shaping_term("discounted", a, b) for t, (a, b) in enumerate(zip(wander, wander[1:])))
    assert paid == pytest.approx(crew.GAMMA ** (len(wander) - 1) * wander[-1] - wander[0])


def test_no_shaping_is_zero_and_unknown_modes_are_refused():
    assert crew.shaping_term("none", -1.0, 0.0) == 0.0
    assert math.isclose(crew.shaping_term("undiscounted", -0.5, -0.25), 0.25)
    with pytest.raises(ValueError):
        crew.CrewTaskEnv.__init__(object.__new__(crew.CrewTaskEnv), shaping="bogus")


def test_progress_counts_task_steps_as_whole_parts_and_as_a_fraction():
    class Inner:
        class env:
            class lab:
                @staticmethod
                def tasks(player, max_age):
                    return [t for t in ({"player": crew.AGENT, "step": 1, "max_step": 3}, {"player": crew.AGENT, "step": 2, "max_step": 2}, {"player": "someone_else", "step": 5, "max_step": 5}) if t["player"] == player]

    env = object.__new__(crew.CrewTaskEnv)
    env.inner = Inner()
    assert env._progress() == pytest.approx(1 / 3 + 1.0)   # the other player's task does not count
    assert env._parts == 3                                  # one step of the first task and both steps of the second
