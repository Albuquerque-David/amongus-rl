"""Pause policy of the environment: strict (the default) and the opt-in `realtime=True` ("skip waiting") mode.

Strict: the game stays frozen between steps for as long as the agent takes, so the world only advances when the agent acts.
Realtime: the game keeps running while the agent is slow; `infos[agent]["game_time"]` tells how much game time each step took and how much of it was skipped.

The fake mod keeps a game clock with the same semantics as the real mod (a step = 1/6 s; in realtime the wall-clock time between steps also counts, times the speed),
so these tests check the Python side. The real mod's behaviour is checked by `test_mod_pause_policy.py` (source) and, with the game, by a local script.
"""

import time

import pytest
from pettingzoo.test import parallel_api_test

from amongus_rl import amongus_v1
from amongus_rl.director import MatchDirector


def make(realtime=False, speed=None, n=4, **kw):
    mod_config = {"time_scale": speed} if speed else None
    env = amongus_v1.parallel_env(num_players=n, max_cycles=300, realtime=realtime, mod_config=mod_config, **kw)
    env.reset(seed=0)
    return env


def noop(env):
    return {a: env.actions.noop() for a in env.agents}


def clock(infos):
    return infos["player_0"]["game_time"]


def test_strict_is_the_default_and_the_mod_is_told_explicitly():
    env = make()
    assert env.realtime is False
    assert env.mod_config["pause_between_steps"] is True, "the mod's config file must not decide how the environment behaves"
    game = env._server.game
    assert game.last_config["pause_between_steps"] is True and game.pause is True
    assert env._state["realtime"] is False
    env.close()


def test_realtime_flag_reaches_the_mod():
    env = make(realtime=True)
    assert env.realtime is True
    game = env._server.game
    assert game.last_config["pause_between_steps"] is False and game.pause is False
    assert env._state["realtime"] is True
    env.close()


@pytest.mark.parametrize("realtime, pause", [(True, True), (False, False)])
def test_contradicting_options_are_rejected(realtime, pause):
    with pytest.raises(ValueError, match="contradict"):
        amongus_v1.parallel_env(num_players=4, realtime=realtime, mod_config={"pause_between_steps": pause})


@pytest.mark.parametrize("realtime, pause", [(True, False), (False, True)])
def test_consistent_options_are_accepted(realtime, pause):
    env = amongus_v1.parallel_env(num_players=4, realtime=realtime, mod_config={"pause_between_steps": pause})
    assert env.realtime is realtime
    env.close()


def test_strict_mode_ignores_how_slow_the_agent_is():
    env = make(speed=5.0)
    _, _, _, _, infos = env.step(noop(env))
    assert clock(infos) == {"elapsed": 0.167, "nominal": 0.167, "skipped": 0.0}
    time.sleep(0.4)  # a slow learner update: at 5x a running game would have gone through 2 s of game time
    _, _, _, _, infos = env.step(noop(env))
    assert clock(infos)["skipped"] == 0.0 and clock(infos)["elapsed"] == clock(infos)["nominal"]
    assert env.skipped_seconds == 0.0
    env.close()


def test_realtime_counts_the_game_time_that_passed_while_the_agent_was_slow():
    env = make(realtime=True, speed=4.0)
    env.step(noop(env))
    time.sleep(0.25)  # 0.25 s of real time at 4x = 1 s of game time without a step
    _, _, _, _, infos = env.step(noop(env))
    c = clock(infos)
    assert 0.9 <= c["skipped"] <= 1.6, c
    assert c["elapsed"] == pytest.approx(c["nominal"] + c["skipped"], abs=0.002)
    assert env.skipped_seconds == pytest.approx(c["skipped"], abs=0.2)
    _, _, _, _, infos = env.step(noop(env))   # an agent that is not slow loses (almost) nothing
    assert clock(infos)["skipped"] < 0.3
    env.close()


def test_realtime_skipped_time_grows_with_the_speed():
    skipped = {}
    for speed in (1.0, 6.0):
        env = make(realtime=True, speed=speed)
        env.step(noop(env))
        time.sleep(0.2)
        _, _, _, _, infos = env.step(noop(env))
        skipped[speed] = clock(infos)["skipped"]
        env.close()
    assert skipped[6.0] > 3 * skipped[1.0], skipped


def test_the_counter_starts_over_with_each_episode():
    env = make(realtime=True, speed=4.0)
    env.step(noop(env))
    time.sleep(0.15)
    env.step(noop(env))
    assert env.skipped_seconds > 0.3
    env.reset(seed=1)
    assert env.skipped_seconds == 0.0
    env.close()


def test_every_agent_gets_the_clock_and_an_old_mod_without_one_is_tolerated():
    env = make()
    _, _, _, _, infos = env.step(noop(env))
    assert all("game_time" in infos[a] for a in env.possible_agents)
    assert env._step_clock({"tick": 0}, {"tick": 1}) is None, "a mod that does not report its clock gives no clock info (and does not break)"
    env.close()


def test_realtime_keeps_the_pettingzoo_contract():
    env = amongus_v1.parallel_env(num_players=4, max_cycles=120, realtime=True)
    parallel_api_test(env, num_cycles=120)


def test_the_single_agent_wrapper_forwards_the_option():
    env = amongus_v1.single_agent_env(agent="player_0", bot="rule", realtime=True)
    assert env.env.realtime is True
    env.close()


class _Client:
    def __init__(self):
        self.ops = []

    def admin(self, op, **kw):
        self.ops.append(op)
        return {"phase": "playing", "players": []}


def test_the_director_asks_for_the_game_to_run_before_it_waits():
    client = _Client()
    MatchDirector(client).wait_phase("playing", timeout=1.0)
    assert client.ops[:2] == ["release", "status"], "waiting for the game to do something needs the game running (the mod keeps it frozen between steps)"


def test_the_director_tolerates_an_old_mod_without_the_release_operation():
    class Old(_Client):
        def admin(self, op, **kw):
            if op == "release":
                raise RuntimeError("unknown op")
            return super().admin(op, **kw)

    MatchDirector(Old()).wait_phase("playing", timeout=1.0)


def test_the_games_rounding_to_whole_frames_is_not_reported_as_skipped_time():
    env = make()
    prev = {"game_time": 100.0, "step_seconds": 1 / 6}
    # measured in the real game: a step can end up to 3 ticks (0.1 s) late at 8x because the game advances in whole frames
    assert env._step_clock(prev, {"game_time": 100.0 + 1 / 6 + 0.1, "step_seconds": 1 / 6, "time_scale": 8.0})["skipped"] == 0.0
    assert env._step_clock(prev, {"game_time": 100.0 + 1 / 6 + 0.033, "step_seconds": 1 / 6, "time_scale": 4.0})["skipped"] == 0.0
    # a real stall is not: 0.5 s of game time at 8x is more than two frames
    assert env._step_clock(prev, {"game_time": 100.0 + 1 / 6 + 0.5, "step_seconds": 1 / 6, "time_scale": 8.0})["skipped"] == pytest.approx(0.5, abs=0.01)
    assert env._step_clock(prev, {"game_time": 100.0 + 1 / 6 + 0.2, "step_seconds": 1 / 6, "time_scale": 1.0})["skipped"] == pytest.approx(0.2, abs=0.01)
    env.close()
