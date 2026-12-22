"""Display names: presets and validation, the names in `infos`, and the bots talking (and reading) with them."""

import pytest
from test_botapi import _talkative, meeting_state

from amongus_rl import amongus_v1
from amongus_rl.names import NAME_PRESETS, resolve_names


def test_presets_lists_and_none():
    assert resolve_names("generic", 7) == list(NAME_PRESETS["generic"][:7])
    assert resolve_names(["A", "B", "C"], 3) == ["A", "B", "C"]
    assert resolve_names(None, 7) is None
    assert len(resolve_names("nostromo", 12)) == 12                   # a short preset is completed with generic names
    assert resolve_names("nostromo", 3) == ["Ripley", "Dallas", "Kane"]


@pytest.mark.parametrize("bad", ["nope", ["A", "A", "B"], ["A", "B"], ["A", "B", "a-very-long-name"], ["A", "B", " "]])
def test_bad_name_settings_are_refused(bad):
    with pytest.raises(ValueError):
        resolve_names(bad, 3)


def test_env_sends_the_names_in_infos_and_defaults_to_generic():
    env = amongus_v1.parallel_env(num_players=4, max_cycles=20)
    _, infos = env.reset(seed=0)
    assert infos["player_0"]["names"] == list(NAME_PRESETS["generic"][:4])
    _, _, _, _, infos = env.step({a: env.actions.noop() for a in env.agents})
    assert infos["player_1"]["names"] == list(NAME_PRESETS["generic"][:4])
    env.close()
    env = amongus_v1.parallel_env(num_players=3, player_names=["Ripley", "Ash", "Kane"])
    assert env.reset(seed=0)[1]["player_2"]["names"] == ["Ripley", "Ash", "Kane"]
    env.close()
    env = amongus_v1.parallel_env(num_players=3, player_names=None)
    assert env.reset(seed=0)[1]["player_0"]["names"] == ["player_0", "player_1", "player_2"]
    env.close()


def test_a_bot_talks_with_the_names_the_screen_shows_and_understands_them():
    env = amongus_v1.parallel_env(num_players=5, max_cycles=300, player_names=["Ada", "Ben", "Cleo", "Dan", "Eli"])
    names = env.reset(seed=0)[1]["player_0"]["names"]
    for p in env._state["players"]:
        p["alive"], p["role"] = True, "crew"
    env._state["phase"] = "playing"
    bot = _talkative(env)
    meeting_state(env, "Discussion")
    obs = env._observe("player_0")
    text = bot.act(obs, {"chat": [{"from": "player_1", "text": "I think Cleo is suspicious"}], "names": names})["chat"]
    assert bot.memory.accused == {2}                                   # "Cleo" is player_2
    assert text == "I think Cleo is suspicious"                        # it repeats the opinion with the name, not with `player_2`
    env.close()
