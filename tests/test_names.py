"""Display names: presets and validation, the names in `infos`, and the bots talking (and reading) with them."""

import pytest
from test_botapi import meeting_state

from amongus_rl import amongus_v1
from amongus_rl.botapi import make_bot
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
    env._state["players"][0].update(role="impostor", role_type="Impostor")
    bot = make_bot("player:normal", env.layout, seed=0, index=0)
    bot.bind(map_size=env.map_size)
    meeting_state(env, "Discussion")
    obs = env._observe("player_0")
    bot.act(obs, {"chat": [{"from": "player_1", "text": "I think Cleo is suspicious"}], "names": names})
    assert bot.meeting.accusers == {2: {1}}                            # "Cleo" is player_2
    said = [bot.act(obs, {"names": names})["chat"] for _ in range(60)]
    assert "I think Cleo is suspicious" in said                        # an impostor joins the accusation, with the name and not with `player_2`
    env.close()
