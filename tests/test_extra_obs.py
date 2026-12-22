"""The optional observation keys (`extra_obs`: the Scientist's `vitals`, the player's `pet`) and the `pets` option. Runs on the fake mod (a toy game)."""

import pytest
from pettingzoo.test import parallel_api_test

from amongus_rl import amongus_v1, protocol
from amongus_rl.layout import PET_FIELDS, VITALS_STATES

PET = protocol.BUTTONS.index("pet")
ABILITY = protocol.BUTTONS.index("ability")
CLOSE = protocol.BUTTONS.index("close")


def make(**kw):
    kw.setdefault("max_cycles", 120)
    return amongus_v1.parallel_env(**kw)


def press(env, agent, *buttons):
    act = env.actions.noop()
    for b in buttons:
        act["buttons"][b] = 1
    return env.step({**{a: env.actions.noop() for a in env.agents}, agent: act})


def test_extra_obs_is_off_by_default_and_the_default_space_is_unchanged():
    env = make(num_players=4)
    obs, _ = env.reset(seed=0)
    assert "vitals" not in env.observation_space("player_0").spaces and "pet" not in obs["player_0"]
    env.close()


def test_extra_obs_adds_the_keys_with_their_shapes_and_keeps_the_pettingzoo_contract():
    env = make(num_players=5, extra_obs=("vitals", "pet"))
    obs, _ = env.reset(seed=0)
    sp = env.observation_space("player_0")
    assert sp["vitals"].shape == (5, len(VITALS_STATES)) and sp["pet"].shape == (len(PET_FIELDS),)
    for a in env.agents:
        assert sp.contains(obs[a])
        assert not obs[a]["vitals"].any() and not obs[a]["pet"].any()   # nobody has the vitals open, nobody wears a pet
    env.close()
    parallel_api_test(make(num_players=4, extra_obs=("vitals", "pet")), num_cycles=60)


@pytest.mark.parametrize("bad", ["vitals", ("vitals", "radar")])
def test_extra_obs_rejects_unknown_keys_and_a_bare_string(bad):
    with pytest.raises(ValueError):
        make(extra_obs=bad)


def test_vitals_show_every_players_state_only_to_the_scientist_while_open():
    env = make(num_players=4, extra_obs=("vitals",))
    env.reset(seed=0)
    game = env._server.game
    sci, other = [p for p in game.players if p["role"] == "crew"][:2]
    game.admin({"type": "admin", "op": "set_roles", "roles": {sci["id"]: "Scientist"}})
    victim = next(p for p in game.players if p["id"] not in (sci["id"], other["id"]) and p["role"] == "crew") if len(game.players) > 3 else other
    victim["alive"] = False
    obs, *_ = press(env, sci["id"], ABILITY)
    v = obs[sci["id"]]["vitals"]
    dead = int(victim["id"].split("_")[1])
    assert v.sum() == 4 and (v.sum(axis=1) == 1).all()                    # one state per player
    assert v[dead, VITALS_STATES.index("dead")] == 1
    assert v[int(sci["id"].split("_")[1]), VITALS_STATES.index("alive")] == 1
    assert not obs[other["id"]]["vitals"].any()                             # only the Scientist sees its vitals
    assert obs[sci["id"]]["action_mask"]["buttons"][CLOSE] == 1
    obs, *_ = press(env, sci["id"], CLOSE)
    assert not obs[sci["id"]]["vitals"].any()                               # closed: nothing
    env.close()


def test_pets_option_equips_an_unlocked_pet_and_pet_is_valid_and_observed():
    env = make(num_players=4, extra_obs=("pet",), pets={"player_1": "pet_ToyPet"})
    assert "pet_ToyPet" in env.available_pets() and "pet_EmptyPet" in env.available_pets()
    obs, _ = env.reset(seed=0)
    assert obs["player_1"]["pet"].tolist() == [1.0, 0.0]
    assert obs["player_0"]["pet"].tolist() == [0.0, 0.0]                    # the others keep what they wear (no pet)
    assert obs["player_1"]["action_mask"]["buttons"][PET] == 1 and obs["player_0"]["action_mask"]["buttons"][PET] == 0
    obs, *_ = press(env, "player_1", PET)
    assert obs["player_1"]["pet"].tolist() == [1.0, 1.0]
    obs, _ = env.reset(seed=1)                                              # applied again at every reset
    assert obs["player_1"]["pet"][0] == 1.0
    env.close()


def test_pets_option_with_one_id_for_everyone_and_the_game_refusing_a_pet_the_account_does_not_have():
    env = make(num_players=3, extra_obs=("pet",), pets="pet_ToyPet")
    obs, _ = env.reset(seed=0)
    assert all(obs[a]["pet"][0] == 1.0 for a in env.agents)
    env.close()
    env = make(num_players=3, pets="pet_NotOwned")
    with pytest.raises(ValueError, match="refused"):
        env.reset(seed=0)
    env.close()
    with pytest.raises(ValueError):
        make(num_players=3, pets={"player_9": "pet_ToyPet"}).reset(seed=0)
    with pytest.raises(ValueError):
        make(pets=3)
