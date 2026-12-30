"""`env.lab`: the lab shortcuts in one public place. They run only when asked for."""

import pytest

from amongus_rl import amongus_v1


@pytest.fixture
def env():
    e = amongus_v1.parallel_env(num_players=5, max_cycles=50)
    yield e
    e.close()


def test_it_needs_a_running_match(env):
    for use in (lambda: env.lab.state, lambda: env.lab.status(), lambda: env.lab.teleport("player_0", (1, 1))):
        with pytest.raises(RuntimeError, match="reset"):
            use()


def test_teleport_moves_one_player(env):
    env.reset(seed=0)
    before = {p["id"]: list(p["pos"]) for p in env.lab.state["players"]}
    env.lab.teleport("player_3", (4.0, 5.0))
    env.step({})
    assert env.lab.player("player_3")["pos"] == [4.0, 5.0]
    assert all(env.lab.player(p)["pos"] == before[p] for p in before if p != "player_3")


def test_set_roles_waits_for_the_game(env):
    env.reset(seed=0)
    env.lab.set_roles({"player_2": "Engineer"})
    assert {p["id"]: p["role_type"] for p in env.lab.status()["players"]}["player_2"] == "Engineer"


def test_the_tasks_of_one_match_can_be_given_again_in_another(env):
    env.reset(seed=0)
    who = next(p["id"] for p in env.lab.state["players"] if p["role"] == "crew")
    env.lab.set_tasks(who, ["FixWiring", "SwipeCard", "FixWiring"])
    env.step({})
    drawn = [t["type_id"] for t in env.lab.tasks(who)]
    assert [t["type"] for t in env.lab.tasks(who)] == ["FixWiring", "SwipeCard", "FixWiring"]
    env.reset(seed=1)
    env.lab.set_tasks(who, drawn)
    env.step({})
    assert [t["type_id"] for t in env.lab.tasks(who)] == drawn and env.lab.player(who)["tasks_total"] == 3


def test_an_unknown_player_is_refused(env):
    env.reset(seed=0)
    for use in (lambda: env.lab.teleport("bob", (0, 0)), lambda: env.lab.set_tasks("player_9", []), lambda: env.lab.set_roles({"x": "Engineer"}), lambda: env.lab.tasks("x")):
        with pytest.raises(ValueError, match="unknown player"):
            use()


def test_any_other_operation_goes_through_command(env):
    env.reset(seed=0)
    assert env.lab.command("tasks_report")["type"] == "tasks_report"
    assert env.versions() == {"game_version": "toy", "mod_version": "fake"}


def test_the_environment_never_uses_a_shortcut_by_itself(env):
    """Every operation the environment sends on its own, over a whole episode."""
    env.reset(seed=0)
    client, sent = env._client, []
    admin = client.admin
    client.admin = lambda op, **kw: (sent.append(op), admin(op, **kw))[1]
    env.reset(seed=1)
    while env.agents:
        env.step({})
    assert not set(sent) & {"teleport", "set_tasks", "set_roles", "complete_tasks", "kill", "set_option", "spirit_lab", "vote"}, sorted(set(sent))
