from pathlib import Path

import pytest

from amongus_rl import amongus_v1
from amongus_rl.assist import AssistConfig
from amongus_rl.fake_mod import FakeModServer

ROOT = Path(__file__).resolve().parents[1]


def test_default_level_is_human_and_nothing_is_assisted():
    c = AssistConfig()
    assert c.level == "human" and not c.active


def test_resolution_order_map_task_length_default():
    c = AssistConfig(
        level="assisted", default_seconds=8, by_length={"Short": 5, "Long": 14},
        tasks={"SwipeCard": 4}, maps={"Polus": {"tasks": {"SwipeCard": 9, "DivertPower": 20}}},
    )
    assert c.seconds("Polus", "SwipeCard", "Short") == 9      # map > type
    assert c.seconds("Skeld", "SwipeCard", "Short") == 4      # tipo > categoria
    assert c.seconds("Skeld", "FixWiring", "Short") == 5      # categoria
    assert c.seconds("Skeld", "Unknown", None) == 8      # global default
    assert c.seconds("Polus", "DivertPower", "Long") == 20


def test_instant_level_ignores_the_tables():
    assert AssistConfig(level="instant", tasks={"SwipeCard": 9}).seconds("Skeld", "SwipeCard", "Short") == 0.0


@pytest.mark.parametrize("bad", [
    {"level": "trapaca"}, {"default_seconds": -1}, {"by_length": {"Enorme": 3}}, {"tasks": {"X": -2}},
])
def test_invalid_configs_are_rejected(bad):
    with pytest.raises(ValueError):
        AssistConfig(**bad)


def test_signature_changes_with_the_config():
    a, b = AssistConfig(level="assisted"), AssistConfig(level="assisted", tasks={"X": 3})
    assert a.signature() != b.signature() and a.signature() == AssistConfig(level="assisted").signature()


def test_repo_yaml_loads_and_covers_every_listed_task():
    path = ROOT / "config" / "assist_tasks.yaml"
    if not path.exists():
        pytest.skip("config/assist_tasks.yaml has not been generated yet")
    c = AssistConfig.from_yaml(path)
    assert c.level == "assisted" and set(c.maps) >= {"Skeld", "MiraHQ", "Polus"}
    assert all(v >= 0 for table in c.maps.values() for v in table["tasks"].values())


def _env(server, **kw):
    return amongus_v1.parallel_env(num_players=4, mod_address=("127.0.0.1", server.port), max_cycles=5, **kw)


def test_env_default_sends_human_level_and_reports_it():
    server = FakeModServer().start()
    try:
        env = _env(server)
        _, infos = env.reset(seed=0)
        assert server.game.assist["level"] == "human"
        assert all(i["assist"].startswith("human:") for i in infos.values())
        env.close()
    finally:
        server.stop()


def test_env_with_assist_sends_the_payload_and_tags_infos():
    server = FakeModServer().start()
    try:
        env = _env(server, assist=AssistConfig(level="assisted", tasks={"SwipeCard": 3}))
        _, infos = env.reset(seed=0)
        assert server.game.assist["level"] == "assisted" and server.game.assist["tasks"] == {"SwipeCard": 3.0}
        assert all(i["assist"].startswith("assisted:") for i in infos.values())
        env.close()
    finally:
        server.stop()


def test_emergency_and_meeting_defaults_and_validation():
    c = AssistConfig(level="assisted")
    assert c.emergency_seconds == 3.0 and c.meeting is True
    payload = c.to_payload()
    assert payload["emergency_seconds"] == 3.0 and payload["meeting"] is True
    with pytest.raises(ValueError):
        AssistConfig(emergency_seconds=-1)


def test_signature_depends_on_emergency_and_meeting():
    base = AssistConfig(level="assisted").signature()
    assert AssistConfig(level="assisted", emergency_seconds=9).signature() != base
    assert AssistConfig(level="assisted", meeting=False).signature() != base


def test_human_ui_is_requested_only_at_human_level():
    """Human level: the agent operates the interface with the mouse, so the mod's test aids (close minigame, vote, Proceed) stay off."""
    for assist, expected in ((None, True), ({"level": "assisted"}, False)):
        server = FakeModServer().start()
        try:
            env = _env(server, assist=assist)
            env.reset(seed=0)
            assert server.game.last_config["human_ui"] is expected
            env.close()
        finally:
            server.stop()


def test_single_session_types_are_loaded_sent_and_change_the_signature():
    """Tasks whose minigame does all the steps in a single opening (sheets, asteroids, reactor rounds): the time counts per session."""
    cfg = AssistConfig.from_yaml(Path(__file__).resolve().parents[1] / "config" / "assist_tasks.yaml")
    assert {"CleanO2Filter", "ClearAsteroids", "StartReactor"} <= set(cfg.single_session)
    assert cfg.to_payload()["single_session"] == sorted(cfg.single_session)
    assert AssistConfig(level="assisted").to_payload()["single_session"] == []
    assert AssistConfig(level="assisted").signature() != AssistConfig(level="assisted", single_session=("ClearAsteroids",)).signature()
    assert AssistConfig(single_session=("B", "A", "A")).single_session == ("A", "B")  # no repeats, in stable order


def test_sabotage_repair_times_are_loaded_sent_and_validated():
    cfg = AssistConfig.from_yaml("config/assist_tasks.yaml", "assisted")
    assert cfg.repair_seconds("lights") == 6 and cfg.repair_seconds("reactor") == 4
    assert cfg.to_payload()["repairs"] == {"lights": 6.0, "comms": 6.0, "reactor": 4.0, "oxygen": 6.0}
    assert AssistConfig(level="assisted", default_seconds=7).repair_seconds("comms") == 7      # not listed: the default time
    assert AssistConfig.from_yaml("config/assist_tasks.yaml", "instant").repair_seconds("lights") == 0.0
    assert AssistConfig(level="assisted").signature() != AssistConfig(level="assisted", repairs={"lights": 3}).signature()
    with pytest.raises(ValueError):
        AssistConfig(repairs={"doors": 3})
    with pytest.raises(ValueError):
        AssistConfig(repairs={"lights": -1})
