import pytest

from amongus_rl import amongus_v1
from amongus_rl.client import ModClient
from amongus_rl.director import DirectorError, MatchDirector
from amongus_rl.fake_mod import FakeModServer


@pytest.fixture
def menu_client():
    server = FakeModServer(start_in_menu=True).start()
    c = ModClient(port=server.port)
    yield c
    c.close()
    server.stop()


def test_admin_flow_menu_lobby_match(menu_client):
    c = menu_client
    assert c.admin("status")["phase"] == "menu"
    assert c.admin("host_local")["phase"] == "lobby"
    assert len(c.admin("add_dummies", n=6)["players"]) == 7
    state = c.admin("start")
    assert state["phase"] == "playing" and len(state["players"]) == 7
    assert c.admin("exit_to_menu")["phase"] == "menu"


def test_director_ensure_match_is_idempotent(menu_client):
    d = MatchDirector(menu_client, poll=0.01, settle=0)
    s1 = d.ensure_match(6)
    assert s1["phase"] == "playing" and len(s1["players"]) == 6
    s2 = d.ensure_match(6)  # already in a match: recreates nothing
    assert [p["id"] for p in s2["players"]] == [p["id"] for p in s1["players"]]
    with pytest.raises(DirectorError):
        d.ensure_match(9)  # match in progress with another size


def test_director_set_roles_and_leave(menu_client):
    d = MatchDirector(menu_client, poll=0.01, settle=0)
    d.ensure_match(5, roles={"player_1": "Viper", "player_2": "Engineer"})
    players = {p["id"]: p for p in menu_client.admin("status")["players"]}
    assert players["player_1"]["role_type"] == "Viper" and players["player_1"]["role"] == "impostor"
    assert players["player_2"]["role_type"] == "Engineer" and players["player_2"]["role"] == "crew"
    assert d.leave()["phase"] == "menu"


def test_director_times_out_with_clear_message(menu_client):
    d = MatchDirector(menu_client, poll=0.01)
    with pytest.raises(DirectorError, match="timed out"):
        d.wait_phase("playing", timeout=0.1)


def test_env_auto_start_marl_and_single_agent():
    server = FakeModServer(start_in_menu=True).start()
    try:
        env = amongus_v1.parallel_env(num_players=5, mod_address=("127.0.0.1", server.port), auto_start=True, start_settle=0, max_cycles=50)
        obs, _ = env.reset(seed=0)
        assert len(env.agents) == 5 and all(o["action_mask"]["move"].any() for o in obs.values())
        env.close()
        # single agent (RL) on the same match: the wrapper also supports auto_start
        single = amongus_v1.single_agent_env(agent="player_1", num_players=5, mod_address=("127.0.0.1", server.port), auto_start=True, start_settle=0, max_cycles=20)
        o, _ = single.reset(seed=0)
        o, r, term, trunc, _ = single.step(single.action_space.sample())
        single.close()
    finally:
        server.stop()


def test_director_restarts_from_menu_after_leaving(menu_client):
    d = MatchDirector(menu_client, poll=0.01, settle=0)
    assert d.ensure_match(4)["phase"] == "playing"
    assert d.leave()["phase"] == "menu"
    assert d.ensure_match(4)["phase"] == "playing"  # starts over without reopening the game


def test_director_restarts_from_end_screen_with_play_again():
    from amongus_rl.fake_mod import FakeModServer

    server = FakeModServer(start_in_menu=True).start()
    try:
        c = ModClient(port=server.port)
        d = MatchDirector(c, poll=0.01, settle=0)
        d.ensure_match(4)
        server.game.winner = "crew"  # the match ended: final screen
        assert c.admin("status")["phase"] == "ended"
        assert d.fresh()["phase"] == "lobby"  # "Play Again" keeps the room (and the players)
        state = d.ensure_match(4)  # from the lobby: starts a new match
        assert state["phase"] == "playing" and len(state["players"]) == 4
        c.close()
    finally:
        server.stop()


def test_director_refuses_the_practice_mode(menu_client):
    """Practice (FreePlay) starts straight in the match, with no lobby: the director must not accept it as a Local room."""
    d = MatchDirector(menu_client, poll=0.01, settle=0)
    d.ensure_match(4)
    real_admin = menu_client.admin

    def practice_status(op, **kw):
        st = real_admin(op, **kw)
        return dict(st, network_mode="FreePlay") if op == "status" else st

    menu_client.admin = practice_status  # type: ignore[assignment]
    # the director leaves the "Practice" match and recreates; since the status still says FreePlay, it ends up refusing
    with pytest.raises(DirectorError):
        d.ensure_match(4)


def test_reset_after_a_truncated_episode_starts_a_fresh_match_but_not_after_a_natural_end(monkeypatch):
    """Truncating by `max_cycles` leaves the game's match running; `reset()` needs a new match (the director is idempotent and would reuse the old one).
    An episode that really ended uses the game's "Play Again" (`ensure_match`), without leaving the room."""
    from amongus_rl.bots import RuleBot
    from amongus_rl.director import MatchDirector as MD

    calls = []
    orig = MD.fresh
    monkeypatch.setattr(MD, "fresh", lambda self, *a, **k: (calls.append(1), orig(self, *a, **k))[1])
    server = FakeModServer(start_in_menu=True).start()
    try:
        env = amongus_v1.parallel_env(num_players=5, mod_address=("127.0.0.1", server.port), auto_start=True, start_settle=0, max_cycles=3)
        env.reset(seed=0)
        assert calls == []                                    # first reset: nothing in progress
        for _ in range(3):
            env.step({a: env.actions.noop() for a in env.agents})
        assert env.agents == []                               # truncado
        env.reset(seed=1)
        assert calls == [1]                                   # new match after truncating
        env.reset(seed=2)                                     # reset in the middle, with no step taken: there is nothing to discard
        assert calls == [1]
        env.max_cycles = 500
        bots = {a: RuleBot(env.layout, seed=i) for i, a in enumerate(env.possible_agents)}
        obs, _ = env.reset(seed=3)
        while env.agents:
            obs, *_ = env.step({a: bots[a].act(obs[a]) for a in env.agents})
        assert env._state["phase"] == "ended"
        n = len(calls)
        env.reset(seed=4)
        assert len(calls) == n                                # ended naturally: uses "Play Again", no `fresh()` (leaving the room)
        env.close()
    finally:
        server.stop()


def _requested_speeds(client):
    seen = []
    original = client.request

    def spy(msg, *a, **k):
        seen.append(msg)
        return original(msg, *a, **k)

    client.request = spy
    return lambda: [m["config"]["time_scale"] for m in seen if m.get("type") == "reset" and "time_scale" in (m.get("config") or {})]


def test_director_runs_the_match_intro_at_the_training_speed(menu_client):
    """Creating and starting the room stays at normal speed (it drops the connection at 10x); once the match has started the intro is only an animation, so it runs at the training speed."""
    speeds = _requested_speeds(menu_client)
    MatchDirector(menu_client, poll=0.01, settle=0, intro_speed=8.0).ensure_match(5)
    assert speeds() == [8.0]


def test_director_leaves_the_intro_at_normal_speed_by_default(menu_client):
    speeds = _requested_speeds(menu_client)
    MatchDirector(menu_client, poll=0.01, settle=0).ensure_match(5)
    assert speeds() == []
    speeds2 = _requested_speeds(menu_client)
    MatchDirector(menu_client, poll=0.01, settle=0, intro_speed=1.0).ensure_match(5)     # normal speed asked: nothing to change
    assert speeds2() == []


def test_director_skip_countdown_is_opt_in_and_sent_before_start(menu_client):
    sent = []
    real = menu_client.request
    menu_client.request = lambda m: (sent.append(m), real(m))[1]
    MatchDirector(menu_client, poll=0.01, settle=0).ensure_match(5)
    assert not any(m.get("type") == "reset" and "skip_countdown" in (m.get("config") or {}) for m in sent)   # off by default
    sent.clear()
    menu_client.admin("exit_to_menu")
    MatchDirector(menu_client, poll=0.01, settle=0, skip_countdown=True).ensure_match(5)
    kinds = [(m.get("type"), m.get("op") or (m.get("config") or {}).get("skip_countdown")) for m in sent]
    assert ("reset", True) in kinds
    assert kinds.index(("reset", True)) < kinds.index(("admin", "start"))   # the countdown is cut before the match is started
