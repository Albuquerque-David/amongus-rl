import pytest
from pettingzoo.test import parallel_api_test, parallel_seed_test

from amongus_rl import amongus_v1
from amongus_rl.bots import RandomBot, RuleBot


def make(**kw):
    kw.setdefault("max_cycles", 200)
    return amongus_v1.parallel_env(**kw)


def test_parallel_api():
    env = make()
    try:
        parallel_api_test(env, num_cycles=300)
    finally:
        env.close()


def test_parallel_seed():
    parallel_seed_test(lambda: make(), num_cycles=100)


def test_api_with_more_players():
    env = make(num_players=6, num_impostors=2)
    try:
        parallel_api_test(env, num_cycles=200)
    finally:
        env.close()


def test_render_rgb_array(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    env = make(render_mode="rgb_array")
    try:
        env.reset(seed=0)
        frame = env.render()
        assert frame.ndim == 3 and frame.shape[2] == 3
    finally:
        env.close()


def test_state_shape_and_range():
    env = make()
    env.reset(seed=0)
    s = env.state()
    assert s.shape == env.state_space.shape and env.state_space.contains(s)
    env.close()


def test_mask_has_one_part_per_action_field_and_blocks_what_is_unavailable():
    env = make()
    obs, _ = env.reset(seed=3)
    for a in env.agents:
        m = obs[a]["action_mask"]
        assert set(m) == {"move", "buttons", "mouse_event", "chat", "target", "sabotage", "vent_to", "images"}
        assert env.observation_space(a)["action_mask"].contains(m)
        assert m["move"].all() and m["mouse_event"].tolist() == [1, 0, 0, 0, 0]  # no interface open: mouse only "nothing"
        assert m["target"].tolist() == [1] + [0] * (env.num_players + 1)  # human level: semantic menu choices blocked
        assert m["sabotage"].sum() == 1 and m["vent_to"].sum() == 1
        assert env.actions.violations(env.actions.noop(), m) == []  # "nothing" is always valid
    env.close()


def test_sparse_reward_only_at_end_and_zero_sum():
    env = make(max_cycles=5000)
    bots = {a: RandomBot(env.layout, seed=i) for i, a in enumerate(env.possible_agents)}
    obs, _ = env.reset(seed=1)
    total = {a: 0.0 for a in env.possible_agents}
    seen_end = False
    while env.agents:
        acts = {a: bots[a].act(obs[a]) for a in env.agents}
        obs, rew, term, trunc, info = env.step(acts)
        for a, r in rew.items():
            total[a] += r
        if any(term.values()):
            seen_end = True
            assert all(info[a]["winner"] in ("crew", "impostor") for a in info)
        else:
            assert all(r == 0.0 for r in rew.values())
    assert seen_end
    assert sorted(set(total.values())) in ([-1.0, 1.0],)
    env.close()


def test_intermediate_reward_must_be_named():
    with pytest.raises(ValueError):
        amongus_v1.parallel_env(intermediate_rewards={"banana": 1.0})


def test_recording(tmp_path):
    from amongus_rl.recorder import read_match

    env = make(record_dir=tmp_path, max_cycles=30)
    obs, _ = env.reset(seed=5)
    while env.agents:
        env.step({a: env.actions.noop() for a in env.agents})
    files = list(tmp_path.glob("*.jsonl"))
    assert len(files) == 1
    header, states = read_match(files[0])
    assert header["format"] == 1 and len(states) == 31
    env.close()


@pytest.mark.parametrize("bot", ["random", "rule"])
def test_single_agent_wrapper_runs(bot):
    from gymnasium.utils.env_checker import check_env

    env = amongus_v1.single_agent_env(bot=bot, max_cycles=100)
    check_env(env.unwrapped if hasattr(env, "unwrapped") else env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    done = False
    while not done:
        obs, r, term, trunc, _ = env.step(env.action_space.sample())
        done = term or trunc
    env.close()


def test_bots_return_valid_actions():
    env = make()
    obs, _ = env.reset(seed=2)
    bots = {a: (RuleBot if i % 2 else RandomBot)(env.layout, seed=i) for i, a in enumerate(env.agents)}
    for _ in range(50):
        if not env.agents:
            break
        acts = {a: bots[a].act(obs[a]) for a in env.agents}
        for a, act in acts.items():
            assert env.action_space(a).contains(act), act
            assert env.actions.violations(act, obs[a]["action_mask"]) == []
        obs, *_ = env.step(acts)
    env.close()


def test_env_survives_end_of_match_with_empty_state():
    """In the real game, when the match ends the state comes without players: the final reward and observation must not break."""
    from amongus_rl.fake_mod import FakeModServer

    server = FakeModServer(drop_players_on_end=True).start()
    try:
        env = amongus_v1.parallel_env(num_players=4, mod_address=("127.0.0.1", server.port), max_cycles=5000)
        obs, _ = env.reset(seed=1)
        bots = {a: RandomBot(env.layout, seed=i) for i, a in enumerate(env.possible_agents)}
        rewards_at_end = None
        while env.agents:
            acts = {a: bots[a].act(obs[a]) for a in env.agents}
            obs, rew, term, trunc, info = env.step(acts)
            if any(term.values()):
                rewards_at_end = rew
        assert rewards_at_end is not None and sorted(set(rewards_at_end.values())) == [-1.0, 1.0]
        assert env.state().shape == env.state_space.shape
        env.close()
    finally:
        server.stop()


def test_map_size_is_measured_from_the_real_mod_and_keeps_positions_inside_the_observation_range():
    """In the real game the hello's `map_size` is provisional and the Skeld coordinates go from -32 to +24: the environment measures the map so the position lands in [-1, 1]."""
    env = make()
    env._connect()
    orig = env._client.admin

    def admin(op, **kw):
        if op == "map_geometry":
            return {"bounds": {"min": [-32.4, -24.0], "max": [23.6, 12.0]}}
        return orig(op, **kw)

    env._client.admin = admin
    obs, _ = env.reset(seed=0)
    assert env.map_size == pytest.approx(32.4)
    for a in env.agents:
        assert env.observation_space(a)["obs"].contains(obs[a]["obs"])
    env.close()


def test_map_size_stays_with_the_fake_mod_when_the_operation_does_not_exist():
    env = make()
    env.reset(seed=0)
    assert env.map_size == 20.0
    env.close()
