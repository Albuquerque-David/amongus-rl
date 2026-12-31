"""Debug / validation mode (`parallel_env(debug=True)`): clean runs report nothing, and every kind of defect we can inject is caught."""

import numpy as np
import pytest

from amongus_rl import amongus_v1
from amongus_rl.botapi import make_bot
from amongus_rl.bots import RuleBot
from amongus_rl.debug import CHECKS, DebugViolation, Validator
from amongus_rl.layout import SLOT_FIELDS


def run_episode(env, seed=0, bots=None, steps=400):
    obs, infos = env.reset(seed=seed)
    bots = bots or {a: RuleBot(env.layout, seed=i) for i, a in enumerate(env.possible_agents)}
    seen = [infos]
    for _ in range(steps):
        if not env.agents:
            break
        obs, rew, term, trunc, infos = env.step({a: bots[a].act(obs[a]) for a in env.agents})
        seen.append(infos)
    return seen


def issues_of(seen):
    return [i for infos in seen for info in infos.values() for i in info.get("debug", {}).get("issues", [])]


def test_a_clean_run_reports_no_problem_and_names_the_reward_terms():
    env = amongus_v1.parallel_env(num_players=5, max_cycles=300, debug=True, intermediate_rewards={"task_done": 0.1, "kill": 0.1})
    all_seen = []
    for ep in range(3):
        all_seen += run_episode(env, seed=ep)
    rep = env.debug_report()
    assert rep["ok"] and rep["problems"] == {} and rep["steps_checked"] > 50
    assert issues_of(all_seen) == []
    terms = [info["debug"]["reward_terms"] for infos in all_seen for info in infos.values()]
    assert any("outcome" in t for t in terms)                        # the match ended with a winner at least once
    env.close()


def test_playerbots_play_clean_under_debug():
    env = amongus_v1.parallel_env(num_players=5, max_cycles=300, debug=True)
    bots = {a: make_bot("player:hard", env.layout, seed=i, index=i) for i, a in enumerate(env.possible_agents)}
    run_episode(env, seed=3, bots=bots)
    assert env.debug_report()["ok"]
    env.close()


def test_debug_off_adds_nothing():
    env = amongus_v1.parallel_env(num_players=4, max_cycles=50)
    seen = run_episode(env)
    assert env.debug_report() is None and all("debug" not in info for infos in seen for info in infos.values())
    env.close()


def test_debug_value_is_validated():
    with pytest.raises(ValueError):
        amongus_v1.parallel_env(num_players=4, debug="yes")


def test_reward_terms_add_up_to_the_reward():
    env = amongus_v1.parallel_env(num_players=5, max_cycles=300, debug=True, intermediate_rewards={"task_done": 0.2})
    obs, _ = env.reset(seed=1)
    bots = {a: RuleBot(env.layout, seed=i) for i, a in enumerate(env.possible_agents)}
    while env.agents:
        obs, rew, _, _, infos = env.step({a: bots[a].act(obs[a]) for a in env.agents})
        for a, r in rew.items():
            assert r == pytest.approx(sum(infos[a]["debug"]["reward_terms"].values()))
    env.close()


# ---------------------------------------------------------------- injected defects: each one must be caught
def corrupt_observations(env, mutate):
    """Wraps `env._observe` so that `mutate(env, agent, obs_dict)` changes what the agent receives."""
    original = env._observe

    def wrapped(agent):
        out = original(agent)
        mutate(env, agent, out)
        return out

    env._observe = wrapped  # type: ignore[method-assign]


def codes(seen):
    return {i.split(":")[0] for i in issues_of(seen)}


def test_a_wrong_position_in_the_observation_is_caught():
    env = amongus_v1.parallel_env(num_players=5, max_cycles=40, debug=True)
    corrupt_observations(env, lambda e, a, o: o["obs"].__setitem__(0, np.float32(np.clip(o["obs"][0] + 0.3, -1, 1))))
    assert "obs.position" in codes(run_episode(env, steps=5))
    env.close()


def test_leaking_the_position_of_a_player_out_of_view_is_caught():
    env = amongus_v1.parallel_env(num_players=5, max_cycles=40, debug=True, vision_radius=1.0)   # a short sight: most players are out of view
    n_self = env.layout.self_size

    def leak(e, a, o):
        for j in range(env.layout.n_slots):
            base = n_self + j * len(SLOT_FIELDS)
            if o["obs"][base] == 0.0:                       # out of view: it must carry nothing
                o["obs"][base + 1], o["obs"][base + 3] = 0.25, 1.0

    corrupt_observations(env, leak)
    seen = run_episode(env, steps=30)
    assert "obs.leak.hidden" in codes(seen)
    env.close()


def test_showing_someone_through_a_closed_door_is_caught():
    from amongus_rl.debug import Validator

    env = amongus_v1.parallel_env(num_players=5, max_cycles=40, vision_radius=8.0)
    env.reset(seed=0)
    me, other = env._state["players"][:2]
    me["pos"], other["pos"] = [5.0, 5.0], [8.0, 5.0]
    before = {me["id"]: env._observe(me["id"])}                 # seen with the door still open
    env._state["sabotage_info"].update(doors_closed=[0], doors=[{"slot": 0, "pos": [6.5, 5.0], "shadow": [6.5, 3.0, 6.5, 7.0]}])

    def found(obs):
        v = Validator(env)
        v.start_episode()
        return {i.split(":")[0] for i in v.check_observations(env._state, obs).get(me["id"], [])}

    assert any("obs.leak.door" in i for i in found(before))
    assert not any("obs.leak.door" in i for i in found({me["id"]: env._observe(me["id"])}))
    env.close()


def test_telling_a_crewmate_who_the_impostors_are_is_caught():
    env = amongus_v1.parallel_env(num_players=5, max_cycles=40, debug=True)
    n_self = env.layout.self_size
    idx = SLOT_FIELDS.index("teammate")

    def tell(e, a, o):
        for j in range(env.layout.n_slots):
            o["obs"][n_self + j * len(SLOT_FIELDS) + idx] = 1.0

    corrupt_observations(env, tell)
    assert "obs.leak.teammate" in codes(run_episode(env, steps=5))
    env.close()


def test_telling_a_crewmate_what_only_the_impostor_knows_about_sabotage_is_caught():
    from amongus_rl.layout import SABOTAGE_FIELDS

    for field in ("cooldown", "door_2"):   # the sabotage cooldown, and a closed door nobody sees
        k = SABOTAGE_FIELDS.index(field)
        env = amongus_v1.parallel_env(num_players=5, max_cycles=40, debug=True)
        corrupt_observations(env, lambda e, a, o, k=k: o["sabotage"].__setitem__(k, 1.0))
        assert "obs.leak.sabotage" in codes(run_episode(env, steps=5))
        env.close()


def test_showing_a_crewmate_its_tasks_with_communications_sabotaged_is_caught():
    from amongus_rl.debug import Validator

    env = amongus_v1.parallel_env(num_players=5, max_cycles=40)
    env.reset(seed=0)
    crew = next(p["id"] for p in env._state["players"] if p["role"] == "crew")
    obs = {crew: env._observe(crew)}
    obs[crew]["tasks"][0, 0] = 1.0
    state = dict(env._state, sabotage_info={"active": True, "kind": "comms"})
    assert any(i.startswith("obs.leak.comms") for i in Validator(env).check_observations(state, obs)[crew])
    env.close()


def test_seeing_through_the_light_radius_is_caught():
    env = amongus_v1.parallel_env(num_players=6, max_cycles=60, debug=True, vision_radius=2.0)
    env._in_view = lambda me, pos: True  # type: ignore[method-assign]  # everybody visible from anywhere
    seen = run_episode(env, steps=40)
    assert "obs.leak.range" in codes(seen)
    env.close()


def test_a_dead_player_that_may_kill_or_report_is_caught():
    env = amongus_v1.parallel_env(num_players=5, max_cycles=300, debug=True)
    env.reset(seed=0)
    env._state["players"][1]["alive"] = False

    def allow_everything(e, a, o):
        o["action_mask"] = {k: np.ones_like(v) for k, v in o["action_mask"].items()}

    corrupt_observations(env, allow_everything)
    problems = env._validator.check_observations(env._state, {a: env._observe(a) for a in env.possible_agents})
    assert any(i.startswith("obs.mask") for i in problems["player_1"])
    env.close()


def test_a_reward_that_does_not_match_its_terms_or_the_outcome_is_caught():
    env = amongus_v1.parallel_env(num_players=5, max_cycles=300, debug=True)
    original = env._rewards
    env._rewards = lambda prev, state: {a: r + 0.5 for a, r in original(prev, state).items()}  # type: ignore[method-assign]
    assert "reward.sum" in codes(run_episode(env, steps=3))
    env.close()

    env = amongus_v1.parallel_env(num_players=5, max_cycles=300, debug=True)
    real_terms = env._reward_terms
    env._reward_terms = lambda prev, state: {a: dict(t, outcome=1.0) for a, t in real_terms(prev, state).items()}  # type: ignore[method-assign]  # pays +1 on every step
    found = codes(run_episode(env, steps=3))
    assert "reward.outcome" in found
    env.close()


def test_the_outcome_paid_twice_and_a_nonfinite_reward_are_caught():
    env = amongus_v1.parallel_env(num_players=4, max_cycles=300, debug=True)
    env.reset(seed=0)
    v = env._validator
    prev = env._state
    ended = dict(prev, phase="ended", winner="crew")
    terms = {a: {"outcome": 1.0 if p["role"] == "crew" else -1.0} for a, p in zip(env.possible_agents, prev["players"])}
    rewards = {a: sum(t.values()) for a, t in terms.items()}
    assert v.check_rewards(prev, ended, rewards, terms) == []
    assert any(i.startswith("reward.outcome.twice") for i in v.check_rewards(prev, ended, rewards, terms))
    v.start_episode()
    assert any(i.startswith("reward.finite") for i in v.check_rewards(prev, ended, dict(rewards, player_0=float("nan")), terms))
    env.close()


def _players(**overrides):
    base = {"id": "player_0", "role": "crew", "alive": True, "tasks_done": 1, "tasks_total": 3}
    return [dict(base, **overrides), dict(base, id="player_1", role="impostor", tasks_done=0)]


@pytest.mark.parametrize("prev_kw, state_kw, code", [
    ({"phase": "ended", "winner": "crew"}, {"phase": "playing", "winner": None}, "state.phase"),
    ({"tick": 10}, {"tick": 4}, "state.tick"),
    ({}, {"winner": "crew"}, "state.winner"),
    ({"phase": "playing"}, {"phase": "ended", "winner": None}, "state.winner"),
])
def test_impossible_game_transitions_are_caught(prev_kw, state_kw, code):
    env = amongus_v1.parallel_env(num_players=3)
    v = Validator(env)
    prev = dict({"tick": 5, "phase": "playing", "winner": None, "players": _players()}, **prev_kw)
    state = dict({"tick": 6, "phase": "playing", "winner": None, "players": _players()}, **state_kw)
    assert any(i.startswith(code) for i in v.check_transition(prev, state))
    env.close()


def test_players_coming_back_to_life_and_tasks_going_backwards_are_caught():
    env = amongus_v1.parallel_env(num_players=3)
    v = Validator(env)
    prev = {"tick": 1, "phase": "playing", "winner": None, "players": _players(alive=False, tasks_done=2)}
    state = {"tick": 2, "phase": "playing", "winner": None, "players": _players(alive=True, tasks_done=1)}
    found = v.check_transition(prev, state)
    assert any(i.startswith("state.alive") for i in found) and any(i.startswith("state.tasks") for i in found)
    env.close()


def test_a_winner_the_numbers_do_not_explain_is_only_a_warning_and_never_raises_in_strict_mode():
    env = amongus_v1.parallel_env(num_players=3, debug="strict")
    v = env._validator
    prev = {"tick": 1, "phase": "playing", "winner": None, "players": _players()}
    crew2 = dict(_players()[0], id="player_2", tasks_done=0)
    state = {"tick": 2, "phase": "ended", "winner": "impostor", "players": _players() + [crew2]}       # 2 crew vs 1 impostor alive: the impostors are not a majority yet
    found = v.check_transition(prev, state)
    assert found and found[0].startswith("warning:state.winner.unexplained")
    v.finish_step(found)                                                                                  # a warning does not raise
    env.close()


def test_strict_mode_raises_at_the_first_real_problem():
    env = amongus_v1.parallel_env(num_players=5, max_cycles=40, debug="strict")
    corrupt_observations(env, lambda e, a, o: o["obs"].__setitem__(0, np.float32(np.clip(o["obs"][0] + 0.3, -1, 1))))
    with pytest.raises(DebugViolation):
        env.reset(seed=0)
    env.close()


def test_every_check_has_a_description():
    assert all(isinstance(v, str) and v for v in CHECKS.values()) and len(CHECKS) >= 20


def _with_extra_task(env, extra):
    original = env._task_report
    env._task_report = lambda max_age=6: list(original(max_age)) + [dict(extra, player="player_0")]  # type: ignore[method-assign]


def test_the_repair_of_an_active_sabotage_in_the_task_list_is_not_a_task_mismatch():
    """The game's HUD lists the sabotage repair next to the player's tasks (id 255 in the real game); the per-player counters do not count it."""
    env = amongus_v1.parallel_env(num_players=5, max_cycles=300, debug=True)
    _with_extra_task(env, {"id": 255, "type": "FixLights", "room": "Electrical", "step": 0, "max_step": None})
    seen = run_episode(env, steps=30)
    assert [i for i in issues_of(seen) if i.startswith("obs.tasks")] == []
    env.close()


def test_a_task_that_the_counters_do_not_know_about_is_caught():
    env = amongus_v1.parallel_env(num_players=5, max_cycles=300, debug=True)
    _with_extra_task(env, {"id": 99, "type": "SwipeCard", "room": "Admin", "step": 0, "max_step": 1})
    assert "obs.tasks" in codes(run_episode(env, steps=30))
    env.close()


def test_an_impostor_win_during_an_active_sabotage_is_explained():
    env = amongus_v1.parallel_env(num_players=3, debug="strict")
    v = env._validator
    crew2 = dict(_players()[0], id="player_2", tasks_done=0)
    prev = {"tick": 1, "phase": "playing", "winner": None, "sabotage_active": True, "players": _players() + [crew2]}
    state = {"tick": 2, "phase": "ended", "winner": "impostor", "sabotage_active": True, "players": _players() + [crew2]}   # nobody fixed the reactor
    assert v.check_transition(prev, state) == []
    env.close()


def test_showing_a_living_player_a_ghost_is_caught(monkeypatch):
    env = amongus_v1.parallel_env(num_players=5, max_cycles=300, debug=True, vision_radius=100.0)
    monkeypatch.setattr(env, "_sees_player", lambda me, p: env._in_view(me, p["pos"]))   # the old rule: range and walls only, whatever the other player's state
    seen = run_episode(env, seed=1, steps=300)
    assert "obs.leak.undrawn" in codes(seen)
    env.close()
