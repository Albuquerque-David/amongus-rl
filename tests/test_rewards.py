"""Optional reward terms (`intermediate_rewards`) and the no-leak rule: a term the player cannot know yet is deferred to the episode's last step.

Two kinds of test: single transitions built by hand from the state (every term's signal, exactly), and short matches on the fake mod's toy game (with its toy meetings)."""

import copy

import pytest

from amongus_rl import amongus_v1, protocol
from amongus_rl.rewards import ALWAYS_DEFERRED, TERMS, UNAVAILABLE

W = 0.5


# ---------------------------------------------------------------- helpers
def make_env(weights, n=5, imps=1, **kw):
    kw.setdefault("max_cycles", 100)
    env = amongus_v1.parallel_env(num_players=n, num_impostors=imps, intermediate_rewards=weights, debug=True, **kw)
    env.reset(seed=0)
    return env


def ids(env, role):
    return [p["id"] for p in env._state["players"] if p["role"] == role]


def transition(env, change, final=False):
    """One hand-made step: copies the current state, lets `change(state, players_by_id)` edit it and computes the rewards and the debug checks of the step."""
    prev = copy.deepcopy(env._state)
    state = copy.deepcopy(prev)
    state["tick"] = env.max_cycles if final else prev["tick"] + 1
    change(state, {p["id"]: p for p in state["players"]})
    env._state = state
    terms = env._reward_terms(prev, state)
    rewards = {a: sum(t.values()) for a, t in terms.items()}
    issues = env._validator.check_rewards(prev, state, rewards, terms, env._last_reward_detail)
    return terms, env._last_reward_detail, issues


def spread(players, spots):
    """Puts the players far apart (the toy's light radius is 8)."""
    for p, xy in zip(players, spots):
        p["pos"] = list(xy)


SPOTS = [(2.0, 2.0), (18.0, 18.0), (18.0, 2.0), (2.0, 18.0), (10.0, 10.0), (10.0, 2.0), (10.0, 18.0)]


def act(env, **kw):
    a = env.actions.noop()
    for b in kw.pop("buttons", ()):
        a["buttons"][protocol.BUTTONS.index(b)] = 1
    a.update(kw)
    return a


def vote_for(env, pid):
    return env.possible_agents.index(pid) + 1


def codes(issues):
    return {i.split(":")[0] for i in issues}


# ---------------------------------------------------------------- names
def test_terms_are_named_and_unavailable_ones_say_why(monkeypatch):
    with pytest.raises(ValueError, match="banana"):
        amongus_v1.parallel_env(intermediate_rewards={"banana": 1.0})
    monkeypatch.setitem(UNAVAILABLE, "banana", "bananas are not in the game")
    with pytest.raises(ValueError, match="bananas are not in the game"):
        amongus_v1.parallel_env(intermediate_rewards={"banana": 1.0})
    assert not set(UNAVAILABLE) & set(TERMS)
    env = amongus_v1.parallel_env(intermediate_rewards={k: 0.1 for k in TERMS})   # every offered term is accepted
    env.close()


def test_no_term_turned_on_keeps_the_default_reward():
    env = make_env({})
    crew = ids(env, "crew")
    terms, detail, issues = transition(env, lambda s, p: p[crew[0]].update(tasks_done=1))
    assert all(t == {} for t in terms.values()) and issues == []
    assert all(d == {"now": {}, "deferred": {}, "released": {}} for d in detail.values())
    env.close()


# ---------------------------------------------------------------- tasks
def test_own_tasks_are_paid_now_and_the_others_tasks_wait_for_the_end():
    env = make_env({"task_done": W, "own_task_done": 1.0})
    a, b = ids(env, "crew")[:2]
    terms, detail, issues = transition(env, lambda s, p: p[a].update(tasks_done=1))
    assert issues == []
    assert terms[a] == {"task_done": W, "own_task_done": 1.0}
    assert terms[b] == {} and detail[b]["deferred"] == {"task_done": W}        # b cannot see a's task (no task bar option reported)
    assert all(not terms[i] for i in ids(env, "impostor"))
    terms, detail, issues = transition(env, lambda s, p: None, final=True)        # truncation: the held part is paid
    assert issues == [] and terms[b] == {"task_done": W} and detail[b]["released"] == {"task_done": W}
    assert env._reward_tracker.pending[b] == {}
    env.close()


def test_a_task_bar_that_updates_always_pays_the_team_term_now():
    env = make_env({"task_done": W})
    a, b = ids(env, "crew")[:2]

    def change(s, p):
        p[a]["tasks_done"] = 1
        s["room_options"] = {"task_bar_mode": "Normal"}

    terms, detail, issues = transition(env, change)
    assert issues == [] and terms[b] == {"task_done": W} and detail[b]["deferred"] == {}
    env.close()


def test_task_steps_count_each_step_of_a_multi_step_task():
    env = make_env({"task_step": 1.0}, n=4)
    game = env._server.game
    crew = next(p for p in game.players if p["role"] == "crew")
    crew["pos"] = list(game.task_pos[0])
    use = {a: (act(env, buttons=["use"]) if a == crew["id"] else env.actions.noop()) for a in env.agents}
    _, rew, *_ = env.step(use)                      # the toy's first task has 1 step
    assert rew[crew["id"]] == 1.0
    _, rew, *_ = env.step(use)                      # the second (FixWiring) has 3
    assert rew[crew["id"]] == 3.0
    assert env.debug_report()["ok"]
    env.close()


# ---------------------------------------------------------------- deaths, kills and survival
def test_a_kill_is_paid_now_to_the_impostor_who_saw_it_and_later_to_the_one_who_did_not():
    env = make_env({"kill": W, "death": -1.0, "alive": 0.01}, n=7, imps=2)
    i1, i2 = ids(env, "impostor")
    crew = ids(env, "crew")
    victim = crew[0]

    def place(s, p):
        spread([p[i1], p[victim], p[i2]] + [p[c] for c in crew[1:]], [(2.0, 2.0), (2.5, 2.0), (18.0, 18.0), (18.0, 2.0), (2.0, 18.0), (10.0, 18.0), (12.0, 18.0)])

    transition(env, place)
    terms, detail, issues = transition(env, lambda s, p: p[victim].update(alive=False))
    assert issues == []
    assert terms[i1]["kill"] == W and "kill" not in terms[i2] and detail[i2]["deferred"] == {"kill": W}
    assert terms[victim] == {"death": -1.0}                    # dead: no `alive`
    assert terms[crew[1]] == {"alive": 0.01}
    terms, _, _ = transition(env, lambda s, p: None, final=True)
    assert terms[i2]["kill"] == W
    env.close()


def test_a_ghost_impostor_sees_every_death():
    env = make_env({"kill": W}, n=7, imps=2)
    i1, i2 = ids(env, "impostor")
    crew = ids(env, "crew")

    def first(s, p):
        spread([p[i1], p[crew[0]], p[i2]] + [p[c] for c in crew[1:]], SPOTS)
        p[i2]["alive"] = False             # (hand-made) i2 is a ghost
    transition(env, first)
    terms, detail, issues = transition(env, lambda s, p: p[crew[0]].update(alive=False))
    assert issues == [] and terms[i2] == {"kill": W}                     # the ghost saw it
    assert terms[i1] == {} and detail[i1]["deferred"] == {"kill": W}     # the living one was far away
    env.close()


# ---------------------------------------------------------------- sabotage, vents and abilities
def test_sabotage_started_and_repaired_go_to_the_teams_now():
    env = make_env({"sabotage_started": 1.0, "sabotage_repaired": 2.0})
    imp, crew = ids(env, "impostor")[0], ids(env, "crew")

    def on(s, p):
        s["sabotage_info"] = dict(s["sabotage_info"], active=True, kind="lights")
    terms, _, issues = transition(env, on)
    assert issues == [] and terms[imp] == {"sabotage_started": 1.0} and all(terms[c] == {} for c in crew)

    def off(s, p):
        s["sabotage_info"] = dict(s["sabotage_info"], active=False, kind=None)
    terms, _, issues = transition(env, off)
    assert issues == [] and terms[imp] == {} and all(terms[c] == {"sabotage_repaired": 2.0} for c in crew)

    def doors(s, p):
        s["sabotage_info"] = dict(s["sabotage_info"], active=True, kind=None, doors_closed=[0])
    terms, _, _ = transition(env, doors)                     # closing doors is not a system sabotage
    assert terms[imp] == {}
    env.close()


def test_vents_and_role_abilities_pay_when_the_state_changes():
    weights = {"vented": 1.0, "engineer_vent": 2.0, "shapeshift": 3.0, "vanish": 4.0, "tracker_track": 5.0, "ability_used": 0.5}
    env = make_env(weights, n=7, imps=2)
    i1, i2 = ids(env, "impostor")
    c = ids(env, "crew")

    def roles(s, p):
        p[i1]["role_type"], p[i2]["role_type"] = "Shapeshifter", "Phantom"
        p[c[0]]["role_type"], p[c[1]]["role_type"] = "Engineer", "Tracker"
    transition(env, roles)

    def use(s, p):
        p[i1].update(in_vent=True, shifted_as=c[2])
        p[i2]["invisible"] = True
        p[c[0]]["in_vent"] = True
        p[c[1]]["tracking"] = True
        p[c[2]]["in_vent"] = True          # a crewmate that is not an Engineer: no term
    terms, _, issues = transition(env, use)
    assert issues == []
    assert terms[i1] == {"vented": 1.0, "shapeshift": 3.0, "ability_used": 0.5}
    assert terms[i2] == {"vanish": 4.0, "ability_used": 0.5}
    assert terms[c[0]] == {"engineer_vent": 2.0, "ability_used": 0.5}
    assert terms[c[1]] == {"tracker_track": 5.0, "ability_used": 0.5}
    assert terms[c[2]] == {}
    terms, _, _ = transition(env, lambda s, p: None)   # nothing changed: nothing paid
    assert all(t == {} for t in terms.values())
    env.close()


def test_scientist_vitals_and_judge_overrule_pay_when_the_state_changes():
    env = make_env({"scientist_vitals": 2.0, "judge_overrule": 3.0, "ability_used": 0.5}, n=7, imps=1)
    c = ids(env, "crew")

    def roles(s, p):
        p[c[0]]["role_type"], p[c[1]]["role_type"] = "Scientist", "Judge"
        p[c[2]]["role_type"] = "Crewmate"
    transition(env, roles)

    def use(s, p):
        p[c[0]]["vitals"] = []                 # opened while communications are sabotaged: still opened
        p[c[1]]["overruled"] = True
        p[c[2]]["vitals"] = [{"id": 0, "state": "alive"}]   # not a Scientist (a map's vitals console): no term
    terms, _, issues = transition(env, use)
    assert issues == []
    assert terms[c[0]] == {"scientist_vitals": 2.0, "ability_used": 0.5}
    assert terms[c[1]] == {"judge_overrule": 3.0, "ability_used": 0.5}
    assert terms[c[2]] == {}
    terms, _, _ = transition(env, lambda s, p: None)   # still open / still overruled: paid once
    assert all(t == {} for t in terms.values())
    env.close()


def test_a_mod_without_the_overrule_field_cannot_pay_judge_overrule():
    env = make_env({"judge_overrule": 1.0})
    env._mod_info = dict(env._mod_info, features=[f for f in env._mod_info["features"] if f != "judge_overruled"])
    with pytest.raises(RuntimeError, match="judge_overruled"):
        env._check_mod_features()
    env.close()


def test_interrogations_and_spirit_messages_pay_who_did_them():
    env = make_env({"detective_interrogate": 2.0, "spirit_message": 3.0, "ability_used": 0.5}, n=7, imps=1)
    imp, c = ids(env, "impostor")[0], ids(env, "crew")

    def roles(s, p):
        p[c[0]]["role_type"], p[c[1]]["role_type"] = "Detective", "SpiritGuide"
    transition(env, roles)

    def use(s, p):
        s["interrogations"] = [{"detective": int(c[0][-1]), "suspect": int(imp[-1]), "tick": 1, "time": 1.0}]
        s["spirit_messages"] = [{"sender": int(c[1][-1]), "target": int(c[2][-1]), "tick": 1, "time": 1.0}]
    terms, _, issues = transition(env, use)
    assert issues == []
    assert terms[c[0]] == {"detective_interrogate": 2.0, "ability_used": 0.5}
    assert terms[c[1]] == {"spirit_message": 3.0, "ability_used": 0.5}
    assert terms[imp] == {} and terms[c[2]] == {}     # being interrogated or receiving a message pays nothing
    terms, _, _ = transition(env, lambda s, p: None)   # the same entries in the next state: paid once
    assert all(t == {} for t in terms.values())
    env.close()


def test_dissolved_bodies_pay_the_viper_and_alerts_pay_the_noisemaker():
    env = make_env({"viper_ability": 2.0, "noisemaker_alert": 3.0, "ability_used": 0.5}, n=7, imps=1)
    imp, c = ids(env, "impostor")[0], ids(env, "crew")

    def roles(s, p):
        p[imp]["role_type"], p[c[0]]["role_type"] = "Viper", "Noisemaker"
    transition(env, roles)

    def facts(s, p):
        s["dissolves"] = [{"viper": int(imp[-1]), "victim": int(c[1][-1]), "tick": 1, "time": 1.0}]
        s["noisemaker_alerts"] = [{"noisemaker": int(c[0][-1]), "tick": 1, "time": 1.0}]
    terms, _, issues = transition(env, facts)
    assert issues == []
    assert terms[imp] == {"viper_ability": 2.0, "ability_used": 0.5}
    assert terms[c[0]] == {"noisemaker_alert": 3.0}   # dying is not an ability use
    assert terms[c[1]] == {}
    terms, _, _ = transition(env, lambda s, p: None)   # the same entries in the next state: paid once
    assert all(t == {} for t in terms.values())
    env.close()


def test_a_mod_without_the_role_facts_cannot_pay_their_terms():
    env = make_env({"spirit_message": 1.0})
    env._mod_info = dict(env._mod_info, features=[f for f in env._mod_info["features"] if f != "role_facts"])
    with pytest.raises(RuntimeError, match="role_facts"):
        env._check_mod_features()
    env.close()


def test_the_toy_game_records_interrogations_and_spirit_messages():
    from amongus_rl.fake_mod import ToyGame

    g = ToyGame()
    g.reset(0, {"num_players": 5, "num_impostors": 1})
    det, sg, near = g.players[1], g.players[2], g.players[3]
    det["role_type"], sg["role_type"] = "Detective", "SpiritGuide"
    det["pos"], near["pos"] = [5.0, 5.0], [5.2, 5.0]
    g._button(det, "ability2")
    assert g.interrogations and g.interrogations[-1]["detective"] == 1 and g.interrogations[-1]["suspect"] == 3
    sg["pos"] = [5.1, 5.1]
    g._send_spirit(sg, [0, 1])
    assert g.spirit_messages and g.spirit_messages[-1]["sender"] == 2


def test_the_toy_viper_body_dissolves_and_the_toy_noisemaker_alerts():
    from amongus_rl.fake_mod import VIPER_DISSOLVE_STEPS, ToyGame

    g = ToyGame()
    g.reset(0, {"num_players": 5, "num_impostors": 1})
    imp = next(p for p in g.players if p["role"] == "impostor")
    crew = [p for p in g.players if p["role"] == "crew"]
    imp["role_type"], crew[0]["role_type"] = "Viper", "Noisemaker"
    for q in g.players:
        q["pos"] = [1.0 + 3.0 * g.players.index(q), 1.0]
    imp["pos"] = crew[0]["pos"] = [10.0, 10.0]
    g._button(imp, "kill")
    assert not crew[0]["alive"] and g.noisemaker_alerts[-1]["noisemaker"] == int(crew[0]["id"][-1])
    assert len(g.bodies) == 1 and g.dissolves == []
    g.tick += VIPER_DISSOLVE_STEPS - 1
    g._dissolve_bodies()
    assert len(g.bodies) == 1
    g.tick += 1
    g._dissolve_bodies()
    assert g.bodies == [] and g.dissolves == [{"viper": int(imp["id"][-1]), "victim": int(crew[0]["id"][-1]), "tick": g.tick, "time": round(g.game_time, 3)}]


def test_the_toy_judge_overrules_once_per_meeting():
    from amongus_rl.fake_mod import ToyGame

    g = ToyGame()
    g.reset(0, {"num_players": 5, "num_impostors": 1, "toy_meetings": True})
    judge = next(p for p in g.players if p["role"] == "crew")
    judge["role_type"] = "Judge"
    g.meeting = {"active": True, "reporter": 0, "body": 2, "votes": {}, "ticks": 0, "results": None}
    assert g._can(judge)["ability"]
    g._apply_meeting(judge, {"buttons": ["ability"], "target": "player_3"})
    assert judge["overruled"] and not g._can(judge)["ability"]


def test_guardian_protect_is_credited_to_the_guardian_angel():
    env = make_env({"guardian_protect": 1.0}, n=7, imps=1)
    c = ids(env, "crew")

    def one(s, p):
        p[c[0]].update(role_type="GuardianAngel", alive=False)
    transition(env, one)
    terms, _, issues = transition(env, lambda s, p: p[c[3]].update(protected_by_guardian=True))
    assert issues == [] and terms[c[0]] == {"guardian_protect": 1.0}

    def two(s, p):   # a second Guardian Angel: the one whose cooldown restarted gets it
        p[c[3]]["protected_by_guardian"] = False
        p[c[1]].update(role_type="GuardianAngel", alive=False)
    transition(env, two)

    def protect(s, p):
        p[c[4]]["protected_by_guardian"] = True
        p[c[1]]["cooldowns"] = dict(p[c[1]]["cooldowns"], ability=30.0)
    terms, _, _ = transition(env, protect)
    assert terms[c[1]] == {"guardian_protect": 1.0} and terms[c[0]] == {}
    env.close()


def test_guardian_protect_on_the_toy_game():
    env = make_env({"guardian_protect": 1.0}, n=5, imps=1, assist={"level": "assisted"})
    game = env._server.game
    ga = next(p for p in game.players if p["role"] == "crew")
    target = next(p for p in game.players if p["role"] == "crew" and p is not ga)
    env._server.game.admin({"op": "set_roles", "roles": {ga["id"]: "GuardianAngel"}})
    ga["alive"] = False
    env._state = env._carry_over(env._state, game.state())
    acts = {a: env.actions.noop() for a in env.agents}
    acts[ga["id"]] = act(env, buttons=["ability"], target=vote_for(env, target["id"]))
    _, rew, *_ = env.step(acts)
    assert rew[ga["id"]] == 1.0 and env._state["players"][int(target["id"][-1])]["protected_by_guardian"]
    env.close()


# ---------------------------------------------------------------- the mod's hidden facts: who killed, the reported body, who sabotaged, who protected
def test_own_kill_and_sabotage_kill_go_to_the_killer_now():
    env = make_env({"own_kill": 1.0, "sabotage_kill": 2.0}, n=7, imps=2)
    i1, i2 = ids(env, "impostor")
    c = ids(env, "crew")

    def kill(s, p):
        p[c[0]]["alive"] = False
        s["kills"] = [{"killer": int(i1[-1]), "victim": int(c[0][-1]), "tick": s["tick"], "time": 1.0}]
    terms, _, issues = transition(env, kill)
    assert issues == [] and terms[i1] == {"own_kill": 1.0} and terms[i2] == {}
    terms, _, _ = transition(env, lambda s, p: None)                      # the same kill in the next state is not new
    assert all(t == {} for t in terms.values())

    def under_sabotage(s, p):
        p[c[1]]["alive"] = False
        s["sabotage_info"] = dict(s["sabotage_info"], active=True, kind="lights")
        s["kills"] = s["kills"] + [{"killer": int(i2[-1]), "victim": int(c[1][-1]), "tick": s["tick"], "time": 2.0}]
    terms, _, issues = transition(env, under_sabotage)
    assert issues == [] and terms[i2] == {"own_kill": 1.0, "sabotage_kill": 2.0} and terms[i1] == {}
    env.close()


def test_guardian_save_goes_to_the_guardian_angel_named_by_the_game():
    env = make_env({"guardian_save": 1.0, "guardian_protect": 0.5}, n=7, imps=1)
    imp = ids(env, "impostor")[0]
    c = ids(env, "crew")

    def angels(s, p):
        for g in (c[0], c[1]):
            p[g].update(role_type="GuardianAngel", alive=False)
    transition(env, angels)
    # two Guardian Angels protect at once and no cooldown tells them apart: `protected_by` says who protected whom
    terms, _, issues = transition(env, lambda s, p: (p[c[2]].update(protected_by_guardian=True, protected_by=int(c[1][-1])),
                                                     p[c[3]].update(protected_by_guardian=True, protected_by=int(c[0][-1]))))
    assert issues == [] and terms[c[0]] == {"guardian_protect": 0.5} and terms[c[1]] == {"guardian_protect": 0.5}

    def blocked(s, p):
        s["failed_kills"] = [{"killer": int(imp[-1]), "victim": int(c[2][-1]), "protected_by": int(c[1][-1]), "tick": s["tick"], "time": 1.0}]
    terms, detail, issues = transition(env, blocked)
    # deferred: we could not confirm the game tells the angel at once, so it is paid at the episode's end (the no-leak rule's safe side)
    assert issues == [] and terms[c[1]] == {} and detail[c[1]]["deferred"] == {"guardian_save": 1.0} and terms[c[0]] == {} and terms[imp] == {}
    env.close()


@pytest.mark.parametrize("body, term", [(2, "body_reported"), (-1, "emergency_called")])
def test_a_meeting_call_pays_its_caller(body, term):
    env = make_env({"body_reported": 1.0, "emergency_called": 2.0}, n=5)
    c = ids(env, "crew")
    victim = f"player_{body}" if body >= 0 else None
    if victim:
        transition(env, lambda s, p: p[victim].update(alive=False))
    caller = next(a for a in c if a != victim)

    def call(s, p):
        s["phase"] = "meeting"
        s["meeting"] = {"active": True, "state": "Discussion", "reporter": int(caller[-1]), "body": body, "anonymous": False, "players": [], "results": None}
    terms, _, issues = transition(env, call)
    assert issues == [] and terms[caller] == {term: {"body_reported": 1.0, "emergency_called": 2.0}[term]}
    assert all(t == {} for a, t in terms.items() if a != caller)
    terms, _, _ = transition(env, lambda s, p: None)                      # the same meeting: paid once
    assert all(t == {} for t in terms.values())
    env.close()


def test_a_sabotage_is_paid_to_whoever_started_it_when_the_game_says_who():
    env = make_env({"sabotage_started": 1.0}, n=7, imps=2)
    i1, i2 = ids(env, "impostor")
    terms, _, issues = transition(env, lambda s, p: s.update(sabotage_info=dict(s["sabotage_info"], active=True, kind="comms", by=int(i2[-1]))))
    assert issues == [] and terms[i2] == {"sabotage_started": 1.0} and terms[i1] == {}
    env.close()


def test_confirm_ejects_in_the_room_options_pays_the_ejection_now():
    env = make_env({"ejected_impostor": 1.0}, n=5)
    imp, c = ids(env, "impostor")[0], ids(env, "crew")

    def eject(s, p):
        p[imp]["alive"] = False
        s["room_options"] = {"task_bar_mode": "MeetingOnly", "confirm_ejects": True}
        s["meeting"] = {"active": False, "state": "Proceeding", "reporter": int(c[0][-1]), "body": -1, "anonymous": True, "players": [],
                        "results": {"votes": [], "skips": 0, "voters": None, "tie": False, "exiled": int(imp[-1]), "exiled_was_impostor": True}}
    terms, detail, issues = transition(env, eject)
    assert issues == [] and all(terms[a] == {"ejected_impostor": 1.0} and detail[a]["deferred"] == {} for a in c)
    env.close()


def test_the_hidden_facts_never_reach_an_observation():
    env = make_env({}, n=5)
    imp, c = ids(env, "impostor")[0], ids(env, "crew")
    base = {a: env._observe(a) for a in env.agents}
    s = env._state
    s["kills"] = [{"killer": int(imp[-1]), "victim": int(c[0][-1]), "tick": 1, "time": 1.0}]
    s["failed_kills"] = [{"killer": int(imp[-1]), "victim": int(c[1][-1]), "protected_by": int(c[2][-1]), "tick": 1, "time": 1.0}]
    s["sabotage_info"] = dict(s["sabotage_info"], by=int(imp[-1]))
    s["room_options"] = {"task_bar_mode": "Normal", "confirm_ejects": True}
    s["interrogations"] = [{"detective": int(c[0][-1]), "suspect": int(imp[-1]), "tick": 1, "time": 1.0}]
    s["spirit_messages"] = [{"sender": int(c[1][-1]), "target": int(c[2][-1]), "tick": 1, "time": 1.0}]
    s["dissolves"] = [{"viper": int(imp[-1]), "victim": int(c[0][-1]), "tick": 1, "time": 1.0}]
    s["noisemaker_alerts"] = [{"noisemaker": int(c[0][-1]), "tick": 1, "time": 1.0}]
    for p in s["players"]:
        p["protected_by"] = int(c[2][-1])
        p["overruled"] = True
    after = {a: env._observe(a) for a in env.agents}
    for a in env.agents:
        for k in base[a]:
            if k == "action_mask":
                continue
            assert (base[a][k] == after[a][k]).all(), (a, k)
    env.close()


def test_debug_flags_facts_that_disagree_with_the_state():
    env = make_env({}, n=5)
    imp, c = ids(env, "impostor")[0], ids(env, "crew")
    prev = copy.deepcopy(env._state)
    state = copy.deepcopy(prev)
    state["kills"] = [{"killer": int(c[1][-1]), "victim": int(c[0][-1]), "tick": 1, "time": 1.0}]   # a crewmate "killed" and the victim is alive
    state["meeting"] = {"active": True, "state": "Discussion", "reporter": int(c[1][-1]), "body": int(imp[-1]), "anonymous": False, "players": [], "results": None}
    found = codes(env._validator.check_transition(prev, state))
    assert {"state.kills", "state.meeting.body"} <= found
    env.close()


def test_the_toy_game_reports_kills_bodies_and_blocked_kills():
    weights = {"own_kill": 1.0, "body_reported": 2.0, "guardian_save": 4.0}
    env = amongus_v1.parallel_env(num_players=7, num_impostors=1, intermediate_rewards=weights, debug=True, max_cycles=30,
                                  assist={"level": "assisted"}, mod_config={"toy_meetings": True})
    env.reset(seed=0)
    game = env._server.game
    imp = next(p for p in game.players if p["role"] == "impostor")
    crew = [p for p in game.players if p["role"] == "crew"]
    ga, guarded, victim, reporter = crew[0], crew[1], crew[2], crew[3]
    game.admin({"op": "set_roles", "roles": {ga["id"]: "GuardianAngel"}})
    ga["alive"] = False
    spread([imp, guarded, ga, victim, reporter] + crew[4:], [(2.0, 2.0), (2.0, 2.0), (2.5, 2.0), (18.0, 18.0), (18.0, 17.0), (10.0, 18.0), (12.0, 18.0)])
    env._state = env._carry_over(env._state, game.state())
    acts = {a: env.actions.noop() for a in env.agents}
    acts[ga["id"]] = act(env, buttons=["ability"], target=vote_for(env, guarded["id"]))
    env.step(acts)
    _, rew, *_ , infos = env.step({a: (act(env, buttons=["kill"]) if a == imp["id"] else env.actions.noop()) for a in env.agents})
    assert guarded["alive"] and rew[ga["id"]] == 0.0 and env._state["failed_kills"][0]["protected_by"] == int(ga["id"][-1])   # guardian_save is deferred
    imp["pos"] = list(victim["pos"])
    _, rew, *_ = env.step({a: (act(env, buttons=["kill"]) if a == imp["id"] else env.actions.noop()) for a in env.agents})
    assert not victim["alive"] and rew[imp["id"]] == 1.0 and env._state["kills"][-1]["victim"] == int(victim["id"][-1])
    _, rew, *_ = env.step({a: (act(env, buttons=["report"]) if a == reporter["id"] else env.actions.noop()) for a in env.agents})
    assert env._state["meeting"]["body"] == int(victim["id"][-1]) and rew[reporter["id"]] == 2.0
    assert env.debug_report()["ok"], env.debug_report()
    env.close()


# ---------------------------------------------------------------- chat
def test_chat_in_a_meeting_and_accusations():
    env = make_env({"chat_sent": 0.1, "accused_impostor": 1.0})
    imp = ids(env, "impostor")[0]
    c = ids(env, "crew")
    imp_name = env.player_names[env.possible_agents.index(imp)]
    crew_name = env.player_names[env.possible_agents.index(c[2])]

    def talk(s, p):
        s["phase"] = "meeting"
        s["chat"] = [{"from": c[0], "text": f"it was {imp_name.lower()}!", "tick": 1, "dead": False},
                     {"from": c[1], "text": f"{crew_name} is sus", "tick": 1, "dead": False},
                     {"from": imp, "text": f"{crew_name} vented", "tick": 1, "dead": False}]
    terms, detail, issues = transition(env, talk)
    assert issues == []
    assert terms[c[0]] == {"chat_sent": 0.1} and detail[c[0]]["deferred"] == {"accused_impostor": 1.0}   # hidden roles: deferred
    assert terms[c[1]] == {"chat_sent": 0.1} and detail[c[1]]["deferred"] == {}
    assert terms[imp] == {"chat_sent": 0.1}

    def outside(s, p):
        s["phase"] = "playing"
        s["chat"] = s["chat"] + [{"from": c[0], "text": "hi", "tick": 2, "dead": False}]
    transition(env, lambda s, p: s.update(phase="playing"))
    terms, _, _ = transition(env, outside)              # not in a meeting: nothing
    assert terms[c[0]] == {}
    terms, _, _ = transition(env, lambda s, p: None, final=True)
    assert terms[c[0]] == {"accused_impostor": 1.0}
    env.close()


# ---------------------------------------------------------------- outcome breakdown
@pytest.mark.parametrize("reason, term, winner", [("CrewmatesByTask", "win_by_tasks", "crew"), ("CrewmatesByVote", "win_by_votes", "crew"),
                                                  ("ImpostorsByKill", "win_by_kills", "impostor"), ("ImpostorsBySabotage", "win_by_sabotage", "impostor")])
def test_the_win_is_split_by_the_games_end_reason(reason, term, winner):
    env = make_env({k: 1.0 for k in ("win_by_tasks", "win_by_votes", "win_by_kills", "win_by_sabotage")})
    terms, _, issues = transition(env, lambda s, p: s.update(phase="ended", winner=winner, end_reason=reason))
    assert issues == []
    for pid, t in terms.items():
        role = next(p["role"] for p in env._state["players"] if p["id"] == pid)
        assert t == ({"outcome": 1.0, term: 1.0} if role == winner else {"outcome": -1.0})
    env.close()


def test_the_toy_game_reports_the_end_reason():
    env = make_env({"win_by_tasks": 1.0}, n=4)
    game = env._server.game
    for p in game.players:
        p["tasks_done"] = p["tasks_total"] - (1 if p["role"] == "crew" else 0)
    crew = next(p for p in game.players if p["role"] == "crew" and p["tasks_total"])
    for p in game.players:
        if p["role"] == "crew" and p is not crew:
            p["tasks_done"] = p["tasks_total"]
    crew["pos"] = list(game.task_pos[-1])
    env._state = env._carry_over(env._state, game.state())
    _, rew, term, _, _ = env.step({a: (act(env, buttons=["use"]) if a == crew["id"] else env.actions.noop()) for a in env.agents})
    assert all(term.values()) and env._state["end_reason"] == "CrewmatesByTask"
    assert rew[crew["id"]] == 2.0   # +1 outcome, +1 win_by_tasks
    env.close()


# ---------------------------------------------------------------- meetings on the toy game
MEETING_TERMS = {"vote_correct": 1.0, "vote_wrong": -1.0, "vote_skip": 0.2, "ejected_impostor": 2.0, "ejected_crewmate": 3.0, "self_ejected": -5.0,
                 "undetected": 0.7, "kill": 0.1}


def meeting_match(eject, n=7, imps=2, skip=lambda w: (), **room):
    """A toy match: impostor i1 kills crewmate c0 out of i2's sight, c1 reports, every living player votes for `eject(players)` (or skips if in `skip(players)`)."""
    env = amongus_v1.parallel_env(num_players=n, num_impostors=imps, intermediate_rewards=MEETING_TERMS, debug=True, max_cycles=12,
                                  mod_config={"toy_meetings": True, **room})
    env.reset(seed=0)
    game = env._server.game
    imp = [p for p in game.players if p["role"] == "impostor"]
    crew = [p for p in game.players if p["role"] == "crew"]
    spread([imp[0], crew[0], imp[1]] + crew[1:], [(2.0, 2.0), (2.0, 2.0), (18.0, 18.0), (18.0, 2.0), (2.0, 18.0), (10.0, 18.0), (12.0, 18.0)])
    env._state = env._carry_over(env._state, game.state())
    seen = [env.step({a: (act(env, buttons=["kill"]) if a == imp[0]["id"] else env.actions.noop()) for a in env.agents})]
    crew[1]["pos"] = list(crew[0]["pos"])
    seen.append(env.step({a: (act(env, buttons=["report"]) if a == crew[1]["id"] else env.actions.noop()) for a in env.agents}))
    assert env._state["phase"] == "meeting"
    who = {"imp": [p["id"] for p in imp], "crew": [p["id"] for p in crew]}
    target, skippers = eject(who), skip(who)
    votes = {a: act(env, target=(env.actions.n_target - 1 if a in skippers else vote_for(env, target))) for a in env.agents}
    seen.append(env.step(votes))
    res = env._state["meeting"]["results"]
    assert res is not None and env._state["phase"] in ("playing", "ended")
    while env.agents:
        seen.append(env.step({a: env.actions.noop() for a in env.agents}))
    return env, seen, who, res


def test_a_crew_vote_for_an_impostor_is_paid_only_at_the_end():
    env, seen, who, res = meeting_match(lambda w: w["imp"][0])
    i1, i2 = who["imp"]
    voter = who["crew"][2]
    _, rew, _, _, infos = seen[2]                     # the result step
    dbg = infos[voter]["debug"]
    assert res["exiled"] == int(i1[-1]) and res["exiled_was_impostor"] is None
    assert dbg["reward_deferred"] == {"vote_correct": 1.0, "ejected_impostor": 2.0} and "vote_correct" not in dbg["reward_terms"]
    assert rew[voter] == 0.0
    assert infos[i1]["debug"]["reward_terms"] == {"self_ejected": -5.0, "kill": 0.1}   # its own ejection; its death is public
    assert infos[i2]["debug"]["reward_terms"] == {"undetected": 0.7, "kill": 0.1} and rew[i2] == pytest.approx(0.8)
    assert infos[i2]["debug"]["reward_deferred"] == {}
    for _, _, _, _, inf in seen[3:-1]:                # nothing hidden paid before the end
        assert not any(k in inf[voter]["debug"]["reward_terms"] for k in ("vote_correct", "ejected_impostor"))
    _, rew, term, trunc, infos = seen[-1]
    assert all(trunc.values()) and not any(term.values())
    assert infos[voter]["debug"]["reward_released"] == {"vote_correct": 1.0, "ejected_impostor": 2.0} and rew[voter] == 3.0
    assert infos[i2]["debug"]["reward_released"] == {"kill": 0.1}    # i2 did not see the first kill: paid at the end
    assert env.debug_report()["ok"], env.debug_report()
    env.close()


def test_confirm_ejects_pays_the_ejected_impostor_now():
    env, seen, who, res = meeting_match(lambda w: w["imp"][0], confirm_ejects=True)
    voter = who["crew"][2]
    assert res["exiled_was_impostor"] is True
    dbg = seen[2][4][voter]["debug"]
    assert dbg["reward_terms"] == {"ejected_impostor": 2.0} and dbg["reward_deferred"] == {"vote_correct": 1.0}
    assert env.debug_report()["ok"]
    env.close()


def test_ejecting_a_crewmate_and_skipping():
    env, seen, who, res = meeting_match(lambda w: w["crew"][2], skip=lambda w: (w["crew"][3],))
    skipper = who["crew"][3]
    i1, i2 = who["imp"]
    ejected, voter = who["crew"][2], who["crew"][4]
    _, _, _, _, infos = seen[2]
    assert res["exiled"] == int(ejected[-1])
    assert infos[i1]["debug"]["reward_terms"] == {"ejected_crewmate": 3.0, "undetected": 0.7, "kill": 0.1}   # impostors know their teammates; an ejection is public
    assert infos[ejected]["debug"]["reward_terms"] == {"self_ejected": -5.0}
    assert infos[skipper]["debug"]["reward_terms"] == {"vote_skip": 0.2}
    assert infos[voter]["debug"]["reward_deferred"] == {"vote_wrong": -1.0}
    assert env.debug_report()["ok"]
    env.close()


def test_anonymous_votes_pay_no_vote_term():
    env, seen, who, res = meeting_match(lambda w: w["imp"][0], anonymous_votes=True)
    assert res["voters"] is None
    voter = who["crew"][2]
    assert "vote_correct" not in seen[2][4][voter]["debug"]["reward_deferred"]
    assert seen[-1][4][voter]["debug"]["reward_released"] == {"ejected_impostor": 2.0}
    env.close()


# ---------------------------------------------------------------- debug mode
def test_debug_catches_a_hidden_term_paid_early():
    env = make_env({"vote_correct": 1.0, "task_done": W}, n=5)
    real = env._reward_tracker.step

    def leaky(prev, state, final):
        out = real(prev, state, final)
        for part in out.values():
            part["now"] = {k: part["now"].get(k, 0.0) + part["deferred"].get(k, 0.0) for k in set(part["now"]) | set(part["deferred"])}
            part["deferred"] = {}
        return out

    env._reward_tracker.step = leaky
    a = ids(env, "crew")[0]
    _, _, issues = transition(env, lambda s, p: p[a].update(tasks_done=1))
    assert "reward.deferred.early" in codes(issues)
    env.close()


def test_debug_catches_a_release_that_does_not_match_what_was_held():
    env = make_env({"task_done": W}, n=5)
    a, b = ids(env, "crew")[:2]
    transition(env, lambda s, p: p[a].update(tasks_done=1))
    env._reward_tracker.pending[b] = {}                       # the held amount is lost
    _, _, issues = transition(env, lambda s, p: None, final=True)
    assert "reward.deferred.release" in codes(issues)
    env.close()


def test_debug_catches_an_always_hidden_term_paid_now():
    env = make_env({k: 1.0 for k in ALWAYS_DEFERRED})
    a = ids(env, "crew")[0]
    real = env._reward_tracker.step
    env._reward_tracker.step = lambda prev, state, final: {k: dict(v, now={"vote_correct": 1.0} if k == a else {}) for k, v in real(prev, state, final).items()}
    _, _, issues = transition(env, lambda s, p: None)
    assert "reward.deferred.early" in codes(issues)
    env.close()


def test_every_term_on_a_toy_match_runs_clean_under_debug():
    from amongus_rl.bots import RuleBot

    env = amongus_v1.parallel_env(num_players=6, num_impostors=2, max_cycles=300, debug=True, intermediate_rewards={k: 0.1 for k in TERMS},
                                  mod_config={"toy_meetings": True})
    for ep in range(2):
        obs, _ = env.reset(seed=ep)
        bots = {a: RuleBot(env.layout, seed=i) for i, a in enumerate(env.possible_agents)}
        while env.agents:
            obs, rew, _, _, infos = env.step({a: bots[a].act(obs[a]) for a in env.agents})
            for a, r in rew.items():
                assert r == pytest.approx(sum(infos[a]["debug"]["reward_terms"].values()))
        assert all(not v for v in env._reward_tracker.pending.values())
    rep = env.debug_report()
    assert rep["ok"], rep
    env.close()


def test_a_mod_without_the_reward_facts_cannot_pay_the_terms_that_need_them():
    env = make_env({"own_kill": 1.0})
    env._mod_info = dict(env._mod_info, features=[f for f in env._mod_info["features"] if f != "reward_facts"])
    with pytest.raises(RuntimeError, match="reward_facts"):
        env._check_mod_features()
    env.close()
