"""Public bots API: decoded perception, action builder, levels, registry and the SmartBot (meeting, chat, memory)."""

from dataclasses import replace

import pytest

from amongus_rl import amongus_v1, protocol
from amongus_rl.botapi import BOT_REGISTRY, LEVELS, Act, BotAI, Perceiver, SmartBot, make_bot, register_bot
from amongus_rl.bots import RandomBot


def make_env(n=4, **kw):
    env = amongus_v1.parallel_env(num_players=n, max_cycles=300, **kw)
    env.reset(seed=0)
    return env


def meeting_state(env, state="NotVoted", results=None, anonymous=False, reporter=-1):
    env._state["phase"] = "meeting"
    env._state["meeting"] = {"active": True, "state": state, "reporter": reporter, "anonymous": anonymous,
                             "players": [{"id": i, "dead": False, "voted": False} for i in range(env.num_players)], "results": results}
    for p in env._state["players"]:
        p["can"].update(targets=[q["id"] for q in env._state["players"] if q["alive"]], skip=True, chat=True)


def test_perceiver_decodes_meeting_sabotage_tasks_and_cooldowns():
    env = make_env()
    meeting_state(env, "Results", reporter=2, results={"votes": [{"target": 1, "n": 2}], "skips": 1, "voters": [{"voter": 0, "target": 1}, {"voter": 2, "target": -1}], "tie": False,
                                                       "exiled": 1, "exiled_was_impostor": False})
    env._state["sabotage_info"] = {"active": True, "kind": "oxygen", "countdown": 20.0, "timer": 0.0, "doors_closed": [2]}
    env._state["players"][0]["role"] = "impostor"   # the closed doors: in a meeting only an impostor still knows them
    env._state["players"][0]["cooldowns"] = {"kill": 10.0, "ability": 0.0, "ability2": 0.0, "sabotage": 0.0}
    env._tasks_cache = (env._state["tick"], tuple(int(p["tasks_done"]) for p in env._state["players"]), [
        {"player": "player_0", "id": 1, "type": "SwipeCard", "room": "Admin", "step": 0, "max_step": 1}])
    obs = env._observe("player_0")
    p = Perceiver(env.layout, env.map_size)(obs, {"chat": [{"from": "player_1", "text": "oi"}]}, step=1, index=0)
    m = p.meeting
    assert m.active and m.state == "results" and m.reporter == 2 and m.ejected == 1 and m.votes[1] == 2 and m.skips == 1 and m.impostor_known and not m.ejected_impostor
    assert m.who_voted[0, 1] == 1 and m.who_voted[2, 4] == 1
    assert p.sabotage["kind"] == "oxygen" and p.sabotage["doors_closed"] == [2] and p.sabotage["active"]
    assert [(t.type, t.room, t.done) for t in p.tasks] == [("SwipeCard", "Admin", False)] and len(p.pending_tasks) == 1
    assert p.cooldowns["kill"] == 1.0 and p.cooldowns["ability"] == 0.0 and p.chat[0]["text"] == "oi" and p.phase == "meeting"
    assert len(p.others) == 3 and [o.index for o in p.others] == [1, 2, 3]
    p2 = Perceiver(env.layout, env.map_size)(env._observe("player_2"), None, step=1, index=2)
    assert [o.index for o in p2.others] == [0, 1, 3]  # the slots skip the player itself
    env.close()


def test_act_builder_builds_valid_actions():
    spec = amongus_v1.parallel_env(num_players=4).actions
    a = Act(spec).move(3).press("use", "report").say("oi").vote(2).sabotage("lights").vent_to("left").images(5, 7).click(0.25, 0.75).build()
    assert a["move"] == 3 and a["buttons"][protocol.BUTTONS.index("use")] == 1 and a["buttons"][protocol.BUTTONS.index("report")] == 1
    assert a["target"] == 3 and Act(spec).vote(None).build()["target"] == spec.n_target - 1
    assert a["chat"] == "oi" and a["sabotage"] == protocol.SABOTAGES.index("lights") and a["vent_to"] == protocol.VENT_TO.index("left") and a["images"].tolist() == [6, 8, 0]
    assert a["mouse"]["event"] == protocol.MOUSE_EVENTS.index("click") and list(a["mouse"]["pos"]) == [0.25, 0.75]
    assert spec.space().contains(a) and spec.to_wire(a, [f"player_{i}" for i in range(4)])["images"] == [5, 7]


def test_registry_and_make_bot_with_levels():
    env = make_env()
    assert {"random", "rule", "task", "smart"} <= set(BOT_REGISTRY) and BOT_REGISTRY["task"].league == "privileged" and BOT_REGISTRY["smart"].league == "observation"
    b = make_bot("smart:hard", env.layout, seed=1, index=2)
    assert isinstance(b, SmartBot) and b.skill is LEVELS["hard"] and b.index == 2
    assert isinstance(make_bot("random", env.layout, seed=1), RandomBot)
    with pytest.raises(KeyError):
        make_bot("naoexiste", env.layout)
    with pytest.raises(ValueError):
        register_bot("x", RandomBot, league="other")
    # a user bot
    class Idle(BotAI):
        def on_step(self, p):
            return Act(self.spec)
    register_bot("idle", Idle, description="does nothing")
    assert make_bot("idle:easy", env.layout).skill is LEVELS["easy"]
    assert list(LEVELS) == ["beginner", "easy", "medium", "hard", "expert"] and LEVELS["beginner"].reaction > LEVELS["expert"].reaction and LEVELS["beginner"].error_rate > LEVELS["expert"].error_rate
    env.close()


def test_skill_reaction_delay_holds_the_movement_between_decisions():
    env = make_env()

    class Walker(BotAI):
        def on_step(self, p):
            return Act(self.spec).move(1 + self._step % 8)   # tries to change direction at every step

    slow = Walker(env.layout, seed=0, skill="beginner")
    fast = Walker(env.layout, seed=0, skill="expert")
    obs = env._observe("player_0")
    env._state["phase"] = "playing"
    obs = env._observe("player_0")
    slow_moves = [slow.act(obs)["move"] for _ in range(24)]
    fast_moves = [fast.act(obs)["move"] for _ in range(24)]
    assert len(set(fast_moves)) > len(set(slow_moves)) or len(set(fast_moves)) == 8                   # reacts at every step
    assert sum(1 for a, b in zip(slow_moves, slow_moves[1:]) if a == b) >= 10                          # o iniciante repete o movimento
    env.close()


def test_smartbot_votes_the_player_seen_near_a_death_and_skips_without_evidence():
    env = make_env(5)
    p0 = env._state["players"]
    for p in p0:
        p["alive"], p["role"] = True, "crew"
    p0[0]["pos"], p0[1]["pos"], p0[2]["pos"], p0[3]["pos"], p0[4]["pos"] = [10, 10], [11, 10], [12, 10.5], [3, 3], [17, 17]
    bot = SmartBot(env.layout, seed=0, skill="expert", index=0)
    bot.bind(map_size=env.map_size)
    env._state["phase"] = "playing"
    bot.act(env._observe("player_0"))                    # sees player_1 and player_2 alive
    p0[1]["alive"] = False                               # player_1 dies in plain sight, with player_2 next to it: a body appears where it was
    env._state["body_positions"] = [[11.0, 10.0]]
    bot.act(env._observe("player_0"))
    assert bot.memory.suspicion.get(2, 0) >= 3.0 and bot.memory.deaths[0][0] == 1
    meeting_state(env, "NotVoted")
    act = bot.act(env._observe("player_0"), {"chat": []})
    assert act["target"] == 3                            # votes for player_2 (index 2 -> target 3)
    # no evidence: skips
    blank = SmartBot(env.layout, seed=0, skill="expert", index=0)
    blank.bind(map_size=env.map_size)
    meeting_state(env, "NotVoted")
    assert blank.act(env._observe("player_0"))["target"] == env.actions.n_target - 1
    env.close()


def test_smartbot_chat_accusations_raise_suspicion_in_proportion_to_gullibility():
    env = make_env()
    easy, hard = SmartBot(env.layout, seed=0, skill="beginner", index=0), SmartBot(env.layout, seed=0, skill="expert", index=0)
    meeting_state(env, "Discussion")
    for b in (easy, hard):
        b.bind(map_size=env.map_size)
        b.act(env._observe("player_0"), {"chat": [{"from": "player_1", "text": "saw player_3 near the body"}, {"from": "player_0", "text": "sus player_2"}]})
    assert easy.memory.suspicion.get(3) == LEVELS["beginner"].gullible and hard.memory.suspicion.get(3) == LEVELS["expert"].gullible
    assert LEVELS["beginner"].gullible > LEVELS["expert"].gullible
    assert 2 not in easy.memory.suspicion                # what the bot itself said does not count
    env.close()


def _chat_of(bot, env, chat=None):
    act = bot.act(env._observe("player_0"), {"chat": chat or []})
    return str(act.get("chat") or "")


def _talkative(env, seed=0, index=0, level="expert"):
    bot = SmartBot(env.layout, seed=seed, skill=replace(LEVELS[level], talk=1.0), index=index)   # always speaks in the meeting
    bot.bind(map_size=env.map_size)
    return bot


def test_smartbot_does_not_claim_a_sighting_it_never_had():
    """Whoever reported the body gets a small suspicion weight from everyone, but nobody may say they SAW them near the body because of it."""
    env = make_env(5)
    for p in env._state["players"]:
        p["alive"], p["role"] = True, "crew"
    env._state["phase"] = "playing"
    for seed in range(20):
        bot = _talkative(env, seed)
        meeting_state(env, "NotVoted", reporter=2)               # player_2 reported; this bot was nowhere near
        text = _chat_of(bot, env)
        assert bot.memory.suspicion.get(2, 0.0) > 0 and 2 not in bot.memory.seen_near
        assert "saw" not in text and "near the body" not in text, text
    env.close()


def test_smartbot_says_it_saw_someone_only_after_really_seeing_them_near_a_death():
    env = make_env(5)
    pl = env._state["players"]
    for p in pl:
        p["alive"], p["role"] = True, "crew"
    pl[0]["pos"], pl[1]["pos"], pl[2]["pos"], pl[3]["pos"], pl[4]["pos"] = [10, 10], [11, 10], [12, 10.5], [3, 3], [17, 17]
    bot = _talkative(env)
    env._state["phase"] = "playing"
    bot.act(env._observe("player_0"))                           # sees player_1 and player_2 alive
    pl[1]["alive"] = False                                      # player_1 dies in plain sight, with player_2 next to it: a body appears where it was and the ghost is not drawn
    env._state["body_positions"] = [[11.0, 10.0]]
    bot.act(env._observe("player_0"))
    assert bot.memory.seen_near == {2} and [d[0] for d in bot.memory.deaths] == [1]
    meeting_state(env, "NotVoted")
    assert _chat_of(bot, env) == "saw player_2 near the body"
    env.close()


def test_a_dead_player_at_the_meeting_table_is_not_a_death_the_bot_saw():
    """In a meeting everybody (the dead too) is visible around the table; that must not turn into "I saw it die next to everyone here"."""
    env = make_env(5)
    pl = env._state["players"]
    for p in pl:
        p["alive"], p["role"] = True, "crew"
    pl[0]["pos"], pl[1]["pos"], pl[2]["pos"], pl[3]["pos"], pl[4]["pos"] = [10, 10], [11, 10], [12, 10.5], [3, 3], [17, 17]
    bot = _talkative(env)
    env._state["phase"] = "playing"
    bot.act(env._observe("player_0"))                           # sees player_1 and player_2 alive
    pl[1]["alive"] = False                                      # player_1 dies where the bot did not see it
    for p, xy in zip(pl, ([1, 1], [1.5, 1], [2, 1.5], [1, 2], [2, 2])):
        p["pos"] = xy                                           # the meeting puts everyone at the table
    env._state["phase"] = "meeting"
    meeting_state(env, "Discussion", reporter=3)
    text = _chat_of(bot, env)
    assert bot.memory.deaths == [] and bot.memory.seen_near == set()
    assert "saw" not in text and "near the body" not in text, text
    env.close()


def test_chat_accusations_are_read_even_when_the_game_drops_the_underscore():
    env = make_env(5)
    bot = _talkative(env)
    meeting_state(env, "Discussion")
    bot.act(env._observe("player_0"), {"chat": [{"from": "player_1", "text": "saw player3 near the body"}]})
    assert bot.memory.accused == {3}
    env.close()


def test_smartbot_repeats_what_others_said_only_as_an_opinion():
    env = make_env(5)
    for p in env._state["players"]:
        p["alive"], p["role"] = True, "crew"
    env._state["phase"] = "playing"
    bot = _talkative(env)
    meeting_state(env, "Discussion")
    text = _chat_of(bot, env, [{"from": "player_1", "text": "saw player_3 near the body"}])
    assert bot.memory.accused == {3} and 3 not in bot.memory.seen_near
    assert text == "I think player_3 is suspicious"
    env.close()


def test_smartbot_impostor_never_votes_for_a_teammate_and_talks():
    env = make_env(5)
    for p in env._state["players"]:
        p["alive"] = True
    env._state["phase"] = "playing"
    env._state["players"][0].update(role="impostor", role_type="Impostor")
    env._state["players"][1].update(role="impostor", role_type="Impostor")
    for p in env._state["players"][2:]:
        p.update(role="crew", role_type="Crewmate")
    env._state["players"][1]["pos"] = [env._state["players"][0]["pos"][0] + 1, env._state["players"][0]["pos"][1]]
    meeting_state(env, "NotVoted")
    for seed in range(30):
        bot = SmartBot(env.layout, seed=seed, skill="expert", index=0)
        bot.bind(map_size=env.map_size)
        bot.memory.suspicion[1] = 9.0                     # even high suspicion of a teammate must never turn into a vote against them
        a = bot.act(env._observe("player_0"), {"chat": []})
        assert a["target"] != 2                           # target 2 = player_1 (teammate)
    env.close()


def test_smartbots_play_full_episodes_on_the_fake_mod():
    env = amongus_v1.parallel_env(num_players=5, max_cycles=400)
    obs, infos = env.reset(seed=3)
    bots = {a: make_bot(("smart:easy", "smart:hard")[i % 2], env.layout, seed=i, index=i) for i, a in enumerate(env.possible_agents)}
    infos = {a: {} for a in env.possible_agents}
    while env.agents:
        obs, rew, term, trunc, infos = env.step({a: bots[a].act(obs[a], infos.get(a)) for a in env.agents})
        for a in env.possible_agents:
            assert env.observation_space(a).contains(obs[a])
    assert env.last_episode is not None and env.last_episode["steps"] > 0
    env.close()


def test_evaluate_runs_episodes_with_fixed_seeds_and_reports_the_league():
    from amongus_rl.evaluation import evaluate

    make = lambda: amongus_v1.parallel_env(num_players=5, max_cycles=150)  # noqa: E731
    out = evaluate(make, "smart:easy", "smart:hard", episodes=3, seed=7)
    assert len(out["records"]) == 3 and out["summary"]["episodes"] == 3 and out["league"] == "observation" and out["lineup"]["crew"] == "smart:easy"
    again = evaluate(make, "smart:easy", "smart:hard", episodes=3, seed=7)
    assert [r["winner"] for r in again["records"]] == [r["winner"] for r in out["records"]] and [r["steps"] for r in again["records"]] == [r["steps"] for r in out["records"]]  # same seed, same matches
    mixed = evaluate(make, "task", "smart:easy", episodes=1, seed=1)
    assert mixed["league"] == "privileged"                 # a privileged bot in the match changes the result's league
    forced = evaluate(make, "smart:easy", "smart:easy", episodes=1, seed=2, overrides={0: "random"})
    assert forced["lineup"]["overrides"] == {0: "random"}


def _report_scene(env, impostor: int):
    """Everyone alive and able to report (a body is in range); `impostor` is the only impostor."""
    env._state["phase"] = "playing"
    for p in env._state["players"]:
        p.update(alive=True, role="crew", role_type="Crewmate")
        p["can"]["report"] = True
    env._state["players"][impostor].update(role="impostor", role_type="Impostor")


def _taskbot(env, i):
    from amongus_rl.bots import TaskBot

    bot = TaskBot(env.layout, seed=i)
    bot.geometry, bot.tasks_fn = object(), (lambda: [])      # the navigation path, without a real map
    bot._roam = lambda pos: 0
    bot._chase_or_roam = lambda obs, pos: 0
    return bot


def _rulebot(env, i):
    from amongus_rl.bots import RuleBot

    return RuleBot(env.layout, seed=i)


def _smartbot(env, i):
    return SmartBot(env.layout, seed=i, skill="expert", index=i)


@pytest.mark.parametrize("make", [_rulebot, _taskbot, _smartbot], ids=["rule", "task", "smart"])
def test_an_impostor_bot_never_reports_but_a_crewmate_bot_does(make):
    env = make_env(4)
    _report_scene(env, impostor=0)
    report = protocol.BUTTONS.index("report")
    for i in range(4):
        obs = env._observe(f"player_{i}")
        assert obs["action_mask"]["buttons"][report], "the scene must offer `report` to everyone"
        bot = make(env, i)
        if hasattr(bot, "bind") and isinstance(bot, SmartBot):
            bot.bind(map_size=env.map_size)
        pressed = bool(bot.act(obs)["buttons"][report])
        assert pressed == (i != 0), f"player_{i}: {'impostor' if i == 0 else 'crewmate'} pressed report={pressed}"
    env.close()


# ---------------------------------------------------------------- repairing sabotages
def _repair_scene(index=0, kind="lights", skill="expert", n=4):
    """A fake match on a synthetic two-room map with the repair consoles of every sabotage; the sabotage `kind` is in progress and the bot (player `index`) is a living crewmate in the left room."""
    from test_mapgeo import make_geo

    geo = make_geo()
    geo.meta["consoles"] = [
        {"id": 0, "room": "Left", "usable_distance": 1.0, "only_from_below": False, "check_walls": False, "pos": [8.0, 7.0], "task_types": ["FixLights"]},
        {"id": 0, "room": "Left", "usable_distance": 1.0, "only_from_below": False, "check_walls": False, "pos": [8.0, 2.0], "task_types": ["ResetReactor"]},
        {"id": 1, "room": "Right", "usable_distance": 1.0, "only_from_below": False, "check_walls": False, "pos": [20.0, 7.0], "task_types": ["ResetReactor"]},
    ]
    env = make_env(n)
    for p in env._state["players"]:
        p["alive"], p["role"] = True, "crew"
    env._state["phase"] = "playing"
    env._state["players"][index]["pos"] = [3.0, 7.0]
    env._state["sabotage_info"] = {"active": True, "kind": kind, "countdown": 30.0, "timer": 0.0, "doors_closed": []}
    bot = SmartBot(env.layout, seed=0, skill=skill, index=index)
    bot.bind(geometry=geo, map_size=env.map_size)
    return env, bot


def _act(env, bot, index=0):
    return bot.act(env._observe(f"player_{index}"), {"chat": []})


def test_smartbot_walks_to_the_repair_console_of_the_sabotage_and_presses_use_there():
    env, bot = _repair_scene()
    for _ in range(LEVELS["expert"].repair_delay + 2):
        a = _act(env, bot)
    assert bot._repair_target is not None and bot._repair_target[0] == (8.0, 7.0)
    assert a["move"] != 0                                              # heading for the console (to the right of the bot)
    env._state["players"][0]["pos"] = [7.6, 7.0]                       # next to it, and the game offers `use`
    env._state["players"][0]["can"]["use"] = True
    a = _act(env, bot)
    assert a["buttons"][protocol.BUTTONS.index("use")] == 1
    env.close()


def test_smartbot_stays_at_the_console_and_does_not_close_the_repair_minigame():
    env, bot = _repair_scene()
    for _ in range(LEVELS["expert"].repair_delay + 2):
        _act(env, bot)
    env._state["players"][0]["pos"] = [7.6, 7.0]
    env._state["players"][0]["can"].update(use=False, close=True)      # the minigame is open
    a = _act(env, bot)
    assert a["move"] == 0 and a["buttons"][protocol.BUTTONS.index("close")] == 0
    env.close()


@pytest.mark.parametrize("level", list(LEVELS))
def test_every_difficulty_repairs_but_the_slower_ones_react_later(level):
    env, bot = _repair_scene(skill=level)
    delay = LEVELS[level].repair_delay
    for _ in range(delay):
        _act(env, bot)
    assert bot._repair_target is None                                  # still carrying on with its tasks
    _act(env, bot)
    assert bot._repair_target is not None
    env.close()
    assert LEVELS["beginner"].repair_delay > LEVELS["easy"].repair_delay > LEVELS["medium"].repair_delay > LEVELS["hard"].repair_delay > LEVELS["expert"].repair_delay > 0


def _reactor_scene(index=0, others=None, n=4):
    """A reactor sabotage with its two consoles equally far from the bot (a left room, bot at (3, 5), consoles at (8, 2) and (8, 8)); `others` = {player index: position} of other living crew."""
    from test_mapgeo import make_geo

    geo = make_geo()
    geo.meta["consoles"] = [{"id": 0, "room": "Left", "usable_distance": 1.0, "only_from_below": False, "check_walls": False, "pos": [8.0, 2.0], "task_types": ["ResetReactor"]},
                            {"id": 1, "room": "Left", "usable_distance": 1.0, "only_from_below": False, "check_walls": False, "pos": [8.0, 8.0], "task_types": ["ResetReactor"]}]
    env = make_env(n, vision_radius=30.0)
    for p in env._state["players"]:
        p["alive"], p["role"] = True, "crew"
        p["pos"] = [1.5, 5.0]
    env._state["phase"] = "playing"
    env._state["players"][index]["pos"] = [3.0, 5.0]
    for k, pos in (others or {}).items():
        env._state["players"][k]["pos"] = list(pos)
    env._state["sabotage_info"] = {"active": True, "kind": "reactor", "countdown": 30.0, "timer": 0.0, "doors_closed": []}
    bot = SmartBot(env.layout, seed=0, skill="expert", index=index)
    bot.bind(geometry=geo, map_size=env.map_size)
    return env, bot


def _run_repair(env, bot, index=0, extra=2):
    for _ in range(LEVELS["expert"].repair_delay + extra):
        _act(env, bot, index)


def test_with_both_reactor_consoles_equally_near_the_player_number_decides():
    targets = []
    for index in (0, 1):
        env, bot = _reactor_scene(index=index)
        _run_repair(env, bot, index)
        targets.append(bot._repair_target[0])
        env.close()
    assert targets == [(8.0, 2.0), (8.0, 8.0)]                          # even numbers take console 0, odd ones console 1


def test_a_nearer_console_wins_over_the_player_number():
    env, bot = _reactor_scene(index=1)                                  # odd: would take console 1 (8, 8) ...
    env._state["players"][1]["pos"] = [3.0, 2.5]                        # ... but it stands right by console 0 (8, 2)
    _run_repair(env, bot, 1)
    assert bot._repair_target[0] == (8.0, 2.0)
    env.close()


def test_a_crewmate_changes_console_when_it_sees_someone_already_at_its_own():
    env, bot = _reactor_scene(index=0, others={2: (8.0, 2.4)})          # player 2 is standing at console 0, where player 0 was heading
    _run_repair(env, bot, 0)
    assert bot._repair_target[0] == (8.0, 8.0)
    env.close()


def test_at_a_console_shared_by_two_the_lower_player_number_stays_and_the_higher_one_leaves():
    for index, stays in ((0, True), (2, False)):
        other = 2 if index == 0 else 0
        env, bot = _reactor_scene(index=index, others={other: (8.0, 2.3)})
        env._state["players"][index]["pos"] = [7.7, 2.0]                # both are at console 0
        env._state["players"][index]["can"]["use"] = True
        _run_repair(env, bot, index)
        assert (bot._repair_target[0] == (8.0, 2.0)) is stays, index
        env.close()


def test_impostors_and_ghosts_do_not_repair_and_the_target_clears_when_the_sabotage_ends():
    env, bot = _repair_scene()
    env._state["players"][0].update(role="impostor")
    for _ in range(LEVELS["expert"].repair_delay + 3):
        _act(env, bot)
    assert bot._repair_target is None
    env._state["players"][0].update(role="crew", alive=False)
    for _ in range(LEVELS["expert"].repair_delay + 3):
        _act(env, bot)
    assert bot._repair_target is None
    env._state["players"][0].update(alive=True)
    for _ in range(LEVELS["expert"].repair_delay + 3):
        _act(env, bot)
    assert bot._repair_target is not None
    env._state["sabotage_info"]["active"] = False                      # somebody fixed it
    _act(env, bot)
    assert bot._repair_target is None and bot._repair_since is None
    env.close()


# ---------------------------------------------------------------- the honesty fixes hold at every difficulty level
@pytest.mark.parametrize("level", list(LEVELS))
def test_no_level_claims_a_sighting_it_never_had(level):
    env = make_env(5)
    for p in env._state["players"]:
        p["alive"], p["role"] = True, "crew"
    env._state["phase"] = "playing"
    for seed in range(10):
        bot = _talkative(env, seed, level=level)
        meeting_state(env, "NotVoted", reporter=2)                        # only the reporter's small suspicion weight, no sighting
        text = _chat_of(bot, env)
        assert "saw" not in text and "near the body" not in text, f"{level}: {text}"
    env.close()


@pytest.mark.parametrize("level", list(LEVELS))
def test_no_level_takes_the_meeting_table_for_a_death_it_saw(level):
    env = make_env(5)
    pl = env._state["players"]
    for p in pl:
        p["alive"], p["role"] = True, "crew"
    pl[0]["pos"], pl[1]["pos"], pl[2]["pos"], pl[3]["pos"], pl[4]["pos"] = [10, 10], [11, 10], [12, 10.5], [3, 3], [17, 17]
    bot = _talkative(env, level=level)
    env._state["phase"] = "playing"
    bot.act(env._observe("player_0"))
    pl[1]["alive"] = False
    for p, xy in zip(pl, ([1, 1], [1.5, 1], [2, 1.5], [1, 2], [2, 2])):
        p["pos"] = xy
    env._state["phase"] = "meeting"
    meeting_state(env, "Discussion", reporter=3)
    _chat_of(bot, env)
    assert bot.memory.deaths == [] and bot.memory.seen_near == set(), level
    env.close()


@pytest.mark.parametrize("level", list(LEVELS))
def test_every_level_still_plays_a_full_episode_with_repairs_on_the_fake_mod(level):
    env = amongus_v1.parallel_env(num_players=5, max_cycles=300, debug=True)
    obs, infos = env.reset(seed=1)
    bots = {a: make_bot(f"smart:{level}", env.layout, seed=i, index=i) for i, a in enumerate(env.possible_agents)}
    infos = {a: {} for a in env.possible_agents}
    while env.agents:
        obs, _, _, _, infos = env.step({a: bots[a].act(obs[a], infos.get(a)) for a in env.agents})
    assert env.debug_report()["ok"]
    env.close()


# ---------------------------------------------------------------- doing a task at the console
def _task_scene(level="hard"):
    """A crewmate next to the console of its only task (SwipeCard, Admin) on a synthetic map; the game offers `use`."""
    from test_mapgeo import make_geo

    geo = make_geo()
    geo.meta["consoles"] = [{"id": 0, "room": "Admin", "usable_distance": 1.0, "only_from_below": False, "check_walls": False, "pos": [8.0, 7.0], "task_types": ["SwipeCard"]}]
    env = make_env(4)
    for p in env._state["players"]:
        p["alive"], p["role"] = True, "crew"
    env._state["phase"] = "playing"
    me = env._state["players"][0]
    me["pos"], me["tasks_total"], me["tasks_done"] = [7.6, 7.0], 1, 0
    me["can"].update(use=True, close=False)
    set_task(env, 0.0)
    bot = SmartBot(env.layout, seed=0, skill=level, index=0)
    bot.bind(geometry=geo, map_size=env.map_size)
    return env, bot


def set_task(env, step_fraction):
    done = step_fraction >= 1.0
    env._tasks_cache = (env._state["tick"], tuple(int(p["tasks_done"]) for p in env._state["players"]),
                        [{"player": "player_0", "id": 1, "type": "SwipeCard", "room": "Admin", "step": 1 if done else 0, "max_step": 1}])


@pytest.mark.parametrize("level", list(LEVELS))
def test_a_crewmate_stays_at_the_console_while_its_task_runs_and_does_not_close_it(level):
    env, bot = _task_scene(level)
    use = protocol.BUTTONS.index("use")
    for _ in range(LEVELS[level].reaction + 2):                         # the bot decides every `reaction` steps
        a = _act(env, bot)
        if a["buttons"][use]:
            break
    assert a["buttons"][use] == 1 and bot._working is not None          # pressed `use`
    me = env._state["players"][0]
    me["can"].update(use=False, close=True)                             # the minigame opened: `use` is no longer offered
    for _ in range(40):                                                 # the task takes a few seconds
        a = _act(env, bot)
        assert a["move"] == 0 and a["buttons"][protocol.BUTTONS.index("close")] == 0, level
    assert bot._task is not None                                        # it did NOT give up on the task
    me["tasks_done"] = 1
    set_task(env, 1.0)                                                  # the task completed
    _act(env, bot)
    assert bot._working is None
    env.close()


def test_a_crewmate_retries_a_use_that_did_not_take_and_gives_up_after_the_timeout():
    env, bot = _task_scene("expert")
    use = protocol.BUTTONS.index("use")
    presses = 0
    for _ in range(SmartBot.WORK_TIMEOUT + 20):                         # `use` is still offered and nothing ever happens
        a = _act(env, bot)
        presses += int(a["buttons"][use])
    assert 2 <= presses <= 4                                            # the first press and at most three retries
    assert bot._working is None and bot._cool                           # then it gave up on this task for a while
    env.close()
