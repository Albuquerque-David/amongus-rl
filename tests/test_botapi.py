"""Public bots API: decoded perception, action builder, levels, registry, and the memory and difficulty of a user's own bot (`BotAI`)."""

import pytest

from amongus_rl import amongus_v1, protocol
from amongus_rl.botapi import BOT_REGISTRY, LEVELS, Act, BotAI, Perceiver, make_bot, register_bot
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
    assert {"random", "rule", "player"} <= set(BOT_REGISTRY) and {BOT_REGISTRY[n].league for n in ("random", "rule", "player")} == {"observation"}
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
    b = make_bot("idle:easy", env.layout, seed=1, index=2)
    assert b.skill is LEVELS["easy"] and b.index == 2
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


class Watcher(BotAI):
    """Does nothing: only what every `BotAI` remembers by itself is under test."""

    def on_step(self, p):
        return Act(self.spec)


def _table_scene(level="expert"):
    """Five living crewmates; the bot (player_0) has just seen player_1 and player_2 next to it."""
    env = make_env(5)
    for p, xy in zip(env._state["players"], ([10, 10], [11, 10], [12, 10.5], [3, 3], [17, 17])):
        p.update(alive=True, role="crew", pos=xy)
    bot = Watcher(env.layout, seed=0, skill=level, index=0)
    bot.bind(map_size=env.map_size)
    env._state["phase"] = "playing"
    bot.act(env._observe("player_0"))
    return env, bot


def test_a_bot_remembers_a_death_in_sight_and_suspects_whoever_was_next_to_it():
    env, bot = _table_scene()
    env._state["players"][1]["alive"] = False            # player_1 dies in plain sight, with player_2 next to it: a body appears where it was
    env._state["body_positions"] = [[11.0, 10.0]]
    bot.act(env._observe("player_0"))
    assert bot.memory.suspicion.get(2, 0) >= 3.0 and bot.memory.deaths[0][0] == 1 and bot.memory.seen_near == {2}
    env.close()


@pytest.mark.parametrize("level", list(LEVELS))
def test_a_dead_player_at_the_meeting_table_is_not_a_death_the_bot_saw(level):
    """In a meeting everybody (the dead too) is visible around the table; that must not turn into "I saw it die next to everyone here"."""
    env, bot = _table_scene(level)
    pl = env._state["players"]
    pl[1]["alive"] = False                                      # player_1 dies where the bot did not see it
    for p, xy in zip(pl, ([1, 1], [1.5, 1], [2, 1.5], [1, 2], [2, 2])):
        p["pos"] = xy                                           # the meeting puts everyone at the table
    meeting_state(env, "Discussion", reporter=3)
    bot.act(env._observe("player_0"), {"chat": []})
    assert bot.memory.deaths == [] and bot.memory.seen_near == set() and bot.memory.suspicion == {}
    env.close()


def test_chat_accusations_raise_suspicion_in_proportion_to_gullibility():
    env = make_env()
    meeting_state(env, "Discussion")
    for level in ("beginner", "expert"):
        b = Watcher(env.layout, seed=0, skill=level, index=0)
        b.bind(map_size=env.map_size)
        b.act(env._observe("player_0"), {"chat": [{"from": "player_1", "text": "saw player_3 near the body"}, {"from": "player_0", "text": "sus player_2"}]})
        assert b.memory.suspicion == {3: LEVELS[level].gullible}, "what the bot itself said does not count"
        assert b.memory.accused == {3} and b.memory.seen_near == set()       # an accusation is not something it saw
    assert LEVELS["beginner"].gullible > LEVELS["expert"].gullible
    env.close()


def test_chat_accusations_are_read_even_when_the_game_drops_the_underscore():
    env, bot = _table_scene()
    meeting_state(env, "Discussion")
    bot.act(env._observe("player_0"), {"chat": [{"from": "player_1", "text": "saw player3 near the body"}]})
    assert bot.memory.accused == {3}
    env.close()


def test_the_single_agent_wrapper_takes_any_registered_bot_with_its_level_and_options():
    env = amongus_v1.single_agent_env(agent="player_1", bot="player:hard", bot_options={"kills": False, "sabotages": False}, num_players=5, max_cycles=40)
    assert sorted(env.bots) == ["player_0", "player_2", "player_3", "player_4"]
    assert all(b.index == int(a[-1]) and b.level.name == "hard" and not b.kills and not b.sabotages for a, b in env.bots.items())
    heard = []
    bot = env.bots["player_2"]
    act = bot.act
    bot.act = lambda obs, info=None: (heard.extend((info or {}).get("chat", [])), act(obs, info))[1]
    env.reset(seed=0)
    for k in range(5):
        env.step(dict(env.env.actions.noop(), chat="hello" if k == 0 else ""))
    assert any(m["text"] == "hello" and m["from"] == "player_1" for m in heard), "the bots read the chat"
    env.close()
    with pytest.raises(KeyError):
        amongus_v1.single_agent_env(bot="nobody")


def test_evaluate_runs_episodes_with_fixed_seeds_and_reports_the_league():
    from amongus_rl.evaluation import evaluate

    make = lambda: amongus_v1.parallel_env(num_players=5, max_cycles=150)  # noqa: E731
    out = evaluate(make, "player:easy", "player:hard", episodes=3, seed=7)
    assert len(out["records"]) == 3 and out["summary"]["episodes"] == 3 and out["league"] == "observation" and out["lineup"]["crew"] == "player:easy"
    again = evaluate(make, "player:easy", "player:hard", episodes=3, seed=7)
    assert [r["winner"] for r in again["records"]] == [r["winner"] for r in out["records"]] and [r["steps"] for r in again["records"]] == [r["steps"] for r in out["records"]]  # same seed, same matches
    register_bot("teacher", RandomBot, "privileged")
    mixed = evaluate(make, "teacher", "player:easy", episodes=1, seed=1)
    assert mixed["league"] == "privileged"                 # a privileged bot in the match changes the result's league
    forced = evaluate(make, "player:easy", "player:easy", episodes=1, seed=2, overrides={0: "random"})
    assert forced["lineup"]["overrides"] == {0: "random"}


def _report_scene(env, impostor: int):
    """Everyone alive and able to report (a body is in range); `impostor` is the only impostor."""
    env._state["phase"] = "playing"
    for p in env._state["players"]:
        p.update(alive=True, role="crew", role_type="Crewmate")
        p["can"]["report"] = True
    env._state["players"][impostor].update(role="impostor", role_type="Impostor")


def _rulebot(env, i):
    from amongus_rl.bots import RuleBot

    return RuleBot(env.layout, seed=i)


def _playerbot(env, i):
    return make_bot("player:easy", env.layout, seed=i, index=i)


@pytest.mark.parametrize("make", [_rulebot, _playerbot], ids=["rule", "player"])
def test_an_impostor_bot_never_reports_but_a_crewmate_bot_does(make):
    env = make_env(4)
    _report_scene(env, impostor=0)
    report = protocol.BUTTONS.index("report")
    for i in range(4):
        obs = env._observe(f"player_{i}")
        assert obs["action_mask"]["buttons"][report], "the scene must offer `report` to everyone"
        bot = make(env, i)
        pressed = bool(bot.act(obs)["buttons"][report])
        assert pressed == (i != 0), f"player_{i}: {'impostor' if i == 0 else 'crewmate'} pressed report={pressed}"
    env.close()
