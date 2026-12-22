"""Action space of amongus_v1: independent buttons, mouse, chat text, semantic choices and ghosts (fake mod)."""

import numpy as np
import pytest

from amongus_rl import amongus_v1, protocol
from amongus_rl.actions import ActionSpec
from amongus_rl.fake_mod import VENTS, ToyGame

A = protocol.make_action


def game(impostor: int = 3, **kw) -> ToyGame:
    """Toy match with explicit roles (a random draw could end the match on the first step)."""
    g = ToyGame(n_players=4, n_impostors=1, **kw)
    for i, p in enumerate(g.players):
        p.update(pos=[10.0, 10.0], role="impostor" if i == impostor else "crew",
                 role_type="Impostor" if i == impostor else "Crewmate", tasks_total=0 if i == impostor else 1, tasks_done=0)
    return g


def player(g: ToyGame, i: int) -> dict:
    return g.players[i]


def test_buttons_are_independent_use_and_vent_in_the_same_step():
    g = game()
    g.task_pos = [list(VENTS[0]["pos"])]
    e = player(g, 0)
    e.update(role="crew", role_type="Engineer", pos=list(VENTS[0]["pos"]), tasks_total=2, tasks_done=0)
    can = g._can(e)
    assert can["use"] and can["vent"]
    g.step({e["id"]: A(0, ["use", "vent"])})
    assert e["tasks_done"] == 1 and e["in_vent"]  # both buttons took effect in the same step


def test_unavailable_buttons_do_nothing_and_unknown_names_are_rejected():
    g = game()
    c = player(g, 1)
    c.update(role="crew", role_type="Crewmate", tasks_total=1, tasks_done=0)
    g.step({c["id"]: A(0, ["kill", "vent", "sabotage", "ability"])})
    assert not c["in_vent"] and c["tasks_done"] == 0 and c["ui"] is None
    with pytest.raises(ValueError):
        A(0, ["teleport"])


def test_sabotage_by_mouse_needs_the_map_open_and_no_assist():
    g = game(impostor=0)
    imp = player(g, 0)
    imp.update(role="impostor", role_type="Impostor")
    assert g._can(imp)["sabotage"] and not g._can(imp)["mouse"]
    g.step({imp["id"]: A(0, ["sabotage"], mouse={"event": "click", "x": 0.9, "y": 0.5})})  # no map open: the click does nothing
    assert g.sabotage is None
    assert g._can(imp)["mouse"] and imp["ui"] == "sabotage"  # opened the sabotage map
    g.step({imp["id"]: A(0, [], mouse={"event": "click", "x": 0.0, "y": 0.5})})
    assert g.sabotage and g.sabotage["name"] == "lights" and imp["ui"] is None
    assert g._can(imp)["sabotages"] == []  # human level: no semantic choice


def test_semantic_choices_exist_only_with_assist():
    g = game(impostor=0)
    imp = player(g, 0)
    imp.update(role="impostor", role_type="Impostor")
    g.step({imp["id"]: A(0, [], sabotage="comms")})
    assert g.sabotage is None  # human: the direct choice is ignored
    g.assist = {"level": "assisted"}
    can = g._can(imp)
    assert "comms" in can["sabotages"] and "door_1" in can["sabotages"]
    g.step({imp["id"]: A(0, [], sabotage="comms")})
    assert g.sabotage["name"] == "comms"


def test_shapeshift_picks_a_target_and_vent_to_moves_between_vents():
    g = game(impostor=0)
    g.assist = {"level": "assisted"}
    s = player(g, 0)
    s.update(role="impostor", role_type="Shapeshifter", pos=list(VENTS[0]["pos"]))
    assert g._can(s)["targets"] == ["player_1", "player_2", "player_3"] and g._can(s)["ability"]
    g.step({s["id"]: A(0, ["ability"], target="player_2")})
    assert s["shifted_as"] == "player_2" and s["cooldown"] > 0
    g.step({s["id"]: A(0, ["vent"])})
    assert s["in_vent"] and g._can(s)["vent_to"] == ["left"]
    g.step({s["id"]: A(0, [], vent_to="left")})
    assert s["pos"] == VENTS[1]["pos"] and s["vent"] == 1


def test_chat_text_reaches_state_and_is_trimmed():
    g = game()
    g.step({player(g, 2)["id"]: A(0, [], chat="vi o player_3 na eletrica " + "x" * 200)})
    msg = g.state()["chat"][-1]
    assert msg["from"] == "player_2" and msg["text"].startswith("vi o player_3") and len(msg["text"]) == protocol.MAX_CHAT


def test_ghost_keeps_playing_moves_chats_and_does_tasks():
    g = game()
    c = player(g, 1)
    c.update(role="crew", role_type="CrewmateGhost", alive=False, tasks_total=1, tasks_done=0, pos=list(g.task_pos[0]))
    can = g._can(c)
    assert can["use"] and can["chat"] and not can["kill"] and not can["vent"] and not can["pet"]
    before = list(c["pos"])
    g.step({c["id"]: A(3, ["use"], chat="I am dead")})
    assert c["tasks_done"] == 1 and c["pos"] != before and g.state()["chat"][-1]["text"] == "I am dead"


def test_ghost_tasks_count_for_the_crew_win():
    g = game(impostor=0)
    g.players[1].update(alive=False, tasks_done=1)
    g.players[2].update(tasks_done=1)
    g.players[3].update(tasks_done=0, pos=list(g.task_pos[0]))
    g.step({"player_3": A(0, ["use"])})
    assert g.winner == "crew"


# ---- conversion and mask in the environment ----
def test_to_wire_maps_indices_to_names():
    spec = ActionSpec(4)
    agents = [f"player_{i}" for i in range(4)]
    act = spec.noop()
    act.update(move=3, target=2, sabotage=protocol.SABOTAGES.index("door_3"), vent_to=3, chat="oi")
    act["buttons"][[protocol.BUTTONS.index("use"), protocol.BUTTONS.index("report")]] = 1
    act["mouse"] = {"event": 4, "pos": np.array([0.25, 1.5], dtype=np.float32)}  # y outside the screen is clipped
    wire = spec.to_wire(act, agents)
    assert wire == {"move": 3, "buttons": ["use", "report"], "mouse": {"event": "click", "x": 0.25, "y": 1.0}, "chat": "oi",
                    "target": "player_1", "sabotage": "door_3", "vent_to": "right"}
    skip = spec.noop()
    skip["target"] = spec.n_target - 1
    assert spec.to_wire(skip, agents)["target"] == "skip"
    assert spec.to_wire(spec.noop(), agents) == {"move": 0, "buttons": []}


def test_sample_with_mask_never_breaks_the_mask():
    env = amongus_v1.parallel_env(num_players=4, max_cycles=50)
    obs, _ = env.reset(seed=0)
    for _ in range(30):
        acts = {a: env.action_space(a).sample(mask=obs[a]["action_mask"]) for a in env.agents}
        for a, act in acts.items():
            assert env.actions.violations(act, obs[a]["action_mask"]) == [], (a, act)
        obs, *_ = env.step(acts)
        if not env.agents:
            break
    env.close()


def test_env_mask_follows_the_game_and_assist_opens_semantic_parts():
    from amongus_rl.fake_mod import FakeModServer

    server = FakeModServer().start()
    try:
        env = amongus_v1.parallel_env(num_players=4, mod_address=("127.0.0.1", server.port), assist={"level": "assisted"}, max_cycles=50)
        obs, _ = env.reset(seed=0)
        g = server.game
        for i, q in enumerate(g.players):
            q.update(role="impostor" if i == 0 else "crew", role_type="Shapeshifter" if i == 0 else "Crewmate", tasks_total=0 if i == 0 else 1)
        g.players[0]["pos"] = list(VENTS[0]["pos"])
        obs, *_ = env.step({a: env.actions.noop() for a in env.agents})
        m = obs["player_0"]["action_mask"]
        assert m["buttons"][protocol.BUTTONS.index("ability")] == 1 and m["buttons"][protocol.BUTTONS.index("vent")] == 1
        assert m["target"].tolist() == [1, 0, 1, 1, 1, 0]  # nothing, the 3 other players, no "skip"
        assert m["sabotage"].sum() == 1 + len(protocol.SABOTAGE_SYSTEMS) + 2
        act = env.actions.noop()
        act["chat"] = "ola"
        obs, _, _, _, infos = env.step({"player_0": act})
        assert infos["player_1"]["chat"] == [{"from": "player_0", "text": "ola", "tick": g.tick - 1, "dead": False}]
        env.close()
    finally:
        server.stop()


def test_ui_observation_is_normalized_and_padded():
    from amongus_rl.env import AmongUsParallelEnv
    from amongus_rl.layout import UI_FIELDS, UI_SLOTS

    ui = AmongUsParallelEnv._ui({"ui": [{"name": "portrait", "kind": 3, "x": 0.25, "y": 0.5, "w": 0.2, "h": 0.1}]})
    assert ui.shape == (UI_SLOTS, len(UI_FIELDS))
    assert ui[0].tolist() == pytest.approx([0.25, 0.5, 0.2, 0.1, 3 / 9])
    assert not ui[1:].any()
    assert not AmongUsParallelEnv._ui({}).any()  # no interface open: all zero


# ---- Spirit Guide: semantic choice of the images ----
def test_images_part_wire_mask_and_violations():
    from amongus_rl.actions import N_IMAGE_SLOTS, N_IMAGES

    spec = ActionSpec(4)
    agents = [f"player_{i}" for i in range(4)]
    act = spec.noop()
    assert "images" not in spec.to_wire(act, agents)
    act["images"] = np.array([6, 0, 56], dtype=np.int64)  # image 5, empty, image 55 (the last of the set)
    assert spec.to_wire(act, agents)["images"] == [5, 55]
    assert spec.space()["images"].contains(act["images"]) and spec.space()["images"].nvec.tolist() == [N_IMAGES] * N_IMAGE_SLOTS
    off, on = spec.mask({}, agents), spec.mask({"spirit": True}, agents)
    assert off["images"].shape == (N_IMAGE_SLOTS, N_IMAGES) and off["images"][:, 0].all() and off["images"][:, 1:].sum() == 0
    assert on["images"].all()
    assert spec.violations(act, off) == ["images"] and spec.violations(act, on) == [] and spec.violations(spec.noop(), off) == []


def test_images_are_sampled_only_when_the_mask_allows():
    spec = ActionSpec(4)
    space = spec.space()
    agents = [f"player_{i}" for i in range(4)]
    for can, expect in (({}, False), ({"spirit": True}, True)):
        mask = spec.mask(can, agents)
        seen = False
        for _ in range(60):
            a = space.sample(mask=mask)
            assert spec.violations(a, mask) == []
            seen |= bool(np.any(a["images"] > 0))
        assert seen == expect
