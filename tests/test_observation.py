"""Observation of `amongus_v1`: local map, field of view with walls, pixels, the Spirit Guide image and bodies. Runs on the fake mod."""

import warnings

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test, parallel_seed_test

from amongus_rl import amongus_v1, protocol
from amongus_rl.bots import RandomBot, RuleBot
from amongus_rl.layout import MAP_LAYERS, MINIMAP_LAYERS, MINIMAP_SIDE, SPIRIT_IMAGES_PER_MESSAGE, SPIRIT_MESSAGES, SPIRIT_POOL
from amongus_rl.localmap import LocalMap, MiniMap
from amongus_rl.mapgeo import MapGeometry

L = {name: i for i, name in enumerate(MAP_LAYERS)}


def make(**kw):
    kw.setdefault("max_cycles", 150)
    return amongus_v1.parallel_env(**kw)


def noop(env):
    return {a: env.actions.noop() for a in env.agents}


def fine_grid(walls_col=None, hole=None, size=20.0):
    """0.1 grid, all walkable, of `size` x `size`; optionally a vertical wall at x = walls_col (with an opening at y = hole)."""
    g = MapGeometry.open_field(size, res=0.1)
    w = np.zeros_like(g.walkable)
    if walls_col is not None:
        c = int(round(walls_col / 0.1))
        w[:, c] = True
        if hole:
            w[int(hole[0] / 0.1): int(hole[1] / 0.1), c] = False
    g.walls = w
    g.walkable = g.walkable & ~w
    return g


# ---------------------------------------------------------------- contrato (PettingZoo / Gymnasium)
def test_parallel_api_v2():
    env = make()
    try:
        parallel_api_test(env, num_cycles=200)
    finally:
        env.close()


def test_parallel_api_v2_with_pixels():
    env = make(pixels=(18, 32))
    try:
        parallel_api_test(env, num_cycles=80)
    finally:
        env.close()


def test_parallel_seed_v2():
    parallel_seed_test(lambda: make(), num_cycles=80)


def test_spaces():
    env = make(pixels=(18, 32))
    sp = env.observation_space("player_0")
    assert set(sp.spaces) == {"obs", "ui", "action_mask", "spirit", "meeting", "sabotage", "tasks", "map", "minimap", "pixels"}
    assert sp["minimap"].shape == (len(MINIMAP_LAYERS), MINIMAP_SIDE, MINIMAP_SIDE)
    assert sp["spirit"].shape == (SPIRIT_MESSAGES, SPIRIT_IMAGES_PER_MESSAGE, SPIRIT_POOL)
    assert sp["map"].shape == (len(MAP_LAYERS), 32, 32) and sp["pixels"].shape == (18, 32, 3) and sp["pixels"].dtype == np.uint8
    assert env.metadata["name"] == "amongus_v1"
    env.close()


def test_optional_parts_can_be_turned_off():
    env = amongus_v1.parallel_env(num_players=4, max_cycles=30, map_view=False)
    obs, _ = env.reset(seed=0)
    assert "map" not in obs["player_0"] and "minimap" not in obs["player_0"] and "pixels" not in obs["player_0"] and {"spirit", "meeting", "sabotage", "tasks"} <= set(obs["player_0"])
    env.close()
    with pytest.raises(ValueError, match="pixels"):
        amongus_v1.parallel_env(pixels=(4, 4))


def test_vector_matches_layout():
    env = make()
    obs, _ = env.reset(seed=0)
    assert obs["player_0"]["obs"].shape == (env.layout.obs_size,)
    assert env.layout.self_fields[-1] == "cd_sabotage" and env.layout.self_size == len(env.layout.self_fields)
    assert env.observation_space("player_0").contains(obs["player_0"])
    env.close()


def test_bots_play():
    env = make(num_players=5, num_impostors=1)
    obs, _ = env.reset(seed=1)
    bots = {a: (RuleBot if i % 2 else RandomBot)(env.layout, seed=i) for i, a in enumerate(env.possible_agents)}
    while env.agents:
        obs, *_ = env.step({a: bots[a].act(obs[a]) for a in env.agents})
        for a in env.possible_agents:
            assert env.observation_space(a).contains(obs[a])
    env.close()


def test_single_agent():
    env = amongus_v1.single_agent_env(max_cycles=20)
    obs, _ = env.reset(seed=0)
    assert "map" in obs and env.observation_space.contains(obs)
    env.close()


# ---------------------------------------------------------------- local map
def test_localmap_rejects_cell_not_multiple_of_grid():
    with pytest.raises(ValueError, match="integer multiple"):
        LocalMap(fine_grid(), (32, 0.45))


def test_localmap_walkable_window_is_centered_and_north_up():
    g = fine_grid()
    g.walkable[:, 150:] = False  # x >= 15 is not walkable (east)
    m = LocalMap(g, (32, 0.5), 8.0).render((10.0, 10.0))  # window: x 2..18 (column = (x - 2) / 0.5), y 2..18
    assert m.shape == (len(MAP_LAYERS), 32, 32) and m.dtype == np.float32 and 0.0 <= m.min() and m.max() <= 1.0
    assert m[L["walkable"], :, :26].min() == 1.0 and m[L["walkable"], :, 26:].max() == 0.0  # x < 15 (columns 0..25) walkable; east is not
    g2 = fine_grid()  # map from 0 to 20, all walkable
    edge = LocalMap(g2, (32, 0.5), 8.0).render((18.0, 10.0))[L["walkable"]]  # window: x 10..26; the map ends at x = 20 (column 20): outside the map is zero
    assert edge[:, :20].min() == 1.0 and edge[:, 20:].max() == 0.0
    north = LocalMap(g2, (32, 0.5), 8.0).render((10.0, 18.0))[L["walkable"]]  # window: y 10..26; the map ends at y = 20: the TOP rows (north) stay empty
    assert north[:20].min() == 0.0 and north[12:].min() == 1.0 and north[:12].max() == 0.0


def test_localmap_marks_objects_in_the_right_cell():
    lm = LocalMap(fine_grid(), (32, 0.5), 8.0)
    pos = (10.0, 10.0)                                      # the window goes from x 2 to 18 and y 2 to 18; column = (x - 2) / 0.5; row 0 = north
    m = lm.render(pos, others=[(12.0, 12.0)], bodies=[(8.0, 9.0)], tasks=[(10.0, 15.2)])
    assert m[L["others"], 31 - 20, 20] == 1.0               # (12, 12): column 20, y = 12 -> cell 20 from the bottom -> row 11
    assert m[L["bodies"], 31 - 14, 12] == 1.0
    assert m[L["tasks"], 31 - 26, 16] == 1.0
    assert m[L["others"]].sum() == 1 and m[L["bodies"]].sum() == 1 and m[L["tasks"]].sum() == 1
    assert lm.render(pos, tasks=[(50.0, 50.0)])[L["tasks"]].sum() == 0  # outside the window: does not show


def test_localmap_vents_come_from_the_geometry():
    g = fine_grid()
    g.meta["vents"] = [{"pos": [11.0, 10.0]}, {"pos": [1.0, 1.0]}]
    m = LocalMap(g, (32, 0.5), 8.0).render((10.0, 10.0))
    assert m[L["vents"]].sum() == 1  # only the vent that falls in the window


def test_localmap_visibility_is_cut_by_walls_but_not_through_the_opening():
    walled = LocalMap(fine_grid(walls_col=12.0, hole=(9.5, 10.5)), (32, 0.5), 8.0).render((8.0, 10.0))[L["visible"]]
    open_ = LocalMap(fine_grid(), (32, 0.5), 8.0).render((8.0, 10.0))[L["visible"]]
    # window: x 0..16 (column = x / 0.5) and y 2..18 (row = 31 - (y - 2) / 0.5); wall at x = 12 (column 24), opening at y 9.5..10.5

    def cell(m, x, y):
        return m[31 - int((y - 2.0) / 0.5), int(x / 0.5)]

    assert cell(walled, 10.0, 12.0) == 1.0     # same side of the wall: visible
    assert cell(walled, 13.5, 12.5) == 0.0     # behind the wall, far from the opening (6 away, inside the radius): shadow
    assert cell(open_, 13.5, 12.5) == 1.0      # without the wall the same point is visible: it was the wall that cut it
    assert cell(walled, 13.5, 10.2) == 1.0     # behind the wall but in front of the opening: the field of view passes
    assert cell(open_, 15.5, 17.5) == 0.0 and cell(open_, 8.0, 17.0) == 1.0  # the radius of 8 also cuts: the window corner (at 10.6) is out; (8, 17), at 7, passes
    assert walled.sum() < open_.sum()
    ghost = LocalMap(fine_grid(walls_col=12.0, hole=(9.5, 10.5)), (32, 0.5), 8.0).render((8.0, 10.0), ghost=True)
    assert cell(ghost[L["visible"]], 13.5, 12.5) == 1.0 and cell(ghost[L["visible"]], 15.5, 17.5) == 1.0  # ghost: unlimited vision (no wall and no radius)


def test_localmap_sees_respects_radius_and_walls():
    lm = LocalMap(fine_grid(walls_col=12.0), (32, 0.5), 8.0)
    assert lm.sees((10.0, 10.0), (11.0, 10.0)) and not lm.sees((10.0, 10.0), (14.0, 10.0)) and not lm.sees((1.0, 1.0), (19.0, 19.0))


def test_ghost_layers_use_the_ghost_rectangle_and_unlimited_vision():
    g = fine_grid(walls_col=12.0)
    g.meta["ghost_bounds"] = {"min": [3.0, 3.0], "max": [17.0, 17.0]}  # the ghost walks over the whole rectangle, going through the wall at x = 12
    m = LocalMap(g, (32, 0.5), 8.0).render((10.0, 10.0), ghost=True)  # window x 2..18, y 2..18
    walk = m[L["walkable"]]
    assert walk[2:30, 2:30].min() == 1.0  # inside the rectangle everything is walkable, including the wall at x = 12
    assert walk[:, :2].max() == 0.0 and walk[:, 30:].max() == 0.0 and walk[:2].max() == 0.0 and walk[30:].max() == 0.0  # outside the rectangle, nothing
    assert m[L["visible"]].sum() == (walk > 0).sum()
    alive = LocalMap(g, (32, 0.5), 8.0).render((10.0, 10.0))[L["walkable"]]
    assert alive[:, 20].max() < 1.0 and alive[15, 2] == 1.0  # alive: the wall at x = 12 (column 20) is not walkable; and the living map ignores ghost_bounds


def test_ghost_geometry_without_ghost_bounds_fails_loudly():
    g = fine_grid()
    g.meta.pop("ghost_bounds")
    with pytest.raises(ValueError, match="ghost_bounds"):
        LocalMap(g, (32, 0.5), 8.0).render((10.0, 10.0), ghost=True)


def test_ghost_sees_every_player_without_radius_or_walls_in_the_vector_and_the_layer():
    env = make(num_players=4)
    env.reset(seed=0)
    env._localmap = LocalMap(fine_grid(walls_col=12.0), (32, 0.5), 8.0)
    pl = env._state["players"]
    pl[0]["pos"], pl[1]["pos"], pl[2]["pos"], pl[3]["pos"] = [10.0, 10.0], [11.0, 10.0], [13.0, 10.0], [19.0, 19.0]  # behind the wall and beyond the radius
    for p in pl:
        p["alive"] = True
    assert env.layout.slots(env._observe("player_0")["obs"])[:, 0].tolist() == [1.0, 0.0, 0.0]  # alive: only player_1
    pl[0]["alive"] = False
    o = env._observe("player_0")
    assert env.layout.slots(o["obs"])[:, 0].tolist() == [1.0, 1.0, 1.0]  # ghost: everyone
    assert o["map"][L["others"]].sum() >= 2  # those that fit in the window (player_3 at (19, 19) is outside it)
    env.close()


# ---------------------------------------------------------------- environment v2: players, bodies, tasks
def test_players_behind_a_wall_are_hidden_in_the_vector_and_in_the_layer():
    env = make(num_players=4)
    env.reset(seed=0)
    env._localmap = LocalMap(fine_grid(walls_col=12.0), (32, 0.5), 8.0)
    pl = env._state["players"]
    pl[0]["pos"], pl[1]["pos"], pl[2]["pos"], pl[3]["pos"] = [10.0, 10.0], [11.0, 10.0], [13.0, 10.0], [0.5, 0.5]  # player_1 on the same side; player_2 behind the wall; player_3 far away
    for p in pl:
        p["alive"] = True
    o = env._observe("player_0")
    slots = env.layout.slots(o["obs"])
    assert slots[0, 0] == 1.0 and slots[1, 0] == 0.0
    assert o["map"][L["others"]].sum() == 1
    pl[0]["alive"] = False  # ghost: only the radius counts (to be checked in the game)
    o = env._observe("player_0")
    assert env.layout.slots(o["obs"])[1, 0] == 1.0 and o["map"][L["others"]].sum() == 2
    env.close()


def test_bodies_appear_in_the_layer_when_seen():
    env = make(num_players=4, num_impostors=1)
    env.reset(seed=0)
    game = env._server.game
    game.bodies = [[game.players[0]["pos"][0], game.players[0]["pos"][1]], [0.0, 0.0]]
    env._state = env._carry_over(env._state, game.state())
    assert env._state["bodies"] == 2 and len(env._state["body_positions"]) == 2
    o = env._observe("player_0")
    assert o["map"][L["bodies"]].sum() >= 1  # the body under the player is in sight
    env.close()


def test_toy_kill_creates_a_body_reported_in_the_state():
    env = make(num_players=4, num_impostors=1)
    env.reset(seed=0)
    game = env._server.game
    imp = next(p for p in game.players if p["role"] == "impostor")
    victim = next(p for p in game.players if p["role"] == "crew")
    victim["pos"] = list(imp["pos"])
    _, _, _, _, _ = env.step({a: (env.actions.noop() if a != imp["id"] else _press(env, "kill")) for a in env.agents})
    assert env._state["bodies"] == 1 and not victim["alive"]
    env.close()


def _press(env, *buttons):
    act = env.actions.noop()
    for b in buttons:
        act["buttons"][protocol.BUTTONS.index(b)] = 1
    return act


def test_tasks_layer_shows_only_the_agents_own_pending_tasks():
    env = make(num_players=4, num_impostors=1, tasks_per_crew=2)
    obs, _ = env.reset(seed=3)
    game = env._server.game
    crew = next(p for p in game.players if p["role"] == "crew")
    imp = next(p for p in game.players if p["role"] == "impostor")
    crew["pos"] = [10.0, 10.0]
    game.task_pos = [[10.0, 12.0], [12.0, 10.0]]
    env._state = game.state()
    env._tasks_cache = None
    m = env._observe(crew["id"])["map"]
    assert m[L["tasks"]].sum() == 2
    assert env._observe(imp["id"])["map"][L["tasks"]].sum() == 0  # impostor: no real tasks in the toy
    crew["tasks_done"] = 1  # completing a task invalidates the cache and it disappears from the layer
    env._state = game.state()
    assert env._observe(crew["id"])["map"][L["tasks"]].sum() == 1
    env.close()


# ---------------------------------------------------------------- minimap (the game's own map)
M = {name: i for i, name in enumerate(MINIMAP_LAYERS)}


def test_minimap_draws_floor_you_and_task_icons_in_the_right_cells():
    g = MapGeometry.open_field(20.0, res=0.5)
    mm = MiniMap(g, side=40)   # 20 x 20 units in 40 cells: 0.5 unit per cell, origin (0, 0)
    assert not mm.render(None).any()  # map closed: nothing on the screen
    out = mm.render({"here": [1.2, 18.7], "tasks": [[19.9, 0.1], [10.0, 10.0]]})
    assert out[M["floor"]].min() == 1.0  # the open field is all floor
    assert out[M["you"]][2, 2] == 1.0 and out[M["you"]].sum() == 1   # x 1.2 -> column 2; y 18.7 -> row 40 - 1 - 37 = 2 (row 0 = north)
    assert out[M["tasks"]][39, 39] == 1.0 and out[M["tasks"]][19, 20] == 1.0 and out[M["tasks"]].sum() == 2


def test_minimap_is_zero_until_the_player_opens_the_map_and_shows_its_pending_tasks():
    env = make(num_players=4, num_impostors=1, tasks_per_crew=2)
    env.reset(seed=3)
    game = env._server.game
    crew = next(p for p in game.players if p["role"] == "crew")
    other = next(p for p in game.players if p["id"] != crew["id"])
    crew["pos"] = [10.0, 10.0]
    game.task_pos = [[4.0, 12.0], [12.0, 4.0]]
    env._state = game.state()
    assert not env._observe(crew["id"])["minimap"].any()           # map closed
    game._button(crew, "map")                                      # the map button opens the game's map
    env._state = game.state()
    mm = env._observe(crew["id"])["minimap"]
    assert mm[M["you"]].sum() == 1 and mm[M["tasks"]].sum() == 2 and mm[M["floor"]].any()
    assert not env._observe(other["id"])["minimap"].any()          # only the player who opened it sees it
    crew["tasks_done"] = 1                                         # a completed task's icon disappears
    env._state = game.state()
    assert env._observe(crew["id"])["minimap"][M["tasks"]].sum() == 1
    game._button(crew, "close")                                    # closing the map clears it
    env._state = game.state()
    assert not env._observe(crew["id"])["minimap"].any()
    env.close()


# ---------------------------------------------------------------- pixels
def test_pixels_only_for_the_screen_agent_and_change_every_step():
    env = make(pixels=(18, 32))
    obs, _ = env.reset(seed=0)
    first = obs["player_0"]["pixels"].copy()
    assert first.shape == (18, 32, 3) and first.dtype == np.uint8 and first.any()
    assert all(not obs[a]["pixels"].any() for a in env.possible_agents if a != "player_0")
    obs, *_ = env.step(noop(env))
    assert not np.array_equal(first, obs["player_0"]["pixels"])
    env.close()


def test_pixels_error_is_explicit_when_the_mod_lacks_frame():
    env = make(pixels=(18, 32))
    env._mod_info = {"features": ["body_positions", "spirit_msg", "meeting", "sabotage_info", "cooldowns"]}
    with pytest.raises(RuntimeError, match="frame"):
        env._check_mod_features()
    env.pixels = None
    env._check_mod_features()  # without `pixels` the `frame` is not required
    env._mod_info = {}
    with pytest.raises(RuntimeError, match="body_positions"):
        env._check_mod_features()
    env.close()


def test_bad_pixels_size_is_rejected():
    with pytest.raises(ValueError, match="pixels"):
        make(pixels=(4, 4))


# ---------------------------------------------------------------- Spirit Guide
def _spirit_setup():
    env = make(num_players=4, num_impostors=1)
    env.reset(seed=0)
    game = env._server.game
    crew = [p for p in game.players if p["role"] == "crew"]
    ghost, target = crew[0], crew[1]
    game.admin({"type": "admin", "op": "set_roles", "roles": {ghost["id"]: "SpiritGuide"}})
    game.assist = {"level": "assisted"}  # choosing the images is a semantic part: only with assistance
    ghost["alive"] = False
    ghost["pos"], target["pos"] = [10.0, 10.0], [10.5, 10.0]
    return env, game, ghost, target


def _send(env, ghost, images=(5, 7)):
    """The Spirit Guide chooses the images (the `images` part of the action, 1..56 = image 0..55) and sends them to the nearest living player."""
    act = env.actions.noop()
    act["images"] = np.array([i + 1 for i in images] + [0] * (3 - len(images)), dtype=np.int64)
    return env.step({**noop(env), ghost["id"]: act})


def test_spirit_message_reaches_only_the_recipient_without_sender():
    env, game, ghost, target = _spirit_setup()
    _, _, _, _, info = _send(env, ghost)
    got = info[target["id"]]["spirit_images"]
    assert got == [[5, 7]]
    assert all("spirit_images" not in info[a] for a in env.agents if a != target["id"])
    o = env._observe(target["id"])
    assert o["spirit"].shape == (SPIRIT_MESSAGES, SPIRIT_IMAGES_PER_MESSAGE, SPIRIT_POOL)
    assert o["spirit"][0, 0, 5] == 1.0 and o["spirit"][0, 1, 7] == 1.0 and o["spirit"].sum() == 2  # the images, in order, in message 0 (the newest)
    sv = env.layout.self_view(o["obs"])
    assert 0.9 < sv["spirit_recent_0"] <= 1.0 and sv["spirit_recent_1"] == 0.0
    other = next(a for a in env.agents if a not in (target["id"], ghost["id"]))
    assert not env._observe(other)["spirit"].any()
    assert ghost["id"] not in str(info[target["id"]])  # only the content, never the sender
    env.close()


def test_spirit_messages_stack_newest_first_and_fade():
    env, game, ghost, target = _spirit_setup()
    _send(env, ghost)
    first = env._observe(target["id"])["spirit"].copy()
    for _ in range(12):
        ghost["cooldown"] = 0
        env.step(noop(env))
    ghost["cooldown"] = 0
    _send(env, ghost, (9,))  # enters the queue: only shows after the minimum interval (18 steps) since the first
    assert not env._observe(target["id"])["spirit"][1].any()
    for _ in range(12):
        env.step(noop(env))
    o = env._observe(target["id"])
    assert o["spirit"][0].any() and o["spirit"][1].any() and not o["spirit"][2].any()  # two visible, the newest at position 0
    sv = env.layout.self_view(o["obs"])
    assert sv["spirit_recent_0"] > sv["spirit_recent_1"] > 0.0
    assert np.array_equal(o["spirit"][1], first[0])  # the first message went down to position 1
    for _ in range(80):  # everything disappears after the message's lifetime
        env.step(noop(env))
    o = env._observe(target["id"])
    assert not o["spirit"].any() and env.layout.self_view(o["obs"])["spirit_recent_0"] == 0.0
    env.close()


def test_spirit_event_is_only_for_the_step_the_message_appears():
    env, game, ghost, target = _spirit_setup()
    _send(env, ghost)
    _, _, _, _, info = env.step(noop(env))
    assert "spirit_images" not in info[target["id"]]
    env.close()


# ---------------------------------------------------------------- vision: the game's light radius and the Shadow layer
def test_light_clear_uses_the_shadow_layer_and_falls_back_to_walls():
    g = fine_grid()
    sh = np.zeros_like(g.walkable)
    sh[:, 120] = True                    # a shadow at x = 12 (only on the Shadow layer)
    g.shadow = sh
    assert not g.light_clear((10.0, 10.0), (14.0, 10.0)) and g.light_clear((10.0, 10.0), (11.5, 10.0))
    g.shadow = None
    w = np.zeros_like(g.walkable)
    w[:, 130] = True                     # without `shadow`, the walls (Ship) count
    g.walls = w
    assert not g.light_clear((10.0, 10.0), (14.0, 10.0)) and g.light_clear((10.0, 10.0), (12.5, 10.0))


def test_localmap_radius_argument_shrinks_the_visible_area():
    lm = LocalMap(fine_grid(), (32, 0.5), 8.0)
    full, small = lm.render((10.0, 10.0), radius=8.0)[L["visible"]].sum(), lm.render((10.0, 10.0), radius=1.0)[L["visible"]].sum()
    assert small < full / 10 and small > 0
    assert lm.sees((10.0, 10.0), (12.5, 10.0), radius=3.0) and not lm.sees((10.0, 10.0), (12.5, 10.0), radius=2.0)


def test_env_uses_the_light_radius_the_game_reports_per_player():
    env = make(num_players=4)
    env.reset(seed=0)
    env._localmap = LocalMap(fine_grid(), (32, 0.5), 8.0)
    pl = env._state["players"]
    pl[0]["pos"], pl[1]["pos"] = [10.0, 10.0], [14.0, 10.0]  # 4 away
    for p in pl:
        p["alive"] = True
        p["light_radius"] = 5.0
    assert env.layout.slots(env._observe("player_0")["obs"])[0, 0] == 1.0       # crewmate: radius 5 sees at 4
    pl[0]["light_radius"] = 1.0                                                   # lights off: the game reduces the radius
    o = env._observe("player_0")
    assert env.layout.slots(o["obs"])[0, 0] == 0.0 and o["map"][L["others"]].sum() == 0
    pl[0]["light_radius"] = 0.0                                                   # without the datum (fake mod): uses `vision_radius`
    assert env.layout.slots(env._observe("player_0")["obs"])[0, 0] == 1.0
    env.close()


# ---------------------------------------------------------------- meeting, sabotage, tasks and cooldowns (observation v2)
def _meeting_state(anonymous):
    return {"active": True, "state": "Results", "reporter": 2, "anonymous": anonymous,
            "players": [{"id": i, "dead": i == 3, "voted": i != 3} for i in range(4)],
            "results": {"votes": [{"target": 1, "n": 2}, {"target": 0, "n": 1}], "skips": 1, "voters": None if anonymous else
                        [{"voter": 0, "target": 1}, {"voter": 1, "target": 0}, {"voter": 2, "target": 1}, {"voter": 3, "target": -1}],
                        "tie": False, "exiled": 1, "exiled_was_impostor": True}}


def _mv(env, vec):
    """Reads the `meeting` vector by name: (scalars, per-player fields, vote matrix)."""
    from amongus_rl.layout import MEETING_PLAYER_FIELDS, MEETING_SCALARS
    n = env.num_players
    sc = {k: float(vec[i]) for i, k in enumerate(MEETING_SCALARS)}
    base = len(MEETING_SCALARS)
    pl = {f: [float(vec[base + p * len(MEETING_PLAYER_FIELDS) + j]) for p in range(n)] for j, f in enumerate(MEETING_PLAYER_FIELDS)}
    mat = np.asarray(vec[base + n * len(MEETING_PLAYER_FIELDS):]).reshape(n, n + 1)
    return sc, pl, mat


def test_meeting_observation_public_votes_show_who_voted_for_whom():
    env = make(num_players=4)
    env.reset(seed=0)
    env._state["meeting"] = _meeting_state(anonymous=False)
    sc, pl, mat = _mv(env, env._observe("player_0")["meeting"])
    assert sc["active"] == 1 and sc["results"] == 1 and sc["discussion"] == 0 and sc["voting"] == 0 and sc["anonymous"] == 0 and sc["revealed"] == 1 and sc["last"] == 0
    assert sc["impostor_known"] == 1 and sc["ejected_impostor"] == 1 and sc["nobody_ejected"] == 0 and sc["skips"] == 0.25
    assert pl["dead"] == [0, 0, 0, 1] and pl["voted"] == [1, 1, 1, 0] and pl["reporter"] == [0, 0, 1, 0] and pl["votes"] == [0.25, 0.5, 0, 0] and pl["ejected"] == [0, 1, 0, 0]
    assert mat[0, 1] == 1 and mat[1, 0] == 1 and mat[2, 1] == 1 and mat[3, 4] == 1 and mat.sum() == 4  # column 4 = skipped
    env.close()


def test_meeting_observation_anonymous_votes_hide_who_voted_but_keep_the_counts():
    env = make(num_players=4)
    env.reset(seed=0)
    env._state["meeting"] = _meeting_state(anonymous=True)
    sc, pl, mat = _mv(env, env._observe("player_0")["meeting"])
    assert sc["anonymous"] == 1 and pl["votes"] == [0.25, 0.5, 0, 0] and mat.sum() == 0  # the count shows; who voted for whom does not
    env.close()


def test_meeting_result_persists_after_the_meeting_and_everyone_is_visible_during_it():
    env = make(num_players=4)
    env.reset(seed=0)
    m = _meeting_state(False)
    m.update(active=False, state="none", players=[])
    env._state["meeting"] = m
    sc, pl, _ = _mv(env, env._observe("player_0")["meeting"])
    assert sc["active"] == 0 and sc["last"] == 1 and sc["revealed"] == 1 and pl["ejected"] == [0, 1, 0, 0]
    assert env._observe("player_0")["meeting"].any()  # there is content
    env._state["meeting"] = None
    assert not env._observe("player_0")["meeting"].any()
    # in the meeting everyone is at the table: the vector shows everyone as visible, even far away and behind a wall
    env._localmap = LocalMap(fine_grid(walls_col=12.0), (32, 0.5), 8.0)
    pl_ = env._state["players"]
    pl_[0]["pos"], pl_[1]["pos"], pl_[2]["pos"] = [2.0, 2.0], [18.0, 18.0], [13.0, 2.0]
    for p in pl_:
        p["alive"] = True
    env._state["phase"] = "playing"
    assert env.layout.slots(env._observe("player_0")["obs"])[:, 0].sum() < 3
    env._state["phase"] = "meeting"
    assert env.layout.slots(env._observe("player_0")["obs"])[:, 0].tolist() == [1.0, 1.0, 1.0]
    env.close()


def test_sabotage_observation_kind_countdown_cooldown_and_doors():
    from amongus_rl.layout import SABOTAGE_FIELDS
    idx = {k: i for i, k in enumerate(SABOTAGE_FIELDS)}
    env = make(num_players=4)
    env.reset(seed=0)
    assert not env._observe("player_0")["sabotage"].any()
    imp = next(p["id"] for p in env._state["players"] if p["role"] == "impostor")
    env._state["sabotage_info"] = {"active": True, "kind": "reactor", "countdown": 30.0, "timer": 0.0, "doors_closed": [0, 3], "doors": []}
    v = env._observe(imp)["sabotage"]
    assert v[idx["kind_reactor"]] == 1 and v[idx["active"]] == 1 and v[idx["countdown"]] == 1.0 and v[idx["door_0"]] == 1 and v[idx["door_3"]] == 1 and v[idx["door_1"]] == 0
    env._state["sabotage_info"]["countdown"] = 15.0
    assert all(env._observe(a)["sabotage"][idx["countdown"]] == 0.5 for a in env.agents)          # fraction of the largest value seen (30); everyone gets the alert
    env._state["sabotage_info"] = {"active": False, "kind": None, "countdown": -1.0, "timer": 20.0, "doors_closed": []}
    env._observe(imp)
    env._state["sabotage_info"]["timer"] = 10.0
    v = env._observe(imp)["sabotage"]
    assert v[idx["active"]] == 0 and v[idx["cooldown"]] == 0.5 and not any(v[idx[f"kind_{k}"]] for k in ("lights", "reactor"))
    env.close()


def test_a_closed_door_hides_what_is_behind_it():
    from amongus_rl.layout import SABOTAGE_FIELDS
    env = make(num_players=4, vision_radius=8.0, map_view=(32, 0.5))
    env.reset(seed=0)
    me, other = env._state["players"][0], env._state["players"][1]
    me["role"], me["pos"], other["pos"] = "crew", [5.0, 5.0], [8.0, 5.0]
    door = {"slot": 2, "pos": [6.5, 5.0], "shadow": [6.5, 3.0, 6.5, 7.0]}

    def sees():
        return bool(env.layout.slots(env._observe(me["id"])["obs"])[0][0])

    env._state["sabotage_info"].update(doors=[], doors_closed=[])
    assert sees()
    env._state["sabotage_info"].update(doors=[door], doors_closed=[2])
    assert not sees()
    assert env._observe(me["id"])["sabotage"][SABOTAGE_FIELDS.index("door_2")] == 1.0   # the door does not hide itself
    env._state["phase"] = "meeting"
    assert sees()
    env._state["phase"], me["alive"] = "playing", False
    assert sees()                                                                       # a ghost
    env.close()


def test_a_crewmate_knows_only_the_closed_doors_it_sees_and_never_the_sabotage_cooldown():
    from amongus_rl.layout import SABOTAGE_FIELDS
    idx = {k: i for i, k in enumerate(SABOTAGE_FIELDS)}
    env = make(num_players=4, vision_radius=3.0)
    env.reset(seed=0)
    imp = next(p for p in env._state["players"] if p["role"] == "impostor")
    crew = next(p for p in env._state["players"] if p["role"] == "crew")
    crew["pos"] = [5.0, 5.0]
    env._state["sabotage_info"] = {"active": False, "kind": None, "countdown": -1.0, "timer": 15.0, "timer_full": 30.0, "doors_closed": [0, 3, 5],
                                   "doors": [{"slot": 0, "pos": [6.0, 5.0]}, {"slot": 3, "pos": [5.0, 15.0]}, {"slot": 5, "pos": [15.0, 5.0]}, {"slot": 5, "pos": [5.0, 7.0]}]}

    def doors(agent):
        v = env._observe(agent)["sabotage"]
        return {k for k in range(16) if v[idx[f"door_{k}"]] == 1.0}

    assert doors(imp["id"]) == {0, 3, 5} and env._observe(imp["id"])["sabotage"][idx["cooldown"]] == 0.5   # its sabotage map; 15 s of the 30 s the game reports
    assert doors(crew["id"]) == {0, 5}                                       # slot 3 is far away; one of slot 5's two doors is near
    assert env._observe(crew["id"])["sabotage"][idx["cooldown"]] == 0.0      # it has no sabotage button
    env._localmap = LocalMap(fine_grid(walls_col=5.5), (32, 0.5), 8.0)
    assert doors(crew["id"]) == {5}                                          # a wall now stands before slot 0's door
    env._state["phase"] = "meeting"
    assert doors(crew["id"]) == set()                                        # at the table it sees no door
    env._state["phase"], crew["alive"] = "playing", False
    assert doors(crew["id"]) == {0, 3, 5}                                    # a ghost sees the whole ship
    env.close()


def test_sabotaged_communications_hide_the_tasks_as_the_game_does():
    from amongus_rl.layout import task_row_type
    env = make(num_players=4)
    env.reset(seed=0)
    players = env._state["players"]
    imp = next(p["id"] for p in players if p["role"] == "impostor")
    crew = next(p for p in players if p["role"] == "crew")
    rows = []
    for a in (imp, crew["id"]):
        rows += [{"player": a, "id": 1, "type": "SwipeCard", "room": "Admin", "step": 0, "max_step": 1, "locations": [[1.0, 1.0]]},
                 {"player": a, "id": 2, "type": "FixComms", "room": "Comms", "step": 0, "max_step": None, "locations": [[9.0, 9.0]]}]
    env._tasks_cache = (env._state["tick"], tuple(int(p["tasks_done"]) for p in players), rows)
    listed = lambda a: [task_row_type(r) for r in env._observe(a)["tasks"] if r[0] > 0.5]  # noqa: E731
    env._state["sabotage_info"] = {"active": True, "kind": "lights", "countdown": -1.0, "timer": 0.0, "doors_closed": []}
    assert listed(crew["id"]) == ["SwipeCard", "FixComms"] and len(env._pending_spots(crew["id"])) == 2     # another sabotage hides nothing
    env._state["sabotage_info"]["kind"] = "comms"
    for alive in (True, False):                                             # the HUD says only "Comms Sabotaged", to a ghost too
        crew["alive"] = alive
        assert listed(crew["id"]) == ["FixComms"]
    assert listed(imp) == ["SwipeCard", "FixComms"]                         # an impostor keeps its list
    assert env._pending_spots(crew["id"]) == env._pending_spots(imp) == [(9.0, 9.0)]   # no task icon for anyone, only the repair
    assert len(env.pending_tasks(crew["id"])) == 2                          # bots' and rewards' view is unchanged
    env.close()


def test_cooldowns_use_the_full_duration_the_game_reports():
    env = make(num_players=4)
    env.reset(seed=0)
    me = env._state["players"][0]
    cd = lambda f: round(env.layout.self_view(env._observe("player_0")["obs"])[f], 6)  # noqa: E731
    me["cooldown_full"] = {"kill": 25.0, "ability": 0.0, "ability2": 0.0, "sabotage": 30.0}
    me["cooldowns"] = {"kill": 10.0, "ability": 8.0, "ability2": 0.0, "sabotage": 10.0}
    assert (cd("cd_kill"), cd("cd_sabotage")) == (0.4, round(10 / 30, 6))    # the first value of the match is not 1
    assert cd("cd_ability") == 1.0                                           # unknown full duration: the largest value seen
    me["cooldowns"]["kill"] = 25.0
    assert cd("cd_kill") == 1.0
    me["cooldowns"]["kill"] = 10.0
    assert cd("cd_kill") == 0.4                                              # the same seconds read the same before and after the first kill
    me["cooldowns"]["kill"] = 40.0
    assert cd("cd_kill") == 1.0                                              # never above 1
    env.close()


def test_tasks_list_observation_and_cooldown_fractions():
    from amongus_rl import protocol
    from amongus_rl.layout import MAX_TASKS, TASK_FIELDS, TASK_ROOM_COL, TASK_TYPE_COL, task_row_room, task_row_type
    env = make(num_players=4)
    env.reset(seed=0)
    me = next(p for p in env._state["players"] if p["tasks_total"] > 0)["id"]
    env._tasks_cache = (env._state["tick"], tuple(int(p["tasks_done"]) for p in env._state["players"]), [
        {"player": me, "id": 2, "type": "FixWiring", "room": "Electrical", "step": 1, "max_step": 3},
        {"player": me, "id": 1, "type": "SwipeCard", "room": "Admin", "step": 1, "max_step": 1},
        {"player": "player_9", "id": 3, "type": "FixWiring", "room": "Admin", "step": 0, "max_step": 3}])
    t = env._observe(me)["tasks"]
    assert t.shape == (MAX_TASKS, len(TASK_FIELDS)) and t[:, 0].sum() == 2                       # only the player's own tasks
    assert t[0, 1] == 1.0 and t[0, 2] == 1.0                                                      # ordered by id: number 1 (SwipeCard) is done
    assert abs(t[1, 2] - 1 / 3) < 1e-6 and t[1, TASK_TYPE_COL + protocol.TASK_TYPES.index("FixWiring")] == 1.0                   # type and room are one-hot
    assert t[1, TASK_TYPE_COL:TASK_ROOM_COL].sum() == 1.0 and t[1, TASK_ROOM_COL + protocol.ROOM_TYPES.index("Electrical")] == 1.0 and t[1, TASK_ROOM_COL:].sum() == 1.0
    assert (task_row_type(t[1]), task_row_room(t[1])) == ("FixWiring", "Electrical")
    # cooldowns: fraction of the largest value seen, 0 when ready
    env._state["players"][0]["cooldowns"] = {"kill": 20.0, "ability": 0.0, "ability2": 0.0, "sabotage": 0.0}
    v = env.layout.self_view(env._observe("player_0")["obs"])
    assert v["cd_kill"] == 1.0 and v["cd_ability"] == 0.0
    env._state["players"][0]["cooldowns"]["kill"] = 5.0
    assert env.layout.self_view(env._observe("player_0")["obs"])["cd_kill"] == 0.25
    env._state["players"][0]["cooldowns"]["kill"] = 0.0
    assert env.layout.self_view(env._observe("player_0")["obs"])["cd_kill"] == 0.0
    env.close()


def test_the_tasks_observation_skips_the_huds_text_lines_but_keeps_a_sabotage_repair():
    """The game's task list also holds a role's hint text (no steps, reported with the enum's default type) and, during a sabotage, its repair. Only the second is a task line."""
    from amongus_rl.layout import TASK_FIELDS  # noqa: F401
    env = make(num_players=4)
    env.reset(seed=0)
    me = next(p for p in env._state["players"] if p["tasks_total"] > 0)["id"]
    env._tasks_cache = (env._state["tick"], tuple(int(p["tasks_done"]) for p in env._state["players"]), [
        {"player": me, "id": 0, "type": "SubmitScan", "room": "Hallway", "step": 0, "max_step": None},        # the Spirit Guide's hint line: not a task
        {"player": me, "id": 2, "type": "FixWiring", "room": "Electrical", "step": 1, "max_step": 3},
        {"player": me, "id": 255, "type": "FixLights", "room": "Electrical", "step": 0, "max_step": None}])   # the repair of an active sabotage: the HUD lists it
    t = env._observe(me)["tasks"]
    assert t[:, 0].sum() == 2


def _three_in_a_row():
    env = make(num_players=4)
    env.reset(seed=0)
    env._localmap = LocalMap(fine_grid(), (32, 0.5), 8.0)   # no wall in the way
    pl = env._state["players"]
    pl[0]["pos"], pl[1]["pos"], pl[2]["pos"], pl[3]["pos"] = [10.0, 10.0], [11.0, 10.0], [12.0, 10.0], [13.0, 10.0]
    for p in pl:
        p["alive"] = True
    return env, pl


def test_a_living_player_is_not_shown_ghosts_players_in_vents_or_invisible_phantoms_but_a_ghost_sees_them():
    env, pl = _three_in_a_row()
    assert env.layout.slots(env._observe("player_0")["obs"])[:, 0].tolist() == [1.0, 1.0, 1.0]   # everyone in range and drawn
    pl[1]["alive"], pl[2]["in_vent"], pl[3]["invisible"] = False, True, True
    o = env._observe("player_0")
    assert env.layout.slots(o["obs"])[:, 0].tolist() == [0.0, 0.0, 0.0]   # a ghost, a vented player and an invisible Phantom: none is drawn for the living
    assert o["map"][L["others"]].sum() == 0
    pl[0]["alive"] = False
    o = env._observe("player_0")
    assert env.layout.slots(o["obs"])[:, 0].tolist() == [1.0, 1.0, 1.0]   # a ghost sees everyone
    env.close()


def test_a_ghosts_chat_message_reaches_only_the_dead():
    env = make(num_players=4)
    env.reset(seed=0)
    pl = env._state["players"]
    for p in pl:
        p["alive"] = True
    pl[2]["alive"] = pl[3]["alive"] = False
    env._state["chat"] = [{"from": "player_1", "text": "hi", "tick": 1, "dead": False}, {"from": "player_3", "text": "boo", "tick": 2, "dead": True}]
    def spoke(agent):   # `spoke` of the slots: the other players, in order (the agent's own slot is left out)
        return env.layout.slots(env._observe(agent)["obs"])[:, 5].tolist()

    assert spoke("player_0") == [1.0, 0.0, 0.0]   # a living player: player_1 spoke, the ghost's message does not exist for it
    assert spoke("player_2") == [0.0, 1.0, 1.0]   # a ghost reads both (slots: player_0, player_1, player_3)
    assert [m["text"] for m in env._chat_for(pl[0], env._state["chat"])] == ["hi"]
    assert [m["text"] for m in env._chat_for(pl[2], env._state["chat"])] == ["hi", "boo"]
    env.close()


def test_asking_for_room_options_the_real_game_does_not_apply_warns_once(monkeypatch):
    env = amongus_v1.parallel_env(num_players=4, num_impostors=1, tasks_per_crew=7, max_cycles=5)
    env.reset(seed=0)
    state = {"players": [{"role": "impostor", "tasks_total": 0}, {"role": "crew", "tasks_total": 5}, {"role": "crew", "tasks_total": 5}, {"role": "crew", "tasks_total": 5}]}   # a room with 5 tasks
    env._warned_room_options = False
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        env._warn_ignored_room_options(state)   # the fake mod applies what is asked: it never warns
    monkeypatch.setattr(type(env), "game_mode", property(lambda self: "window"))   # now pretend it is the real game
    env._warned_room_options = False
    with pytest.warns(UserWarning, match="tasks_per_crew=7 was asked, but the real game's room has 5"):
        env._warn_ignored_room_options(state)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        env._warn_ignored_room_options(state)   # only once
    env.close()


def test_room_options_that_were_not_asked_for_never_warn(monkeypatch):
    env = amongus_v1.parallel_env(num_players=4, max_cycles=5)
    env.reset(seed=0)
    monkeypatch.setattr(type(env), "game_mode", property(lambda self: "window"))
    env._warned_room_options = False
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        env._warn_ignored_room_options({"players": [{"role": "impostor", "tasks_total": 0}, {"role": "impostor", "tasks_total": 0}, {"role": "crew", "tasks_total": 9}]})
    env.close()


def test_the_minimap_never_drops_a_console_that_sits_outside_the_walkable_area():
    geo = MapGeometry.open_field(20.0, res=0.1)
    x_max = geo.origin[0] + geo.walkable.shape[1] * geo.res
    geo.meta["consoles"] = [{"pos": [x_max + 0.3, 10.0]}]   # a console a little beyond the last walkable cell, as the Navigation steering console is on the Skeld
    mini = MiniMap(geo)
    assert mini.to_cell((x_max + 0.3, 10.0)) is not None
    out = mini.render({"here": None, "tasks": [[x_max + 0.3, 10.0]]})
    assert out[MINIMAP_LAYERS.index("tasks")].sum() == 1
    assert mini.floor[:, 0].max() > 0.9 and mini.floor[:, -1].max() == 0.0   # the floor is not diluted into the edge columns: the strip beyond the walkable area stays empty


def test_vents_are_drawn_to_a_crewmate_only_in_its_field_of_view_and_to_impostors_and_engineers_always():
    env = make(num_players=4)
    env.reset(seed=0)
    me = env._state["players"][0]
    near, far = (me["pos"][0] + 1.0, me["pos"][1]), (me["pos"][0] + 6.0, me["pos"][1])
    env._localmap.geo.meta["vents"] = [{"pos": list(near)}, {"pos": list(far)}]
    env._localmap.vents = [near, far]
    env._localmap.radius = 2.0   # a short sight: only the near vent is in view
    for role, role_type, alive, expected in (("crew", "Crewmate", True, 1), ("impostor", "Impostor", True, 2), ("crew", "Engineer", True, 2), ("crew", "Crewmate", False, 2)):
        me.update(role=role, role_type=role_type, alive=alive, light_radius=2.0)
        assert env._observe("player_0")["map"][L["vents"]].sum() == expected, (role_type, alive)
    env.close()


# ---------------------------------------------------------------- the optional `ship` observation (the whole ship, always on)
SHIP = {name: i for i, name in enumerate(("floor", "you", "tasks"))}


def test_ship_is_off_by_default_and_both_versions_have_the_same_shape():
    assert "ship" not in make(num_players=4).observation_space("player_0").spaces
    for mode in ("centered", "fixed"):
        env = amongus_v1.parallel_env(num_players=4, max_cycles=20, ship_view=mode)
        obs, _ = env.reset(seed=0)
        assert env.observation_space("player_0")["ship"].shape == (3, 64, 64) and obs["player_0"]["ship"].shape == (3, 64, 64)
        env.close()
    with pytest.raises(ValueError):
        amongus_v1.parallel_env(num_players=4, ship_view="sideways")


def test_centered_ship_puts_the_player_in_the_middle_and_a_task_where_it_is_relative_to_the_player():
    from amongus_rl.localmap import ShipView

    geo = MapGeometry.open_field(40.0, res=0.1)
    view = ShipView(geo, "centered")
    out = view.render((20.0, 20.0), [(23.0, 25.0), (100.0, 100.0)])   # 3 units east and 5 north (the second is far outside)
    r0, c0 = int(np.argwhere(out[SHIP["you"]])[0][0]), int(np.argwhere(out[SHIP["you"]])[0][1])
    tr, tc = np.argwhere(out[SHIP["tasks"]]).tolist()[0]
    assert out[SHIP["you"]].sum() == 1 and out[SHIP["tasks"]].sum() == 1
    assert (tc - c0, r0 - tr) == (3, 5)                 # east = +columns, north = -rows
    moved = view.render((25.0, 20.0), [(23.0, 25.0)])   # the player walks 5 east: the same task is now 2 west
    r1, c1 = np.argwhere(moved[SHIP["you"]])[0]
    tr, tc = np.argwhere(moved[SHIP["tasks"]])[0]
    assert (r1, c1) == (r0, c0) and (tc - c1, r1 - tr) == (-2, 5)
    assert out[SHIP["floor"]].sum() > 0   # the floor is drawn


def test_centered_ship_shows_the_floor_shifting_and_zeros_beyond_the_ship():
    from amongus_rl.localmap import ShipView

    geo = MapGeometry.open_field(40.0, res=0.1)   # floor everywhere in [0, 40]
    view = ShipView(geo, "centered")
    near_edge = view.render((2.0, 20.0))   # 2 units from the west edge: the left of the window is outside the ship
    assert near_edge[SHIP["floor"]][:, 0].sum() == 0 and near_edge[SHIP["floor"]][:, 32].sum() > 0
    centre = view.render((20.0, 20.0))
    assert centre[SHIP["floor"]].sum() > near_edge[SHIP["floor"]].sum()


def test_fixed_ship_is_the_minimap_picture_but_always_on():
    from amongus_rl.localmap import MiniMap, ShipView

    geo = MapGeometry.open_field(40.0, res=0.1)
    fixed, mini = ShipView(geo, "fixed"), MiniMap(geo)
    out = fixed.render((10.0, 12.0), [(30.0, 5.0)])
    assert np.array_equal(out, mini.render({"here": [10.0, 12.0], "tasks": [[30.0, 5.0]]}))
    assert out[SHIP["you"]].sum() == 1 and out[SHIP["tasks"]].sum() == 1


@pytest.mark.parametrize("mode", ["centered", "fixed"])
def test_the_environment_fills_ship_with_the_players_position_and_its_pending_tasks(mode):
    env = amongus_v1.parallel_env(num_players=4, max_cycles=20, ship_view=mode)
    obs, _ = env.reset(seed=0)
    ship = obs["player_0"]["ship"]
    assert ship[SHIP["you"]].sum() == 1 and ship[SHIP["floor"]].sum() > 0
    expected = len(env._pending_spots("player_0"))
    assert expected >= 1 and ship[SHIP["tasks"]].sum() <= expected   # (two consoles can share a cell)
    assert ship[SHIP["tasks"]].sum() >= 1
    env.close()


def test_ship_view_refuses_to_run_without_the_map():
    with pytest.raises(ValueError, match="map_view"):
        amongus_v1.parallel_env(num_players=4, map_view=False, ship_view="centered")
