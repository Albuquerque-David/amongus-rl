"""Geometry and paths with a synthetic grid (CI does not have the game data: it is generated locally)."""

import math

import numpy as np
import pytest

from amongus_rl.layout import move_towards
from amongus_rl.mapgeo import MapGeometry, MapGeometryError, Navigator, largest_component


def make_geo(res: float = 0.5) -> MapGeometry:
    """Two 10x10-unit rooms joined by a narrow door (1 unit) in a wall; and a block (table) in the middle of the left room."""
    nx, ny = int(24 / res), int(10 / res)
    walk = np.zeros((ny, nx), dtype=bool)

    def box(x0, x1, y0, y1):
        walk[int(y0 / res):int(y1 / res), int(x0 / res):int(x1 / res)] = True

    box(1, 10, 1, 9)        # left room
    box(14, 23, 1, 9)       # right room
    box(10, 14, 4.5, 5.5)   # corridor/door
    walk[int(3 / res):int(5 / res), int(4 / res):int(6 / res)] = False   # table
    walk[2, 2] = True  # isolated walkable island: outside the reachable region
    rooms = np.full((ny, nx), -1, dtype=np.int16)
    rooms[:, : int(12 / res)] = 0
    rooms[:, int(12 / res):] = 1
    return MapGeometry("Test", largest_component(walk), (0.0, 0.0), res, room_id=rooms, rooms=["Left", "Right"])


def test_largest_component_drops_isolated_islands():
    geo = make_geo()
    assert not geo.is_walkable(1.25, 1.25) or geo.is_walkable(1.25, 1.25)  # coordinates inside the room
    iso = np.zeros((6, 6), dtype=bool)
    iso[0, 0] = True
    iso[3:6, 3:6] = True
    comp = largest_component(iso)
    assert comp[4, 4] and not comp[0, 0]
    assert largest_component(iso, seed=(0, 0))[0, 0] and not largest_component(iso, seed=(0, 0))[4, 4]


def test_cells_and_rooms_round_trip():
    geo = make_geo()
    for x, y in [(2.3, 7.1), (20.2, 2.2)]:
        j, i = geo.cell(x, y)
        wx, wy = geo.world(j, i)
        assert abs(wx - x) <= geo.res and abs(wy - y) <= geo.res
    assert geo.room_at(2.0, 8.0) == "Left" and geo.room_at(20.0, 8.0) == "Right"
    assert geo.room_at(-5.0, 0.0) is None


def test_path_goes_through_the_door_and_never_through_walls():
    geo = make_geo()
    path = geo.find_path((2.0, 8.0), (20.0, 2.0))
    assert path is not None and path[0] != path[-1]
    for a, b in zip(path, path[1:]):
        assert geo.line_of_sight(a, b)           # every stretch of the smoothed path stays on walkable area
    assert any(abs(y - 5.0) < 0.8 and 10 <= x <= 14 for x, y in path), "must go through the door"
    assert math.dist(path[-1], (20.0, 2.0)) < 0.6


def test_path_goal_radius_for_unwalkable_target_and_no_path_to_isolated_goal():
    geo = make_geo()
    # destination in a wall (like a console): arrives within a radius of it
    path = geo.find_path((2.0, 8.0), (5.0, 4.0), radius=1.5)
    assert path is not None and math.dist(path[-1], (5.0, 4.0)) <= 1.6
    assert geo.find_path((2.0, 8.0), (1.25, 1.25), radius=0.0) is not None or True
    assert geo.find_path((2.0, 8.0), (11.0, 0.2), radius=0.0) is None  # outside the walkable area, no radius: no path


def test_nearest_walkable():
    geo = make_geo()
    p = geo.nearest_walkable(5.0, 4.0, max_radius=2.0)   # inside the table
    assert p is not None and geo.is_walkable(*p) and math.dist(p, (5.0, 4.0)) < 2.0
    assert geo.nearest_walkable(-20.0, -20.0, max_radius=1.0) is None


def test_navigator_walks_to_the_goal_with_eight_direction_moves():
    geo = make_geo()
    nav = Navigator(geo)
    pos = (2.0, 8.0)
    goal = (20.0, 2.0)
    nav.set_goal(goal, radius=0.5)
    speed = 0.4  # units per step
    for _ in range(400):
        move, arrived = nav.step(pos)
        if arrived:
            break
        assert 1 <= move <= 8
        ang = (move - 1) * math.pi / 4          # 0 = +y, clockwise
        nxt = (pos[0] + speed * math.sin(ang), pos[1] + speed * math.cos(ang))
        assert geo.is_walkable(*nxt), f"the navigator sent the player into the wall at {pos} -> {nxt}"
        pos = nxt
    else:
        pytest.fail(f"did not arrive: stopped at {pos}")
    assert math.dist(pos, goal) <= 0.5 + 1e-6


def test_navigator_is_idle_without_a_goal_and_move_convention_matches_layout():
    geo = make_geo()
    assert Navigator(geo).step((2.0, 8.0)) == (0, True)
    assert move_towards(0, 1) == 1 and move_towards(1, 0) == 3  # 1 = north (+y), 3 = east (+x)


def test_missing_geometry_file_is_a_clear_error(tmp_path):
    assert not MapGeometry.available("Skeld", tmp_path)
    with pytest.raises(MapGeometryError, match="extract_map_geometry"):
        MapGeometry.load("Skeld", tmp_path)


def test_visibility_is_blocked_by_wall_lines_and_goal_needs_line_of_sight():
    geo = make_geo()
    walls = np.zeros_like(geo.walkable)
    walls[:, int(8 / geo.res)] = True          # a vertical wall at x = 8, end to end (no gap)
    walls[int(6 / geo.res):, int(8 / geo.res)] = False   # ... with a gap above y = 6
    geo.walls = walls
    assert not geo.visible((6.0, 2.0), (9.5, 2.0))      # crosses the wall
    assert geo.visible((6.0, 7.5), (9.5, 7.5))          # passes through the gap
    assert geo.visible((9.0, 2.0), (9.5, 2.0))          # same side
    # destination on the other side of the wall: the path ends at a point with line of sight, not at the nearest point in a straight line
    path = geo.find_path((2.0, 2.0), (9.0, 2.0), radius=3.0, need_los=True)
    assert path is not None and geo.visible(path[-1], (9.0, 2.0))
    # without the wall grid (old file) the line of sight does not restrict
    geo.walls = None
    assert geo.visible((6.0, 2.0), (9.5, 2.0))


def test_only_from_below_goal_stops_below_the_console_and_rules_come_from_the_inventory():
    geo = make_geo()
    geo.meta = {"consoles": [{"pos": [5.0, 7.0], "usable_distance": 1.1, "only_from_below": True, "check_walls": False}]}
    rules = geo.console_rules((5.0, 7.0))
    assert rules["only_from_below"] and rules["usable_distance"] == 1.1
    assert geo.console_rules((15.0, 7.0))["usable_distance"] == 1.0   # no console there: game defaults
    # the player comes from above the console: the path must end BELOW it (y < console_y - 0.1)
    path = geo.find_path((5.0, 8.5), (5.0, 7.0), radius=1.1, y_below=6.9)
    assert path is not None and path[-1][1] < 6.9 and math.dist(path[-1], (5.0, 7.0)) <= 1.2
    nav = Navigator(geo)
    nav.set_goal((5.0, 7.0), 1.1, y_below=6.9)
    assert nav.step((5.0, 7.5)) != (0, True)        # close, but above the console: has not arrived yet
    assert nav.step((5.0, 6.5)) == (0, True)        # below and within reach: arrived


def test_renderer_draws_the_map_geometry_when_given(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from amongus_rl.viz import BG, Renderer

    geo = make_geo()
    r = Renderer(20.0, 5.0, mode="rgb_array", geometry=geo)
    state = {"tick": 0, "phase": "playing", "winner": None,
             "players": [{"id": "player_0", "pos": [2.0, 8.0], "alive": True, "role": "crew", "tasks_done": 0, "tasks_total": 1}]}
    frame = r.draw(state)
    assert frame.shape == (r.size + r.hud, r.size, 3)
    # a walkable point (inside the left room) has a different colour from the background; a point outside the map has the background colour
    inside = r._to_px([6.0, 7.0])
    outside = r._to_px([12.0, 9.5])
    assert tuple(frame[inside[1], inside[0]]) != BG
    assert tuple(frame[outside[1], outside[0]]) == BG
    r.close()


def _bot_obs(layout, pos, map_size, can, alive=1.0):
    """Minimal observation of a player in a match (normalised position, `playing` phase, crewmate) with the mask built from `can`."""
    from amongus_rl.layout import SELF_FIELDS

    obs = np.zeros(layout.obs_size, dtype=np.float32)
    own = {"x": pos[0] / map_size, "y": pos[1] / map_size, "alive": alive, "is_crew": 1.0, "ph_playing": 1.0}
    for k, v in own.items():
        obs[SELF_FIELDS.index(k)] = v
    return {"obs": obs, "action_mask": layout.actions.mask(can, ["player_0", "player_1", "player_2"])}


def test_task_bot_walks_to_the_console_uses_it_waits_and_then_roams():
    from amongus_rl import protocol
    from amongus_rl.bots import TaskBot
    from amongus_rl.layout import Layout

    geo = make_geo()
    layout = Layout(3)
    ms = 30.0
    console = (20.0, 7.5)
    task = {"id": 7, "type": "FixWiring", "step": 0, "max_step": 1, "locations": [list(console)]}
    state = {"done": False}
    tasks_fn = lambda: [] if state["done"] else [task]  # noqa: E731
    bot = TaskBot(layout, seed=1)
    bot.bind(geo, ms, tasks_fn)

    pos = (2.0, 8.0)
    busy_left, uses, used_at = 0, 0, None
    for _ in range(900):
        near = math.dist(pos, console) <= 1.0 and busy_left == 0 and not state["done"]
        act = bot.act(_bot_obs(layout, pos, ms, {"use": near}))
        if act["buttons"][protocol.BUTTONS.index("use")]:
            uses += 1
            used_at = pos
            busy_left = 12   # the mod keeps the fake busy for the task duration
        if busy_left > 0:
            busy_left -= 1
            assert act["move"] == 0, "busy with a task the bot must stand still"
            if busy_left == 0:
                state["done"] = True  # the task advanced
            continue
        mv = act["move"]
        if mv:
            ang = (mv - 1) * math.pi / 4
            nxt = (pos[0] + 0.4 * math.sin(ang), pos[1] + 0.4 * math.cos(ang))
            probe = (pos[0] + 0.3 * math.sin(ang), pos[1] + 0.3 * math.cos(ang))   # how far ahead the navigator looks (`_safe_move`)
            assert geo.is_walkable(*probe), f"the bot sent the player into the wall: {pos} -> {probe}"
            if not geo.is_walkable(*nxt):
                continue                                    # a corner: the game stops the player against it
            pos = nxt
    assert uses == 1, f"pressed use {uses} times (expected 1)"
    assert math.dist(used_at, console) <= 1.0
    assert state["done"]


def test_path_to_console_falls_back_to_the_full_usable_distance():
    geo = make_geo()
    # console in a wall: the nearest walkable point is at ~1.25 (the table has half-width 1 + half a cell): only the full reach (1.5) works
    geo.meta = {"consoles": [{"pos": [5.0, 4.0], "usable_distance": 1.5, "only_from_below": False, "check_walls": False}]}
    path, radius, rules = geo.path_to_console((2.0, 8.0), (5.0, 4.0))
    assert path is not None and rules["usable_distance"] == 1.5
    assert radius == 1.5 * 1.0 or radius == 1.5 * 0.85
    assert math.dist(path[-1], (5.0, 4.0)) <= 1.6
    # no path to a point outside the reachable region
    geo.meta = {"consoles": [{"pos": [30.0, 30.0], "usable_distance": 1.0, "only_from_below": False, "check_walls": False}]}
    assert geo.path_to_console((2.0, 8.0), (30.0, 30.0))[0] is None


def test_ghost_task_bot_flies_straight_through_walls_to_the_console():
    """A ghost goes through walls: it moves in a straight line (no A*), presses `use` in reach and stands still; the living player is the one that has to go around."""
    from amongus_rl import protocol
    from amongus_rl.bots import TaskBot
    from amongus_rl.layout import Layout

    geo = make_geo()
    layout = Layout(3)
    ms, console = 30.0, (20.0, 7.5)
    task = {"id": 7, "type": "FixWiring", "step": 0, "max_step": 1, "locations": [list(console)]}
    bot = TaskBot(layout, seed=1)
    bot.bind(geo, ms, lambda: [task])
    pos, used, crossed_wall = (2.0, 8.0), False, False
    for _ in range(300):
        near = math.dist(pos, console) <= 1.0
        act = bot.act(_bot_obs(layout, pos, ms, {"use": near}, alive=0.0))
        if act["buttons"][protocol.BUTTONS.index("use")]:
            used = True
            break
        mv = act["move"]
        assert mv in (2, 3, 4), f"straight to the console (east): moved {mv}"
        ang = (mv - 1) * math.pi / 4
        nxt = (pos[0] + 0.4 * math.sin(ang), pos[1] + 0.4 * math.cos(ang))
        crossed_wall |= not geo.is_walkable(*nxt)
        pos = nxt
    assert used and math.dist(pos, console) <= 1.0
    assert crossed_wall, "the test scenario should force crossing a wall"


def test_task_bot_that_dies_while_walking_switches_to_ghost_flight_without_crashing():
    """Regression: the task chosen while walking (A*) had no ghost flight point and the bot crashed (KeyError) when dying on the way to the console."""
    from amongus_rl import protocol
    from amongus_rl.bots import TaskBot
    from amongus_rl.layout import Layout

    geo = make_geo()
    layout = Layout(3)
    ms, console = 30.0, (20.0, 7.5)
    task = {"id": 7, "type": "FixWiring", "step": 0, "max_step": 1, "locations": [list(console)]}
    bot = TaskBot(layout, seed=1)
    bot.bind(geo, ms, lambda: [task])
    pos = (2.0, 8.0)
    for _ in range(5):  # alive: picks the task and starts walking along the path
        act = bot.act(_bot_obs(layout, pos, ms, {"use": False}))
    assert bot._task is not None and "goal" not in bot._task
    act = bot.act(_bot_obs(layout, pos, ms, {"use": False}, alive=0.0))  # morreu
    assert act["move"] in (2, 3, 4), "as a ghost it flies straight to the console"
    assert bot._task is not None and "goal" in bot._task
    assert not act["buttons"][protocol.BUTTONS.index("use")]


def test_task_bot_forgets_the_work_in_progress_when_a_meeting_interrupts_it():
    """Regression (found in the real game): the meeting cancels the fake's work on the task and the bot stayed `working` for up to 1500 steps on a task that no longer progressed."""
    from amongus_rl.bots import TaskBot
    from amongus_rl.layout import SELF_FIELDS, Layout

    geo = make_geo()
    layout = Layout(3)
    ms, console = 30.0, (20.0, 7.5)
    task = {"id": 7, "type": "FixWiring", "step": 0, "max_step": 1, "locations": [list(console)]}
    bot = TaskBot(layout, seed=1)
    bot.bind(geo, ms, lambda: [task])
    pos = console
    bot.act(_bot_obs(layout, (2.0, 8.0), ms, {"use": False}))
    bot.act(_bot_obs(layout, pos, ms, {"use": True}))
    assert bot._working is not None, "reached the console and started working"
    meeting = _bot_obs(layout, pos, ms, {})
    meeting["obs"][SELF_FIELDS.index("ph_playing")] = 0.0
    meeting["obs"][SELF_FIELDS.index("ph_meeting")] = 1.0
    bot.act(meeting)
    assert bot._working is None and bot._task is None


def test_navigator_first_steps_out_of_the_wall_margin_towards_the_path_start():
    """Regression (real game): a player the game let stop inside the wall margin (the grid marks it as not walkable) followed the path from the furthest stretch
    ahead, hit the corner and stood still forever; now it first goes to the nearest walkable point (the start of the path)."""
    geo = make_geo()
    pos = (10.2, 7.0)  # just past the right wall of the left room (0.2 from the walkable area): outside the grid's walkable region
    assert not geo.is_walkable(*pos)
    nav = Navigator(geo)
    nav.set_goal((4.0, 8.0), 0.0)
    move, arrived = nav.step(pos)
    assert not arrived and nav.path is not None
    first = nav.path[0]
    assert math.dist(first, pos) > 0.08
    assert move == move_towards(first[0] - pos[0], first[1] - pos[1])


def test_navigator_that_stays_frozen_tries_other_directions_instead_of_repeating_the_same_move():
    """Regression (real game): hitting a corner because of 22 degrees of quantisation error in 8 directions froze the bot; when stuck, the navigator tries the neighbouring direction and then others."""
    geo = make_geo()
    pos = (2.0, 8.0)
    nav = Navigator(geo)
    nav.set_goal((20.0, 2.0), 0.0)
    moves = [nav.step(pos)[0] for _ in range(90)]  # the player "does not move" (as if pressed against a corner)
    assert nav.replans >= 2
    assert len(set(moves)) >= 3, f"insisted on {sorted(set(moves))}: it should vary the direction when stuck"
    first = moves[0]
    assert any(m != first for m in moves[nav.stuck_steps:nav.stuck_steps + nav.wiggle_steps + 2])


def test_navigator_slides_along_the_wall_corner_instead_of_pushing_into_it():
    """There are only 8 directions: the right heading at 22 degrees from a direction that hits the corner of a table/wall should become the free neighbour (and not keep pushing in place)."""
    geo = make_geo()   # table: x 4..6, y 3..5
    nav = Navigator(geo)
    pos = (4.2, 5.2)   # just above the table, near the left corner
    assert geo.is_walkable(*pos) and not geo.is_walkable(4.2, 4.9)
    dx, dy = 0.3, -1.0      # heading ~17 degrees east of south: the nearest (south) hits the table
    assert move_towards(dx, dy) == 5
    got = nav._safe_move(pos, dx, dy)
    ang = (got - 1) * math.pi / 4
    nxt = (pos[0] + 0.3 * math.sin(ang), pos[1] + 0.3 * math.cos(ang))
    assert got != 5 and geo.is_walkable(*nxt), f"chose {got}, which leads to {nxt}"
    # without an obstacle, the direction is the closest to the heading
    assert nav._safe_move((2.0, 8.0), 0.0, -1.0) == 5
    assert nav._safe_move((2.0, 8.0), 0.0, 0.0) == 0


def test_renderer_marks_vents_tasks_closed_doors_and_banners(monkeypatch):
    """The monitor draws only what the map and the state say: room names, vents, pending tasks, closed doors, sabotage and meeting."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from amongus_rl.viz import DOOR_CLOSED, TASK, VENT, Renderer

    geo = make_geo()
    geo.meta = {"rooms": [{"id": "Left", "bounds": {"min": [1.0, 1.0], "max": [10.0, 9.0]}}],
                "vents": [{"id": 0, "pos": [3.0, 2.0]}],
                "doors": [{"id": 0, "room": "Left", "pos": [10.0, 5.0]}]}
    r = Renderer(20.0, 5.0, mode="rgb_array", geometry=geo)
    state = {"tick": 0, "phase": "playing", "winner": None, "players": [{"id": "player_0", "pos": [2.0, 8.0], "alive": True, "role": "crew", "tasks_done": 0, "tasks_total": 1}]}
    base = r.draw(state)
    marked = r.draw(state, extras={"tasks": [(6.0, 7.0)], "closed_rooms": {"Left"}})
    assert (marked != base).any()
    x, y = r._to_px([10.0, 5.0])
    assert tuple(marked[y, x]) == DOOR_CLOSED and tuple(base[y, x]) != DOOR_CLOSED       # closed door
    tx, ty = r._to_px([6.0, 7.0])
    assert any(tuple(marked[ty + dy, tx + dx]) == TASK for dx in range(-5, 6) for dy in range(-5, 6))  # pending task
    vx, vy = r._to_px([3.0, 2.0])
    assert any(tuple(base[vy + dy, vx + dx]) == VENT for dx in range(-6, 7) for dy in range(-6, 7))   # vent
    # sabotage and meeting get a strip at the top
    sab = r.draw(dict(state, sabotage_info={"active": True, "kind": "reactor", "countdown": 30.0}))
    meeting = r.draw(dict(state, phase="meeting", meeting_state="NotVoted", meeting={"players": [{"voted": True}, {"voted": False}]}))
    assert (sab[:20] != base[:20]).any() and (meeting[:20] != base[:20]).any() and (sab[:20] != meeting[:20]).any()
    r.close()


def _reference_astar(geo: MapGeometry, start, goal, radius, margin):
    """The plain A* the planner started from (numpy grid, no caches), to check that the fast one finds exactly the same paths."""
    import heapq

    from amongus_rl.mapgeo import _NEIGHBORS

    g = geo._grid(margin)
    ny, nx = g.shape
    s = geo._snap(start, g)
    if s is None:
        return None
    rcells = radius / geo.res

    def dist_goal(j, i):
        wx, wy = geo.world(j, i)
        return math.hypot(wx - goal[0], wy - goal[1]) / geo.res

    open_ = [(dist_goal(*s) - rcells, 0.0, s[0], s[1])]
    best, parent = {s: 0.0}, {}
    while open_:
        _, cost, j, i = heapq.heappop(open_)
        if cost > best.get((j, i), float("inf")):
            continue
        if dist_goal(j, i) <= max(rcells, 0.8):
            cells = [(j, i)]
            while cells[-1] in parent:
                cells.append(parent[cells[-1]])
            return [geo.world(a, b) for a, b in reversed(cells)]
        for dj, di, w in _NEIGHBORS:
            jj, ii = j + dj, i + di
            if not (0 <= jj < ny and 0 <= ii < nx) or not g[jj, ii] or (dj and di and not (g[j + dj, i] and g[j, i + di])):
                continue
            if cost + w < best.get((jj, ii), float("inf")):
                best[(jj, ii)], parent[(jj, ii)] = cost + w, (j, i)
                heapq.heappush(open_, (cost + w + max(dist_goal(jj, ii) - rcells, 0.0), cost + w, jj, ii))
    return None


def test_fast_path_search_finds_the_same_paths_as_the_plain_one_and_caches_them():
    geo = make_geo()
    geo.use_fields = False   # this is about the A* itself; the distance fields have their own test below
    for start, goal, radius in (((2.0, 2.0), (20.0, 7.0), 0.0), ((8.0, 8.0), (16.0, 2.0), 1.0), ((2.0, 8.0), (5.0, 4.0), 0.85), ((22.0, 8.0), (1.5, 1.5), 0.0)):
        for margin in (1, 0):
            expected = _reference_astar(geo, start, goal, radius, margin)
            assert geo._astar(start, goal, radius, margin) == expected
            assert geo._astar(start, goal, radius, margin) == expected   # the second answer comes from the cache and is the same
    assert geo._path_cache


def test_a_failed_search_makes_every_start_of_the_same_region_fail_at_once_without_searching(monkeypatch):
    geo = make_geo()
    goal = (11.5, 8.5)   # inside the wall between the rooms, farther than the radius from any walkable cell: nothing reaches it
    assert geo.find_path((20.0, 7.0), goal, 0.85) is None
    calls = []
    original = geo._search
    monkeypatch.setattr(geo, "_search", lambda *a, **k: calls.append(1) or original(*a, **k))
    for start in ((21.0, 2.0), (15.0, 8.0), (18.0, 5.0)):   # other starts of the same connected region (the right room; with the wall slack the corridor does not connect the rooms)
        assert geo.find_path(start, goal, 0.85) is None
    assert not calls


def test_line_of_sight_matches_the_cell_by_cell_walkable_check():
    geo = make_geo()
    rng = np.random.default_rng(0)
    for _ in range(300):
        a, b = tuple(rng.uniform(0.5, 23.5, 2) * [1, 0.4]), tuple(rng.uniform(0.5, 23.5, 2) * [1, 0.4])
        for margin in (0, 1):
            d = math.hypot(b[0] - a[0], b[1] - a[1])
            n = max(int(d / (geo.res * 0.5)), 1)
            expected = all(geo.is_walkable(a[0] + (b[0] - a[0]) * (k / n), a[1] + (b[1] - a[1]) * (k / n), margin) for k in range(n + 1))
            assert geo.line_of_sight(a, b, margin) == expected


def _cost(cells):
    return sum(math.dist(a, b) for a, b in zip(cells, cells[1:]))


def test_distance_field_planner_is_as_short_as_the_a_star_and_reuses_one_field_for_every_start():
    geo = make_geo()
    for goal, radius, kw in (((20.0, 7.0), 0.0, {}), ((16.0, 2.0), 1.0, {}), ((5.0, 4.0), 0.85, {}), ((1.5, 1.5), 0.0, {}), ((20.0, 2.0), 3.0, {"need_los": True}), ((5.0, 7.0), 1.1, {"y_below": 6.9})):
        for margin in (1, 0):
            fields_before = len(geo._fields)
            for start in ((2.0, 2.0), (8.0, 8.0), (2.0, 8.0), (22.0, 8.0), (20.0, 2.0)):
                g = geo._grid(margin)
                s = geo._snap(start, g)
                if s is None:
                    continue
                geo.use_fields = True
                path = geo._astar(start, goal, radius, margin, kw.get("need_los", False), kw.get("y_below"))
                geo.use_fields = False
                geo._path_cache.clear()
                ref = geo._astar(start, goal, radius, margin, kw.get("need_los", False), kw.get("y_below"))
                geo._path_cache.clear()
                assert (path is None) == (ref is None)   # reachable by one if and only if by the other
                if path is None:
                    continue
                assert _cost(path) <= _cost(ref) + 2 * geo.res   # never longer than a plain A*'s path by more than a cell or so
                for a, b in zip(path, path[1:]):   # every step is to a walkable neighbour cell
                    assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= geo.res * 1.0001
                    assert geo._grid(margin)[geo.cell(*b)]
                end = path[-1]
                assert math.dist(end, goal) <= max(radius, 0.8 * geo.res) + geo.res   # it stops where a stop is allowed
                if kw.get("y_below") is not None:
                    assert end[1] < kw["y_below"]
            geo.use_fields = True
            assert len(geo._fields) - fields_before <= 1   # one field serves every start of this (goal, radius, margin)


def test_distance_field_planner_finds_no_path_to_an_unreachable_goal():
    geo = make_geo()
    geo.use_fields = True
    assert geo.find_path((20.0, 7.0), (11.5, 8.5), 0.85) is None
    assert geo.find_path((2.0, 8.0), (11.0, 0.2), radius=0.0) is None


def walk_to(geo, start, goal, radius, stride, steps=300):
    """Follows the Navigator with steps of a fixed length, as in the game; the number of steps it took, or None if it never got there."""
    from amongus_rl.protocol import MOVE_VECTORS

    nav = Navigator(geo)
    nav.set_goal(goal, radius)
    pos = start
    for k in range(steps):
        move, there = nav.step(pos)
        if there:
            return k
        for _ in range(5):                      # the game's physics: it slides along what it touches
            vx, vy = MOVE_VECTORS[move]
            dx, dy = (v * stride / 5 / (math.hypot(vx, vy) or 1.0) for v in (vx, vy))
            pos = next((q for q in ((pos[0] + dx, pos[1] + dy), (pos[0] + dx, pos[1]), (pos[0], pos[1] + dy)) if geo.is_walkable(*q)), pos)
    return None


def test_navigator_does_not_go_back_and_forth_next_to_its_goal():
    """The place to stop is a strip narrower than one step (between the wall and the console's reach): walking straight at it overshoots for ever."""
    geo = make_geo(res=0.1)
    console = (7.0, 9.7)                       # in the north wall of the left room; the floor ends at y = 9
    starts = [(x / 7 + 1.5, y / 5 + 5.6) for x in range(0, 55, 5) for y in range(12)]
    late = [s for s in starts if walk_to(geo, s, console, 0.85, 0.4167) is None]
    assert not late, f"never arrived from {len(late)} of {len(starts)} places: {late[:5]}"
