# Map and navigation

The map geometry is a grid of the map measured from your own copy of the game. This page covers what it holds, how to extract it, where it is stored, the
`map`, `minimap` and optional `ship` observations built on it, and the path-planning helpers (`MapGeometry`, `Navigator`) you can use in scripted bots and reward code.

## Map geometry

The mod measures the map with the game's own physics, without changing anything: for each small cell, whether a player's body fits there. The result is
stored as a NumPy file with:

| Part | What it is |
|---|---|
| `walkable`, `reach` | cells where the player's body fits; `reach` keeps only those connected to where the player stood (the empty space around the ship is dropped) |
| `walls` | cells crossed by a wall line (the game's `Ship` layer): line of sight, as the game checks it for using a console |
| `shadow` | cells crossed by what blocks light (the game's `Shadow` layer): the field of view |
| `room_id` | the room of each cell |
| `meta` | JSON: bounds, origin and resolution of the grid, the rectangle a ghost can fly over (`ghost_bounds`), the player's body, spawn points, rooms, doors, task consoles with the game's use rules, vents with their neighbours |

Coordinates are the game's world coordinates (x to the right, y up, in game units), the same as player positions in the game's state. The grid has `res`
game units per cell (0.1 by default) and row 0 is the lowest y.

You need it, with the real game, for the `map` and `minimap` observations and the shadows of the [field of view](observation.md#field-of-view). The monitor
draws it, and the bots that walk to their tasks plan on it. The fake mod needs none.

The geometry is derived from Innersloth's map artwork, so it is not distributed: everyone extracts it from their own copy of the game, and it stays out of git.

## Extracting it

Start the game with the mod and wait for the main menu (see [Game setup](../getting-started/real-game.md)), then:

```bash
uv run python scripts/extract_map_geometry.py --port 7777
```

The script creates a Local room with 7 players, starts a match, has the mod test the grid row by row, writes `measurements/maps/skeld.npz` and prints how many
rooms, consoles, vents and doors it found. With the default options the Skeld gives a 560 x 360 grid, 21 rooms, 60 task consoles, 14 vents and 13 doors.
Doors are measured open; if one is closed the script warns that it enters the grid as a wall.

| Option | Default | What it does |
|---|---|---|
| `--host` | `127.0.0.1` | the mod's host |
| `--port` | `7777` | the mod's port |
| `--map` | `Skeld` | `Skeld`, `MiraHQ`, `Polus`, `Airship` or `Fungle`; the script sets the room's map |
| `--res` | `0.1` | cell side, in game units |
| `--batch` | `24` | grid rows per request to the mod |
| `--layers` | `Ship,ShortObjects` | the game layers whose solid colliders block the player (walls, furniture, consoles) |
| `--pad` | `0.03` | margin added to the body's radius, so paths do not scrape corners |
| `--out` | `$AMONGUS_RL_MAPS`, else `measurements/maps` | output folder |
| `--settle` | `3.0` | seconds to wait between the steps of starting the match |

> **Note:** the Skeld is the only map validated so far. The other names are accepted, but their grids, ghost rectangles and console rules have not been checked
> against the game.

## Where it is stored

- The file is `<folder>/<map>.npz`, with the map's name in lower case (`skeld.npz`).
- The folder is `measurements/maps` **relative to the current directory**, or the `AMONGUS_RL_MAPS` environment variable when it is set. Run your code from
  the repository root, or set `AMONGUS_RL_MAPS` to an absolute path. The extraction script writes to the same folder by default (`--out` changes it).
- `MapGeometry.available("Skeld")` says whether the file exists; `MapGeometry.path_for("Skeld")` gives its path.

## Without the geometry

| Situation | What happens |
|---|---|
| fake mod | an open square of `env.map_size` (20) units with no walls is used; nothing to extract |
| `map` on, `map_name` set, file missing (fake mod too) | the constructor raises `MapGeometryError` with the command to run |
| real game, `map` on, no `map_name` | the first `reset()` raises `ValueError` |
| `map_view=False` | no `map`, `minimap` or `ship`; the field of view is the light radius only, and walls hide nobody |
| a file without `ghost_bounds` | `ValueError` as soon as a player becomes a ghost: extract it again |
| a file without `shadow` | the field of view uses the wall lines instead |

`map_name` selects the file and, when the environment creates the match (`auto_start=True`), the room's map. A match that is already running keeps its own map: name
the map it is playing.

## The map observation

![The Skeld as the extraction script measures it: the walkable floor, the task consoles (dots), a path planned from the start in the Cafeteria to the Swipe Card console in Admin, and the 16 x 16-unit window of the map observation around the start, whose walkable layer is drawn on the right as 32 x 32 cells](../../static/img/skeld-map-light.png#gh-light-mode-only)![The Skeld as the extraction script measures it: the walkable floor, the task consoles (dots), a path planned from the start in the Cafeteria to the Swipe Card console in Admin, and the 16 x 16-unit window of the map observation around the start, whose walkable layer is drawn on the right as 32 x 32 cells](../../static/img/skeld-map-dark.png#gh-dark-mode-only)

`map` is a set of top-down layers centred on the player, north up, like the feature layers of PySC2. Its shape is `(6, size, size)`, `float32` in [0, 1]. With
the default `map_view=(32, 0.5)` it is 32 x 32 cells of 0.5 units: a 16 x 16-unit window. Row 0 is north, column 0 is west, and anything outside the map is 0.

| Layer | Alive | Ghost |
|---|---|---|
| `walkable` | walkable fraction of each cell: the floor plan, which every player knows | the part of each cell inside the ghost's rectangle, walls and furniture included |
| `visible` | 1 where the cell is in your field of view now | 1 wherever a ghost can fly |
| `others` | the living players you see now | every living player in the window |
| `bodies` | the bodies you see now | every body in the window |
| `tasks` | the consoles of your own pending tasks | the same |
| `vents` | every vent for impostors and the Engineer; for a crewmate only the vents in its field of view | every vent |

- `visible` casts 128 rays from the player, sampled every 0.05 units up to the light radius; a ray stops at a closed door or after the first `shadow` cell (that cell is seen, what
  lies behind it is not). Your own cell is always visible.
- `tasks` marks the consoles the game associates with each of your pending tasks now. It is re-read when any player completes a task, otherwise every 12
  steps, so the next console of a multi-step task can appear about 2 seconds of game time late.
- `map_view=(size, cell)` changes the window: `size` at least 2, and `cell` an integer multiple of the geometry's resolution (0.1 by default; any value on the
  fake mod). For example `(64, 0.5)` covers 32 x 32 units and `(32, 0.2)` gives finer detail over 6.4 x 6.4 units. Another `cell` raises `ValueError` at the
  first `reset()`.

Read a layer by name:

```python
from amongus_rl.layout import MAP_LAYERS

visible = obs["player_0"]["map"][MAP_LAYERS.index("visible")]    # (32, 32), row 0 = north
```

## The minimap observation

`minimap` is the game's own map of the whole ship, what a player sees after pressing the `map` button. Its shape is `(3, 64, 64)`, north up, with the ship's
bounding square fitted into the image.

| Layer | What it is |
|---|---|
| `floor` | the ship's floor plan: walkable fraction of each cell |
| `you` | the "you are here" point the game draws |
| `tasks` | the task icons the game draws: your pending tasks and, while one is active, the sabotage repair |

- It is filled only while the player has the map open (the `map` button opens it, `close` closes it). With the map closed every layer is 0, since nothing of
  it is on the screen.
- `you` and `tasks` are read from the game's map while it is open and converted to world coordinates with the game's own map scale: nothing is added that the
  game does not draw.
- With the real game only the local player has a HUD map, so the other agents always get zeros. On the fake mod, any player who presses `map` gets it.

## The ship observation

`ship` is optional: it exists only with `ship_view="centered"` or `ship_view="fixed"`, and it needs the `map` observation (`ship_view` with `map_view=False` raises
`ValueError`). It is the `minimap` picture without the map button: it is filled at every step. Its shape is `(3, 64, 64)`, `float32` in [0, 1], north up (row 0 = north, column 0 = west), with the same layers in both versions.

| Layer | What it is |
|---|---|
| `floor` | the ship's floor plan: walkable fraction of each cell |
| `you` | your own cell (a single 1) |
| `tasks` | the consoles where your pending tasks are done now: one 1 per console |

| Version | Cell | Orientation |
|---|---|---|
| `fixed` | the ship's bounding square fitted into the image: about 0.66 units per cell on the Skeld. The same picture as `minimap` | the ship does not move; `you` moves over it |
| `centered` | 1 unit | a 64 x 64-unit window centred on you: your cell is row 31, column 32; the floor shifts as you walk |

- Both versions are north up; `centered` does not rotate.
- `tasks` is the same list as the `tasks` layer of `map`: the consoles the game associates with each of your pending tasks now, re-read when any player completes a task
  and otherwise every 12 steps. A finished task is no longer drawn; a task with several consoles shows the ones the game associates with it now, so the next console of a
  multi-step task can appear about 2 seconds of game time late.
- Two consoles in the same cell give one 1. In `centered`, a console outside the window (more than about 32 units from you) is not drawn, and the part of the window beyond
  the ship's floor is 0.
- A ghost keeps its `ship`: `floor` is the walkable floor plan (not the rectangle a ghost can fly over, as in `map`), `you` is its own cell and `tasks` its pending tasks.
- Every agent gets its own `ship`, from its own position and tasks; it does not depend on a HUD map, unlike `minimap`. Why it exists:
  [Observation](observation.md#why-ship-exists).

```python
from amongus_rl import amongus_v1
from amongus_rl.layout import SHIP_LAYERS

env = amongus_v1.parallel_env(num_players=7, mod_address=("127.0.0.1", 7777), auto_start=True, map_name="Skeld", ship_view="centered")
obs, infos = env.reset(seed=0)
tasks = obs["player_0"]["ship"][SHIP_LAYERS.index("tasks")]    # (64, 64): your pending consoles, around you
```

## Paths and navigation

`amongus_rl.mapgeo` plans walks on the geometry. The built-in bots and the [PPO example](../training/ppo-example.md) use it; you can use it in your own
scripted bots, reward shaping or analysis. It is not part of the observation: a policy that uses it gets help a human player does not have.

```python
from amongus_rl.mapgeo import MapGeometry, Navigator

# `env` is a real-game environment (see Environment overview), `obs` the latest observations
geo = MapGeometry.load("Skeld")                                         # reads measurements/maps/skeld.npz
o = obs["player_0"]["obs"]
pos = (float(o[0]) * env.map_size, float(o[1]) * env.map_size)       # your world position
console = tuple(env.pending_tasks("player_0")[0]["locations"][0])      # a pending task's console (privileged helper)

path, radius, rules = geo.path_to_console(pos, console)                # path is None when it cannot be reached
distance = geo.walk_distance_to_console(pos, console)                  # walking distance around the walls, in game units

nav = Navigator(geo)
nav.set_goal(console, radius, need_los=rules["check_walls"],
             y_below=rules["pos"][1] - 0.1 if rules["only_from_below"] else None)
move, arrived = nav.step(pos)        # call it every step with the current position; `move` is the `move` action
```

| Call | What it does |
|---|---|
| `MapGeometry.load(name, directory=None)` | loads a geometry file (raises `MapGeometryError` if it is missing) |
| `MapGeometry.open_field(size, res=0.5)` | an open square with no walls, like the fake mod's world |
| `geo.is_walkable(x, y)`, `geo.room_at(x, y)` | whether a point is walkable; the room's name there, or `None` |
| `geo.nearest_walkable(x, y, max_radius=2.0)` | the nearest walkable point, or `None` |
| `geo.find_path(start, goal, radius=0.0, ...)` | a path of world points to within `radius` of `goal`, or `None` |
| `geo.console_rules(pos)` | the game's use rules of the console at `pos`: `usable_distance`, `only_from_below`, `check_walls` |
| `geo.path_to_console(start, console)` | `(path, radius, rules)` to a place where the game lets you use that console; `(None, None, rules)` if there is none |
| `geo.walk_distance_to_console(start, console)` | the walking distance to that place, or `None`; one distance field per console, so later calls are lookups |
| `geo.line_of_sight(a, b)` | the segment lies entirely on walkable cells |
| `geo.visible(a, b)` | no wall line between the points (the game's check for using a console) |
| `geo.light_clear(a, b)` | nothing blocks light between the points (the field of view) |
| `geo.ghost_bounds`, `geo.bounds` | the ghost's rectangle `(x0, y0, x1, y1)`; the grid's extent |
| `Navigator(geo)` | follows a path with movement actions |
| `nav.set_goal(goal, radius=0.0, need_los=False, y_below=None)` | sets the destination and the conditions to stop |
| `nav.step(pos)` | `(move, arrived)`: `move` from 0 to 8 (0 = stay), `arrived` once the conditions hold |

How it plans:

- Paths go over 8 neighbours without cutting corners, keep one cell away from walls when possible, and are straightened by line of sight. By default each
  destination gets one distance field shared by every start (`geo.use_fields = False` searches with A* per start instead); results are cached.
- The console rules come from the game: the usable distance, `only_from_below` (the player must stand below the console) and `check_walls` (no wall in
  between). `path_to_console` stops at 85% of the usable distance, then at 100%, then at the nearest walkable cell. A plain `find_path` to a console's position
  often fails, because consoles sit inside furniture: use `path_to_console`.
- `Navigator` replans when you drift more than 0.6 units off the path or barely move for 14 steps, waits 12 steps before retrying a failed plan, slides along
  wall corners and tries other directions when stuck, as a person would. If it walks 8 units without leaving a 2-unit square, it is going round in circles: it tries again from other
  places near, and after 10 times sets `failed`, so that your code can pick another destination.
- Not modelled in the paths: doors closed by a sabotage (the grid has them open; vision does take them into account) and vents as shortcuts. Ghosts need no path: they fly straight over walls inside
  `ghost_bounds`.
