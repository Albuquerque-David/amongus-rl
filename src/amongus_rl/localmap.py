"""The environment's `map` observation: 2D layers seen from above, centred on the player (north up), like the PySC2 *feature layers*.

Only what a human player would know or see goes in: the floor plan (which is known), what is in the field of view now (radius and walls),
the consoles of the player's OWN pending tasks (the HUD list) and the vents (drawn on the map for everyone). No players or bodies out of sight.

Row 0 of the image = north (larger y); column 0 = west. Layers: `layout.MAP_LAYERS`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

from .layout import DEFAULT_MAP_VIEW, MAP_LAYERS, MINIMAP_LAYERS, MINIMAP_SIDE, SHIP_LAYERS, SHIP_MODES, SHIP_SIDE
from .mapgeo import MapGeometry

Point = tuple[float, float]


Box = tuple[float, float, float, float]   # (x0, y0, x1, y1): the light blocker of a closed door


def _crosses(a: Point, b: Point, box: Box) -> bool:
    """The segment a-b goes through the axis-aligned box `(x0, y0, x1, y1)`."""
    lo, hi = 0.0, 1.0
    for p, q, low, high in ((a[0], b[0], box[0], box[2]), (a[1], b[1], box[1], box[3])):
        d = q - p
        if abs(d) < 1e-9:
            if not low <= p <= high:
                return False
            continue
        t0, t1 = sorted(((low - p) / d, (high - p) / d))
        lo, hi = max(lo, t0), min(hi, t1)
        if lo > hi:
            return False
    return True


class LocalMap:
    """Renders the `map` observation of one player: a `size` x `size` window of `cell`-unit cells around them (`view` = `(size, cell)`), and answers field-of-view questions (`sees`)."""

    def __init__(self, geometry: MapGeometry, view: tuple[int, float] = DEFAULT_MAP_VIEW, vision_radius: float = 8.0, n_rays: int = 128):
        size, cell = view
        k = cell / geometry.res
        if size < 2 or abs(k - round(k)) > 1e-6 or round(k) < 1:
            raise ValueError(f"map_view={view}: the cell side ({cell}) must be an integer multiple of the grid resolution ({geometry.res:g}) and size >= 2")
        self.geo = geometry
        self.size = int(size)
        self.cell = float(cell)
        self.k = int(round(k))
        self.radius = float(vision_radius)
        # Field-of-view rays: fixed angles and samples every 0.05 (half a grid cell, so a diagonal never crosses a wall line).
        angles = np.linspace(0.0, 2.0 * math.pi, int(n_rays), endpoint=False)
        steps = np.arange(0.05, self.radius + 1e-9, 0.05)
        self._steps = steps
        self._cos, self._sin = np.cos(angles), np.sin(angles)
        self._dx = (np.cos(angles)[:, None] * steps[None, :]).astype(np.float32)
        self._dy = (np.sin(angles)[:, None] * steps[None, :]).astype(np.float32)
        self._walk_cache: dict[tuple[int, int], np.ndarray] = {}   # `_walkable` depends only on the window's grid origin, and a player moves a cell at a time
        self.vents: list[Point] = [(float(v["pos"][0]), float(v["pos"][1])) for v in geometry.meta.get("vents", [])]

    @property
    def shape(self) -> tuple[int, int, int]:
        return (len(MAP_LAYERS), self.size, self.size)

    # ---- field of view ---------------------------------------------------------------------------------------------------------------
    def sees(self, a: Point, b: Point, radius: float | None = None, doors: Sequence[Box] = ()) -> bool:
        """`b` is in the field of view of whoever is at `a`: within the light radius (the game's, `light_radius`), with no shadow (the game's `Shadow` layer) and no closed door (`doors`: their light
        blockers) in between."""
        if math.dist(a, b) > (self.radius if radius is None else min(radius, self.radius)):
            return False
        return self.geo.light_clear(a, b) and not any(_crosses(a, b, box) for box in doors)

    # ---- layers ------------------------------------------------------------------------------------------------------------------------
    def _origin(self, pos: Point) -> tuple[int, int, float, float]:
        """Fine cell (row, column) of the south-west corner of the window and the world (x, y) of that corner."""
        j0, i0 = self.geo.cell(*pos)
        half = self.size * self.k // 2
        js, is_ = j0 - half, i0 - half
        return js, is_, self.geo.origin[0] + is_ * self.geo.res, self.geo.origin[1] + js * self.geo.res

    def _to_cell(self, p: Point, xw: float, ys: float) -> tuple[int, int] | None:
        """(row, column) of the window cell containing world point `p`, given the window's south-west corner `(xw, ys)`; None outside the window."""
        ci, cj = int(math.floor((p[0] - xw) / self.cell)), int(math.floor((p[1] - ys) / self.cell))
        if 0 <= ci < self.size and 0 <= cj < self.size:
            return self.size - 1 - cj, ci  # row 0 = north
        return None

    def _walkable(self, js: int, is_: int) -> np.ndarray:
        """Walkable fraction of each map cell around the window origin (cached: it depends on nothing else; do not modify the returned array)."""
        key = (js, is_)
        hit = self._walk_cache.get(key)
        if hit is None:
            if len(self._walk_cache) >= 4096:
                self._walk_cache.clear()
            hit = self._walk_cache[key] = self._walkable_uncached(js, is_)
        return hit

    def _walkable_uncached(self, js: int, is_: int) -> np.ndarray:
        n = self.size * self.k
        rows, cols = js + np.arange(n), is_ + np.arange(n)
        ny, nx = self.geo.walkable.shape
        ok_r, ok_c = (rows >= 0) & (rows < ny), (cols >= 0) & (cols < nx)
        win = np.zeros((n, n), np.float32)
        if ok_r.any() and ok_c.any():
            win[np.ix_(ok_r, ok_c)] = self.geo.walkable[np.ix_(rows[ok_r], cols[ok_c])]
        coarse = win.reshape(self.size, self.k, self.size, self.k).mean(axis=(1, 3))
        return np.flipud(coarse)

    def _visible(self, pos: Point, js: int, is_: int, walls: bool, radius: float | None = None, doors: Sequence[Box] = ()) -> np.ndarray:
        """Field-of-view cells: the disc of radius `radius` (the game's light radius), cut by shadows (rays from the player, stopping at the first collider of the `Shadow` layer).

        Only the ray samples inside the light radius are computed (a crewmate's radius is smaller than the maximum the rays are built for): a sample's visibility only depends on the samples
        BEFORE it on the same ray, so dropping the far ones changes nothing for the near ones (the result is identical to computing all and masking, see tests/test_localmap.py)."""
        x, y = pos
        m = len(self._steps)
        if radius is not None and radius < self.radius:
            m = int(np.searchsorted(self._steps, radius, side="right"))   # samples with step <= radius
        if m == 0:   # a radius smaller than the first sample: only the player's own cell
            out = np.zeros((self.size, self.size), np.float32)
            self._mark_own_cell(out, pos, js, is_)
            return np.flipud(out)
        px, py = x + self._dx[:, :m], y + self._dy[:, :m]
        jj = np.floor((py - self.geo.origin[1]) / self.geo.res).astype(np.int64)
        ii = np.floor((px - self.geo.origin[0]) / self.geo.res).astype(np.int64)
        keep = None
        w = (self.geo.shadow if self.geo.shadow is not None else self.geo.walls) if walls else None
        if w is not None:
            ny, nx = w.shape
            inside = (jj >= 0) & (jj < ny) & (ii >= 0) & (ii < nx)
            hit = w[np.clip(jj, 0, ny - 1), np.clip(ii, 0, nx - 1)] & inside   # outside the grid counts as free, as before
            hit[:, 1:] &= hit[:, :-1].copy()   # two consecutive samples = a real crossing of the shadow line (same as MapGeometry.light_clear)
            hit[:, 0] = False
            blocked = np.maximum.accumulate(hit, axis=1)
            keep = np.empty_like(blocked)
            keep[:, 0] = True
            keep[:, 1:] = ~blocked[:, :-1]   # the first wall is still seen; what comes after is not
        for box in doors:
            behind = self._steps[None, :m] > self._ray_entry(pos, box)[:, None] + self.geo.res   # the door itself is still seen, like the first wall
            keep = ~behind if keep is None else keep & ~behind
        cj = np.floor((jj - js) / self.k).astype(np.int64)
        ci = np.floor((ii - is_) / self.k).astype(np.int64)
        ok = (cj >= 0) & (cj < self.size) & (ci >= 0) & (ci < self.size)
        if keep is not None:
            ok &= keep
        out = np.zeros((self.size, self.size), np.float32)
        out[cj[ok], ci[ok]] = 1.0
        self._mark_own_cell(out, pos, js, is_)
        return np.flipud(out)

    def _ray_entry(self, pos: Point, box: Box) -> np.ndarray:
        """How far along each ray from `pos` the box starts (inf = the ray misses it). Exact, because a closed door can be thinner than the distance between two ray samples."""
        near, far = np.zeros(len(self._cos)), np.full(len(self._cos), np.inf)
        for d, p, low, high in ((self._cos, pos[0], box[0], box[2]), (self._sin, pos[1], box[1], box[3])):
            safe = np.where(np.abs(d) < 1e-9, 1e-9, d)
            t0, t1 = (low - p) / safe, (high - p) / safe
            near, far = np.maximum(near, np.minimum(t0, t1)), np.minimum(far, np.maximum(t0, t1))
        return np.where(near <= far, near, np.inf)

    def _mark_own_cell(self, out: np.ndarray, pos: Point, js: int, is_: int) -> None:
        """Sets the player's own cell in `out` (south row first, before the flip): it is always visible."""
        xw, ys = self.geo.origin[0] + is_ * self.geo.res, self.geo.origin[1] + js * self.geo.res
        me_i, me_j = int(math.floor((pos[0] - xw) / self.cell)), int(math.floor((pos[1] - ys) / self.cell))
        if 0 <= me_i < self.size and 0 <= me_j < self.size:
            out[me_j, me_i] = 1.0

    def _ghost_walkable(self, js: int, is_: int) -> np.ndarray:
        """Where a ghost walks: the rectangle of the map's outer limit (it crosses walls and furniture). Fraction of each cell inside the rectangle."""
        gb = self.geo.ghost_bounds
        if gb is None:
            raise ValueError("the geometry has no `ghost_bounds`: generate it again with scripts/extract_map_geometry.py (game open)")
        n = self.size * self.k
        xs = self.geo.origin[0] + (is_ + np.arange(n) + 0.5) * self.geo.res
        ys = self.geo.origin[1] + (js + np.arange(n) + 0.5) * self.geo.res
        inside = ((xs >= gb[0]) & (xs <= gb[2]))[None, :] & ((ys >= gb[1]) & (ys <= gb[3]))[:, None]
        return np.flipud(inside.astype(np.float32).reshape(self.size, self.k, self.size, self.k).mean(axis=(1, 3)))

    def render(self, pos: Point, others: Iterable[Point] = (), bodies: Iterable[Point] = (), tasks: Iterable[Point] = (), ghost: bool = False, radius: float | None = None, vents: Iterable[Point] | None = None, doors: Sequence[Box] = ()) -> np.ndarray:
        """Layers `(len(MAP_LAYERS), size, size)` float32 in [0, 1], centred on `pos`. `others` and `bodies` already come filtered by the field of view.
        `vents`: the vents to draw (default: all of the geometry's; see `env._vents_for`). `doors`: the light blockers of the closed doors. `ghost`: the ghost has unlimited vision (sees the whole map, no radius or walls) and walks the whole map rectangle (crosses walls and furniture)."""
        js, is_, xw, ys = self._origin(pos)
        out = np.zeros(self.shape, np.float32)
        if ghost:
            out[0] = self._ghost_walkable(js, is_)
            out[1] = (out[0] > 0).astype(np.float32)
        else:
            out[0] = self._walkable(js, is_)
            out[1] = self._visible(pos, js, is_, walls=True, radius=radius, doors=doors)
        for layer, points in ((2, others), (3, bodies), (4, tasks), (5, self.vents if vents is None else vents)):
            for p in points:
                c = self._to_cell(p, xw, ys)
                if c is not None:
                    out[layer, c[0], c[1]] = 1.0
        return out


class MiniMap:
    """The `minimap` observation: the game's own map of the WHOLE ship (what the player sees after pressing the map button), north up.

    The positions come from the game's map objects (the mod reads them only while the map is open): the "you are here" point and the task icons.
    With the map closed the observation is all zeros, as nothing of it is on the screen. The floor plan is the map's drawing.
    """

    def __init__(self, geometry: MapGeometry, side: int = MINIMAP_SIDE):
        self.geo = geometry
        self.side = int(side)
        rows, cols = np.nonzero(geometry.walkable)
        if rows.size == 0:
            rows, cols = np.array([0, geometry.walkable.shape[0] - 1]), np.array([0, geometry.walkable.shape[1] - 1])
        x0, x1 = geometry.origin[0] + cols.min() * geometry.res, geometry.origin[0] + (cols.max() + 1) * geometry.res
        y0, y1 = geometry.origin[1] + rows.min() * geometry.res, geometry.origin[1] + (rows.max() + 1) * geometry.res
        # A console can sit a little outside the walkable area (the player uses it from nearby): the square also covers every console and vent, so no task icon is ever dropped.
        spots = [tuple(c["pos"]) for c in geometry.meta.get("consoles", [])] + [tuple(v["pos"]) for v in geometry.meta.get("vents", [])]
        if spots:
            x0, x1 = min(x0, min(x for x, _ in spots) - 0.5), max(x1, max(x for x, _ in spots) + 0.5)
            y0, y1 = min(y0, min(y for _, y in spots) - 0.5), max(y1, max(y for _, y in spots) + 0.5)
        span = max(x1 - x0, y1 - y0)
        self.cell = span / self.side                                    # world units per minimap cell (the ship's bounding square, centred)
        self.x0, self.y0 = (x0 + x1) / 2 - span / 2, (y0 + y1) / 2 - span / 2
        floor = np.zeros((self.side, self.side), np.float32)
        count = np.zeros((self.side, self.side), np.float32)
        ys, xs = np.nonzero(np.ones_like(geometry.walkable, dtype=bool))
        wx, wy = geometry.origin[0] + (xs + 0.5) * geometry.res, geometry.origin[1] + (ys + 0.5) * geometry.res
        ci, cj = np.floor((wx - self.x0) / self.cell).astype(int), np.floor((wy - self.y0) / self.cell).astype(int)
        inside = (ci >= 0) & (ci < self.side) & (cj >= 0) & (cj < self.side)   # only the cells inside the square count (no clipping into the edge columns)
        np.add.at(floor, (self.side - 1 - cj[inside], ci[inside]), geometry.walkable[ys, xs][inside].astype(np.float32))
        np.add.at(count, (self.side - 1 - cj[inside], ci[inside]), 1.0)
        self.floor = np.where(count > 0, floor / np.maximum(count, 1.0), 0.0).astype(np.float32)   # walkable fraction of each cell

    @property
    def shape(self) -> tuple[int, int, int]:
        return (len(MINIMAP_LAYERS), self.side, self.side)

    def to_cell(self, p: Point) -> tuple[int, int] | None:
        """(row, column) of the minimap cell containing world point `p` (row 0 = north); None outside the ship's square."""
        ci, cj = int(math.floor((p[0] - self.x0) / self.cell)), int(math.floor((p[1] - self.y0) / self.cell))
        if 0 <= ci < self.side and 0 <= cj < self.side:
            return self.side - 1 - cj, ci  # row 0 = north
        return None

    def render(self, view: dict | None) -> np.ndarray:
        """`view` = what the mod read from the open map (`{"here": [x, y] | None, "tasks": [[x, y], ...]}`), or None with the map closed (all zeros)."""
        out = np.zeros(self.shape, np.float32)
        if not view:
            return out
        out[MINIMAP_LAYERS.index("floor")] = self.floor
        here = view.get("here")
        if here is not None and (c := self.to_cell((float(here[0]), float(here[1])))) is not None:
            out[MINIMAP_LAYERS.index("you")][c] = 1.0
        for t in view.get("tasks") or []:
            if (c := self.to_cell((float(t[0]), float(t[1])))) is not None:
                out[MINIMAP_LAYERS.index("tasks")][c] = 1.0
        return out


class ShipView:
    """The optional `ship` observation: the WHOLE ship, always on (no button), with the floor, "you are here" and the consoles of the player's pending tasks. Two versions:

    * `fixed`: the same picture as `minimap` (north up, the ship's bounding square fitted into the image, 0.66 units per cell) but always on. A policy has to compare the "you" cell with the task cells.
    * `centered`: 1 unit per cell, centred on the player (the player is at row `SHIP_SIDE // 2 - 1`, column `SHIP_SIDE // 2`), north up. The direction to a task is where its dot is relative to the centre.
    """

    def __init__(self, geometry: MapGeometry, mode: str, side: int = SHIP_SIDE):
        if mode not in SHIP_MODES:
            raise ValueError(f"ship_view must be one of {SHIP_MODES}")
        self.mode, self.side, self.geo = mode, int(side), geometry
        if mode == "fixed":
            self._mini = MiniMap(geometry, self.side)
        else:
            k = int(round(1.0 / geometry.res))
            h, w = (geometry.walkable.shape[0] // k) * k, (geometry.walkable.shape[1] // k) * k
            floor = geometry.walkable[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3)).astype(np.float32)   # row 0 = south
            half = self.side // 2
            self._floor = np.pad(floor, half)   # a window around any position never leaves the array
            self._half = half

    @property
    def shape(self) -> tuple[int, int, int]:
        return (len(SHIP_LAYERS), self.side, self.side)

    def render(self, pos: Point, tasks: Iterable[Point] = ()) -> np.ndarray:
        """Layers `(len(SHIP_LAYERS), side, side)` float32 in [0, 1] for a player at `pos` whose pending task consoles are at `tasks`."""
        if self.mode == "fixed":
            return self._mini.render({"here": [float(pos[0]), float(pos[1])], "tasks": [[float(x), float(y)] for x, y in tasks]})
        g, half = self.geo, self._half
        ci, cj = int(math.floor((pos[0] - g.origin[0]) / 1.0)), int(math.floor((pos[1] - g.origin[1]) / 1.0))
        out = np.zeros(self.shape, np.float32)
        window = self._floor[cj : cj + 2 * half, ci : ci + 2 * half]   # (the array is padded by `half`: this is [cj - half, cj + half) of the map)
        out[0] = window[::-1]
        out[1, half - 1, half] = 1.0
        for x, y in tasks:
            i, j = int(math.floor((x - g.origin[0]) / 1.0)) - (ci - half), int(math.floor((y - g.origin[1]) / 1.0)) - (cj - half)
            if 0 <= i < self.side and 0 <= j < self.side:
                out[2, self.side - 1 - j, i] = 1.0
        return out
