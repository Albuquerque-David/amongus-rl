"""The local map's field of view: the optimized `_visible` gives exactly what the straightforward version (all ray samples computed, then masked by the light radius) gave."""

import math

import numpy as np
import pytest

from amongus_rl.layout import DEFAULT_MAP_VIEW
from amongus_rl.localmap import LocalMap
from amongus_rl.mapgeo import MapGeometry, largest_component


def synthetic_geo(res: float = 0.5, seed: int = 0) -> MapGeometry:
    """A 40x30-unit floor with random wall bars (also as the Shadow layer), so rays are blocked in many ways."""
    rng = np.random.default_rng(seed)
    nx, ny = int(40 / res), int(30 / res)
    walk = np.zeros((ny, nx), dtype=bool)
    walk[int(1 / res):int(29 / res), int(1 / res):int(39 / res)] = True
    shadow = np.zeros((ny, nx), dtype=bool)
    for _ in range(40):
        x0, y0 = rng.integers(2, nx - 12), rng.integers(2, ny - 12)
        if rng.random() < 0.5:
            shadow[y0, x0:x0 + rng.integers(3, 12)] = True
        else:
            shadow[y0:y0 + rng.integers(3, 12), x0] = True
    walk &= ~shadow
    rooms = np.zeros((ny, nx), dtype=np.int16)
    return MapGeometry("Synthetic", largest_component(walk), (0.0, 0.0), res, room_id=rooms, rooms=["Room"], walls=shadow.copy(), shadow=shadow)


def reference_visible(lm: LocalMap, pos, js, is_, walls, radius):
    """The previous implementation, verbatim: every ray sample is computed and the ones beyond the light radius are masked at the end."""
    x, y = pos
    px, py = x + lm._dx, y + lm._dy
    jj = np.floor((py - lm.geo.origin[1]) / lm.geo.res).astype(np.int64)
    ii = np.floor((px - lm.geo.origin[0]) / lm.geo.res).astype(np.int64)
    keep = np.ones(jj.shape, bool)
    w = (lm.geo.shadow if lm.geo.shadow is not None else lm.geo.walls) if walls else None
    if w is not None:
        ny, nx = w.shape
        inside = (jj >= 0) & (jj < ny) & (ii >= 0) & (ii < nx)
        hit = np.zeros(jj.shape, bool)
        hit[inside] = w[jj[inside], ii[inside]]
        hit[:, 1:] &= hit[:, :-1].copy()
        hit[:, 0] = False
        blocked = np.maximum.accumulate(hit, axis=1)
        keep = ~np.concatenate([np.zeros((hit.shape[0], 1), bool), blocked[:, :-1]], axis=1)
    cj = np.floor((jj - js) / lm.k).astype(np.int64)
    ci = np.floor((ii - is_) / lm.k).astype(np.int64)
    ok = keep & (cj >= 0) & (cj < lm.size) & (ci >= 0) & (ci < lm.size)
    if radius is not None and radius < lm.radius:
        ok &= (lm._steps <= radius)[None, :]
    out = np.zeros((lm.size, lm.size), np.float32)
    out[cj[ok], ci[ok]] = 1.0
    xw, ys = lm.geo.origin[0] + is_ * lm.geo.res, lm.geo.origin[1] + js * lm.geo.res
    me_i, me_j = int(math.floor((x - xw) / lm.cell)), int(math.floor((y - ys) / lm.cell))
    if 0 <= me_i < lm.size and 0 <= me_j < lm.size:
        out[me_j, me_i] = 1.0
    return np.flipud(out)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_visible_is_identical_to_the_reference_for_every_radius(seed):
    geo = synthetic_geo(seed=seed)
    lm = LocalMap(geo, DEFAULT_MAP_VIEW, 7.5)
    rng = np.random.default_rng(100 + seed)
    radii = [None, 7.5, 5.0, 1.0, 0.03, 0.05, 0.06, 4.999, 7.0]   # crewmate, impostor, lights off, tiny, edges of the sample grid
    for _ in range(60):
        pos = (float(rng.uniform(-2, 42)), float(rng.uniform(-2, 32)))   # also outside the floor
        js, is_, _, _ = lm._origin(pos)
        for radius in radii:
            for walls in (True, False):
                want = reference_visible(lm, pos, js, is_, walls, radius)
                got = lm._visible(pos, js, is_, walls=walls, radius=radius)
                assert got.dtype == want.dtype and np.array_equal(got, want), (pos, radius, walls)


def test_render_is_unchanged_end_to_end():
    geo = synthetic_geo()
    lm = LocalMap(geo, DEFAULT_MAP_VIEW, 7.5)
    out = lm.render((10.0, 10.0), others=[(11.0, 10.5)], tasks=[(9.0, 9.0)], radius=5.0)
    assert out.shape == lm.shape and out.dtype == np.float32 and out[1].sum() > 0


def test_walkable_cache_returns_the_same_values():
    lm = LocalMap(synthetic_geo(), DEFAULT_MAP_VIEW, 7.5)
    for js, is_ in ((10, 10), (0, 0), (-5, 3), (50, 70), (10, 10)):
        want = lm._walkable_uncached(js, is_)
        got = lm._walkable(js, is_)
        assert np.array_equal(got, want) and np.array_equal(lm._walkable(js, is_), want)
    assert (10, 10) in lm._walk_cache


DOOR = (12.0, 5.0, 12.0, 15.0)   # a closed door's light blocker is a line, as in the game (its box has no thickness)


def test_a_closed_door_blocks_the_line_of_sight_and_nothing_else():
    geo = MapGeometry.open_field(20.0, res=0.1)
    lm = LocalMap(geo, (32, 0.5), 8.0)
    a = (10.0, 10.0)
    assert lm.sees(a, (14.0, 10.0)) and not lm.sees(a, (14.0, 10.0), doors=[DOOR])
    assert not lm.sees((14.0, 10.0), a, doors=[DOOR])
    assert lm.sees(a, (11.9, 10.0), doors=[DOOR]) and lm.sees(a, (6.0, 10.0), doors=[DOOR])   # before the door, and on the other side of the viewer
    assert lm.sees((10.0, 3.0), (14.0, 3.0), doors=[DOOR])                                    # past the end of the door


def test_the_visible_layer_stops_at_a_closed_door():
    geo = MapGeometry.open_field(20.0, res=0.1)
    lm = LocalMap(geo, (32, 0.5), 7.5)
    pos = (10.0, 10.0)
    free, shut = lm.render(pos)[1], lm.render(pos, doors=[DOOR])[1]
    js, is_, xw, ys = lm._origin(pos)
    x = xw + (np.arange(32) + 0.5) * 0.5
    y = (ys + (np.arange(32) + 0.5) * 0.5)[::-1]
    beside = np.abs(y - 10.0) < 1.0
    assert free[np.ix_(beside, (x > 12.6) & (x < 16.0))].all() and not shut[np.ix_(beside, x > 12.6)].any()
    assert np.array_equal(free[:, x < 11.5], shut[:, x < 11.5])
    assert np.array_equal(lm.render(pos, ghost=True)[1], lm.render(pos, ghost=True, doors=[DOOR])[1])   # a ghost sees through everything
