"""Generates a map's geometry from the real game.

The mod measures the walkable area with the game's physics (read-only); this script builds the grid, rasterises the rooms and stores everything in `measurements/maps/<map>.npz`
(ignored by git: the data derives from Innersloth's map artwork; the repository only has the generator). Everyone runs it against their own copy of the game.

Usage (game at the main menu):  uv run python scripts/extract_map_geometry.py --port 7777 [--map Skeld] [--res 0.1] [--out measurements/maps]
"""

import argparse
import base64
import json
import math
import pathlib
import time

import numpy as np

from amongus_rl.client import ModClient
from amongus_rl.director import MatchDirector
from amongus_rl.mapgeo import largest_component, maps_dir

MAP_IDS = {"Skeld": 0, "MiraHQ": 1, "Polus": 2, "Airship": 4, "Fungle": 5}   # the game's map ids (3 is Dleks, the mirrored Skeld)


def rasterize_rooms(rooms: list[dict], x0: float, y0: float, res: float, nx: int, ny: int) -> np.ndarray:
    """Index of the room (position in `rooms`) of each cell; -1 outside any room. Polygon by the even-odd rule, at the cell centre."""
    grid = np.full((ny, nx), -1, dtype=np.int16)
    xs = x0 + (np.arange(nx) + 0.5) * res
    ys = y0 + (np.arange(ny) + 0.5) * res
    for idx, room in enumerate(rooms):
        for path in room.get("area") or []:
            pts = np.asarray(path, dtype=float)
            if len(pts) < 3:
                continue
            i0 = max(int((pts[:, 0].min() - x0) / res), 0)
            i1 = min(int(math.ceil((pts[:, 0].max() - x0) / res)), nx)
            j0 = max(int((pts[:, 1].min() - y0) / res), 0)
            j1 = min(int(math.ceil((pts[:, 1].max() - y0) / res)), ny)
            if i1 <= i0 or j1 <= j0:
                continue
            gx, gy = np.meshgrid(xs[i0:i1], ys[j0:j1])
            inside = np.zeros(gx.shape, dtype=bool)
            n = len(pts)
            for k in range(n):
                ax, ay = pts[k]
                bx, by = pts[(k + 1) % n]
                cond = (ay > gy) != (by > gy)
                with np.errstate(divide="ignore", invalid="ignore"):
                    xcross = (bx - ax) * (gy - ay) / (by - ay) + ax
                inside ^= cond & (gx < xcross)
            sub = grid[j0:j1, i0:i1]
            sub[inside & (sub < 0)] = idx
    return grid


def read_grid(client: ModClient, x0: float, y0: float, res: float, nx: int, ny: int, batch: int, layers: list[str], t0: float | None = None, **options) -> np.ndarray:
    """Asks the mod for the grid, `batch` rows per call: True where a cell is free of the colliders of `layers`. `options` go to the mod as they are (`pad`: extra margin
    on the player's body; `wall=True`: True where no wall line crosses the cell). With `t0` (when the reading started) it prints the progress every 5 calls."""
    free = np.zeros((ny, nx), dtype=bool)
    for row0 in range(0, ny, batch):
        row1 = min(row0 + batch, ny)
        rows = client.admin("map_geometry", what="rows", x0=x0, y0=y0, res=res, nx=nx, row0=row0, row1=row1, layers=layers, **options)
        if rows.get("error"):
            raise SystemExit(f"the mod refused: {rows['error']}")
        bits = np.frombuffer(base64.b64decode(rows["bits"]), dtype=np.uint8).reshape(row1 - row0, (nx + 7) // 8)   # packed bits, least significant first
        free[row0:row1] = np.unpackbits(bits, axis=1, bitorder="little")[:, :nx].astype(bool)
        if t0 is not None and (row0 // batch) % 5 == 0:
            print(f"  rows {row1}/{ny} ({time.time() - t0:.0f}s)", flush=True)
    return free


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7777)
    ap.add_argument("--map", default="Skeld", choices=list(MAP_IDS))
    ap.add_argument("--res", type=float, default=0.1, help="grid cell side, in game units")
    ap.add_argument("--batch", type=int, default=24, help="rows per call to the mod")
    ap.add_argument("--layers", default="Ship,ShortObjects", help="game layers whose solid colliders block the player")
    ap.add_argument("--pad", type=float, default=0.03, help="extra margin (units) added to the body radius, so the path does not scrape corners")
    ap.add_argument("--out", default=str(maps_dir()), help="folder for the geometry file (default: $AMONGUS_RL_MAPS or measurements/maps, where the environment looks for it)")
    ap.add_argument("--settle", type=float, default=3.0)
    args = ap.parse_args()

    client = ModClient(args.host, args.port, timeout=120.0)
    d = MatchDirector(client, settle=args.settle)
    try:
        client.hello()
        d.fresh()
        d.ensure_match(7, map_id=MAP_IDS[args.map])
        client.request({"type": "reset", "seed": 0, "config": {"time_scale": 1.0, "disable_game_end": True}})
        meta = client.admin("map_geometry", what="meta")
        if meta.get("error"):
            raise SystemExit(f"the mod refused: {meta['error']}")
        if not meta.get("doors_all_open", True):
            print("WARNING: there are closed doors; they enter the grid as walls.")
        print("layers:", json.dumps(meta.get("layers")), "| ShipOnlyMask", meta.get("ship_only_mask"), "| ShipAndObjectsMask", meta.get("ship_and_objects_mask"))
        (xmin, ymin), (xmax, ymax) = meta["bounds"]["min"], meta["bounds"]["max"]
        res = args.res
        nx, ny = int(math.ceil((xmax - xmin) / res)), int(math.ceil((ymax - ymin) / res))
        print(f"map {meta['map']}: bounds x[{xmin:.1f}, {xmax:.1f}] y[{ymin:.1f}, {ymax:.1f}]; grid {nx}x{ny} (cell {res}); body {meta['body']}; layers {args.layers}")

        # Walkable: the player's body (plus `--pad`) fits there without touching the colliders of `--layers`.
        t0 = time.time()
        walk = read_grid(client, xmin, ymin, res, nx, ny, args.batch, args.layers.split(","), t0=t0, pad=args.pad)
        print(f"grid read in {time.time() - t0:.0f}s; walkable area: {walk.mean() * 100:.1f}% of the cells")

        # Walls (only the Ship layer, as the game measures the line of sight between the player and a console): 1 = a wall line crosses the cell.
        walls = ~read_grid(client, xmin, ymin, res, nx, ny, args.batch, ["Ship"], wall=True)
        print(f"walls: {walls.mean() * 100:.1f}% of the cells")

        # Shadows: the `Shadow` layer is the one that blocks LIGHT in the game (the players' field of view), not `Ship`; its colliders are the shadow "casters". Same measurement as the walls.
        shadow = ~read_grid(client, xmin, ymin, res, nx, ny, args.batch, ["Shadow"], wall=True)
        print(f"shadows (Shadow layer): {shadow.mean() * 100:.1f}% of the cells")

        # Reachable region: the one containing the player (areas outside the map have no wall and enter the grid as walkable).
        px, py = meta["player_pos"]
        seed = (int((py - ymin) / res), int((px - xmin) / res))
        reach = largest_component(walk, seed)
        print(f"reachable from the player: {reach.sum()} cells ({reach.sum() * res * res:.0f} units²)")
        room_grid = rasterize_rooms(meta["rooms"], xmin, ymin, res, nx, ny)
        report = client.admin("tasks_report")
        meta["origin"] = [xmin, ymin]
        meta["res"] = res
        meta["layers_used"] = args.layers.split(",")
        meta["pad"] = args.pad
        meta["shape"] = [ny, nx]
        meta["consoles"] = report.get("consoles", [])
        meta["system_consoles"] = report.get("system_consoles", [])
        meta["vents"] = report.get("vents", [])
        out = pathlib.Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{args.map.lower()}.npz"
        np.savez_compressed(path, walkable=walk, reach=reach, walls=walls, shadow=shadow, room_id=room_grid, meta=json.dumps(meta))
        print(f"saved to {path} ({path.stat().st_size / 1024:.0f} KB); {len(meta['rooms'])} rooms, {len(meta['consoles'])} consoles, {len(meta['vents'])} vents, {len(meta['doors'])} doors")
    finally:
        try:
            client.request({"type": "reset", "seed": 0, "config": {"time_scale": 1.0, "uncap_frame_rate": False}})
        except Exception:  # noqa: BLE001
            pass
        client.close()


if __name__ == "__main__":
    main()
