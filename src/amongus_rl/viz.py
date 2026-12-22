"""Simplified pygame view: the map seen from above, drawn from the state.

It does not depend on the game's screen. Two points of view:
  - full view (default): all players, roles and bodies;
  - one player's view (`view_agent="player_0"`): shows only that player's field of view.
"""

from __future__ import annotations

from typing import Any

import numpy as np

CREW_COLORS = [(66, 135, 245), (60, 190, 100), (240, 200, 50), (230, 130, 40), (150, 90, 210), (80, 210, 210), (220, 120, 170), (160, 160, 160)]
IMPOSTOR_RING = (220, 40, 40)
BG = (24, 26, 33)
GRID = (40, 43, 54)
FLOOR = (52, 58, 78)   # walkable area (when there is map geometry)
FLOOR_EDGE = (74, 82, 108)
TEXT = (230, 230, 235)
ROOM_TEXT = (96, 104, 130)
VENT = (150, 90, 90)
TASK = (240, 200, 60)
DOOR_CLOSED = (220, 70, 60)
MARGIN = 20   # pixels between the map and the window's edge


class Renderer:
    """Draws the state from above with pygame: in a window (`mode="human"`) or to an RGB array (`mode="rgb_array"`)."""

    def __init__(self, map_size: float, vision_radius: float, mode: str = "rgb_array", size: int = 640, fps: int = 30, geometry=None):
        """`geometry`: optional `MapGeometry`. With it the window shows the map's walkable area instead of the empty grid."""
        import pygame  # late import: pygame is optional

        self.pg = pygame
        self.map_size = map_size
        self.geometry = geometry
        self._bg = None
        self._bg_pos = (0, 0)  # where the pre-drawn background goes (set with it, in `_build_background`)
        self._view = None  # (xmin, ymin, scale, offset_x, offset_y) in the mode with geometry
        self.vision_radius = vision_radius
        self.mode = mode
        self.size = size
        self.hud = 44
        self.fps = fps
        pygame.init()
        pygame.font.init()
        self.font = pygame.font.SysFont("dejavusans", 15)
        self.font_small = pygame.font.SysFont("dejavusans", 11)
        if mode == "human":
            pygame.display.set_caption("amongus-rl (simplified view)")
            self.screen = pygame.display.set_mode((size, size + self.hud))
            self.clock = pygame.time.Clock()
        else:
            self.screen = pygame.Surface((size, size + self.hud))

    def _build_background(self) -> None:
        """Pre-draws the map's walkable area (and outline) and fixes the world -> pixel transform (the whole map fits in the window, keeping the proportion)."""
        geo = self.geometry
        js, is_ = np.nonzero(geo.walkable)
        x0 = geo.origin[0] + is_.min() * geo.res
        x1 = geo.origin[0] + (is_.max() + 1) * geo.res
        y0 = geo.origin[1] + js.min() * geo.res
        y1 = geo.origin[1] + (js.max() + 1) * geo.res
        scale = (self.size - 2 * MARGIN) / max(x1 - x0, y1 - y0)
        off_x = MARGIN + ((self.size - 2 * MARGIN) - (x1 - x0) * scale) / 2
        off_y = MARGIN + ((self.size - 2 * MARGIN) - (y1 - y0) * scale) / 2
        self._view = (x0, y0, scale, off_x, off_y)
        w, h = int(round((x1 - x0) * scale)), int(round((y1 - y0) * scale))
        sub = geo.walkable[js.min():js.max() + 1, is_.min():is_.max() + 1]
        edge = sub & ~(np.roll(sub, 1, 0) & np.roll(sub, -1, 0) & np.roll(sub, 1, 1) & np.roll(sub, -1, 1))
        img = np.zeros((sub.shape[1], sub.shape[0], 3), dtype=np.uint8)  # surfarray: [x, y]
        flipped = sub[::-1, :]                                            # row 0 = smaller y; on screen y grows downwards
        eflip = edge[::-1, :]
        img[:] = BG
        img[flipped.T] = FLOOR
        img[eflip.T] = FLOOR_EDGE
        small = self.pg.surfarray.make_surface(img)
        self._bg = self.pg.transform.scale(small, (w, h))
        self._bg_pos = (int(off_x), int(self.size - off_y - h))

    def _to_px(self, pos: list[float]) -> tuple[int, int]:
        """World position -> window pixel (y grows downwards on screen)."""
        if self.geometry is not None and self._view is not None:
            x0, y0, scale, off_x, off_y = self._view
            h = (self._bg.get_height() if self._bg is not None else 0)
            return int(off_x + (pos[0] - x0) * scale), int(self._bg_pos[1] + h - (pos[1] - y0) * scale)
        scale = (self.size - 2 * MARGIN) / self.map_size
        return int(MARGIN + pos[0] * scale), int(self.size - MARGIN - pos[1] * scale)

    def _draw_map_marks(self, screen, extras: dict[str, Any]) -> None:
        """Map marks over the floor: room names, vents, pending tasks and closed doors (only what the map and the state say)."""
        pg = self.pg
        meta = (self.geometry.meta if self.geometry is not None else None) or {}
        for room in meta.get("rooms", []):
            b = room.get("bounds")
            if not b or room.get("id") == "Hallway":
                continue
            cx, cy = (b["min"][0] + b["max"][0]) / 2, (b["min"][1] + b["max"][1]) / 2
            label = self.font_small.render(str(room["id"]), True, ROOM_TEXT)
            x, y = self._to_px([cx, cy])
            screen.blit(label, (x - label.get_width() // 2, y - label.get_height() // 2))
        if extras.get("vents", True):
            for v in meta.get("vents", []):
                x, y = self._to_px(v["pos"])
                pg.draw.polygon(screen, VENT, [(x, y - 5), (x + 5, y + 4), (x - 5, y + 4)], 1)
        for door in meta.get("doors", []):
            if door.get("room") in extras.get("closed_rooms", ()):
                x, y = self._to_px(door["pos"])
                pg.draw.rect(screen, DOOR_CLOSED, (x - 5, y - 5, 10, 10))
        for t in extras.get("tasks", []):
            x, y = self._to_px(t)
            pg.draw.circle(screen, TASK, (x, y), 4, 1)
            pg.draw.circle(screen, TASK, (x, y), 1)

    def draw(self, state: dict[str, Any], view_agent: str | None = None, reward_text: str = "", extras: dict[str, Any] | None = None) -> np.ndarray | None:
        """`extras` (optional): pending `tasks` [(x, y)], `closed_rooms` {room}, `vents` bool. Drawing only: does not change the game."""
        pg = self.pg
        extras = extras or {}
        screen = self.screen
        screen.fill(BG)
        if self.geometry is not None:
            if self._bg is None:
                self._build_background()
            scale = self._view[2]
            screen.blit(self._bg, self._bg_pos)
        else:
            scale = (self.size - 2 * MARGIN) / self.map_size
            for i in range(0, int(self.map_size) + 1, 5):
                a = self._to_px([i, 0])
                b = self._to_px([i, self.map_size])
                pg.draw.line(screen, GRID, a, b)
                a = self._to_px([0, i])
                b = self._to_px([self.map_size, i])
                pg.draw.line(screen, GRID, a, b)

        if self.geometry is not None:
            self._draw_map_marks(screen, extras)
        players = state["players"]
        viewer = next((p for p in players if p["id"] == view_agent), None) if view_agent else None
        if viewer is not None:
            cx, cy = self._to_px(viewer["pos"])
            pg.draw.circle(screen, (45, 50, 66), (cx, cy), int(self.vision_radius * scale))

        for idx, p in enumerate(players):
            if viewer is not None and p is not viewer:
                dx = p["pos"][0] - viewer["pos"][0]
                dy = p["pos"][1] - viewer["pos"][1]
                if (dx * dx + dy * dy) ** 0.5 > self.vision_radius:
                    continue
            x, y = self._to_px(p["pos"])
            color = CREW_COLORS[idx % len(CREW_COLORS)]
            if p["alive"]:
                pg.draw.circle(screen, color, (x, y), 9)
                if viewer is None or p is viewer or viewer["role"] == "impostor":
                    if p["role"] == "impostor":
                        pg.draw.circle(screen, IMPOSTOR_RING, (x, y), 12, 2)
            else:  # body
                pg.draw.line(screen, color, (x - 8, y - 8), (x + 8, y + 8), 4)
                pg.draw.line(screen, color, (x - 8, y + 8), (x + 8, y - 8), 4)
            label = self.font.render(str(idx), True, TEXT)
            screen.blit(label, (x + 10, y - 20))

        banner = None
        sab = state.get("sabotage_info") or {}
        if sab.get("active") and sab.get("kind"):
            cd = sab.get("countdown", -1)
            banner = (f"SABOTAGE: {sab['kind']}" + (f" ({cd:.0f}s)" if isinstance(cd, (int, float)) and cd >= 0 else ""), IMPOSTOR_RING)
        elif extras.get("closed_rooms"):
            banner = (f"doors closed: {', '.join(sorted(extras['closed_rooms']))}", (230, 160, 60))
        if state.get("phase") == "meeting":
            m = state.get("meeting") or {}
            voted = sum(1 for q in m.get("players", []) if q.get("voted"))
            banner = (f"MEETING ({state.get('meeting_state')}): {voted} voted", (240, 220, 90))
        if banner:
            text = self.font.render(banner[0], True, banner[1])
            pg.draw.rect(screen, (16, 17, 22), (0, 0, text.get_width() + 20, text.get_height() + 8))
            screen.blit(text, (10, 4))

        done = sum(p["tasks_done"] for p in players)
        total = sum(p["tasks_total"] for p in players)
        alive = sum(1 for p in players if p["alive"])
        winner = state.get("winner")
        line = f"tick {state['tick']}  {state['phase']}  alive {alive}/{len(players)}  tasks {done}/{total}"
        if winner:
            line += f"  winner: {winner}"
        pg.draw.rect(screen, (16, 17, 22), (0, self.size, self.size, self.hud))
        screen.blit(self.font.render(line, True, TEXT), (10, self.size + 6))
        if reward_text:
            screen.blit(self.font.render(reward_text, True, (170, 170, 180)), (10, self.size + 24))

        if self.mode == "human":
            pg.event.pump()
            pg.display.flip()
            self.clock.tick(self.fps)
            return None
        return np.transpose(np.array(pg.surfarray.pixels3d(screen)), (1, 0, 2)).copy()

    def close(self) -> None:
        """Shuts pygame down (closes the window)."""
        self.pg.quit()
