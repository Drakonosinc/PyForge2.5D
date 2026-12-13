from __future__ import annotations

from dataclasses import dataclass
import math
import pygame

from ..core.lighting import validate_finite
from .iso_map import IsoMap, IsoTile


def _resolve_screen_size(screen_size: tuple[int, int] | pygame.Surface | None) -> tuple[int, int]:
    if screen_size is None:
        surf = pygame.display.get_surface()
        return surf.get_size() if surf is not None else (640, 360)
    if isinstance(screen_size, pygame.Surface):
        return screen_size.get_size()
    return (int(screen_size[0]), int(screen_size[1]))


@dataclass
class IsoCamera:
    """Isometric / dimetric 2.5D camera with exact bi-directional projection and height-aware picking."""

    x: float = 0.0
    y: float = 0.0
    zoom: float = 1.0
    tile_w: int = 64
    tile_h: int = 32
    elevation_px: int = 24

    def grid_to_screen(
        self,
        gx: float,
        gy: float,
        z: float = 0.0,
        screen_size: tuple[int, int] | pygame.Surface | None = None,
    ) -> tuple[float, float]:
        validate_finite("IsoCamera.grid_to_screen", x=self.x, y=self.y, zoom=self.zoom, gx=gx, gy=gy, z=z)
        sw, sh = _resolve_screen_size(screen_size)
        zoom = max(0.1, float(self.zoom))
        tw = float(self.tile_w) * zoom
        th = float(self.tile_h) * zoom
        eh = float(self.elevation_px) * zoom
        dx = float(gx) - float(self.x)
        dy = float(gy) - float(self.y)
        sx = sw * 0.5 + (dx - dy) * (tw * 0.5)
        sy = sh * 0.5 + (dx + dy) * (th * 0.5) - float(z) * eh
        return sx, sy

    def screen_to_grid(
        self,
        sx: float,
        sy: float,
        z: float = 0.0,
        screen_size: tuple[int, int] | pygame.Surface | None = None,
    ) -> tuple[float, float]:
        validate_finite("IsoCamera.screen_to_grid", x=self.x, y=self.y, zoom=self.zoom, sx=sx, sy=sy, z=z)
        sw, sh = _resolve_screen_size(screen_size)
        zoom = max(0.1, float(self.zoom))
        tw_half = max(1e-5, float(self.tile_w) * zoom * 0.5)
        th_half = max(1e-5, float(self.tile_h) * zoom * 0.5)
        eh = float(self.elevation_px) * zoom
        u = (float(sx) - sw * 0.5) / tw_half
        v = (float(sy) - sh * 0.5 + float(z) * eh) / th_half
        gx = float(self.x) + 0.5 * (u + v)
        gy = float(self.y) + 0.5 * (v - u)
        return gx, gy

    def pick_tile(
        self,
        sx: float,
        sy: float,
        iso_map: IsoMap,
        screen_size: tuple[int, int] | pygame.Surface | None = None,
    ) -> IsoTile | None:
        """
        Height-aware isometric tile picker: checks tiles in strict front-to-back order
        so elevated foreground tiles accurately intercept clicks ahead of lower tiles behind them.
        """
        validate_finite("IsoCamera.pick_tile", x=self.x, y=self.y, zoom=self.zoom, sx=sx, sy=sy)
        sw, sh = _resolve_screen_size(screen_size)
        zoom = max(0.1, float(self.zoom))
        tw = float(self.tile_w) * zoom
        th = float(self.tile_h) * zoom
        eh = float(self.elevation_px) * zoom
        half_tw = tw * 0.5
        half_th = th * 0.5

        z_levels = iso_map.z_levels()
        if not z_levels:
            return None

        if len(z_levels) <= 256:
            candidates: list[IsoTile] = []
            tiles_dict = iso_map.tiles
            side_span = 2.0 * eh / max(1e-5, th)
            for z in z_levels:
                rx1, ry1 = self.screen_to_grid(sx, sy, z=float(z + 1), screen_size=(sw, sh))
                diff_val = rx1 - ry1
                sum_val = rx1 + ry1
                d_lo = math.floor(diff_val) - 1
                d_hi = math.ceil(diff_val) + 1
                s_lo = math.floor(sum_val - 2.0 - side_span) - 1
                s_hi = math.ceil(sum_val) + 1
                for d in range(d_lo, d_hi + 1):
                    for s in range(s_lo, s_hi + 1):
                        if (s + d) & 1:
                            continue
                        tile = tiles_dict.get(((s + d) >> 1, (s - d) >> 1, z))
                        if tile is not None:
                            candidates.append(tile)
            candidates.sort(key=lambda t: (t.gx + t.gy, t.z), reverse=True)
        else:
            candidates = iso_map.iter_tiles_front_to_back()

        for tile in candidates:
            # 1. Quick check on top diamond plane `z = tile.z + 1`
            rx, ry = self.screen_to_grid(sx, sy, z=float(tile.z + 1), screen_size=(sw, sh))
            if tile.gx <= rx < tile.gx + 1.0 and tile.gy <= ry < tile.gy + 1.0:
                return tile
            # 2. Check front-facing left/right vertical side faces of the unit prism
            top_x, top_y = self.grid_to_screen(tile.gx, tile.gy, z=float(tile.z + 1), screen_size=(sw, sh))
            dx_px = sx - top_x
            if -half_tw <= dx_px <= half_tw:
                if dx_px <= 0.0:
                    # Left side face between x in [-half_tw, 0]
                    t_frac = (dx_px + half_tw) / max(1e-5, half_tw)  # 0 at West, 1 at South
                    edge_top = top_y + half_th + t_frac * half_th
                else:
                    # Right side face between x in [0, half_tw]
                    t_frac = dx_px / max(1e-5, half_tw)  # 0 at South, 1 at East
                    edge_top = top_y + th - t_frac * half_th
                if edge_top <= sy <= edge_top + eh:
                    return tile
        return None
