from __future__ import annotations

from dataclasses import dataclass
from .iso_map import IsoMap, IsoTile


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
        screen_size: tuple[int, int] = (640, 360),
    ) -> tuple[float, float]:
        sw, sh = screen_size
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
        screen_size: tuple[int, int] = (640, 360),
    ) -> tuple[float, float]:
        sw, sh = screen_size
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
        screen_size: tuple[int, int] = (640, 360),
    ) -> IsoTile | None:
        """
        Height-aware isometric tile picker: checks tiles in strict front-to-back order
        so elevated foreground tiles accurately intercept clicks ahead of lower tiles behind them.
        """
        zoom = max(0.1, float(self.zoom))
        tw = float(self.tile_w) * zoom
        th = float(self.tile_h) * zoom
        eh = float(self.elevation_px) * zoom
        half_tw = tw * 0.5
        half_th = th * 0.5

        ordered = sorted(iso_map.iter_tiles(), key=lambda t: (t.gx + t.gy, t.z), reverse=True)
        for tile in ordered:
            # 1. Quick check on top diamond plane `z = tile.z + 1`
            rx, ry = self.screen_to_grid(sx, sy, z=float(tile.z + 1), screen_size=screen_size)
            if tile.gx <= rx < tile.gx + 1.0 and tile.gy <= ry < tile.gy + 1.0:
                return tile
            # 2. Check front-facing left/right vertical side faces of the unit prism
            top_x, top_y = self.grid_to_screen(tile.gx, tile.gy, z=float(tile.z + 1), screen_size=screen_size)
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
