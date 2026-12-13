from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence
import warnings
import numpy as np

from ..core.lighting import validate_finite


@dataclass
class DoorState:
    """Animated sliding door located inside a grid cell `(cx, cy)`."""

    texture_id: int
    open_amount: float = 0.0
    opening: bool = False
    speed: float = 1.5


@dataclass(frozen=True)
class RayHit:
    """Result of a 2D DDA raycast against a `GridMap`."""

    cell_x: int
    cell_y: int
    distance: float
    side: int  # 0 = X-side (vertical wall), 1 = Y-side (horizontal wall)
    wall_u: float
    texture_id: int
    is_door: bool = False


class GridMap:
    """
    2D tile grid supporting solid walls, per-tile floor/ceiling textures,
    animated recessed sliding doors, and exact DDA raycasting.
    """

    def __init__(
        self,
        grid: np.ndarray | list[list[int]],
        default_floor_id: int = 1,
        default_ceiling_id: int = 2,
        floor_grid: np.ndarray | list[list[int]] | None = None,
        ceiling_grid: np.ndarray | list[list[int]] | None = None,
    ) -> None:
        self.grid: np.ndarray = np.ascontiguousarray(np.asarray(grid, dtype=np.int32))
        if self.grid.ndim != 2 or self.grid.shape[0] == 0 or self.grid.shape[1] == 0:
            raise ValueError("GridMap requires a non-empty 2D grid")
        self.height: int = int(self.grid.shape[0])
        self.width: int = int(self.grid.shape[1])
        self.default_floor_id: int = int(default_floor_id)
        self.default_ceiling_id: int = int(default_ceiling_id)

        self.floor_grid: np.ndarray | None = None
        if floor_grid is not None:
            fg = np.ascontiguousarray(np.asarray(floor_grid, dtype=np.int32))
            if fg.ndim != 2 or fg.shape != (self.height, self.width):
                raise ValueError(
                    f"floor_grid shape {fg.shape} does not match grid shape {(self.height, self.width)}"
                )
            self.floor_grid = fg

        self.ceiling_grid: np.ndarray | None = None
        if ceiling_grid is not None:
            cg = np.ascontiguousarray(np.asarray(ceiling_grid, dtype=np.int32))
            if cg.ndim != 2 or cg.shape != (self.height, self.width):
                raise ValueError(
                    f"ceiling_grid shape {cg.shape} does not match grid shape {(self.height, self.width)}"
                )
            self.ceiling_grid = cg

        self.doors: dict[tuple[int, int], DoorState] = {}

    def in_bounds(self, cx: int, cy: int) -> bool:
        return 0 <= cx < self.width and 0 <= cy < self.height

    def get_cell(self, cx: int, cy: int) -> int:
        if not self.in_bounds(cx, cy):
            return 1
        return int(self.grid[cy, cx])

    def set_cell(self, cx: int, cy: int, value: int) -> None:
        if self.in_bounds(cx, cy):
            self.grid[cy, cx] = int(value)

    def add_door(
        self,
        cx: int,
        cy: int,
        texture_id: int,
        open_amount: float = 0.0,
        speed: float = 1.5,
    ) -> DoorState:
        icx, icy = int(cx), int(cy)
        if not self.in_bounds(icx, icy):
            raise ValueError(
                f"Door coordinates ({icx}, {icy}) out of bounds for {self.width}x{self.height} GridMap"
            )
        prev_val = int(self.grid[icy, icx])
        if prev_val > 0:
            warnings.warn(
                f"add_door({icx}, {icy}) overwrote solid wall cell (id={prev_val}).",
                UserWarning,
                stacklevel=2,
            )
        self.grid[icy, icx] = 0
        door = DoorState(
            texture_id=int(texture_id),
            open_amount=max(0.0, min(1.0, float(open_amount))),
            opening=False,
            speed=float(speed),
        )
        self.doors[(icx, icy)] = door
        return door

    def toggle_door(self, cx: int, cy: int) -> bool:
        door = self.doors.get((int(cx), int(cy)))
        if door is None:
            return False
        door.opening = not door.opening
        return True

    @staticmethod
    def _position_blocks_cell(cx: int, cy: int, pos: tuple[float, ...]) -> bool:
        px = float(pos[0])
        py = float(pos[1])
        r = float(pos[2]) if len(pos) > 2 else 0.25
        qx = max(float(cx), min(px, float(cx + 1)))
        qy = max(float(cy), min(py, float(cy + 1)))
        dx = px - qx
        dy = py - qy
        return (dx * dx + dy * dy) < (r * r)

    def update_doors(
        self,
        dt: float,
        blocked_positions: Sequence[tuple[float, ...]] = (),
    ) -> None:
        validate_finite("GridMap.update_doors", dt=dt)
        step_dt = max(0.0, float(dt))
        for (cx, cy), door in self.doors.items():
            if door.opening:
                door.open_amount = min(1.0, door.open_amount + door.speed * step_dt)
            else:
                if blocked_positions and any(
                    self._position_blocks_cell(cx, cy, pos) for pos in blocked_positions
                ):
                    # Keep doorway passable while an occupant is inside its cell
                    door.open_amount = max(door.open_amount, 0.75)
                    continue
                door.open_amount = max(0.0, door.open_amount - door.speed * step_dt)

    def is_solid(self, x: float, y: float) -> bool:
        cx, cy = int(math.floor(x)), int(math.floor(y))
        if not self.in_bounds(cx, cy):
            return True
        if int(self.grid[cy, cx]) > 0:
            return True
        door = self.doors.get((cx, cy))
        if door is not None and door.open_amount < 0.75:
            return True
        return False

    def raycast_2d(
        self,
        ox: float,
        oy: float,
        dx: float,
        dy: float,
        max_dist: float = 32.0,
    ) -> RayHit | None:
        """Exact 2D DDA raycast supporting walls, recessed sliding doors, axis-aligned rays, and in-wall safety."""
        validate_finite("GridMap.raycast_2d", ox=ox, oy=oy, dx=dx, dy=dy, max_dist=max_dist)
        ray_len = math.hypot(dx, dy)
        if ray_len < 1e-12:
            return None
        rdx = dx / ray_len
        rdy = dy / ray_len

        mx = int(math.floor(ox))
        my = int(math.floor(oy))
        if not self.in_bounds(mx, my):
            return None
        start_val = int(self.grid[my, mx])
        if start_val > 0:
            return RayHit(mx, my, 0.001, 0, 0.0, start_val, is_door=False)

        # If ray originates inside a door cell, check its recessed midpoint plane before stepping out!
        start_door = self.doors.get((mx, my))
        if start_door is not None and start_door.open_amount < 0.999:
            best_hit: RayHit | None = None
            if abs(rdx) > 1e-12:
                tx = (mx + 0.5 - ox) / rdx
                if 1e-5 < tx <= max_dist:
                    ym = oy + tx * rdy
                    if my <= ym < my + 1.0:
                        u = ym - my
                        if u >= start_door.open_amount:
                            best_hit = RayHit(
                                mx,
                                my,
                                max(1e-4, tx),
                                0,
                                u - start_door.open_amount,
                                start_door.texture_id,
                                is_door=True,
                            )
            if abs(rdy) > 1e-12:
                ty = (my + 0.5 - oy) / rdy
                if 1e-5 < ty <= max_dist and (best_hit is None or ty < best_hit.distance):
                    xm = ox + ty * rdx
                    if mx <= xm < mx + 1.0:
                        u = xm - mx
                        if u >= start_door.open_amount:
                            best_hit = RayHit(
                                mx,
                                my,
                                max(1e-4, ty),
                                1,
                                u - start_door.open_amount,
                                start_door.texture_id,
                                is_door=True,
                            )
            if best_hit is not None:
                return best_hit

        delta_x = 1e30 if abs(rdx) < 1e-12 else abs(1.0 / rdx)
        delta_y = 1e30 if abs(rdy) < 1e-12 else abs(1.0 / rdy)

        if rdx < 0.0:
            step_x = -1
            side_x = (ox - mx) * delta_x
        else:
            step_x = 1
            side_x = (mx + 1.0 - ox) * delta_x

        if rdy < 0.0:
            step_y = -1
            side_y = (oy - my) * delta_y
        else:
            step_y = 1
            side_y = (my + 1.0 - oy) * delta_y

        max_steps = int(max_dist * 3.0) + 16
        for _ in range(max_steps):
            if side_x < side_y:
                dist = side_x
                side_x += delta_x
                mx += step_x
                side = 0
            else:
                dist = side_y
                side_y += delta_y
                my += step_y
                side = 1

            if dist > max_dist or not self.in_bounds(mx, my):
                return None

            cell_val = int(self.grid[my, mx])
            if cell_val > 0:
                if side == 0:
                    hit_pos = oy + dist * rdy
                else:
                    hit_pos = ox + dist * rdx
                wall_u = hit_pos - math.floor(hit_pos)
                return RayHit(mx, my, max(1e-4, dist), side, wall_u, cell_val, is_door=False)

            door = self.doors.get((mx, my))
            if door is not None and door.open_amount < 0.999:
                if side == 0 and abs(rdx) > 1e-12:
                    t_mid = (mx + 0.5 - ox) / rdx
                    if 0.0 < t_mid <= max_dist:
                        y_mid = oy + t_mid * rdy
                        if my <= y_mid < my + 1.0:
                            u = y_mid - my
                            if u >= door.open_amount:
                                return RayHit(
                                    mx,
                                    my,
                                    max(1e-4, t_mid),
                                    0,
                                    u - door.open_amount,
                                    door.texture_id,
                                    is_door=True,
                                )
                elif side == 1 and abs(rdy) > 1e-12:
                    t_mid = (my + 0.5 - oy) / rdy
                    if 0.0 < t_mid <= max_dist:
                        x_mid = ox + t_mid * rdx
                        if mx <= x_mid < mx + 1.0:
                            u = x_mid - mx
                            if u >= door.open_amount:
                                return RayHit(
                                    mx,
                                    my,
                                    max(1e-4, t_mid),
                                    1,
                                    u - door.open_amount,
                                    door.texture_id,
                                    is_door=True,
                                )
        return None
