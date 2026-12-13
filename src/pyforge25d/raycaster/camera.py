from __future__ import annotations

from dataclasses import dataclass
import math

from ..core.lighting import validate_finite
from .grid_map import GridMap


def _circle_overlaps_cell(x: float, y: float, r: float, cx: int, cy: int) -> bool:
    """Exact circle vs axis-aligned unit grid cell `[cx, cx+1] x [cy, cy+1]` overlap test."""
    qx = max(float(cx), min(x, float(cx + 1)))
    qy = max(float(cy), min(y, float(cy + 1)))
    dx = x - qx
    dy = y - qy
    return (dx * dx + dy * dy) < (r * r)


@dataclass
class RayCamera:
    """First-person 2.5D camera with horizontal angle, Y-shear pitch, eye elevation, and FOV."""

    x: float = 2.5
    y: float = 2.5
    angle: float = 0.0
    pitch: float = 0.0
    z_height: float = 0.5
    fov: float = 66.0

    @property
    def dir_x(self) -> float:
        return math.cos(self.angle)

    @property
    def dir_y(self) -> float:
        return math.sin(self.angle)

    def clamp_state(self) -> None:
        self.pitch = max(-0.55, min(0.55, float(self.pitch)))
        self.z_height = max(0.12, min(0.88, float(self.z_height)))


class FirstPerson25DController:
    """
    First-person 2.5D movement controller with swept, separate-axis sliding circle
    collision against a `GridMap` (supports walking smoothly through open sliding doors
    and escaping if a door closes while occupied).
    """

    def __init__(
        self,
        camera: RayCamera,
        move_speed: float = 3.5,
        rot_speed: float = 2.4,
        collision_radius: float = 0.22,
    ) -> None:
        self.camera: RayCamera = camera
        self.move_speed: float = float(move_speed)
        self.rot_speed: float = float(rot_speed)
        self.collision_radius: float = max(0.05, float(collision_radius))

    def _can_occupy(
        self,
        grid_map: GridMap,
        x: float,
        y: float,
        ignore_doors: set[tuple[int, int]] | None = None,
    ) -> bool:
        r = self.collision_radius
        min_cx = int(math.floor(x - r))
        max_cx = int(math.floor(x + r))
        min_cy = int(math.floor(y - r))
        max_cy = int(math.floor(y + r))
        for cy in range(min_cy, max_cy + 1):
            for cx in range(min_cx, max_cx + 1):
                if not _circle_overlaps_cell(x, y, r, cx, cy):
                    continue
                if not grid_map.in_bounds(cx, cy) or int(grid_map.grid[cy, cx]) > 0:
                    return False
                door = grid_map.doors.get((cx, cy))
                if door is not None and door.open_amount < 0.75:
                    if ignore_doors is None or (cx, cy) not in ignore_doors:
                        return False
        return True

    def _overlapping_closed_doors(
        self,
        grid_map: GridMap,
        x: float,
        y: float,
    ) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
        inside_doors: set[tuple[int, int]] = set()
        edge_doors: set[tuple[int, int]] = set()
        if not grid_map.doors:
            return inside_doors, edge_doors
        r = self.collision_radius
        cur_cx = int(math.floor(x))
        cur_cy = int(math.floor(y))
        for (dcx, dcy), door in grid_map.doors.items():
            if door.open_amount >= 0.75:
                continue
            if _circle_overlaps_cell(x, y, r, dcx, dcy):
                if dcx == cur_cx and dcy == cur_cy:
                    inside_doors.add((dcx, dcy))
                else:
                    edge_doors.add((dcx, dcy))
        return inside_doors, edge_doors

    def _can_move_to(
        self,
        grid_map: GridMap,
        cur_x: float,
        cur_y: float,
        nxt_x: float,
        nxt_y: float,
        inside_doors: set[tuple[int, int]],
        edge_doors: set[tuple[int, int]],
    ) -> bool:
        ignored = inside_doors | edge_doors
        if not self._can_occupy(grid_map, nxt_x, nxt_y, ignore_doors=ignored if ignored else None):
            return False
        r = self.collision_radius
        for dcx, dcy in edge_doors:
            if _circle_overlaps_cell(nxt_x, nxt_y, r, dcx, dcy):
                cx_mid = dcx + 0.5
                cy_mid = dcy + 0.5
                cur_d2 = (cur_x - cx_mid) ** 2 + (cur_y - cy_mid) ** 2
                nxt_d2 = (nxt_x - cx_mid) ** 2 + (nxt_y - cy_mid) ** 2
                if nxt_d2 <= cur_d2 + 1e-12:
                    return False
        return True

    def move(
        self,
        grid_map: GridMap,
        dt: float,
        forward: float = 0.0,
        strafe: float = 0.0,
        turn: float = 0.0,
        pitch_delta: float = 0.0,
    ) -> tuple[float, float]:
        cam = self.camera
        validate_finite(
            "FirstPerson25DController.move",
            cam_x=cam.x,
            cam_y=cam.y,
            cam_angle=cam.angle,
            cam_pitch=cam.pitch,
            cam_z_height=cam.z_height,
            dt=dt,
            forward=forward,
            strafe=strafe,
            turn=turn,
            pitch_delta=pitch_delta,
        )
        step_dt = max(0.0, min(0.1, float(dt)))
        cam.angle = (cam.angle + float(turn) * self.rot_speed * step_dt) % math.tau
        if pitch_delta != 0.0:
            cam.pitch += float(pitch_delta) * step_dt
        cam.clamp_state()

        mag = math.hypot(forward, strafe)
        if mag > 1.0:
            forward /= mag
            strafe /= mag

        cos_a = math.cos(cam.angle)
        sin_a = math.sin(cam.angle)
        # Forward along (cos_a, sin_a), right strafe along (-sin_a, cos_a)
        vx = (cos_a * forward - sin_a * strafe) * self.move_speed * step_dt
        vy = (sin_a * forward + cos_a * strafe) * self.move_speed * step_dt

        dist = math.hypot(vx, vy)
        max_step = max(0.05, min(0.25, self.collision_radius * 0.5))
        n_steps = max(1, int(math.ceil(dist / max_step)))
        svx = vx / n_steps
        svy = vy / n_steps

        for _ in range(n_steps):
            inside_doors, edge_doors = self._overlapping_closed_doors(grid_map, cam.x, cam.y)
            nx = cam.x + svx
            if svx != 0.0 and self._can_move_to(grid_map, cam.x, cam.y, nx, cam.y, inside_doors, edge_doors):
                cam.x = nx

            inside_doors, edge_doors = self._overlapping_closed_doors(grid_map, cam.x, cam.y)
            ny = cam.y + svy
            if svy != 0.0 and self._can_move_to(grid_map, cam.x, cam.y, cam.x, ny, inside_doors, edge_doors):
                cam.y = ny

        return (cam.x, cam.y)
