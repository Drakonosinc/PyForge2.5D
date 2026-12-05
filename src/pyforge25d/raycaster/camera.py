from __future__ import annotations

from dataclasses import dataclass
import math
from .grid_map import GridMap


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
    First-person 2.5D movement controller with separate-axis sliding circle collision
    against a `GridMap` (supports walking smoothly through open sliding doors).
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

    def _can_occupy(self, grid_map: GridMap, x: float, y: float) -> bool:
        r = self.collision_radius
        return not (
            grid_map.is_solid(x - r, y - r)
            or grid_map.is_solid(x + r, y - r)
            or grid_map.is_solid(x - r, y + r)
            or grid_map.is_solid(x + r, y + r)
        )

    def move(
        self,
        grid_map: GridMap,
        dt: float,
        forward: float = 0.0,
        strafe: float = 0.0,
        turn: float = 0.0,
        pitch_delta: float = 0.0,
    ) -> tuple[float, float]:
        step_dt = max(0.0, min(0.1, float(dt)))
        cam = self.camera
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

        nx = cam.x + vx
        if self._can_occupy(grid_map, nx, cam.y):
            cam.x = nx

        ny = cam.y + vy
        if self._can_occupy(grid_map, cam.x, ny):
            cam.y = ny

        return (cam.x, cam.y)
