from __future__ import annotations

from dataclasses import dataclass
import math
import pygame

from ..core.lighting import validate_finite


def _resolve_screen_size(screen_size: tuple[int, int] | pygame.Surface | None) -> tuple[int, int]:
    if screen_size is None:
        surf = pygame.display.get_surface()
        return surf.get_size() if surf is not None else (640, 360)
    if isinstance(screen_size, pygame.Surface):
        return screen_size.get_size()
    return (int(screen_size[0]), int(screen_size[1]))


@dataclass
class StackCamera:
    """Top-down / tilted 2.5D Sprite Stacking camera with pan, zoom, rotation, and vertical tilt."""

    x: float = 0.0
    y: float = 0.0
    zoom: float = 2.0
    rotation: float = 0.0
    tilt: float = 0.65

    def _clamped_tilt(self) -> float:
        return max(0.25, min(1.0, float(self.tilt)))

    def world_to_camera(self, wx: float, wy: float) -> tuple[float, float]:
        dx = float(wx) - float(self.x)
        dy = float(wy) - float(self.y)
        c = math.cos(self.rotation)
        s = math.sin(self.rotation)
        rx = dx * c - dy * s
        ry = dx * s + dy * c
        return rx, ry

    def world_to_screen(
        self,
        wx: float,
        wy: float,
        z: float = 0.0,
        screen_size: tuple[int, int] | pygame.Surface | None = None,
    ) -> tuple[float, float]:
        validate_finite(
            "StackCamera.world_to_screen",
            x=self.x,
            y=self.y,
            zoom=self.zoom,
            rotation=self.rotation,
            tilt=self.tilt,
            wx=wx,
            wy=wy,
            z=z,
        )
        rx, ry = self.world_to_camera(wx, wy)
        zoom = max(0.1, float(self.zoom))
        tilt = self._clamped_tilt()
        sw, sh = _resolve_screen_size(screen_size)
        sx = sw * 0.5 + rx * zoom
        sy = sh * 0.5 + ry * zoom * tilt - float(z) * zoom
        return sx, sy

    def screen_to_world(
        self,
        sx: float,
        sy: float,
        screen_size: tuple[int, int] | pygame.Surface | None = None,
    ) -> tuple[float, float]:
        validate_finite(
            "StackCamera.screen_to_world",
            x=self.x,
            y=self.y,
            zoom=self.zoom,
            rotation=self.rotation,
            tilt=self.tilt,
            sx=sx,
            sy=sy,
        )
        sw, sh = _resolve_screen_size(screen_size)
        zoom = max(0.1, float(self.zoom))
        tilt = self._clamped_tilt()
        rx = (float(sx) - sw * 0.5) / zoom
        ry = (float(sy) - sh * 0.5) / (zoom * tilt)
        c = math.cos(-self.rotation)
        s = math.sin(-self.rotation)
        wx = float(self.x) + rx * c - ry * s
        wy = float(self.y) + rx * s + ry * c
        return wx, wy
