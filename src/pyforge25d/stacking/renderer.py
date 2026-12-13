from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import pygame

from ..core.lighting import validate_finite
from .camera import StackCamera
from .stack import VoxelSliceStack


@dataclass
class StackedObject:
    """World entity rendered as a volumetric 2.5D Sprite Stack."""

    stack: VoxelSliceStack
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    angle: float = 0.0
    scale: float = 1.0
    slice_spacing: float = 1.0
    cast_shadow: bool = True
    shadow_alpha: int = 90
    visible: bool = True


class StackRenderer:
    """
    Depth-sorted volumetric 2.5D Sprite Stacking renderer with ground grid,
    soft drop shadows, and angle-cached slice blitting.
    """

    def __init__(
        self,
        ground_color: tuple[int, int, int] = (36, 46, 58),
        grid_enabled: bool = True,
        grid_spacing: float = 32.0,
        grid_color: tuple[int, int, int] = (52, 66, 84),
    ) -> None:
        self.ground_color = ground_color
        self.grid_enabled: bool = bool(grid_enabled)
        self.grid_spacing: float = max(4.0, float(grid_spacing))
        self.grid_color = grid_color

    def _draw_ground_grid(self, screen: pygame.Surface, camera: StackCamera) -> None:
        sw, sh = screen.get_size()
        sp = self.grid_spacing
        # Sample world corners to cover visible viewport
        corners = [
            camera.screen_to_world(0, 0, (sw, sh)),
            camera.screen_to_world(sw, 0, (sw, sh)),
            camera.screen_to_world(0, sh, (sw, sh)),
            camera.screen_to_world(sw, sh, (sw, sh)),
        ]
        min_x = min(c[0] for c in corners)
        max_x = max(c[0] for c in corners)
        min_y = min(c[1] for c in corners)
        max_y = max(c[1] for c in corners)

        span_x = max_x - min_x
        span_y = max_y - min_y
        while max(span_x / sp, span_y / sp) > 40.0:
            sp *= 2.0

        x0 = int(min_x // sp) * sp
        y0 = int(min_y // sp) * sp
        x = x0
        steps = 0
        while x <= max_x + sp and steps < 64:
            p1 = camera.world_to_screen(x, min_y - sp, 0.0, (sw, sh))
            p2 = camera.world_to_screen(x, max_y + sp, 0.0, (sw, sh))
            pygame.draw.line(screen, self.grid_color, p1, p2, 1)
            x += sp
            steps += 1
        y = y0
        steps = 0
        while y <= max_y + sp and steps < 64:
            p1 = camera.world_to_screen(min_x - sp, y, 0.0, (sw, sh))
            p2 = camera.world_to_screen(max_x + sp, y, 0.0, (sw, sh))
            pygame.draw.line(screen, self.grid_color, p1, p2, 1)
            y += sp
            steps += 1

    def render(
        self,
        screen: pygame.Surface,
        camera: StackCamera,
        objects: Sequence[StackedObject],
    ) -> dict[str, int]:
        validate_finite(
            "StackCamera",
            x=camera.x,
            y=camera.y,
            zoom=camera.zoom,
            rotation=camera.rotation,
            tilt=camera.tilt,
        )
        sw, sh = screen.get_size()
        screen.fill(self.ground_color)
        if self.grid_enabled:
            self._draw_ground_grid(screen, camera)

        tilt = max(0.25, min(1.0, float(camera.tilt)))
        zoom = max(0.1, float(camera.zoom))

        sortable: list[tuple[float, float, StackedObject]] = []
        for obj in objects:
            if not obj.visible or not obj.stack.slices or obj.scale <= 1e-4:
                continue
            _, ry = camera.world_to_camera(obj.x, obj.y)
            sortable.append((ry, obj.z, obj))
        sortable.sort(key=lambda item: (item[0], item[1]))

        drawn_objects = 0
        drawn_slices = 0
        for _, _, obj in sortable:
            comb_angle = obj.angle + camera.rotation
            comb_scale = obj.scale * zoom
            sx, sy_ground = camera.world_to_screen(obj.x, obj.y, 0.0, (sw, sh))
            sy_base = sy_ground - obj.z * zoom
            step_px = float(obj.slice_spacing) * zoom * (1.25 - 0.55 * tilt)

            # Size-aware viewport cull (accounts for rotated slice extent, stack height, and shadow offset)
            half_rad = 0.5 * obj.stack.max_slice_diag * comb_scale + 8.0
            stack_h = len(obj.stack.slices) * max(0.0, step_px)
            top_y = sy_base - stack_h - half_rad * tilt
            bot_y = max(sy_base, sy_ground) + half_rad * tilt + 6.0
            if sx + half_rad < 0.0 or sx - half_rad > sw or bot_y < 0.0 or top_y > sh:
                continue

            if obj.cast_shadow:
                sh_surf = obj.stack.get_shadow_surface(comb_angle, scale=comb_scale, tilt=tilt, alpha=obj.shadow_alpha)
                if sh_surf is not None:
                    screen.blit(
                        sh_surf,
                        (int(sx - sh_surf.get_width() * 0.5 + 3), int(sy_ground - sh_surf.get_height() * 0.5 + 3)),
                    )

            rot_slices = obj.stack.get_rotated_slices(comb_angle, scale=comb_scale, tilt=tilt)
            cur_y = sy_base
            for sl in rot_slices:
                screen.blit(sl, (int(sx - sl.get_width() * 0.5), int(cur_y - sl.get_height() * 0.5)))
                cur_y -= step_px
                drawn_slices += 1
            drawn_objects += 1

        return {"objects_drawn": drawn_objects, "slices_drawn": drawn_slices}
