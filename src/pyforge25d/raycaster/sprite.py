from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence
from ..core.texture import Texture25D


@dataclass
class BillboardSprite:
    """
    World-space 2.5D billboard sprite rendered with per-column Z-buffer wall occlusion.
    Optionally accepts `directional_textures` (4 or 8 angles) for classic DOOM-style facing frames.
    """

    x: float
    y: float
    texture: Texture25D
    z: float = 0.0
    scale_w: float = 1.0
    scale_h: float = 1.0
    directional_textures: Sequence[Texture25D] | None = None
    facing_angle: float = 0.0
    emissive: float = 0.0
    visible: bool = True

    def select_texture(self, cam_x: float, cam_y: float) -> Texture25D:
        if not self.directional_textures:
            return self.texture
        n = len(self.directional_textures)
        if n == 1:
            return self.directional_textures[0]
        view_angle = math.atan2(cam_y - self.y, cam_x - self.x)
        rel = (view_angle - self.facing_angle) % math.tau
        sector = int((rel + (math.pi / n)) // (math.tau / n)) % n
        return self.directional_textures[sector]
