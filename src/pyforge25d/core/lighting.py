from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np


@dataclass
class Fog25D:
    """Linear distance fog shared across Raycaster, Mode-7, and Pseudo-Road renderers."""

    enabled: bool = True
    color: tuple[int, int, int] = (18, 22, 34)
    near: float = 3.0
    far: float = 16.0

    def factor(self, dist: float | np.ndarray) -> float | np.ndarray:
        if not self.enabled:
            if isinstance(dist, np.ndarray):
                return np.zeros_like(dist, dtype=np.float32)
            return 0.0
        span = max(1e-5, float(self.far) - float(self.near))
        if isinstance(dist, np.ndarray):
            return np.clip((dist.astype(np.float32) - float(self.near)) / span, 0.0, 1.0)
        return max(0.0, min(1.0, (float(dist) - float(self.near)) / span))

    def apply_rgb(self, rgb: np.ndarray, dist: np.ndarray | float) -> np.ndarray:
        if not self.enabled:
            return rgb
        f = self.factor(dist)
        if isinstance(f, np.ndarray):
            f_exp = f[..., None]
        else:
            f_exp = float(f)
        fog_c = np.array(self.color, dtype=np.float32)
        out = rgb.astype(np.float32) * (1.0 - f_exp) + fog_c * f_exp
        return np.clip(out, 0.0, 255.0).astype(np.uint8)


@dataclass
class AmbientLight25D:
    """Base ambient illumination applied before additive PointLight25D contributions."""

    intensity: float = 1.0
    color: tuple[int, int, int] = (255, 255, 255)


@dataclass
class PointLight25D:
    """Unshadowed radial point light source with smooth quadratic falloff."""

    x: float
    y: float
    z: float = 0.5
    radius: float = 6.0
    intensity: float = 1.0
    color: tuple[int, int, int] = (255, 220, 150)


def compute_point_lighting(
    wx: np.ndarray | float,
    wy: np.ndarray | float,
    ambient: AmbientLight25D | None = None,
    lights: Sequence[PointLight25D] = (),
) -> np.ndarray:
    """
    Compute RGB lighting multiplier `(..., 3)` float32:
      `ambient_color_norm * ambient.intensity + sum_i(light_color_norm_i * intensity_i * max(0, 1 - d/r)^2)`
    Up to 16 active lights are evaluated identically between pure NumPy and C99 kernels.
    """
    amb = ambient if ambient is not None else AmbientLight25D()
    wx_a = np.asarray(wx, dtype=np.float32)
    wy_a = np.asarray(wy, dtype=np.float32)
    shape = np.broadcast_shapes(wx_a.shape, wy_a.shape)

    amb_rgb = np.array(
        [
            (amb.color[0] / 255.0) * float(amb.intensity),
            (amb.color[1] / 255.0) * float(amb.intensity),
            (amb.color[2] / 255.0) * float(amb.intensity),
        ],
        dtype=np.float32,
    )
    out = np.broadcast_to(amb_rgb, shape + (3,)).copy()

    for light in lights[:16]:
        r = max(1e-4, float(light.radius))
        dx = wx_a - float(light.x)
        dy = wy_a - float(light.y)
        dist = np.sqrt(dx * dx + dy * dy)
        t = np.maximum(0.0, 1.0 - dist / r)
        falloff = (t * t) * float(light.intensity)
        lr = light.color[0] / 255.0
        lg = light.color[1] / 255.0
        lb = light.color[2] / 255.0
        out[..., 0] += falloff * lr
        out[..., 1] += falloff * lg
        out[..., 2] += falloff * lb

    return out
