from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence
import numpy as np
import pygame

from ..core.framebuffer import PixelBuffer
from ..core.lighting import Fog25D, validate_finite
from ..core.texture import Texture25D


@dataclass
class Mode7Camera:
    """SNES Mode-7 perspective ground-plane camera."""

    x: float = 0.0
    y: float = 0.0
    height: float = 32.0
    angle: float = 0.0
    pitch: float = 0.0
    fov: float = 70.0
    horizon_ratio: float = 0.45


@dataclass
class Mode7Sprite:
    """World-space 2.5D billboard standing on or above a Mode-7 ground plane."""

    x: float
    y: float
    texture: Texture25D
    z: float = 0.0
    scale: float = 24.0
    visible: bool = True


class Mode7Renderer:
    """
    SNES Mode-7 style perspective ground-plane renderer with sky gradient, distance fog,
    depth-sorted sprites, and optional C99 acceleration with identical NumPy fallback.
    """

    def __init__(
        self,
        ground_texture: Texture25D,
        render_scale: float = 0.5,
        wrap: bool = True,
        fog: Fog25D | None = None,
        sky_colors: tuple[tuple[int, int, int], tuple[int, int, int]] = ((28, 78, 162), (168, 214, 255)),
        border_color: tuple[int, int, int] = (24, 34, 48),
        use_native: bool = True,
    ) -> None:
        self.ground_texture: Texture25D = ground_texture
        self.render_scale: float = max(0.15, min(1.0, float(render_scale)))
        self.wrap: bool = bool(wrap)
        self.fog: Fog25D = fog if fog is not None else Fog25D(enabled=True, color=sky_colors[1], near=90.0, far=420.0)
        self.sky_colors = sky_colors
        self.border_color = border_color
        self.use_native: bool = bool(use_native)
        self._fb: PixelBuffer = PixelBuffer(320, 180)

    @property
    def native_active(self) -> bool:
        try:
            from ..core.native_bridge import HAS_NATIVE_25D, NATIVE_25D_LIB
            return bool(self.use_native and HAS_NATIVE_25D and NATIVE_25D_LIB is not None)
        except Exception:
            return False

    def _compute_horizon(self, rh: int, camera: Mode7Camera) -> int:
        p = max(-1.25, min(1.25, float(camera.pitch)))
        return int(round(rh * float(camera.horizon_ratio) + math.tan(p) * (rh * 0.45)))

    def _draw_sky(self, rgb: np.ndarray, horizon: int) -> None:
        rh, _, _ = rgb.shape
        h_clamped = max(0, min(rh, horizon + 1))
        if h_clamped > 0:
            top_c = np.array(self.sky_colors[0], dtype=np.float32)
            hor_c = np.array(self.sky_colors[1], dtype=np.float32)
            t = np.linspace(0.0, 1.0, h_clamped, dtype=np.float32)[:, None]
            grad = np.clip(top_c * (1.0 - t) + hor_c * t, 0.0, 255.0).astype(np.uint8)
            rgb[:h_clamped, :, :] = grad[:, None, :]

    def _render_numpy_plane(self, rgb: np.ndarray, camera: Mode7Camera, horizon: int) -> None:
        rh, rw, _ = rgb.shape
        self._draw_sky(rgb, horizon)
        start_y = max(0, horizon + 1)
        if start_y >= rh:
            return

        fov_rad = math.radians(max(20.0, min(140.0, float(camera.fov))))
        plane_len = math.tan(fov_rad * 0.5)
        focal_px = (rw * 0.5) / max(1e-5, plane_len)
        dir_x = math.cos(camera.angle)
        dir_y = math.sin(camera.angle)
        plane_x = -dir_y * plane_len
        plane_y = dir_x * plane_len

        rows = np.arange(start_y, rh, dtype=np.float32)
        p = np.maximum(rows - float(horizon), 0.5)
        row_dist = (max(1.0, float(camera.height)) * focal_px) / p  # (R,)

        col_norm = (2.0 * (np.arange(rw, dtype=np.float32) + 0.5) / rw) - 1.0
        ray_dx = (dir_x + plane_x * col_norm).astype(np.float32)
        ray_dy = (dir_y + plane_y * col_norm).astype(np.float32)

        wx = float(camera.x) + row_dist[:, None] * ray_dx[None, :]
        wy = float(camera.y) + row_dist[:, None] * ray_dy[None, :]

        tex = self.ground_texture
        ix = np.floor(wx).astype(np.int32)
        iy = np.floor(wy).astype(np.int32)
        if self.wrap:
            tx = ix % tex.width
            ty = iy % tex.height
            sampled = tex.rgb[ty, tx].astype(np.float32)
        else:
            oob = (ix < 0) | (ix >= tex.width) | (iy < 0) | (iy >= tex.height)
            tx = np.clip(ix, 0, tex.width - 1)
            ty = np.clip(iy, 0, tex.height - 1)
            sampled = tex.rgb[ty, tx].astype(np.float32)
            if np.any(oob):
                sampled[oob] = np.array(self.border_color, dtype=np.float32)

        if self.fog.enabled:
            f = self.fog.factor(row_dist)[:, None, None]
            fog_c = np.array(self.fog.color, dtype=np.float32)
            sampled = sampled * (1.0 - f) + fog_c * f

        rgb[start_y:rh, :, :] = np.clip(sampled, 0.0, 255.0).astype(np.uint8)

    def _render_sprites(
        self,
        rgb: np.ndarray,
        camera: Mode7Camera,
        horizon: int,
        sprites: Sequence[Mode7Sprite],
    ) -> int:
        if not sprites:
            return 0
        rh, rw, _ = rgb.shape
        fov_rad = math.radians(max(20.0, min(140.0, float(camera.fov))))
        plane_len = math.tan(fov_rad * 0.5)
        focal_px = (rw * 0.5) / max(1e-5, plane_len)
        inv_plane = 1.0 / max(1e-5, plane_len)
        dir_x = math.cos(camera.angle)
        dir_y = math.sin(camera.angle)

        ordered: list[tuple[float, Mode7Sprite]] = []
        for sp in sprites:
            if not sp.visible:
                continue
            dx = sp.x - camera.x
            dy = sp.y - camera.y
            depth = dx * dir_x + dy * dir_y
            if depth > 1.0:
                ordered.append((depth, sp))
        ordered.sort(key=lambda item: item[0], reverse=True)

        drawn = 0
        fog_c = np.array(self.fog.color, dtype=np.float32)
        cam_h = max(1.0, float(camera.height))
        max_spr_px = rh * 6.0
        for depth, sp in ordered:
            sx = sp.x - camera.x
            sy = sp.y - camera.y
            trans_x = (-sx * dir_y + sy * dir_x) * inv_plane
            screen_cx = (rw * 0.5) * (1.0 + trans_x / depth)
            spr_px = (focal_px / depth) * float(sp.scale)
            if spr_px < 1.5 or spr_px > max_spr_px:
                continue

            fade_d = min(1.0, (depth - 1.0) / 5.0)
            fade_s = min(1.0, (max_spr_px - spr_px) / max(1.0, rh * 3.5))
            near_alpha = min(fade_d, fade_s)
            if near_alpha <= 1e-3:
                continue

            bot_y = horizon + ((cam_h - float(sp.z)) * focal_px) / depth
            top_y = bot_y - spr_px
            x0 = max(0, int(math.floor(screen_cx - spr_px * 0.5)))
            x1 = min(rw, int(math.ceil(screen_cx + spr_px * 0.5)))
            y0 = max(0, int(math.floor(top_y)))
            y1 = min(rh, int(math.ceil(bot_y)))
            if x1 <= x0 or y1 <= y0:
                continue

            tex = sp.texture
            src_rgb = tex.rgb
            if self.fog.enabled:
                f = float(self.fog.factor(depth))
                if f > 0.0:
                    src_rgb = np.clip(
                        src_rgb.astype(np.float32) * (1.0 - f) + fog_c * f,
                        0.0,
                        255.0,
                    ).astype(np.uint8)
            xs = np.arange(x0, x1, dtype=np.float32)
            ys = np.arange(y0, y1, dtype=np.float32)
            tx = np.clip(((xs - (screen_cx - spr_px * 0.5)) * (tex.width / spr_px)).astype(np.int32), 0, tex.width - 1)
            ty = np.clip(((ys - top_y) * (tex.height / spr_px)).astype(np.int32), 0, tex.height - 1)
            patch_u8 = src_rgb[ty[:, None], tx[None, :]]

            if near_alpha < 0.999:
                dest = rgb[y0:y1, x0:x1, :]
                blended = (
                    dest.astype(np.float32) * (1.0 - near_alpha) + patch_u8.astype(np.float32) * near_alpha
                ).astype(np.uint8)
                if tex.alpha is not None:
                    mask = tex.alpha[ty[:, None], tx[None, :]] >= 128
                    dest[mask] = blended[mask]
                    rgb[y0:y1, x0:x1, :] = dest
                else:
                    rgb[y0:y1, x0:x1, :] = blended
            elif tex.alpha is not None:
                mask = tex.alpha[ty[:, None], tx[None, :]] >= 128
                dest = rgb[y0:y1, x0:x1, :]
                dest[mask] = patch_u8[mask]
                rgb[y0:y1, x0:x1, :] = dest
            else:
                rgb[y0:y1, x0:x1, :] = patch_u8
            drawn += 1

        return drawn

    def render(
        self,
        screen: pygame.Surface,
        camera: Mode7Camera,
        sprites: Sequence[Mode7Sprite] = (),
    ) -> dict[str, int | bool]:
        validate_finite(
            "Mode7Camera",
            x=camera.x,
            y=camera.y,
            height=camera.height,
            angle=camera.angle,
            pitch=camera.pitch,
            fov=camera.fov,
            horizon_ratio=camera.horizon_ratio,
        )
        sw, sh = screen.get_size()
        rw = max(32, int(round(sw * self.render_scale)))
        rh = max(24, int(round(sh * self.render_scale)))
        self._fb.resize(rw, rh)
        horizon = self._compute_horizon(rh, camera)

        used_native = False
        from ..core.native_bridge import HAS_NATIVE_25D, NATIVE_25D_LIB

        lib = NATIVE_25D_LIB
        if self.use_native and HAS_NATIVE_25D and lib is not None:
            self._draw_sky(self._fb.rgb, horizon)
            tex = self.ground_texture
            tex_rgb = tex.rgb if tex.rgb.flags["C_CONTIGUOUS"] else np.ascontiguousarray(tex.rgb, dtype=np.uint8)
            lib.pf25d_render_mode7(
                self._fb.rgb.ctypes.data,
                rw,
                rh,
                horizon,
                float(camera.x),
                float(camera.y),
                max(1.0, float(camera.height)),
                float(camera.angle),
                float(camera.fov),
                tex_rgb.ctypes.data,
                tex.width,
                tex.height,
                1 if self.wrap else 0,
                int(self.border_color[0]),
                int(self.border_color[1]),
                int(self.border_color[2]),
                1 if self.fog.enabled else 0,
                float(self.fog.near),
                float(self.fog.far),
                float(self.fog.color[0]),
                float(self.fog.color[1]),
                float(self.fog.color[2]),
            )
            used_native = True
        else:
            self._render_numpy_plane(self._fb.rgb, camera, horizon)

        sprites_drawn = self._render_sprites(self._fb.rgb, camera, horizon, sprites)
        self._fb.blit_to(screen)
        return {"width": rw, "height": rh, "sprites_drawn": sprites_drawn, "native": used_native}
