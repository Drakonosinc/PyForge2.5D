from __future__ import annotations

from collections import OrderedDict
import math
from typing import Sequence
import warnings
import numpy as np
import pygame

from ..core.lighting import (
    AmbientLight25D,
    PointLight25D,
    compute_point_lighting,
    select_active_lights,
    validate_finite,
)
from ..core.texture import Texture25D
from .camera import IsoCamera
from .iso_map import IsoEntity, IsoMap, IsoTile


class IsoRenderer:
    """
    Fast unit-stacked 2.5D Isometric Renderer featuring:
      - Vectorized pre-warped textured isometric block caching (zero per-frame affine warping!)
      - Hidden-block occlusion culling for stacked columns
      - Painter-order sorting of tiles & fractional-coordinate entities with drop shadows
      - `AmbientLight25D` + `PointLight25D` illumination tinting (supporting both darkening and brightening)
    """

    def __init__(
        self,
        bg_color: tuple[int, int, int] = (18, 26, 40),
        ambient: AmbientLight25D | None = None,
        max_cache_entries: int = 256,
    ) -> None:
        self.bg_color = bg_color
        self.ambient: AmbientLight25D = ambient if ambient is not None else AmbientLight25D()
        self.max_cache_entries: int = max(32, int(max_cache_entries))
        self._face_cache: OrderedDict[tuple, pygame.Surface] = OrderedDict()
        self._shadow_cache: OrderedDict[tuple[int, int], pygame.Surface] = OrderedDict()
        self._entity_cache: OrderedDict[tuple[tuple[int, int], int, int], pygame.Surface] = OrderedDict()
        self._warned_light_limit: bool = False

    @staticmethod
    def _build_block_surface(tile: IsoTile, tw: int, th: int, eh: int) -> pygame.Surface:
        w = max(4, int(tw))
        h_top = max(4, int(th))
        h_side = max(2, int(eh))
        total_h = h_top + h_side
        half_w = w * 0.5
        half_h = h_top * 0.5

        rgba = np.zeros((total_h, w, 4), dtype=np.uint8)
        yy, xx = np.mgrid[0:total_h, 0:w].astype(np.float32)
        px = xx + 0.5
        py = yy + 0.5

        # 1. Top Diamond: u in [0,1], v in [0,1] evaluated at pixel centers
        u_top = ((px - half_w) / max(1.0, half_w) + py / max(1.0, half_h)) * 0.5
        v_top = (py / max(1.0, half_h) - (px - half_w) / max(1.0, half_w)) * 0.5
        top_mask = (u_top >= -1e-4) & (u_top <= 1.0 + 1e-4) & (v_top >= -1e-4) & (v_top <= 1.0 + 1e-4)
        if np.any(top_mask):
            if tile.top_texture is not None:
                tex = tile.top_texture
                tx = np.clip((u_top[top_mask] * tex.width).astype(np.int32), 0, tex.width - 1)
                ty = np.clip((v_top[top_mask] * tex.height).astype(np.int32), 0, tex.height - 1)
                rgba[top_mask, :3] = tex.rgb[ty, tx]
            else:
                rgba[top_mask, :3] = np.array(tile.top_color, dtype=np.uint8)
            rgba[top_mask, 3] = 255

        # 2. Left Side Parallelogram (West -> South): x < half_w, shaded 0.80x
        u_l = px / max(1.0, half_w)
        y_l_top = half_h + u_l * half_h
        v_l = (py - y_l_top) / max(1.0, float(h_side))
        left_mask = (
            (~top_mask)
            & (px < half_w)
            & (u_l >= -1e-4)
            & (u_l <= 1.0 + 1e-4)
            & (v_l >= -1e-4)
            & (v_l <= 1.0 + 1e-4)
        )
        if np.any(left_mask):
            if tile.side_left_texture is not None:
                tex = tile.side_left_texture
                tx = np.clip((u_l[left_mask] * tex.width).astype(np.int32), 0, tex.width - 1)
                ty = np.clip((v_l[left_mask] * tex.height).astype(np.int32), 0, tex.height - 1)
                rgba[left_mask, :3] = (tex.rgb[ty, tx].astype(np.float32) * 0.80).astype(np.uint8)
            else:
                rgba[left_mask, :3] = np.array(tile.left_color, dtype=np.uint8)
            rgba[left_mask, 3] = 255

        # 3. Right Side Parallelogram (South -> East): x >= half_w, shaded 0.60x
        u_r = (px - half_w) / max(1.0, half_w)
        y_r_top = h_top - u_r * half_h
        v_r = (py - y_r_top) / max(1.0, float(h_side))
        right_mask = (
            (~top_mask)
            & (px >= half_w)
            & (u_r >= -1e-4)
            & (u_r <= 1.0 + 1e-4)
            & (v_r >= -1e-4)
            & (v_r <= 1.0 + 1e-4)
        )
        if np.any(right_mask):
            if tile.side_right_texture is not None:
                tex = tile.side_right_texture
                tx = np.clip((u_r[right_mask] * tex.width).astype(np.int32), 0, tex.width - 1)
                ty = np.clip((v_r[right_mask] * tex.height).astype(np.int32), 0, tex.height - 1)
                rgba[right_mask, :3] = (tex.rgb[ty, tx].astype(np.float32) * 0.60).astype(np.uint8)
            else:
                rgba[right_mask, :3] = np.array(tile.right_color, dtype=np.uint8)
            rgba[right_mask, 3] = 255

        surf = pygame.Surface((w, total_h), pygame.SRCALPHA)
        rgb_wh = np.ascontiguousarray(np.transpose(rgba[:, :, :3], (1, 0, 2)))
        pygame.surfarray.blit_array(surf, rgb_wh)
        alp_v = pygame.surfarray.pixels_alpha(surf)
        alp_v[:, :] = rgba[:, :, 3].T
        del alp_v
        return surf

    @staticmethod
    def _tex_sig(tex: Texture25D | None, fallback_color: tuple[int, int, int], memo: dict[int, tuple[int, int]]) -> tuple:
        if tex is None:
            return fallback_color
        obj_id = id(tex)
        sig = memo.get(obj_id)
        if sig is None:
            sig = tex.cache_key()
            memo[obj_id] = sig
        return sig

    def _get_block_surface(
        self,
        tile: IsoTile,
        tw: int,
        th: int,
        eh: int,
        tex_sig_memo: dict[int, tuple[int, int]],
    ) -> pygame.Surface:
        key = (
            self._tex_sig(tile.top_texture, tile.top_color, tex_sig_memo),
            self._tex_sig(tile.side_left_texture, tile.left_color, tex_sig_memo),
            self._tex_sig(tile.side_right_texture, tile.right_color, tex_sig_memo),
            tw,
            th,
            eh,
        )
        cached = self._face_cache.get(key)
        if cached is not None:
            self._face_cache.move_to_end(key)
            return cached
        surf = self._build_block_surface(tile, tw, th, eh)
        self._face_cache[key] = surf
        while len(self._face_cache) > self.max_cache_entries:
            self._face_cache.popitem(last=False)
        return surf

    def _get_shadow_surface(self, sh_w: int, sh_h: int) -> pygame.Surface:
        key = (sh_w, sh_h)
        cached = self._shadow_cache.get(key)
        if cached is not None:
            self._shadow_cache.move_to_end(key)
            return cached
        sh_s = pygame.Surface((sh_w, sh_h), pygame.SRCALPHA)
        pygame.draw.ellipse(sh_s, (8, 12, 20, 110), (0, 0, sh_w, sh_h))
        self._shadow_cache[key] = sh_s
        while len(self._shadow_cache) > self.max_cache_entries:
            self._shadow_cache.popitem(last=False)
        return sh_s

    def _get_entity_surface(
        self,
        texture: Texture25D,
        dw: int,
        dh: int,
        tex_sig_memo: dict[int, tuple[int, int]],
    ) -> pygame.Surface:
        obj_id = id(texture)
        sig = tex_sig_memo.get(obj_id)
        if sig is None:
            sig = texture.cache_key()
            tex_sig_memo[obj_id] = sig
        key = (sig, dw, dh)
        cached = self._entity_cache.get(key)
        if cached is not None:
            self._entity_cache.move_to_end(key)
            return cached
        src = texture.to_surface()
        spr_s = pygame.transform.scale(src, (dw, dh))
        self._entity_cache[key] = spr_s
        while len(self._entity_cache) > self.max_cache_entries:
            self._entity_cache.popitem(last=False)
        return spr_s

    def _get_tinted_surface(self, base: pygame.Surface, mult_rgb: tuple[float, float, float]) -> pygame.Surface:
        r = max(0.0, float(mult_rgb[0]))
        g = max(0.0, float(mult_rgb[1]))
        b = max(0.0, float(mult_rgb[2]))
        if abs(r - 1.0) < 0.01 and abs(g - 1.0) < 0.01 and abs(b - 1.0) < 0.01:
            return base
        if r <= 1.005 and g <= 1.005 and b <= 1.005:
            mr = max(0, min(255, int(round(r * 255.0))))
            mg = max(0, min(255, int(round(g * 255.0))))
            mb = max(0, min(255, int(round(b * 255.0))))
            tinted = base.copy()
            tinted.fill((mr, mg, mb, 255), special_flags=pygame.BLEND_RGBA_MULT)
            return tinted

        # Brightening (> 1.0 on at least one channel): scale RGB in fixed-point while preserving alpha
        tinted = base.copy()
        px = pygame.surfarray.pixels3d(tinted)
        q = np.clip(np.round(np.array((r, g, b), dtype=np.float32) * 128.0), 0.0, 2048.0).astype(np.uint16)
        scaled = (px.astype(np.uint16) * q) >> 7
        np.minimum(scaled, 255, out=scaled)
        px[:] = scaled.astype(np.uint8)
        del px
        return tinted

    def render(
        self,
        screen: pygame.Surface,
        camera: IsoCamera,
        iso_map: IsoMap,
        entities: Sequence[IsoEntity] = (),
        lights: Sequence[PointLight25D] = (),
        highlight_tile: IsoTile | None = None,
    ) -> dict[str, int]:
        validate_finite("IsoCamera", x=camera.x, y=camera.y, zoom=camera.zoom)
        sw, sh = screen.get_size()
        screen.fill(self.bg_color)
        zoom = max(0.1, float(camera.zoom))
        half_w = max(4, int(math.ceil(camera.tile_w * zoom * 0.5)))
        tw = half_w * 2
        half_h = max(2, int(math.ceil(camera.tile_h * zoom * 0.5)))
        th = half_h * 2
        eh = max(4, int(math.ceil(camera.elevation_px * zoom)))

        active_lights, truncated = select_active_lights(lights, float(camera.x), float(camera.y), 16)
        if truncated and not self._warned_light_limit:
            self._warned_light_limit = True
            warnings.warn(
                "IsoRenderer: more than 16 PointLight25D sources provided; using the 16 closest lights.",
                UserWarning,
                stacklevel=2,
            )

        # Collect visible tiles (skip completely hidden interior column blocks!) and entities into unified painter list
        draw_list: list[tuple] = []
        for tile in iso_map.iter_tiles():
            if (
                iso_map.has_tile(tile.gx, tile.gy, tile.z + 1)
                and iso_map.has_tile(tile.gx + 1, tile.gy, tile.z)
                and iso_map.has_tile(tile.gx, tile.gy + 1, tile.z)
            ):
                continue
            sx, sy = camera.grid_to_screen(tile.gx, tile.gy, z=float(tile.z + 1), screen_size=(sw, sh))
            if sx + half_w < -4 or sx - half_w > sw + 4 or sy + th + eh < -4 or sy > sh + 4:
                continue
            draw_list.append((tile.gx + tile.gy, tile.z, float(tile.gx + tile.gy), 0, tile, sx, sy))

        for ent in entities:
            if not ent.visible or ent.scale <= 1e-4:
                continue
            sx, sy = camera.grid_to_screen(ent.gx, ent.gy, z=float(ent.z), screen_size=(sw, sh))
            dw = max(4, int(round(tw * 0.72 * ent.scale)))
            dh = max(4, int(round(dw * (ent.texture.height / max(1, ent.texture.width)))))
            ax, ay = ent.anchor
            ex0 = sx - dw * ax
            ey0 = sy - dh * ay
            ex1 = ex0 + dw
            ey1 = ey0 + dh
            if ent.cast_shadow:
                sh_w = max(8, int(tw * 0.44 * ent.scale))
                sh_h = max(4, int(th * 0.44 * ent.scale))
                ex0 = min(ex0, sx - sh_w * 0.5)
                ex1 = max(ex1, sx + sh_w * 0.5)
                ey0 = min(ey0, sy - sh_h * 0.5)
                ey1 = max(ey1, sy + sh_h * 0.5)
            if ex1 < -4 or ex0 > sw + 4 or ey1 < -4 or ey0 > sh + 4:
                continue
            cgx = int(math.floor(ent.gx))
            cgy = int(math.floor(ent.gy))
            cz = int(math.floor(ent.z))
            draw_list.append((cgx + cgy, cz, float(ent.gx + ent.gy), 1, ent, sx, sy, dw, dh))

        draw_list.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

        # Batch-compute lighting once for all draw items (including 3D Z elevation)
        n_items = len(draw_list)
        if n_items > 0:
            wx_arr = np.empty((n_items,), dtype=np.float32)
            wy_arr = np.empty((n_items,), dtype=np.float32)
            wz_arr = np.empty((n_items,), dtype=np.float32)
            for idx, item in enumerate(draw_list):
                obj = item[4]
                if item[3] == 0:
                    wx_arr[idx] = obj.gx + 0.5
                    wy_arr[idx] = obj.gy + 0.5
                    wz_arr[idx] = obj.z + 0.5
                else:
                    wx_arr[idx] = float(obj.gx)
                    wy_arr[idx] = float(obj.gy)
                    wz_arr[idx] = float(obj.z)
            lit_arr = compute_point_lighting(wx_arr, wy_arr, self.ambient, active_lights, wz=wz_arr)
        else:
            lit_arr = np.zeros((0, 3), dtype=np.float32)

        tiles_drawn = 0
        entities_drawn = 0
        hl_key = (highlight_tile.gx, highlight_tile.gy, highlight_tile.z) if highlight_tile is not None else None
        tex_sig_memo: dict[int, tuple[int, int]] = {}

        for idx, item in enumerate(draw_list):
            kind = item[3]
            obj = item[4]
            sx, sy = item[5], item[6]
            mult = (float(lit_arr[idx, 0]), float(lit_arr[idx, 1]), float(lit_arr[idx, 2]))

            if kind == 0:
                base_surf = self._get_block_surface(obj, tw, th, eh, tex_sig_memo)
                final_surf = self._get_tinted_surface(base_surf, mult)
                screen.blit(final_surf, (int(round(sx - half_w)), int(round(sy))))
                tiles_drawn += 1
                if hl_key == (obj.gx, obj.gy, obj.z):
                    pts = [
                        (int(round(sx)), int(round(sy))),
                        (int(round(sx + half_w)), int(round(sy + th * 0.5))),
                        (int(round(sx)), int(round(sy + th))),
                        (int(round(sx - half_w)), int(round(sy + th * 0.5))),
                    ]
                    pygame.draw.polygon(screen, (255, 232, 88), pts, 2)
            else:
                ent: IsoEntity = obj
                dw, dh = item[7], item[8]
                if ent.cast_shadow:
                    sh_w = max(8, int(tw * 0.44 * ent.scale))
                    sh_h = max(4, int(th * 0.44 * ent.scale))
                    sh_s = self._get_shadow_surface(sh_w, sh_h)
                    screen.blit(sh_s, (int(round(sx - sh_w * 0.5)), int(round(sy - sh_h * 0.5))))
                spr_s = self._get_entity_surface(ent.texture, dw, dh, tex_sig_memo)
                spr_s = self._get_tinted_surface(spr_s, mult)
                ax, ay = ent.anchor
                screen.blit(spr_s, (int(round(sx - dw * ax)), int(round(sy - dh * ay))))
                entities_drawn += 1

        return {"tiles_drawn": tiles_drawn, "entities_drawn": entities_drawn}
